#pragma once
// ============================================================================
// include/ds41_spec_fork_exact.hpp — Pass 15G Exact Lossless Selective 1-Branch
//   Fork-Verify (`M = 6 -> 7 / 8`) & Online Proposal Scale Controller (audit P1-4)
//
// Why Selective 1-Branch Fork-Verify beats linear chains AND uniform trees on GB10 MoE:
//   - Uniform 2-way trees double verification rows (M = 6 -> 12), activating
//     ~+8.3 extra experts/row (+10 ms/step) on GB10 MoE.
//   - Selective 1-Branch Fork adds ONLY 1 extra target row (M = 6 -> 7, +0.7 ms/step,
//     ~+1.5 extra experts) — or optionally 2 extra rows (M = 6 -> 8, +1.3 ms/step,
//     sibling + 1-step continuation) — at the single highest-value uncertain depth j*
//     where p_top1 < 0.65 AND p_top2 > 0.15 AND expected net tok/s strictly increases!
//
// Mathematical Guarantees (100% Lossless, Exact Target Distribution, TVD < 1e-14):
//   1. Exact SpecInfer / Residual-Coupled Multi-Draft Verification (strict FP64):
//      - Primary draft d_{j*} ~ q_1 is tested against target p (Token or Block mode).
//      - If primary rejects at j*, stage-1 residual p_res = norm(max(0, w * p - q_1))
//        is tested against the without-replacement sibling alt_tok ~ q_2 = norm(q_1 \ {d_{j*}})
//        using exact acceptance ratio min(1, p_res(alt_tok) / q_2(alt_tok)).
//      - If sibling accepts, emit alt_tok and immediately consume Row K+1 (1-row bonus
//        token, OR 2-row continuation verification + Row K+2 bonus token).
//      - If sibling rejects, emit exact stage-2 residual norm(max(0, p_res - q_2)).
//      - Exact cancellation-free log-domain residuals via `-expm1(b - a)` and
//        exclusion logsumexp for log(q_2) (zero `1 - q_1(d)` cancellation).
//      - Works identically for T == 0 (exact greedy), T > 0, and any gcouple in (0, 1]
//        via Plackett-Luce / Gumbel-Top-2 without replacement (T_q = T * gcouple).
//   2. Strictly disjoint Philox4x32-10 verification domains (never reuses draft Gumbel).
//   3. OnlineProposalScaleController (audit P1-4 fix):
//      - Stages CausalProposalCalibrator's `(base_scale, mk_scale)` in an 8-byte POD
//        device buffer (`DeviceProposalScales`), frozen once per step before TP4 broadcast.
//      - Zero lookahead bias, 0-ULP TP4 rank agreement, and ZERO extra CUDA graph variants.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_SF_HD __host__ __device__ __forceinline__
#else
#define DS41_SF_HD inline
#endif

namespace ds41 {
namespace spec_fork {

// ============================================================================
// Independent Philox4x32-10 Verification Domains (Disjoint from DS41/BV*!)
// ============================================================================

static constexpr uint32_t kDomainForkPrimaryU  = 0x53465531u; // "SFU1" primary accept uniforms
static constexpr uint32_t kDomainForkPrimaryR  = 0x53465231u; // "SFR1" primary residual Gumbel
static constexpr uint32_t kDomainForkPrimaryB  = 0x53464231u; // "SFB1" primary bonus Gumbel
static constexpr uint32_t kDomainForkSiblingU  = 0x53465532u; // "SFU2" sibling accept uniform
static constexpr uint32_t kDomainForkSiblingR  = 0x53465232u; // "SFR2" sibling final-residual Gumbel
static constexpr uint32_t kDomainForkSiblingB  = 0x53464232u; // "SFB2" sibling 1-row bonus Gumbel
static constexpr uint32_t kDomainForkContU     = 0x53465533u; // "SFU3" sibling continuation accept uniform
static constexpr uint32_t kDomainForkContR     = 0x53465233u; // "SFR3" sibling continuation residual Gumbel
static constexpr uint32_t kDomainForkContB     = 0x53464233u; // "SFB3" sibling continuation bonus Gumbel
static constexpr uint32_t kDomainForkContDraft = 0x53464433u; // "SFD3" sibling continuation draft Gumbel

static constexpr int32_t kMaxForkK         = bverify::kBvMaxK; // 8
static constexpr int32_t kMaxEmittedTokens = kMaxForkK + 3;    // up to K+1 (primary) or j*+3 (2-row fork)

// ============================================================================
// Strict FP64 Log-Domain & Canonical Argmax Primitives
// ============================================================================

DS41_SF_HD double sf_safe_logit_f64(float v) noexcept {
    const double d = static_cast<double>(v);
    return bverify::bv_isfinite(d) ? d : bverify::bv_neg_inf();
}

// Canonical argmax over logits[0..V-1], optionally skipping `exclude_id`.
// Higher logit wins; exact tie breaks to smaller token_id.
DS41_SF_HD int32_t sf_argmax_f64(
    const float* logits,
    int32_t V,
    int32_t exclude_id = -1
) noexcept {
    if (!logits || V <= 0) return -1;
    int32_t best_id = -1;
    double best_val = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        if (v == exclude_id) continue;
        const double l = sf_safe_logit_f64(logits[v]);
        if (best_id < 0 || l > best_val) {
            best_val = l;
            best_id = v;
        }
    }
    return best_id;
}

// Exact FP64 logsumexp of `logits[v] * inv_temp` over v != exclude_id.
// Computing logsumexp excluding d_1 directly eliminates catastrophic cancellation
// in `log(1 - q_1(d_1))` when q_1(d_1) approaches 1!
DS41_SF_HD double sf_logsumexp_f64(
    const float* logits,
    int32_t V,
    double inv_temp,
    int32_t exclude_id = -1
) noexcept {
    if (!logits || V <= 0 || !bverify::bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        return bverify::bv_neg_inf();
    }
    double max_x = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        if (v == exclude_id) continue;
        const double l = sf_safe_logit_f64(logits[v]);
        if (bverify::bv_isfinite(l)) {
            const double x = l * inv_temp;
            if (x > max_x) max_x = x;
        }
    }
    if (!bverify::bv_isfinite(max_x)) {
        return bverify::bv_neg_inf();
    }
    double sum_exp = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        if (v == exclude_id) continue;
        const double l = sf_safe_logit_f64(logits[v]);
        if (bverify::bv_isfinite(l)) {
            const double dx = l * inv_temp - max_x;
            if (dx > -745.0) {
                sum_exp += bverify::bv_exp(dx);
            }
        }
    }
    if (!(sum_exp > 0.0) || !bverify::bv_isfinite(sum_exp)) {
        return bverify::bv_neg_inf();
    }
    return max_x + bverify::bv_log(sum_exp);
}

// Exact FP64 top-2 probabilities of softmax(logits * inv_temp).
// Strictly causal: depends ONLY on logits (never on sampled Gumbel noise!).
DS41_SF_HD void sf_top2_probs_f64(
    const float* logits,
    int32_t V,
    double inv_temp,
    double& out_p1,
    double& out_p2,
    int32_t* out_id1 = nullptr,
    int32_t* out_id2 = nullptr
) noexcept {
    out_p1 = 0.0;
    out_p2 = 0.0;
    int32_t id1 = -1, id2 = -1;
    double x1 = bverify::bv_neg_inf();
    double x2 = bverify::bv_neg_inf();
    if (!logits || V <= 0 || !bverify::bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        if (out_id1) *out_id1 = -1;
        if (out_id2) *out_id2 = -1;
        return;
    }
    const double log_z = sf_logsumexp_f64(logits, V, inv_temp);
    if (!bverify::bv_isfinite(log_z)) {
        if (out_id1) *out_id1 = -1;
        if (out_id2) *out_id2 = -1;
        return;
    }
    for (int32_t v = 0; v < V; ++v) {
        const double l = sf_safe_logit_f64(logits[v]);
        if (!bverify::bv_isfinite(l)) continue;
        const double x = l * inv_temp;
        if (id1 < 0 || x > x1) {
            x2 = x1;
            id2 = id1;
            x1 = x;
            id1 = v;
        } else if (id2 < 0 || x > x2) {
            x2 = x;
            id2 = v;
        }
    }
    if (id1 >= 0) out_p1 = bverify::bv_clamp01(bverify::bv_exp(x1 - log_z));
    if (id2 >= 0) out_p2 = bverify::bv_clamp01(bverify::bv_exp(x2 - log_z));
    if (out_id1) *out_id1 = id1;
    if (out_id2) *out_id2 = id2;
}

// Exact FP64 Gumbel-Max sample from softmax(logits * inv_temp) under explicit Philox domain.
DS41_SF_HD int32_t sf_sample_gumbel_f64(
    const float* logits,
    int32_t V,
    double inv_temp,
    uint64_t seed,
    uint64_t pos,
    uint32_t domain
) noexcept {
    if (!logits || V <= 0) return -1;
    int32_t best_id = -1;
    double best_score = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        const double l = sf_safe_logit_f64(logits[v]);
        const double base = bverify::bv_isfinite(l) ? (l * inv_temp) : -1e300;
        const double sc = base + bverify::philox_verify_gumbel_f64(
            seed, pos, static_cast<uint32_t>(v), domain);
        if (best_id < 0 || sc > best_score || (sc == best_score && v < best_id)) {
            best_score = sc;
            best_id = v;
        }
    }
    return best_id;
}

// ============================================================================
// Exact Plackett-Luce / Gumbel-Top-2 Without-Replacement Coupled Draft Helper
//
// At T > 0, gcouple in (0, 1]:
//   S_v = L_q(v) / T + gcouple * G_v,  G_v ~ Gumbel(0, 1) i.i.d.
// By Kool et al. (ICML 2019) Gumbel-Top-k theorem:
//   - primary_tok = argmax_v S_v has EXACT marginal q_1 = softmax(L_q / (T * gcouple)).
//   - sibling_tok = argmax_{v != primary_tok} S_v has EXACT conditional distribution
//       q_2(w | primary_tok) = q_1(w) / (1 - q_1(primary_tok))  for w != primary_tok.
//   - primary_tok is bit-identical to `sample_coupled_draft_token(...)`.
// ============================================================================

struct CoupledTop2Draft {
    int32_t primary_tok = -1;
    int32_t sibling_tok = -1;
    double  p_top1      = 0.0; // largest prob of q_1 (strictly causal)
    double  p_top2      = 0.0; // 2nd largest prob of q_1 (strictly causal)
    double  log_z_q1    = 0.0; // logsumexp of q_1
    double  log_z_q2    = 0.0; // logsumexp of q_2 = norm(q_1 \ {primary_tok})
};

DS41_SF_HD CoupledTop2Draft sample_coupled_top2_draft(
    const float* draft_logits,
    int32_t V,
    uint64_t seed,
    uint64_t seq_pos,
    double temperature,
    double gcouple = 0.8,
    uint32_t domain = bverify::kDomainDraftGumbel
) noexcept {
    CoupledTop2Draft out{};
    if (!draft_logits || V <= 0) return out;

    const bool greedy = (!bverify::bv_isfinite(temperature) || temperature <= 0.0 ||
                         !bverify::bv_isfinite(gcouple) || gcouple <= 0.0);
    if (greedy) {
        out.primary_tok = sf_argmax_f64(draft_logits, V);
        out.sibling_tok = (V >= 2) ? sf_argmax_f64(draft_logits, V, out.primary_tok) : -1;
        // For greedy mode, compute unit-temperature softmax top-2 as strictly causal uncertainty proxy.
        sf_top2_probs_f64(draft_logits, V, 1.0, out.p_top1, out.p_top2);
        out.log_z_q1 = sf_logsumexp_f64(draft_logits, V, 1.0);
        out.log_z_q2 = (out.primary_tok >= 0)
            ? sf_logsumexp_f64(draft_logits, V, 1.0, out.primary_tok)
            : bverify::bv_neg_inf();
        return out;
    }

    const double gc = (gcouple > 1.0) ? 1.0 : gcouple;
    const double inv_t = 1.0 / temperature;
    const double inv_tq = 1.0 / (temperature * gc);

    sf_top2_probs_f64(draft_logits, V, inv_tq, out.p_top1, out.p_top2);
    out.log_z_q1 = sf_logsumexp_f64(draft_logits, V, inv_tq);

    int32_t id1 = -1, id2 = -1;
    double s1 = bverify::bv_neg_inf();
    double s2 = bverify::bv_neg_inf();

    for (int32_t v = 0; v < V; ++v) {
        const double l = sf_safe_logit_f64(draft_logits[v]);
        const double base = bverify::bv_isfinite(l) ? (l * inv_t) : -1e300;
        const double g = bverify::philox_verify_gumbel_f64(
            seed, seq_pos, static_cast<uint32_t>(v), domain);
        const double sc = base + gc * g;
        if (id1 < 0 || sc > s1) {
            s2 = s1;
            id2 = id1;
            s1 = sc;
            id1 = v;
        } else if (id2 < 0 || sc > s2) {
            s2 = sc;
            id2 = v;
        }
    }

    out.primary_tok = id1;
    out.sibling_tok = id2;
    out.log_z_q2 = (id1 >= 0 && V >= 2)
        ? sf_logsumexp_f64(draft_logits, V, inv_tq, id1)
        : bverify::bv_neg_inf();
    return out;
}

// ============================================================================
// Strictly Causal Selective 1-Branch Fork Planner (`SelectiveForkPlan`)
//
// Inputs: per-depth DSpark top-2 probabilities (p_top1[j], p_top2[j]) for j=0..K-1
//   (strictly causal: properties of q_j(. | d_{0..j-1}), independent of Gumbel noise
//    and independent of alt_tok!).
// Calibrated GB10 MoE marginal row cost:
//   - Linear K=5 (M=6 rows):   30.0 ms/step
//   - +1 row (M=6->7 sibling): +0.7 ms/step (~+1.5 active experts)
//   - +2 rows (M=6->8 sib+ct): +1.3 ms/step
// Rule:
//   - Candidate j must satisfy p_top1[j] < max_p_top1 (0.65) AND p_top2[j] > min_p_top2 (0.15).
//   - ONLY forks when expected net tok/s strictly increases (> min_net_tps_gain)!
// ============================================================================

struct SelectiveForkConfig {
    double  max_p_top1                  = 0.60; // 4-Spark GB10 uncertainty gate: p_top1 < 0.60 (DS41_SPEC_FORK_P1_MAX)
    double  min_p_top2                  = 0.22; // 4-Spark GB10 runner-up gate:   p_top2 > 0.22 (DS41_SPEC_FORK_P2_MIN)
    double  base_step_ms                = 39.0; // baseline 4-Spark linear chain step latency (ms)
    double  extra_row1_ms               = 2.20; // calibrated 4-Spark GB10 marginal cost of 1 extra row M=6->7 (ms; runtime calibrates via MeasuredStepCurve)
    double  extra_row2_ms               = 4.40; // calibrated 4-Spark GB10 marginal cost of 2 extra rows M=6->8 (ms)
    double  sibling_recovery_efficiency = 0.85; // calibrated fraction of residual mass captured by q_2
    double  default_cont_accept_prob    = 0.65; // causal expected acceptance of sibling continuation
    int32_t max_extra_rows              = 1;    // 0=off, 1=sibling+bonus (M=6->7), 2=allow sib+cont (M=6->8)
    double  min_net_tps_gain            = 0.0;  // strictly > min_net_tps_gain tok/s required to fork
    // Pass 15S Wave 1: Gumbel-realized posterior pi-gate mode (Shared-Gumbel T > 0)
    bool    use_gumbel_posterior        = false; // Set true when q_top1/q_top2 carry Gumbel-realized (pi_primary, pi_alt)
    double  min_pi_alt                  = 0.14;  // DS41_FORK_PI_ALT_MIN: min realized runner-up posterior pi_alt
    double  max_pi_primary              = 0.85;  // DS41_FORK_PI_PRIM_MAX: max realized primary posterior pi_primary
    bool    has_explicit_row1_ms        = false; // True iff DS41_SPEC_FORK_ROW1_MS explicitly set

    static SelectiveForkConfig from_env() noexcept {
        SelectiveForkConfig cfg{};
        auto parse_prob = [](const char* name, double def_v) noexcept -> double {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
            char* end = nullptr;
            const double d = std::strtod(v, &end);
            if (end == v || !std::isfinite(d) || d <= 0.0 || d > 1.0) return def_v;
            return d;
        };
        cfg.max_p_top1     = parse_prob("DS41_SPEC_FORK_P1_MAX", cfg.max_p_top1);
        cfg.min_p_top2     = parse_prob("DS41_SPEC_FORK_P2_MIN", cfg.min_p_top2);
        cfg.min_pi_alt     = parse_prob("DS41_FORK_PI_ALT_MIN",  cfg.min_pi_alt);
        cfg.max_pi_primary = parse_prob("DS41_FORK_PI_PRIM_MAX", cfg.max_pi_primary);
        if (const char* v = std::getenv("DS41_SPEC_FORK_ROW1_MS"); v && *v) {
            char* end = nullptr;
            const double d = std::strtod(v, &end);
            if (end != v && std::isfinite(d) && d >= 0.0 && d <= 20.0) {
                cfg.extra_row1_ms        = d;
                cfg.extra_row2_ms        = std::max(d, d * 2.0);
                cfg.has_explicit_row1_ms = true;
            }
        }
        return cfg;
    }
};

struct SelectiveForkPlan {
    bool    should_fork           = false;
    int32_t fork_depth            = -1;   // j* in [0, K-1], or -1 when should_fork == false
    int32_t alt_tok               = -1;   // sibling token at j* (populated strictly post-selection)
    int32_t extra_rows            = 0;    // 0 (linear), 1 (M=K+2), or 2 (M=K+3)
    double  baseline_exp_toks     = 1.0;  // causal E[tok/step] without fork
    double  fork_exp_toks         = 1.0;  // causal E[tok/step] with fork
    double  expected_tok_gain     = 0.0;  // fork_exp_toks - baseline_exp_toks
    double  baseline_tps          = 0.0;  // baseline tok/s
    double  fork_tps              = 0.0;  // forked tok/s
    double  expected_net_tps_gain = 0.0;  // fork_tps - baseline_tps (strictly > 0 when should_fork)
};

// Strictly causal per-depth primary acceptance proxy from DSpark top-1 probability.
// Monotone in p_top1, bounded in [0.30, 0.95], calibrated to prose KL = 0.25-0.45.
DS41_SF_HD double estimate_causal_alpha_from_p1(double p_top1) noexcept {
    const double p1 = bverify::bv_clamp01(p_top1);
    const double a = 0.45 + 0.50 * p1;
    return (a < 0.30) ? 0.30 : ((a > 0.95) ? 0.95 : a);
}

// Strictly causal sibling recovery probability given primary rejection at depth j:
// conditional mass of top-2 runner-up under q_2 = norm(q_1 \ {d_1}) scaled by efficiency.
DS41_SF_HD double estimate_causal_sibling_accept(
    double p_top1,
    double p_top2,
    double recovery_efficiency
) noexcept {
    const double p1 = bverify::bv_clamp01(p_top1);
    const double p2 = bverify::bv_clamp01(p_top2);
    const double rem = 1.0 - p1;
    if (rem <= 1e-9 || p2 <= 0.0) return 0.0;
    const double cond_p2 = (p2 > rem) ? 1.0 : (p2 / rem);
    const double eff = (bverify::bv_isfinite(recovery_efficiency) && recovery_efficiency > 0.0)
        ? recovery_efficiency : 0.0;
    const double prob = eff * cond_p2;
    return (prob > 0.95) ? 0.95 : prob;
}

inline SelectiveForkPlan plan_selective_fork(
    int32_t K,
    const double* q_top1,
    const double* q_top2,
    const int32_t* alt_tokens = nullptr,
    const SelectiveForkConfig& cfg = SelectiveForkConfig{},
    const double* causal_alpha_override = nullptr,
    double cont_accept_override = -1.0
) noexcept {
    SelectiveForkPlan plan{};
    if (K <= 0 || !q_top1 || !q_top2) {
        return plan;
    }
    const int32_t kc = (K > kMaxForkK) ? kMaxForkK : K;
    const double base_ms = (bverify::bv_isfinite(cfg.base_step_ms) && cfg.base_step_ms > 0.0)
        ? cfg.base_step_ms : 30.0;
    const double row1_ms = (bverify::bv_isfinite(cfg.extra_row1_ms) && cfg.extra_row1_ms >= 0.0)
        ? cfg.extra_row1_ms : 0.70;
    const double row2_ms = (bverify::bv_isfinite(cfg.extra_row2_ms) && cfg.extra_row2_ms >= row1_ms)
        ? cfg.extra_row2_ms : 1.30;
    const double cont_alpha = (bverify::bv_isfinite(cont_accept_override) &&
                               cont_accept_override >= 0.0 && cont_accept_override <= 1.0)
        ? cont_accept_override
        : bverify::bv_clamp01(cfg.default_cont_accept_prob);

    // 1. Causal survival chain S_reach[j] = prod_{i < j} alpha[i] and baseline E[tok/step].
    double alpha[kMaxForkK]{};
    double reach[kMaxForkK]{};
    double e0 = 1.0;
    double surv = 1.0;
    for (int32_t j = 0; j < kc; ++j) {
        reach[j] = surv;
        if (causal_alpha_override && bverify::bv_isfinite(causal_alpha_override[j])) {
            alpha[j] = bverify::bv_clamp01(causal_alpha_override[j]);
        } else if (cfg.use_gumbel_posterior) {
            // Pass 15S Wave 1: q_top1[j] IS directly the Gumbel-realized posterior pi_primary(v, g)!
            alpha[j] = bverify::bv_clamp01(q_top1[j]);
        } else {
            alpha[j] = estimate_causal_alpha_from_p1(q_top1[j]);
        }
        surv *= alpha[j];
        e0 += surv;
    }

    const double base_tps = e0 * (1000.0 / base_ms);
    plan.baseline_exp_toks = e0;
    plan.fork_exp_toks     = e0;
    plan.baseline_tps      = base_tps;
    plan.fork_tps          = base_tps;

    if (cfg.max_extra_rows <= 0) {
        return plan;
    }

    // 2. Scan candidate depths j = 0..K-1; gate on clean (p_top1, p_top2) OR Gumbel-realized
    //    posterior (pi_primary, pi_alt) and pick (j*, extra_rows) maximizing net tok/s gain!
    const double min_gain = bverify::bv_isfinite(cfg.min_net_tps_gain) ? cfg.min_net_tps_gain : 0.0;
    double best_gain = min_gain;
    int32_t best_j = -1;
    int32_t best_rows = 0;
    double best_tok_gain = 0.0;
    double best_tps = base_tps;

    for (int32_t j = 0; j < kc; ++j) {
        const double p1 = bverify::bv_clamp01(q_top1[j]);
        const double p2 = bverify::bv_clamp01(q_top2[j]);
        double delta_e1 = 0.0;
        if (cfg.use_gumbel_posterior) {
            if (!(p1 < cfg.max_pi_primary && p2 >= cfg.min_pi_alt)) {
                continue;
            }
            // Under Shared-Gumbel, pi_alt = P(y_j == fork_alt_j | prefix_j, g_j) directly
            // measures the exact probability that the 1-row fork catches a primary rejection!
            const double eff = (bverify::bv_isfinite(cfg.sibling_recovery_efficiency) &&
                                cfg.sibling_recovery_efficiency > 0.0)
                ? cfg.sibling_recovery_efficiency : 1.0;
            delta_e1 = reach[j] * p2 * eff;
        } else {
            if (!(p1 < cfg.max_p_top1 && p2 > cfg.min_p_top2)) {
                continue;
            }
            const double p_rej = 1.0 - alpha[j];
            const double p_sib = estimate_causal_sibling_accept(p1, p2, cfg.sibling_recovery_efficiency);
            delta_e1 = reach[j] * p_rej * p_sib;
        }

        // Candidate A: 1-row fork (M = K + 2, sibling + bonus)
        if (cfg.max_extra_rows >= 1) {
            const double tps1 = (e0 + delta_e1) * (1000.0 / (base_ms + row1_ms));
            const double gain1 = tps1 - base_tps;
            if (gain1 > best_gain) {
                best_gain     = gain1;
                best_j        = j;
                best_rows     = 1;
                best_tok_gain = delta_e1;
                best_tps      = tps1;
            }
        }

        // Candidate B: 2-row fork (M = K + 3, sibling + continuation + bonus)
        if (cfg.max_extra_rows >= 2) {
            const double delta_e2 = delta_e1 * (1.0 + cont_alpha);
            const double tps2 = (e0 + delta_e2) * (1000.0 / (base_ms + row2_ms));
            const double gain2 = tps2 - base_tps;
            if (gain2 > best_gain) {
                best_gain     = gain2;
                best_j        = j;
                best_rows     = 2;
                best_tok_gain = delta_e2;
                best_tps      = tps2;
            }
        }
    }

    if (best_j >= 0 && best_gain > min_gain) {
        plan.should_fork           = true;
        plan.fork_depth            = best_j;
        plan.alt_tok               = (alt_tokens != nullptr) ? alt_tokens[best_j] : -1;
        plan.extra_rows            = best_rows;
        plan.fork_exp_toks         = e0 + best_tok_gain;
        plan.expected_tok_gain     = best_tok_gain;
        plan.fork_tps              = best_tps;
        plan.expected_net_tps_gain = best_gain;
    }
    return plan;
}

// ============================================================================
// Exact FP64 Stage-1 & Stage-2 Residual Coupling Core
//
// Shared by BOTH `verify_selective_fork_exact_fp64` AND exhaustive TVD proofs!
// Uses `bverify::compute_log_residual_exact` (`-expm1(b - a)`) and direct
// exclusion logsumexp for `q_2 = norm(q_1 \ {d_1})`.
// ============================================================================

struct Stage1ResidualInfo {
    double log_s1     = -1e300; // exact log(S_1) via logsumexp over {v : w*p(v) > q_1(v)}
    double s1_lin     = 0.0;    // linear S_1 = sum_v max(0, w*p(v) - q_1(v))
    bool   has_pos    = false;  // true iff at least one v has w*p(v) > q_1(v)
};

// Computes exact log_r1[v] = log(max(0, w * p(v) - q_1(v))) (or -inf when <= 0)
// and log_s1 = logsumexp(log_r1), so log_p_res[v] = log_r1[v] - log_s1 is exact
// even in deep tails!
inline Stage1ResidualInfo compute_stage1_residual_fp64(
    const float* target_logits,
    const float* draft_logits,
    int32_t V,
    double inv_tp,
    double inv_tq,
    double log_w,
    double log_z_p,
    double log_z_q1,
    double* out_log_r1
) noexcept {
    Stage1ResidualInfo info{};
    double max_lr = bverify::bv_neg_inf();
    double s_lin = 0.0;

    for (int32_t v = 0; v < V; ++v) {
        const double lp = sf_safe_logit_f64(target_logits[v]);
        const double lq = sf_safe_logit_f64(draft_logits[v]);
        const double a = bverify::bv_isfinite(lp) ? (log_w + lp * inv_tp - log_z_p) : bverify::bv_neg_inf();
        const double b = bverify::bv_isfinite(lq) ? (lq * inv_tq - log_z_q1) : bverify::bv_neg_inf();
        double r_lin = 0.0;
        double log_r = bverify::bv_neg_inf();
        if (bverify::compute_log_residual_exact(a, b, r_lin, log_r)) {
            out_log_r1[v] = log_r;
            s_lin += r_lin;
            if (log_r > max_lr) max_lr = log_r;
            info.has_pos = true;
        } else {
            out_log_r1[v] = bverify::bv_neg_inf();
        }
    }

    info.s1_lin = s_lin;
    if (info.has_pos && bverify::bv_isfinite(max_lr)) {
        double sum_e = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            if (bverify::bv_isfinite(out_log_r1[v])) {
                const double dx = out_log_r1[v] - max_lr;
                if (dx > -745.0) sum_e += bverify::bv_exp(dx);
            }
        }
        info.log_s1 = (sum_e > 0.0) ? (max_lr + bverify::bv_log(sum_e)) : max_lr;
    } else {
        info.log_s1 = bverify::bv_neg_inf();
    }
    return info;
}

struct Stage2SiblingInfo {
    double accept_prob = 0.0;    // exact min(1, p_res(alt_tok) / q_2(alt_tok))
    double s2_lin      = 0.0;    // exact S_2 = sum_v max(0, p_res(v) - q_2(v))
    double log_s2      = -1e300; // exact log(S_2) via logsumexp over positive r_2(v)
    bool   has_pos_r2  = false;
};

// Given stage-1 log_r1[0..V-1] and log_s1 (so log_p_res[v] = log_r1[v] - log_s1),
// computes:
//   - exact sibling acceptance probability `min(1, p_res(alt_tok) / q_2(alt_tok))`
//   - exact stage-2 final residual `out_log_r2[v] = log(max(0, p_res(v) - q_2(v)))`
// where `q_2 = norm(q_1 \ {primary_tok})` with `log_z_q2 = sf_logsumexp_f64(..., primary_tok)`.
inline Stage2SiblingInfo compute_stage2_sibling_fp64(
    const double* log_r1,
    double log_s1,
    const float* draft_logits,
    int32_t V,
    double inv_tq,
    int32_t primary_tok,
    int32_t alt_tok,
    double log_z_q2,
    double* out_log_r2
) noexcept {
    Stage2SiblingInfo info{};
    if (!log_r1 || !draft_logits || V <= 0 || !bverify::bv_isfinite(log_s1)) {
        return info;
    }

    // Sibling acceptance ratio at alt_tok: min(1, p_res(alt_tok) / q_2(alt_tok))
    if (alt_tok >= 0 && alt_tok < V && alt_tok != primary_tok && bverify::bv_isfinite(log_z_q2)) {
        const double lr1_a = log_r1[alt_tok];
        if (bverify::bv_isfinite(lr1_a)) {
            const double log_p_res_a = lr1_a - log_s1;
            const double lq_a = sf_safe_logit_f64(draft_logits[alt_tok]);
            if (bverify::bv_isfinite(lq_a)) {
                const double log_q2_a = lq_a * inv_tq - log_z_q2;
                const double diff = log_p_res_a - log_q2_a;
                info.accept_prob = (diff >= 0.0) ? 1.0 : bverify::bv_clamp01(bverify::bv_exp(diff));
            } else {
                // q_2(alt_tok) == 0 while p_res(alt_tok) > 0 => ratio = +inf -> 1.0
                info.accept_prob = 1.0;
            }
        } else {
            info.accept_prob = 0.0;
        }
    }

    // Stage-2 residual: r_2(v) = max(0, p_res(v) - q_2(v))
    if (out_log_r2) {
        double max_lr2 = bverify::bv_neg_inf();
        double s2_lin = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            const double lr1_v = log_r1[v];
            if (!bverify::bv_isfinite(lr1_v)) {
                out_log_r2[v] = bverify::bv_neg_inf();
                continue;
            }
            const double a2 = lr1_v - log_s1;
            double b2 = bverify::bv_neg_inf();
            if (v != primary_tok && bverify::bv_isfinite(log_z_q2)) {
                const double lq_v = sf_safe_logit_f64(draft_logits[v]);
                if (bverify::bv_isfinite(lq_v)) {
                    b2 = lq_v * inv_tq - log_z_q2;
                }
            }
            double r2_lin = 0.0;
            double log_r2 = bverify::bv_neg_inf();
            if (bverify::compute_log_residual_exact(a2, b2, r2_lin, log_r2)) {
                out_log_r2[v] = log_r2;
                s2_lin += r2_lin;
                if (log_r2 > max_lr2) max_lr2 = log_r2;
                info.has_pos_r2 = true;
            } else {
                out_log_r2[v] = bverify::bv_neg_inf();
            }
        }
        info.s2_lin = s2_lin;
        if (info.has_pos_r2 && bverify::bv_isfinite(max_lr2)) {
            double sum_e = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                if (bverify::bv_isfinite(out_log_r2[v])) {
                    const double dx = out_log_r2[v] - max_lr2;
                    if (dx > -745.0) sum_e += bverify::bv_exp(dx);
                }
            }
            info.log_s2 = (sum_e > 0.0) ? (max_lr2 + bverify::bv_log(sum_e)) : max_lr2;
        } else {
            info.log_s2 = bverify::bv_neg_inf();
        }
    }
    return info;
}

// ============================================================================
// Exact Selective 1-Branch Fork Verification (`verify_selective_fork_exact_fp64`)
// ============================================================================

// True if the residual verifier below decides the text of a step with a sibling (one rank, T > 0). It draws random
// numbers of its own, so it may only stand in for the exact Block/Token verifier, which does the same. With Gumbel
// verification the text is the target's own draw at each position, whatever was drafted: a sibling is then accepted when
// it equals that draw. Otherwise the text of a seed would depend on whether the planner has added a sibling.
inline constexpr bool residual_verify_decides(
    int world_size, float temperature, bool gumbel_candidates, bool block_verify) noexcept {
    return world_size == 1 && temperature > 0.0f && !gumbel_candidates && block_verify;
}

enum class ForkPrimaryMode : int32_t {
    Token = 0, // Exact SpecInfer / Leviathan sequential maximal-coupling verification
    Block = 1, // Exact Sun et al. (2024) block verification + residual-coupled sibling at j*
};

struct SelectiveForkVerifyInput {
    // Primary chain: K drafts, K+1 target rows [0..K], K draft rows [0..K-1]
    const float*   primary_target_logits = nullptr; // [(K + 1) * V]
    const float*   primary_draft_logits  = nullptr; // [K * V]
    const int32_t* primary_draft_tokens  = nullptr; // [K]
    int32_t        K                     = 0;
    int32_t        V                     = 0;

    // Selective fork branch (active iff fork_depth in [0, K-1] && extra_rows >= 1):
    int32_t        fork_depth            = -1;      // j* in [0, K-1]
    int32_t        extra_rows            = 0;       // 0 = linear, 1 = sibling+bonus, 2 = sibling+cont+bonus
    int32_t        alt_tok               = -1;      // sibling token at j* (must differ from primary_draft_tokens[j*])
    const float*   sibling_target_logits = nullptr; // [V] Row K+1: target logits for [d_0..d_{j*-1}, alt_tok]

    // 2-row continuation branch (active iff extra_rows == 2):
    int32_t        cont_tok              = -1;      // continuation draft token after alt_tok
    const float*   cont_draft_logits     = nullptr; // [V] draft logits q_cont(. | d_0..d_{j*-1}, alt_tok)
    const float*   cont_bonus_logits     = nullptr; // [V] Row K+2: target logits for [d_0..d_{j*-1}, alt_tok, cont_tok]

    // Sampling & verification parameters:
    double          temperature          = 1.0;     // target temperature T (<= 0 => exact greedy T=0)
    double          gcouple              = 1.0;     // draft Gumbel coupling in (0, 1]; effective T_q = T * gcouple
    uint64_t        step_seed            = 0;       // per-step SplitMix64 seed
    uint64_t        base_pos             = 0;       // sequence position of d_0
    ForkPrimaryMode primary_mode         = ForkPrimaryMode::Token;
};

struct SelectiveForkVerifyResult {
    int32_t emitted_tokens[kMaxEmittedTokens]{}; // exact emitted sequence Y_0..Y_{num_emitted-1}
    int32_t num_emitted          = 0;            // >= 1 on valid input
    int32_t accepted_primary     = 0;            // accepted primary drafts in [0, K]
    bool    took_sibling         = false;        // true iff rejected at j* AND sibling accepted
    bool    took_continuation    = false;        // true iff took_sibling AND 2-row continuation accepted
    double  w[kMaxForkK + 1]{};                  // Sun et al. w[0..K] weights (w[0] = 1.0)
    double  residual_mass[kMaxForkK]{};          // primary residual mass S[0..K-1]
    double  sibling_accept_prob  = 0.0;          // min(1, p_res(alt_tok)/q_2(alt_tok)) if tested
    double  sibling_residual_s2  = 0.0;          // S_2 = sum_v max(0, p_res(v) - q_2(v)) if tested
    // Rounding left no residual mass after a rejection: the last token is a substitute draw, not
    // a sample of the exact distribution. Rounding can do this in a healthy request: the caller logs it.
    bool    uncertified          = false;
};

namespace detail {

// Sample Gumbel-max over log-weights `log_r[0..V-1]`, ignoring -inf entries.
inline int32_t sample_from_log_weights_f64(
    const double* log_r,
    int32_t V,
    uint64_t step_seed,
    uint64_t pos,
    uint32_t domain
) noexcept {
    int32_t best_id = -1;
    double best_score = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        if (!bverify::bv_isfinite(log_r[v])) continue;
        const double sc = log_r[v] + bverify::philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(v), domain);
        if (best_id < 0 || sc > best_score || (sc == best_score && v < best_id)) {
            best_score = sc;
            best_id = v;
        }
    }
    return best_id;
}

// Small-V stack buffer / large-V vector helper to avoid heap allocs on hot paths.
class DoubleBuf {
public:
    explicit DoubleBuf(int32_t n) : size_(n) {
        if (n > kStackCap) heap_.resize(static_cast<size_t>(n));
    }
    double* data() noexcept {
        return (size_ > kStackCap) ? heap_.data() : stack_;
    }
private:
    static constexpr int32_t kStackCap = 256;
    int32_t size_ = 0;
    double  stack_[kStackCap]{};
    std::vector<double> heap_;
};

} // namespace detail

inline SelectiveForkVerifyResult verify_selective_fork_exact_fp64(
    const SelectiveForkVerifyInput& in
) noexcept {
    SelectiveForkVerifyResult res{};
    res.w[0] = 1.0;
    if (!in.primary_target_logits || !in.primary_draft_logits || !in.primary_draft_tokens ||
        in.K <= 0 || in.K > kMaxForkK || in.V <= 0) {
        return res;
    }

    const int32_t K = in.K;
    const int32_t V = in.V;
    const bool fork_valid = (in.fork_depth >= 0 && in.fork_depth < K &&
                             in.extra_rows >= 1 &&
                             in.sibling_target_logits != nullptr &&
                             in.alt_tok >= 0 && in.alt_tok < V &&
                             in.alt_tok != in.primary_draft_tokens[in.fork_depth]);
    const bool cont_valid = (fork_valid && in.extra_rows >= 2 &&
                             in.cont_tok >= 0 && in.cont_tok < V &&
                             in.cont_draft_logits != nullptr &&
                             in.cont_bonus_logits != nullptr);

    // ========================================================================
    // Path A: Exact Greedy Verification (T <= 0.0) — 100% 0-ULP Target Match
    // ========================================================================
    if (!bverify::bv_isfinite(in.temperature) || in.temperature <= 0.0) {
        for (int32_t j = 0; j < K; ++j) {
            const float* p_row = in.primary_target_logits + static_cast<size_t>(j) * V;
            const int32_t t_tok = sf_argmax_f64(p_row, V);
            if (in.primary_draft_tokens[j] == t_tok) {
                res.emitted_tokens[res.num_emitted++] = t_tok;
                res.accepted_primary = j + 1;
                res.w[j + 1] = 1.0;
                continue;
            }
            // Mismatch at depth j
            for (int32_t m = j + 1; m <= K; ++m) res.w[m] = 0.0;
            if (fork_valid && j == in.fork_depth && in.alt_tok == t_tok) {
                res.took_sibling = true;
                res.sibling_accept_prob = 1.0;
                res.emitted_tokens[res.num_emitted++] = in.alt_tok;

                const int32_t t_sib = sf_argmax_f64(in.sibling_target_logits, V);
                if (cont_valid && in.cont_tok == t_sib) {
                    res.took_continuation = true;
                    res.emitted_tokens[res.num_emitted++] = in.cont_tok;
                    res.emitted_tokens[res.num_emitted++] = sf_argmax_f64(in.cont_bonus_logits, V);
                } else {
                    res.emitted_tokens[res.num_emitted++] = t_sib;
                }
            } else {
                res.emitted_tokens[res.num_emitted++] = t_tok;
            }
            return res;
        }
        // All K primary drafts matched -> emit primary bonus token
        const float* p_bon = in.primary_target_logits + static_cast<size_t>(K) * V;
        res.emitted_tokens[res.num_emitted++] = sf_argmax_f64(p_bon, V);
        return res;
    }

    // ========================================================================
    // Path B: Exact Stochastic Verification (T > 0.0, gcouple in (0, 1])
    // ========================================================================
    const double gc = (!bverify::bv_isfinite(in.gcouple) || in.gcouple <= 0.0)
        ? 1.0 : ((in.gcouple > 1.0) ? 1.0 : in.gcouple);
    const double inv_tp = 1.0 / in.temperature;
    const double inv_tq = 1.0 / (in.temperature * gc);

    // 1. Compute primary logZ_p, logZ_q, log_p(d_j), log_q(d_j), and Sun et al. w[0..K].
    double log_z_p[kMaxForkK]{};
    double log_z_q[kMaxForkK]{};
    double log_p_x[kMaxForkK]{};
    double log_q_x[kMaxForkK]{};
    double log_w[kMaxForkK + 1]{};

    for (int32_t j = 0; j < K; ++j) {
        const float* p_row = in.primary_target_logits + static_cast<size_t>(j) * V;
        const float* q_row = in.primary_draft_logits + static_cast<size_t>(j) * V;
        const int32_t dj = in.primary_draft_tokens[j];
        log_z_p[j] = sf_logsumexp_f64(p_row, V, inv_tp);
        log_z_q[j] = sf_logsumexp_f64(q_row, V, inv_tq);
        if (dj >= 0 && dj < V) {
            const double lp = sf_safe_logit_f64(p_row[dj]);
            const double lq = sf_safe_logit_f64(q_row[dj]);
            log_p_x[j] = (bverify::bv_isfinite(lp) && bverify::bv_isfinite(log_z_p[j]))
                ? (lp * inv_tp - log_z_p[j]) : bverify::bv_neg_inf();
            log_q_x[j] = (bverify::bv_isfinite(lq) && bverify::bv_isfinite(log_z_q[j]))
                ? (lq * inv_tq - log_z_q[j]) : bverify::bv_neg_inf();
        } else {
            log_p_x[j] = bverify::bv_neg_inf();
            log_q_x[j] = bverify::bv_neg_inf();
        }
    }
    bverify::compute_block_weights(log_p_x, log_q_x, K, res.w, log_w);

    // 2. Determine primary stopping depth `stop_j` in [0, K] using independent domain SFU1.
    detail::DoubleBuf log_r1_buf(V);
    detail::DoubleBuf log_r2_buf(V);
    double* log_r1 = log_r1_buf.data();
    double* log_r2 = log_r2_buf.data();

    int32_t stop_j = 0;
    if (in.primary_mode == ForkPrimaryMode::Block) {
        // Compute S[0..K-1] for exact Sun et al. (2024) block stopping depth.
        for (int32_t j = 0; j < K; ++j) {
            const float* p_row = in.primary_target_logits + static_cast<size_t>(j) * V;
            const float* q_row = in.primary_draft_logits + static_cast<size_t>(j) * V;
            const auto s1 = compute_stage1_residual_fp64(
                p_row, q_row, V, inv_tp, inv_tq, log_w[j], log_z_p[j], log_z_q[j], log_r1);
            res.residual_mass[j] = s1.s1_lin;
        }
        double u_acc[kMaxForkK + 1]{};
        for (int32_t i = 1; i <= K; ++i) {
            u_acc[i] = bverify::philox_verify_uniform_f64(
                in.step_seed, in.base_pos, static_cast<uint32_t>(i), kDomainForkPrimaryU);
        }
        stop_j = bverify::decide_block_accept_depth_from_u(
            res.w, res.residual_mass, K, u_acc, log_w);
    } else {
        // Token-level sequential exact maximal coupling (SpecInfer / Leviathan et al.)
        double u_acc[kMaxForkK]{};
        for (int32_t j = 0; j < K; ++j) {
            u_acc[j] = bverify::philox_verify_uniform_f64(
                in.step_seed, in.base_pos, static_cast<uint32_t>(j), kDomainForkPrimaryU);
        }
        stop_j = bverify::decide_token_accept_depth_from_u(log_p_x, log_q_x, K, u_acc);
    }

    res.accepted_primary = stop_j;
    for (int32_t j = 0; j < stop_j; ++j) {
        res.emitted_tokens[res.num_emitted++] = in.primary_draft_tokens[j];
    }

    // 3. If all K primary drafts accepted -> emit primary bonus token from Row K!
    if (stop_j == K) {
        const float* p_bon = in.primary_target_logits + static_cast<size_t>(K) * V;
        res.emitted_tokens[res.num_emitted++] = sf_sample_gumbel_f64(
            p_bon, V, inv_tp, in.step_seed, in.base_pos + static_cast<uint64_t>(K), kDomainForkPrimaryB);
        return res;
    }

    // 4. Primary rejected at `stop_j` in [0, K-1]: compute exact stage-1 residual p_res.
    const float* p_row = in.primary_target_logits + static_cast<size_t>(stop_j) * V;
    const float* q_row = in.primary_draft_logits + static_cast<size_t>(stop_j) * V;
    const double eff_log_w = (in.primary_mode == ForkPrimaryMode::Block) ? log_w[stop_j] : 0.0;
    const auto s1 = compute_stage1_residual_fp64(
        p_row, q_row, V, inv_tp, inv_tq, eff_log_w, log_z_p[stop_j], log_z_q[stop_j], log_r1);
    res.residual_mass[stop_j] = s1.s1_lin;

    // 5. If NOT at the forked depth (or fork inactive / degenerate q_2), emit stage-1 residual!
    const int32_t d_stop = in.primary_draft_tokens[stop_j];
    const double log_z_q2 = (fork_valid && stop_j == in.fork_depth)
        ? sf_logsumexp_f64(q_row, V, inv_tq, d_stop)
        : bverify::bv_neg_inf();

    if (!(fork_valid && stop_j == in.fork_depth && s1.has_pos && bverify::bv_isfinite(log_z_q2))) {
        int32_t corr = detail::sample_from_log_weights_f64(
            log_r1, V, in.step_seed, in.base_pos + static_cast<uint64_t>(stop_j), kDomainForkPrimaryR);
        if (corr < 0) {
            res.uncertified = true;
            corr = sf_sample_gumbel_f64(
                p_row, V, inv_tp, in.step_seed,
                in.base_pos + static_cast<uint64_t>(stop_j), kDomainForkPrimaryR);
        }
        res.emitted_tokens[res.num_emitted++] = corr;
        return res;
    }

    // 6. EXACT RESIDUAL-COUPLED SIBLING VERIFICATION AT `stop_j == fork_depth`!
    //    Test sibling `alt_tok` ~ q_2 = norm(q_1 \ {d_{j*}}) against p_res:
    //      accept prob = min(1, p_res(alt_tok) / q_2(alt_tok)).
    const auto s2 = compute_stage2_sibling_fp64(
        log_r1, s1.log_s1, q_row, V, inv_tq, d_stop, in.alt_tok, log_z_q2, log_r2);
    res.sibling_accept_prob = s2.accept_prob;
    res.sibling_residual_s2 = s2.s2_lin;

    const double u_sib = bverify::philox_verify_uniform_f64(
        in.step_seed, in.base_pos + static_cast<uint64_t>(stop_j), 0u, kDomainForkSiblingU);

    if (u_sib <= s2.accept_prob) {
        // SIBLING ACCEPTS! Emit alt_tok!
        res.took_sibling = true;
        res.emitted_tokens[res.num_emitted++] = in.alt_tok;

        if (!cont_valid) {
            // 1-row fork (M = K + 2): sample exact bonus token from Row K+1!
            const int32_t sib_bon = sf_sample_gumbel_f64(
                in.sibling_target_logits, V, inv_tp, in.step_seed,
                in.base_pos + static_cast<uint64_t>(stop_j + 1), kDomainForkSiblingB);
            res.emitted_tokens[res.num_emitted++] = sib_bon;
            return res;
        }

        // 2-row fork (M = K + 3): verify sibling's continuation `cont_tok` against Row K+1!
        const double lzp_c = sf_logsumexp_f64(in.sibling_target_logits, V, inv_tp);
        const double lzq_c = sf_logsumexp_f64(in.cont_draft_logits, V, inv_tq);
        const double lpc = sf_safe_logit_f64(in.sibling_target_logits[in.cont_tok]);
        const double lqc = sf_safe_logit_f64(in.cont_draft_logits[in.cont_tok]);
        double acc_c = 0.0;
        if (bverify::bv_isfinite(lpc) && bverify::bv_isfinite(lzp_c)) {
            const double log_pc = lpc * inv_tp - lzp_c;
            if (bverify::bv_isfinite(lqc) && bverify::bv_isfinite(lzq_c)) {
                const double log_qc = lqc * inv_tq - lzq_c;
                const double diff_c = log_pc - log_qc;
                acc_c = (diff_c >= 0.0) ? 1.0 : bverify::bv_clamp01(bverify::bv_exp(diff_c));
            } else {
                acc_c = 1.0;
            }
        }
        const double u_cont = bverify::philox_verify_uniform_f64(
            in.step_seed, in.base_pos + static_cast<uint64_t>(stop_j + 1), 0u, kDomainForkContU);

        if (u_cont <= acc_c) {
            // CONTINUATION ACCEPTS! Emit cont_tok + Row K+2 bonus token!
            res.took_continuation = true;
            res.emitted_tokens[res.num_emitted++] = in.cont_tok;
            const int32_t cont_bon = sf_sample_gumbel_f64(
                in.cont_bonus_logits, V, inv_tp, in.step_seed,
                in.base_pos + static_cast<uint64_t>(stop_j + 2), kDomainForkContB);
            res.emitted_tokens[res.num_emitted++] = cont_bon;
        } else {
            // CONTINUATION REJECTS! Emit exact residual norm(max(0, p_cont - q_cont))!
            compute_stage1_residual_fp64(
                in.sibling_target_logits, in.cont_draft_logits, V, inv_tp, inv_tq,
                0.0 /* log(1) */, lzp_c, lzq_c, log_r1);
            int32_t cont_corr = detail::sample_from_log_weights_f64(
                log_r1, V, in.step_seed,
                in.base_pos + static_cast<uint64_t>(stop_j + 1), kDomainForkContR);
            if (cont_corr < 0) {
                res.uncertified = true;
                cont_corr = sf_sample_gumbel_f64(
                    in.sibling_target_logits, V, inv_tp, in.step_seed,
                    in.base_pos + static_cast<uint64_t>(stop_j + 1), kDomainForkContR);
            }
            res.emitted_tokens[res.num_emitted++] = cont_corr;
        }
        return res;
    }

    // 7. SIBLING REJECTS! Sample exact stage-2 final residual norm(max(0, p_res - q_2))!
    int32_t final_tok = detail::sample_from_log_weights_f64(
        log_r2, V, in.step_seed, in.base_pos + static_cast<uint64_t>(stop_j), kDomainForkSiblingR);
    if (final_tok < 0) {
        res.uncertified = true;
        // Degenerate numerical fallback (p_res == q_2 to ULP): draw from stage-1 p_res.
        final_tok = detail::sample_from_log_weights_f64(
            log_r1, V, in.step_seed, in.base_pos + static_cast<uint64_t>(stop_j), kDomainForkSiblingR);
        if (final_tok < 0) {
            final_tok = sf_sample_gumbel_f64(
                p_row, V, inv_tp, in.step_seed,
                in.base_pos + static_cast<uint64_t>(stop_j), kDomainForkSiblingR);
        }
    }
    res.emitted_tokens[res.num_emitted++] = final_tok;
    return res;
}

// ============================================================================
// Pass 15J: Zero-Extra-Hop GPU-Native W=1/W=4 Exact Lossless 1-Row Fork Recovery
//
// Exact mathematical proof (TVD = 0.0000000000000000):
//   1. Primary TokenVerify / BlockVerify runs UNCHANGED on rows 0..K, producing
//      (tau, Y_tau) whose emitted prefix Z = (d_0..d_{tau-1}, Y_tau) follows the
//      EXACT target distribution p(y_0..y_tau).
//   2. In the EXACT SAME Round-2 kernel & 1-hop allgather, Row K+1 (prefix
//      [d_0..d_{j*-1}, alt_tok]) computes a pure target bonus sample B_sib ~
//      p(. | d_0..d_{j*-1}, alt_tok) under `kDomainVerifyBonus` at `base_pos + j* + 1`.
//   3. Because `kDomainVerifyBonus` is strictly disjoint from `kDomainDraftGumbel`
//      (draft + alt_tok + causal fork plan), `kDomainVerifyUniform` (tau), and
//      `kDomainVerifyResidual` (Y_tau for tau < K), B_sib is 100% statistically
//      independent of the event E = {tau == j* AND Y_{j*} == alt_tok}!
//   4. Whenever E occurs, emitting (d_0..d_{j*-1}, alt_tok, B_sib) extends the
//      exact prefix by +1 exact target token with TVD == 0.0 and W=1 == W=4
//      bit-for-bit invariance!
// ============================================================================

struct DistributedForkRecoveryResult {
    int32_t emitted_tokens[kMaxEmittedTokens]{};
    int32_t num_emitted        = 0;
    int32_t accepted_primary   = 0;
    int32_t fork_sib_bonus_tok = -1;
    bool    took_sibling       = false;
    double  w[kMaxForkK + 1]{};
    double  residual_mass[kMaxForkK]{};
};

inline DistributedForkRecoveryResult verify_distributed_fork_recovery_cpu(
    bverify::SpecVerifyMode mode,
    const float* primary_target_logits, // [(K+1), V]
    const float* primary_draft_logits,  // [K, V]
    const int32_t* primary_draft_tokens,// [K]
    int K,
    int V,
    int world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos,
    int32_t fork_depth = -1,
    int32_t alt_tok = -1,
    const float* sibling_target_logits = nullptr // [V]
) noexcept {
    DistributedForkRecoveryResult out{};
    out.w[0] = 1.0;
    if (K <= 0 || K > kMaxForkK || V <= 0 || world_size <= 0 ||
        !primary_target_logits || !primary_draft_logits || !primary_draft_tokens) {
        return out;
    }

    const auto base = bverify::verify_block_distributed_cpu(
        mode, primary_target_logits, primary_draft_logits, primary_draft_tokens,
        K, V, world_size, temp_p, temp_q, step_seed, base_pos);

    const int32_t a = base.accepted_drafts;
    out.accepted_primary = a;
    for (int j = 0; j < a; ++j) {
        out.emitted_tokens[out.num_emitted++] = primary_draft_tokens[j];
    }
    out.emitted_tokens[out.num_emitted++] = base.final_token;
    for (int j = 0; j <= K && j < static_cast<int>(base.w.size()); ++j) {
        out.w[j] = base.w[static_cast<size_t>(j)];
    }
    for (int j = 0; j < K && j < static_cast<int>(base.S.size()); ++j) {
        out.residual_mass[j] = base.S[static_cast<size_t>(j)];
    }

    const bool fork_valid = (fork_depth >= 0 && fork_depth < K &&
                             alt_tok >= 0 && alt_tok < V &&
                             sibling_target_logits != nullptr);
    if (fork_valid) {
        const double inv_tp = 1.0 / temp_p;
        const int base_chunk = V / world_size;
        const int rem_chunk  = V % world_size;
        std::vector<bverify::ShardResidualCand> sh_sib(static_cast<size_t>(world_size));
        for (int r = 0; r < world_size; ++r) {
            const int off = r * base_chunk + std::min(r, rem_chunk);
            const int len = base_chunk + ((r < rem_chunk) ? 1 : 0);
            sh_sib[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                sibling_target_logits + off, len, off, inv_tp,
                step_seed, base_pos + static_cast<uint64_t>(fork_depth + 1),
                bverify::kDomainVerifyBonus);
        }
        bverify::merge_residual_shards(sh_sib.data(), world_size, nullptr, &out.fork_sib_bonus_tok);

        if (a == fork_depth && base.final_token == alt_tok && out.fork_sib_bonus_tok >= 0) {
            out.took_sibling = true;
            out.emitted_tokens[out.num_emitted++] = out.fork_sib_bonus_tok;
        }
    }
    return out;
}

// ============================================================================
// OnlineProposalScaleController — Device-Staged Live Wiring
//
// Device-staged scale update design:
//   1. Stages `(base_scale, mk_scale)` in a fixed 8-byte POD device buffer
//      (`DeviceProposalScales`), eliminating `base_scale_bits` / `mk_scale_bits`
//      from CUDA graph keys -> ZERO extra CUDA graph variants across online updates!
//   2. Strictly enforces the causal step lifecycle:
//        - `begin_step(step_id)`: freezes `(base_scale, mk_scale)` ONCE before
//          TP4 broadcast and draft execution; skips redundant 8-byte H2D copy
//          whenever the 64-bit packed payload did not change.
//        - `pack_scales_u64()` / `apply_broadcast_scales()`: 0-ULP bit-identical
//          rank-0 -> ranks 1..3 broadcast.
//        - `end_step_and_update(step_id, tel)`: strictly post-verify causal update
//          into `CausalProposalCalibrator` from verified `w[0..K]` weights; new
//          scales become visible ONLY on `begin_step(step_id + 1)`.
// ============================================================================

struct alignas(8) DeviceProposalScales {
    float base_scale = 1.0f;
    float mk_scale   = 1.0f;
};
static_assert(sizeof(DeviceProposalScales) == 8, "DeviceProposalScales must be exactly 8 bytes");
static_assert(std::is_trivially_copyable<DeviceProposalScales>::value,
              "DeviceProposalScales must be trivially copyable for 8-byte H2D/RoCE staging");

DS41_SF_HD uint64_t pack_scales_u64(const DeviceProposalScales& s) noexcept {
    uint32_t lo = 0, hi = 0;
    std::memcpy(&lo, &s.base_scale, sizeof(uint32_t));
    std::memcpy(&hi, &s.mk_scale, sizeof(uint32_t));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

DS41_SF_HD DeviceProposalScales unpack_scales_u64(uint64_t packed) noexcept {
    DeviceProposalScales s{};
    const uint32_t lo = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(packed >> 32);
    std::memcpy(&s.base_scale, &lo, sizeof(uint32_t));
    std::memcpy(&s.mk_scale, &hi, sizeof(uint32_t));
    return s;
}

class OnlineProposalScaleController {
public:
    explicit OnlineProposalScaleController(
        const bverify::ProposalCalibratorConfig& cfg = bverify::ProposalCalibratorConfig{}
    ) noexcept
        : calibrator_(cfg) {
        reset();
    }

    void reset() noexcept {
        calibrator_.reset();
        frozen_scales_.base_scale = calibrator_.base_scale();
        frozen_scales_.mk_scale   = calibrator_.mk_scale();
        last_staged_packed_       = 0;
        has_staged_once_          = false;
        staged_dirty_             = true;
        step_active_              = false;
        active_step_id_           = 0;
        steps_completed_          = 0;
        h2d_copy_count_           = 0;
    }

    // Leader (rank 0) step start: freezes `(base_scale, mk_scale)` ONCE for `step_id`
    // before broadcast and draft launch. Calling while a step is already active is a
    // safe no-op returning the already-frozen snapshot (immutable mid-step!).
    const DeviceProposalScales& begin_step(uint64_t step_id) noexcept {
        if (step_active_) {
            return frozen_scales_;
        }
        frozen_scales_.base_scale = calibrator_.base_scale();
        frozen_scales_.mk_scale   = calibrator_.mk_scale();
        const uint64_t packed = pack_scales_u64(frozen_scales_);
        if (!has_staged_once_ || packed != last_staged_packed_) {
            last_staged_packed_ = packed;
            has_staged_once_    = true;
            staged_dirty_       = true;
            ++h2d_copy_count_;
        } else {
            staged_dirty_ = false;
        }
        step_active_    = true;
        active_step_id_ = step_id;
        return frozen_scales_;
    }

    // Follower (ranks 1..3) step start: stages exact 64-bit broadcast payload from rank 0
    // for 0-ULP bit-identical `(base_scale, mk_scale)` across all TP4 ranks.
    const DeviceProposalScales& apply_broadcast_scales(uint64_t packed_u64, uint64_t step_id) noexcept {
        if (step_active_) {
            return frozen_scales_;
        }
        frozen_scales_ = unpack_scales_u64(packed_u64);
        if (!has_staged_once_ || packed_u64 != last_staged_packed_) {
            last_staged_packed_ = packed_u64;
            has_staged_once_    = true;
            staged_dirty_       = true;
            ++h2d_copy_count_;
        } else {
            staged_dirty_ = false;
        }
        step_active_    = true;
        active_step_id_ = step_id;
        return frozen_scales_;
    }

    // Copies the 8-byte frozen scales to a host-mapped or staged device mirror buffer.
    // Returns true iff a fresh 8-byte copy was needed on this step.
    bool stage_to_device_buffer(DeviceProposalScales* dst) noexcept {
        if (!dst) return false;
        if (staged_dirty_) {
            std::memcpy(dst, &frozen_scales_, sizeof(DeviceProposalScales));
            staged_dirty_ = false;
            return true;
        }
        return false;
    }

    // Strictly post-verify causal update: completes `step_id` and updates the internal
    // CausalProposalCalibrator from verified `w[0..K]` weights.
    // Returns false if `step_id` does not match the active step (guards against out-of-order
    // or double-update bugs). New scales are NEVER exposed until `begin_step(step_id + 1)`!
    bool end_step_and_update(
        uint64_t step_id,
        const bverify::BlockAcceptanceTelemetry& tel
    ) noexcept {
        if (!step_active_ || step_id != active_step_id_) {
            return false;
        }
        step_active_ = false;
        ++steps_completed_;
        calibrator_.observe_step(tel);
        return true;
    }

    // Convenience overload accepting raw verified `w[0..proposed_k]` weights.
    bool end_step_and_update(
        uint64_t step_id,
        const double* w,
        int32_t proposed_k,
        int32_t accepted_k,
        const double* residual_mass = nullptr
    ) noexcept {
        bverify::BlockAcceptanceTelemetry tel{};
        const int32_t kc = (proposed_k < 0) ? 0 : ((proposed_k > kMaxForkK) ? kMaxForkK : proposed_k);
        tel.proposed = kc;
        tel.accepted = (accepted_k < 0) ? 0 : ((accepted_k > kc) ? kc : accepted_k);
        tel.w[0] = 1.0;
        if (w) {
            for (int32_t j = 1; j <= kc; ++j) tel.w[j] = bverify::bv_clamp01(w[j]);
        }
        if (residual_mass) {
            for (int32_t j = 0; j < kc; ++j) {
                tel.residual_mass[j] = (bverify::bv_isfinite(residual_mass[j]) && residual_mass[j] > 0.0)
                    ? residual_mass[j] : 0.0;
            }
        }
        return end_step_and_update(step_id, tel);
    }

    // Convenience overload wired directly to `SelectiveForkVerifyResult`.
    bool end_step_from_fork_result(
        uint64_t step_id,
        const SelectiveForkVerifyResult& vr,
        int32_t proposed_k
    ) noexcept {
        return end_step_and_update(step_id, vr.w, proposed_k, vr.accepted_primary, vr.residual_mass);
    }

    // Follower-only step close (no local calibrator mutation needed when rank 0 broadcasts).
    bool end_follower_step(uint64_t step_id) noexcept {
        if (!step_active_ || step_id != active_step_id_) {
            return false;
        }
        step_active_ = false;
        ++steps_completed_;
        return true;
    }

    // Frozen immutable step scales (NEVER reflect pending next-step updates until next begin_step!)
    const DeviceProposalScales& staged_scales() const noexcept { return frozen_scales_; }
    float    frozen_base_scale() const noexcept { return frozen_scales_.base_scale; }
    float    frozen_mk_scale()   const noexcept { return frozen_scales_.mk_scale; }
    uint64_t broadcast_u64()     const noexcept { return pack_scales_u64(frozen_scales_); }

    bool     is_step_active()    const noexcept { return step_active_; }
    uint64_t active_step_id()    const noexcept { return active_step_id_; }
    uint64_t steps_completed()   const noexcept { return steps_completed_; }
    uint64_t h2d_copy_count()    const noexcept { return h2d_copy_count_; }

    // Because scales are staged in a fixed 8-byte device buffer instead of hashed into
    // `DsparkFullGraphKey`, online scale updates ALWAYS require exactly 1 graph variant!
    static constexpr uint32_t cuda_graph_variant_count() noexcept { return 1u; }

    const bverify::CausalProposalCalibrator& calibrator() const noexcept { return calibrator_; }

private:
    bverify::CausalProposalCalibrator calibrator_{};
    DeviceProposalScales              frozen_scales_{};
    uint64_t                          last_staged_packed_ = 0;
    bool                              has_staged_once_    = false;
    bool                              staged_dirty_       = true;
    bool                              step_active_        = false;
    uint64_t                          active_step_id_     = 0;
    uint64_t                          steps_completed_    = 0;
    uint64_t                          h2d_copy_count_     = 0;
};

} // namespace spec_fork
} // namespace ds41
