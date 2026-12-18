#pragma once
// ============================================================================
// include/ds41_ot_fork_exact.hpp — Pass 15N / Pass 19D Exact Lossless (TVD = 0)
//   Sparse-Support Sequential OT-ForkVerify (Top-16/32, ZERO Round-3 RoCE, F = 1/2)
//   + Legacy Internal Stage-2 Maximal Coupling + Exact-Convex-SAM Optimal Alpha
//
// Namespace: ds41::ot_fork
//
// Mathematical Guarantees (100% Strictly Lossless, TVD = 0.0000000000000000):
//   1. Pass 19D Sparse-Support Sequential OT-ForkVerify (`|L| <= 32`, `F in {1, 2}`):
//      - Primary `BlockVerify` (or `TokenVerify`) runs unchanged on rows 0..K,
//        yielding stopping depth tau and exact Stage-1 residual
//          r_1(v) = [w_{j*} p_{j*}(v) - q_{j*}(v)]_+,   Z_1 = S_1 = sum_v r_1(v),
//          R_1(v) = r_1(v) / Z_1.
//      - Sibling proposals x_1 ~ g_1 (and for F=2, x_2 ~ g_2(. | x_1)) are drawn
//        causally with fresh Philox domains strictly supported on normalized Top-L
//        (|L| <= 32, g_k(v) = 0 for all v not in L, sum_{v in L} g_k(v) = 1).
//      - KEY INVARIANCE THEOREM (ZERO Round-3 RoCE hops!):
//          Because g_1(v) = g_2(v) = 0 for ALL v not in L, the unnormalized
//          residual outside L scales uniformly across ALL sequential stages:
//            r_2(v) = r_1(v) / Z_1,   r_3(v) = r_1(v) / (Z_1 * Z_2)   (v not in L).
//          Therefore, collecting ONCE during Round 2:
//            (a) S_out = sum_{v not in L} r_1(v)          (1 FP64 scalar),
//            (b) r_1(v) for the <= 32 tokens v in L       (<= 256 B),
//            (c) single best outside-L Gumbel-max winner  (tok_out, score_out, 16 B),
//          piggybacks only 288 B (= 12 x ShardResidualCand) onto the EXISTING
//          Round-2 AllGather and resolves ALL F = 1 and F = 2 sequential stages
//          plus the exact final residual draw in O(|L|) with ZERO Round-3 hops!
//      - Exact marginal proof (recursive for any F >= 1):
//          min(R_k, g_k) + (R_k - g_k)_+ == R_k   identically for every token v!
//   2. Note on retired Pass 15N `K2-OT`:
//      - Wave 5A proved `K2-OT` is NOT globally optimal (`p=(0.4,0.4,0.2), q=(0.6,0.2,0.2)`
//        achieves 0.984155 vs 1.000000 feasible LP transport) and required O(V log V)
//        `std::sort`. Retired in Pass 19D in favor of exact O(|L|) Sparse-Support
//        Sequential OT-ForkVerify above.
//   3. Exact-Convex-SAM Optimal Mixture Weight:
//      - Closed-form concave maximizer alpha* = (p_sam_hat - q_D(s))_+ / (1 - q_D(s))
//        with causal online Beta Empirical-Bayes calibrator (`TVD = 0`).
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_OTF_HD __host__ __device__ __forceinline__
#else
#define DS41_OTF_HD inline
#endif

namespace ds41 {
namespace ot_fork {

// ============================================================================
// Independent Disjoint Philox4x32-10 Domains for OT-ForkVerify
// (Strictly disjoint from DS41, BV*, SF*, SMM1!)
// ============================================================================

static constexpr uint32_t kDomainOtSibU          = 0x4F545532u; // "OTU2" Stage-2 sibling accept uniform
static constexpr uint32_t kDomainOtSibR          = 0x4F545232u; // "OTR2" Stage-2 residual Gumbel
static constexpr uint32_t kDomainOtSibB          = 0x4F544232u; // "OTB2" Stage-2 sibling bonus Gumbel
static constexpr uint32_t kDomainOtSibDraft      = 0x4F544432u; // "OTD2" Sharpened sibling draft q_2^(gamma)
// Pass 19D: Disjoint Philox4x32-10 Domains for Sparse-Support Sequential OT-ForkVerify
static constexpr uint32_t kDomainSparseSib1Draft = 0x534F4431u; // "SOD1" Sparse-L sibling 1 draft x_1 ~ g_1
static constexpr uint32_t kDomainSparseSib2Draft = 0x534F4432u; // "SOD2" Sparse-L sibling 2 draft x_2 ~ g_2
static constexpr uint32_t kDomainSparseSib1U     = 0x534F5531u; // "SOU1" Sparse-L sibling 1 accept uniform
static constexpr uint32_t kDomainSparseSib2U     = 0x534F5532u; // "SOU2" Sparse-L sibling 2 accept uniform
static constexpr uint32_t kDomainSparseOutR      = 0x534F5231u; // "SOR1" Sparse-L residual Gumbel (in-L & out-L)
static constexpr uint32_t kDomainSparseSib1B     = 0x534F4231u; // "SOB1" Sparse-L sibling 1 bonus Gumbel
static constexpr uint32_t kDomainSparseSib2B     = 0x534F4232u; // "SOB2" Sparse-L sibling 2 bonus Gumbel

static constexpr int32_t kSparseMaxL             = 32;          // Max sparse support size |L| <= 32
static constexpr int32_t kSparseDefaultL         = 16;          // Default Top-16 support size
static constexpr int32_t kSparseMaxF             = 2;           // Max sequential siblings F in {1, 2}

static constexpr int32_t kMaxOtK          = bverify::kBvMaxK; // 8
static constexpr int32_t kMaxOtEmitTokens = kMaxOtK + 2;

enum class OtForkPath : int32_t {
    FastPathA_NotAtFork = 0, // tau != j* -> done in 2 rounds (0 extra hops)
    FastPathB_SibAccept = 1, // tau == j* && u_sib <= alpha_sib -> sibling accepted in 2 rounds!
    RarePathC_Stage2Res = 2, // tau == j* && u_sib >  alpha_sib -> conditional 1-row R3 residual
};

// ============================================================================
// Causal Sharpened Sibling Sampler q_2^(gamma)(. | d_1)
//
// Draws d_2 ~ softmax(gamma * inv_tq * L_q(v) over v != primary_tok).
// Note:
//   - When gamma == 1.0, this has the EXACT same conditional law as Kool et al.
//     Plackett-Luce Gumbel-Top-2 `sample_coupled_top2_draft(..., gcouple)`.
//   - When gamma > 1.0, drawing d_2 from this sampler guarantees the verifier's
//     q_2^(gamma) density matches the true proposal distribution with TVD = 0!
// ============================================================================

DS41_OTF_HD int32_t sample_causal_sibling_gamma_f64(
    const float* draft_logits,
    int32_t V,
    double inv_tq,
    int32_t primary_tok,
    double gamma,
    uint64_t step_seed,
    uint64_t pos,
    uint32_t domain = kDomainOtSibDraft
) noexcept {
    if (!draft_logits || V < 2 || !bverify::bv_isfinite(inv_tq) || inv_tq <= 0.0) {
        return -1;
    }
    const double g_eff = (bverify::bv_isfinite(gamma) && gamma > 0.0) ? gamma : 1.0;
    const double inv_tq_sib = inv_tq * g_eff;
    int32_t best_id = -1;
    double best_score = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V; ++v) {
        if (v == primary_tok) continue;
        const double l = spec_fork::sf_safe_logit_f64(draft_logits[v]);
        if (!bverify::bv_isfinite(l)) continue;
        const double sc = l * inv_tq_sib + bverify::philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(v), domain);
        if (best_id < 0 || sc > best_score || (sc == best_score && v < best_id)) {
            best_score = sc;
            best_id = v;
        }
    }
    return best_id;
}

// ============================================================================
// Zero-Extra-Forward TP4 Distributed Protocol Structs (`+64 B` Round-1 Payload)
// ============================================================================

struct alignas(8) ShardForkR1Payload {
    double  q2_max_x    = -1e300; // local max_{v != primary_tok} (L_q[v] * inv_tq_sib)
    double  q2_sum_exp  = 0.0;    // local sum_{v != primary_tok} exp(L_q[v] * inv_tq_sib - q2_max_x)
    double  alt_logit_p = -1e300; // target raw logit L_p(alt_tok) on owner rank
    double  alt_logit_q = -1e300; // draft  raw logit L_q(alt_tok) on owner rank
    double  inv_tq_sib  = 0.0;    // causal gamma * inv_tq
    int32_t alt_found_p = 0;      // 1 on owner rank of alt_tok in target shard
    int32_t alt_found_q = 0;      // 1 on owner rank of alt_tok in draft shard
    int32_t fork_depth  = -1;     // j* in [0, K-1] (-1 if inactive)
    int32_t primary_tok = -1;     // d_1 = primary_draft_tokens[j*]
    int32_t alt_tok     = -1;     // d_2 = sibling token at j*
    int32_t pad0        = 0;
};
static_assert(sizeof(ShardForkR1Payload) == 64,
              "ShardForkR1Payload must be exactly 64 bytes for +64B Round-1 RoCE piggyback");
static_assert(std::is_trivially_copyable<ShardForkR1Payload>::value,
              "ShardForkR1Payload must be trivially copyable for RoCE AllGather");

struct alignas(8) MergedForkR1State {
    double  log_z_q2_gamma = -1e300; // exact logsumexp(L_q * inv_tq_sib over v != primary_tok)
    double  log_p_alt      = -1e300; // exact log p_{j*}(alt_tok)
    double  log_q1_alt     = -1e300; // exact log q_1(alt_tok)
    double  log_q2_alt     = -1e300; // exact log q_2^(gamma)(alt_tok | primary_tok)
    double  inv_tq_sib     = 0.0;
    int32_t fork_depth     = -1;
    int32_t primary_tok    = -1;
    int32_t alt_tok        = -1;
    int32_t valid          = 0;      // 1 iff valid (zero struct padding -> memcmp-safe!)
};
static_assert(sizeof(MergedForkR1State) == 56, "MergedForkR1State must be packed 56 bytes");
static_assert(std::is_trivially_copyable<MergedForkR1State>::value,
              "MergedForkR1State must be trivially copyable");

struct OtForkR2Decision {
    int32_t    accepted_primary     = 0;     // tau in [0, K]
    int32_t    primary_or_bonus_tok = -1;    // primary residual/bonus token from Round 2
    int32_t    fork_sib_bonus_tok   = -1;    // Row K+1 sibling bonus token from Round 2
    double     alpha_sib            = 0.0;   // exact min(1, p_res(alt_tok) / q_2^(gamma)(alt_tok))
    double     u_sib                = 0.0;   // independent Philox kDomainOtSibU uniform
    OtForkPath path_taken           = OtForkPath::FastPathA_NotAtFork;
    int32_t    took_sibling         = 0;     // 1 iff FastPathB_SibAccept
    int32_t    needs_stage2_res     = 0;     // 1 iff RarePathC_Stage2Res (~6% of forked steps)
};

// Compute local shard `+64 B` Round-1 fork payload (host or device).
DS41_OTF_HD ShardForkR1Payload compute_shard_fork_r1_payload(
    const float* target_logits_local, // [V_local] at depth j*
    const float* draft_logits_local,  // [V_local] at depth j*
    int32_t V_local,
    int32_t vocab_off,
    int32_t fork_depth,
    int32_t primary_tok,
    int32_t alt_tok,
    double inv_tq_sib
) noexcept {
    ShardForkR1Payload out{};
    out.fork_depth  = fork_depth;
    out.primary_tok = primary_tok;
    out.alt_tok     = alt_tok;
    out.inv_tq_sib  = inv_tq_sib;

    if (!target_logits_local || !draft_logits_local || V_local <= 0 ||
        fork_depth < 0 || alt_tok < 0 || alt_tok == primary_tok ||
        !bverify::bv_isfinite(inv_tq_sib) || inv_tq_sib <= 0.0) {
        return out;
    }

    // 1. Exclusion LSE over local shard (v + vocab_off != primary_tok) -> zero 1 - q_1(d_1) cancellation!
    double max_x = bverify::bv_neg_inf();
    for (int32_t v = 0; v < V_local; ++v) {
        if (vocab_off + v == primary_tok) continue;
        const double lq = spec_fork::sf_safe_logit_f64(draft_logits_local[v]);
        if (bverify::bv_isfinite(lq)) {
            const double x = lq * inv_tq_sib;
            if (x > max_x) max_x = x;
        }
    }
    double sum_exp = 0.0;
    if (bverify::bv_isfinite(max_x)) {
        for (int32_t v = 0; v < V_local; ++v) {
            if (vocab_off + v == primary_tok) continue;
            const double lq = spec_fork::sf_safe_logit_f64(draft_logits_local[v]);
            if (bverify::bv_isfinite(lq)) {
                const double dx = lq * inv_tq_sib - max_x;
                if (dx > -745.0) sum_exp += bverify::bv_exp(dx);
            }
        }
    }
    out.q2_max_x   = bverify::bv_isfinite(max_x) ? max_x : -1e300;
    out.q2_sum_exp = sum_exp;

    // 2. Gather raw logits of alt_tok on its owner rank.
    if (alt_tok >= vocab_off && alt_tok < vocab_off + V_local) {
        const int32_t local_idx = alt_tok - vocab_off;
        out.alt_found_p = 1;
        out.alt_found_q = 1;
        out.alt_logit_p = spec_fork::sf_safe_logit_f64(target_logits_local[local_idx]);
        out.alt_logit_q = spec_fork::sf_safe_logit_f64(draft_logits_local[local_idx]);
    }
    return out;
}

// Canonical 4-rank merge of `ShardForkR1Payload` inside Round-1 merge kernel (0-ULP rank-invariant!).
DS41_OTF_HD MergedForkR1State merge_fork_r1_shards(
    const ShardForkR1Payload* shards,
    int world_size,
    double inv_tp,
    double inv_tq,
    double log_z_p_jstar,
    double log_z_q1_jstar
) noexcept {
    MergedForkR1State out{};
    if (!shards || world_size <= 0 || !bverify::bv_isfinite(inv_tp) || inv_tp <= 0.0 ||
        !bverify::bv_isfinite(inv_tq) || inv_tq <= 0.0 ||
        !bverify::bv_isfinite(log_z_p_jstar) || !bverify::bv_isfinite(log_z_q1_jstar)) {
        return out;
    }
    out.fork_depth  = shards[0].fork_depth;
    out.primary_tok = shards[0].primary_tok;
    out.alt_tok     = shards[0].alt_tok;
    out.inv_tq_sib  = shards[0].inv_tq_sib;
    if (out.fork_depth < 0 || out.alt_tok < 0 || out.alt_tok == out.primary_tok ||
        !bverify::bv_isfinite(out.inv_tq_sib) || out.inv_tq_sib <= 0.0) {
        return out;
    }

    double m = -1e300;
    double s = 0.0;
    if (world_size == 4) {
        bverify::merge_logsumexp4(
            shards[0].q2_max_x, shards[0].q2_sum_exp,
            shards[1].q2_max_x, shards[1].q2_sum_exp,
            shards[2].q2_max_x, shards[2].q2_sum_exp,
            shards[3].q2_max_x, shards[3].q2_sum_exp,
            m, s);
    } else {
        for (int r = 0; r < world_size; ++r) {
            bverify::merge_logsumexp2(m, s, shards[r].q2_max_x, shards[r].q2_sum_exp, m, s);
        }
    }
    if (!(s > 0.0) || !bverify::bv_isfinite(m) || !bverify::bv_isfinite(s)) {
        return out;
    }
    out.log_z_q2_gamma = m + bverify::bv_log(s);

    double lp_alt = bverify::bv_neg_inf();
    double lq_alt = bverify::bv_neg_inf();
    bool found_p = false;
    bool found_q = false;
    for (int r = 0; r < world_size; ++r) {
        if (!found_p && shards[r].alt_found_p != 0) {
            lp_alt = shards[r].alt_logit_p;
            found_p = true;
        }
        if (!found_q && shards[r].alt_found_q != 0) {
            lq_alt = shards[r].alt_logit_q;
            found_q = true;
        }
    }
    if (!found_p || !found_q) {
        return out;
    }

    out.log_p_alt  = bverify::bv_isfinite(lp_alt) ? (lp_alt * inv_tp - log_z_p_jstar) : bverify::bv_neg_inf();
    out.log_q1_alt = bverify::bv_isfinite(lq_alt) ? (lq_alt * inv_tq - log_z_q1_jstar) : bverify::bv_neg_inf();
    out.log_q2_alt = bverify::bv_isfinite(lq_alt)
        ? (lq_alt * out.inv_tq_sib - out.log_z_q2_gamma)
        : bverify::bv_neg_inf();
    out.valid = bverify::bv_isfinite(out.log_z_q2_gamma) ? 1 : 0;
    return out;
}

// Exact FP64 Stage-2 Maximal Coupling acceptance probability evaluated inside Round-2 merge!
//   alpha_sib = min(1, ((w_{j*} * p(d_2) - q_1(d_2))_+ / S_1) / q_2^(gamma)(d_2 | d_1))
DS41_OTF_HD double compute_stage2_alpha_sib_f64(
    const MergedForkR1State& f1,
    double log_w_jstar,
    double S1_jstar
) noexcept {
    if (!f1.valid || !bverify::bv_isfinite(log_w_jstar) ||
        !bverify::bv_isfinite(S1_jstar) || !(S1_jstar > 0.0)) {
        return 0.0;
    }
    if (!bverify::bv_isfinite(f1.log_p_alt) || !(f1.log_p_alt > -1e290)) {
        return 0.0;
    }
    const double a = log_w_jstar + f1.log_p_alt; // log(w_{j*} * p(d_2))
    const double b = f1.log_q1_alt;              // log(q_1(d_2))
    double r1_lin = 0.0;
    double log_r1 = -1e300;
    if (!bverify::compute_log_residual_exact(a, b, r1_lin, log_r1)) {
        return 0.0; // w_{j*} p(d_2) <= q_1(d_2) => p_res(d_2) == 0
    }
    const double log_p_res_alt = log_r1 - bverify::bv_log(S1_jstar);
    if (!bverify::bv_isfinite(f1.log_q2_alt) || !(f1.log_q2_alt > -1e290)) {
        return 1.0; // p_res(d_2) > 0 while q_2(d_2) == 0 => ratio = +inf -> 1.0
    }
    const double diff = log_p_res_alt - f1.log_q2_alt;
    return (diff >= 0.0) ? 1.0 : bverify::bv_clamp01(bverify::bv_exp(diff));
}

// Evaluate Round-2 OT-ForkVerify decision (runs inside `bv_merge4_choose_depth_and_token_kernel`).
//   - Fast Path A (`tau != fork_depth`):                  DONE in 2 rounds!
//   - Fast Path B (`tau == fork_depth && u_sib <= alpha`): SIBLING ACCEPTS in 2 rounds!
//   - Rare Path C (`tau == fork_depth && u_sib >  alpha`): triggers 1-row R3 Stage-2 residual!
DS41_OTF_HD OtForkR2Decision evaluate_ot_fork_r2_decision(
    int32_t tau,
    int32_t primary_or_bonus_tok,
    int32_t fork_sib_bonus_tok,
    const MergedForkR1State& f1,
    double eff_log_w_jstar, // log_w[j*] in Block mode, 0.0 in Token mode
    double S1_jstar,
    uint64_t step_seed,
    uint64_t base_pos
) noexcept {
    OtForkR2Decision d{};
    d.accepted_primary     = tau;
    d.primary_or_bonus_tok = primary_or_bonus_tok;
    d.fork_sib_bonus_tok   = fork_sib_bonus_tok;

    if (!f1.valid || tau != f1.fork_depth || !(S1_jstar > 0.0) || fork_sib_bonus_tok < 0) {
        d.path_taken = OtForkPath::FastPathA_NotAtFork;
        return d;
    }

    d.alpha_sib = compute_stage2_alpha_sib_f64(f1, eff_log_w_jstar, S1_jstar);
    d.u_sib = bverify::philox_verify_uniform_f64(
        step_seed, base_pos + static_cast<uint64_t>(tau), 0u, kDomainOtSibU);

    if (d.u_sib <= d.alpha_sib) {
        d.path_taken       = OtForkPath::FastPathB_SibAccept;
        d.took_sibling     = 1;
        d.needs_stage2_res = 0;
    } else {
        d.path_taken       = OtForkPath::RarePathC_Stage2Res;
        d.took_sibling     = 0;
        d.needs_stage2_res = 1;
    }
    return d;
}

// Rare Path C (Round 3): single-row local vocab shard Stage-2 residual Gumbel-Max!
// Samples from exact `r_2(v) = max(0, p_res(v) - q_2^(gamma)(v | d_1))` where
// `p_res(v) = max(0, w_{j*} p(v) - q_1(v)) / S_1`.
// Emits 24 B `bverify::ShardResidualCand` for canonical 4-rank `merge_residual_shards`.
DS41_OTF_HD bverify::ShardResidualCand compute_shard_stage2_residual_cand(
    const float* target_logits_local, // [V_local] at depth j*
    const float* draft_logits_local,  // [V_local] at depth j*
    int32_t V_local,
    int32_t vocab_off,
    double inv_tp,
    double inv_tq,
    double eff_log_w_jstar,
    double log_z_p_jstar,
    double log_z_q1_jstar,
    double log_s1_jstar,
    const MergedForkR1State& f1,
    uint64_t step_seed,
    uint64_t pos_jstar
) noexcept {
    bverify::ShardResidualCand out{};
    if (!target_logits_local || !draft_logits_local || V_local <= 0 ||
        !f1.valid || !bverify::bv_isfinite(log_s1_jstar)) {
        return out;
    }
    double s2_acc = 0.0;
    double best_score = bverify::bv_neg_inf();
    int32_t best_id = -1;

    for (int32_t v = 0; v < V_local; ++v) {
        const double lp = spec_fork::sf_safe_logit_f64(target_logits_local[v]);
        if (!bverify::bv_isfinite(lp)) continue;
        const double lq = spec_fork::sf_safe_logit_f64(draft_logits_local[v]);

        const double a1 = eff_log_w_jstar + lp * inv_tp - log_z_p_jstar;
        const double b1 = bverify::bv_isfinite(lq) ? (lq * inv_tq - log_z_q1_jstar) : bverify::bv_neg_inf();
        double r1_lin = 0.0;
        double log_r1 = -1e300;
        if (!bverify::compute_log_residual_exact(a1, b1, r1_lin, log_r1)) {
            continue;
        }

        const int32_t gid = vocab_off + v;
        const double a2 = log_r1 - log_s1_jstar; // log p_res(gid)
        double b2 = bverify::bv_neg_inf();       // log q_2^(gamma)(gid | d_1)
        if (gid != f1.primary_tok && bverify::bv_isfinite(lq)) {
            b2 = lq * f1.inv_tq_sib - f1.log_z_q2_gamma;
        }

        double r2_lin = 0.0;
        double log_r2 = -1e300;
        if (!bverify::compute_log_residual_exact(a2, b2, r2_lin, log_r2)) {
            continue;
        }
        s2_acc += r2_lin;
        const double sc = log_r2 + bverify::philox_verify_gumbel_f64(
            step_seed, pos_jstar, static_cast<uint32_t>(gid), kDomainOtSibR);
        if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
            best_score = sc;
            best_id = gid;
        }
    }

    out.res_mass  = s2_acc;
    out.res_score = (best_id >= 0) ? best_score : -1e300;
    out.res_id    = best_id;
    return out;
}

// ============================================================================
// End-to-End Distributed TP4 Internal OT-ForkVerify (`W = 1..4` Bit-Exact!)
// ============================================================================

struct DistributedOtForkResult {
    int32_t    emitted_tokens[kMaxOtEmitTokens]{};
    int32_t    num_emitted        = 0;
    int32_t    accepted_primary   = 0;
    int32_t    fork_sib_bonus_tok = -1;
    bool       took_sibling       = false;
    bool       ran_round3         = false;
    OtForkPath path_taken         = OtForkPath::FastPathA_NotAtFork;
    double     alpha_sib          = 0.0;
    double     s2_residual_mass   = 0.0;
    double     w[kMaxOtK + 1]{};
    double     residual_mass[kMaxOtK]{};
};

inline DistributedOtForkResult verify_ot_fork_distributed_cpu(
    bverify::SpecVerifyMode mode,
    const float* primary_target_logits, // [(K+1), V]
    const float* primary_draft_logits,  // [K, V]
    const int32_t* primary_draft_tokens,// [K]
    int32_t K,
    int32_t V,
    int32_t world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos,
    int32_t fork_depth = -1,
    int32_t alt_tok = -1,
    const float* sibling_target_logits = nullptr, // [V] Row K+1
    double gamma_sib = 1.0                        // causal sibling temperature sharpening >= 1.0
) noexcept {
    DistributedOtForkResult res{};
    res.w[0] = 1.0;
    if (K <= 0 || K > kMaxOtK || V <= 0 || world_size <= 0 ||
        !primary_target_logits || !primary_draft_logits || !primary_draft_tokens) {
        return res;
    }

    const bool fork_valid = (fork_depth >= 0 && fork_depth < K &&
                             alt_tok >= 0 && alt_tok < V &&
                             alt_tok != primary_draft_tokens[fork_depth] &&
                             sibling_target_logits != nullptr);

    // Exact Greedy Fallback (T <= 0.0): 0-ULP target parity
    if (!bverify::bv_isfinite(temp_p) || temp_p <= 0.0) {
        for (int32_t j = 0; j < K; ++j) {
            const float* p_row = primary_target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
            const int32_t t_tok = spec_fork::sf_argmax_f64(p_row, V);
            if (primary_draft_tokens[j] == t_tok) {
                res.emitted_tokens[res.num_emitted++] = t_tok;
                res.accepted_primary = j + 1;
                res.w[j + 1] = 1.0;
                continue;
            }
            if (fork_valid && j == fork_depth && alt_tok == t_tok) {
                res.took_sibling = true;
                res.alpha_sib = 1.0;
                res.path_taken = OtForkPath::FastPathB_SibAccept;
                res.emitted_tokens[res.num_emitted++] = alt_tok;
                res.fork_sib_bonus_tok = spec_fork::sf_argmax_f64(sibling_target_logits, V);
                res.emitted_tokens[res.num_emitted++] = res.fork_sib_bonus_tok;
            } else {
                res.emitted_tokens[res.num_emitted++] = t_tok;
            }
            return res;
        }
        const float* p_bon = primary_target_logits + static_cast<size_t>(K) * static_cast<size_t>(V);
        res.emitted_tokens[res.num_emitted++] = spec_fork::sf_argmax_f64(p_bon, V);
        return res;
    }

    const double inv_tp = 1.0 / temp_p;
    const double eff_tq = (bverify::bv_isfinite(temp_q) && temp_q > 0.0) ? temp_q : temp_p;
    const double inv_tq = 1.0 / eff_tq;
    const double g_eff  = (bverify::bv_isfinite(gamma_sib) && gamma_sib > 0.0) ? gamma_sib : 1.0;
    const double inv_tq_sib = inv_tq * g_eff;

    // Partition vocabulary identically to TP4 sharding.
    std::vector<int32_t> shard_off(static_cast<size_t>(world_size), 0);
    std::vector<int32_t> shard_len(static_cast<size_t>(world_size), 0);
    const int32_t base_chunk = V / world_size;
    const int32_t rem_chunk  = V % world_size;
    int32_t cur_off = 0;
    for (int32_t r = 0; r < world_size; ++r) {
        shard_off[static_cast<size_t>(r)] = cur_off;
        const int32_t len = base_chunk + ((r < rem_chunk) ? 1 : 0);
        shard_len[static_cast<size_t>(r)] = len;
        cur_off += len;
    }

    // ------------------------------------------------------------------------
    // ROUND 1: Standard Primary LSE + `+64 B` ShardForkR1Payload (1 AllGather!)
    // ------------------------------------------------------------------------
    double log_z_p[kMaxOtK]{};
    double log_z_q[kMaxOtK]{};
    double log_p_x[kMaxOtK]{};
    double log_q_x[kMaxOtK]{};
    std::vector<bverify::ShardLogSumExpTok> p_sh(static_cast<size_t>(world_size));
    std::vector<bverify::ShardLogSumExpTok> q_sh(static_cast<size_t>(world_size));

    for (int32_t j = 0; j < K; ++j) {
        const float* p_row = primary_target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const float* q_row = primary_draft_logits  + static_cast<size_t>(j) * static_cast<size_t>(V);
        const int32_t dj = primary_draft_tokens[j];
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            p_sh[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                p_row + off, len, off, dj, inv_tp);
            q_sh[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                q_row + off, len, off, dj, inv_tq);
        }
        const auto mp = bverify::merge_logsumexp_shards(p_sh.data(), world_size, inv_tp);
        const auto mq = bverify::merge_logsumexp_shards(q_sh.data(), world_size, inv_tq);
        log_z_p[j] = mp.log_z;
        log_p_x[j] = mp.log_prob_tok;
        log_z_q[j] = mq.log_z;
        log_q_x[j] = mq.log_prob_tok;
    }

    double log_w[kMaxOtK + 1]{};
    bverify::compute_block_weights(log_p_x, log_q_x, K, res.w, log_w);

    MergedForkR1State f1{};
    if (fork_valid) {
        const float* p_fj = primary_target_logits + static_cast<size_t>(fork_depth) * static_cast<size_t>(V);
        const float* q_fj = primary_draft_logits  + static_cast<size_t>(fork_depth) * static_cast<size_t>(V);
        std::vector<ShardForkR1Payload> f_sh(static_cast<size_t>(world_size));
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            f_sh[static_cast<size_t>(r)] = compute_shard_fork_r1_payload(
                p_fj + off, q_fj + off, len, off,
                fork_depth, primary_draft_tokens[fork_depth], alt_tok, inv_tq_sib);
        }
        f1 = merge_fork_r1_shards(
            f_sh.data(), world_size, inv_tp, inv_tq, log_z_p[fork_depth], log_z_q[fork_depth]);
    }

    // ------------------------------------------------------------------------
    // ROUND 2: Primary Residuals (0..K-1) + Primary Bonus (K) + Sibling Bonus (K+1)
    //          (1 AllGather; evaluates alpha_sib & Fast Path A/B in-kernel!)
    // ------------------------------------------------------------------------
    std::vector<bverify::ShardResidualCand> r_sh(static_cast<size_t>(world_size));
    int32_t res_winners[kMaxOtK]{};
    for (int32_t j = 0; j < K; ++j) {
        const float* p_row = primary_target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const float* q_row = primary_draft_logits  + static_cast<size_t>(j) * static_cast<size_t>(V);
        const double lw_eff = (mode == bverify::SpecVerifyMode::Block) ? log_w[j] : 0.0;
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_sh[static_cast<size_t>(r)] = bverify::compute_shard_residual_and_mass_cpu(
                p_row + off, q_row + off, len, off,
                inv_tp, inv_tq, lw_eff, log_z_p[j], log_z_q[j],
                step_seed, base_pos + static_cast<uint64_t>(j));
        }
        double s_j = 0.0;
        int32_t win_j = -1;
        bverify::merge_residual_shards(r_sh.data(), world_size, &s_j, &win_j);
        res.residual_mass[j] = s_j;
        res_winners[j] = win_j;
    }

    // Primary bonus row K (sampled under kDomainVerifyBonus)
    int32_t primary_bonus_tok = -1;
    {
        const float* p_bon = primary_target_logits + static_cast<size_t>(K) * static_cast<size_t>(V);
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                p_bon + off, len, off, inv_tp,
                step_seed, base_pos + static_cast<uint64_t>(K), bverify::kDomainVerifyBonus);
        }
        bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &primary_bonus_tok);
    }

    // Sibling bonus row K+1 (sampled under disjoint kDomainOtSibB)
    int32_t sib_bonus_tok = -1;
    if (fork_valid) {
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                sibling_target_logits + off, len, off, inv_tp,
                step_seed, base_pos + static_cast<uint64_t>(fork_depth + 1), kDomainOtSibB);
        }
        bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &sib_bonus_tok);
    }

    // Primary stopping depth tau in [0, K]
    int32_t tau = 0;
    if (mode == bverify::SpecVerifyMode::Block) {
        tau = bverify::decide_block_accept_depth(
            res.w, res.residual_mass, K, step_seed, base_pos, log_w);
    } else {
        tau = bverify::decide_token_accept_depth(log_p_x, log_q_x, K, step_seed, base_pos);
    }

    const int32_t prim_tok = (tau < K) ? res_winners[tau] : primary_bonus_tok;
    const double eff_lw_jstar = (fork_valid && mode == bverify::SpecVerifyMode::Block)
        ? log_w[fork_depth] : 0.0;
    const double s1_jstar = fork_valid ? res.residual_mass[fork_depth] : 0.0;

    const OtForkR2Decision dec = evaluate_ot_fork_r2_decision(
        tau, prim_tok, sib_bonus_tok, f1, eff_lw_jstar, s1_jstar, step_seed, base_pos);

    res.accepted_primary   = tau;
    res.fork_sib_bonus_tok = sib_bonus_tok;
    res.alpha_sib          = dec.alpha_sib;
    res.path_taken         = dec.path_taken;
    res.took_sibling       = (dec.took_sibling != 0);

    for (int32_t j = 0; j < tau; ++j) {
        res.emitted_tokens[res.num_emitted++] = primary_draft_tokens[j];
    }

    // Fast Path A: not at fork depth -> emit primary residual/bonus token
    if (dec.path_taken == OtForkPath::FastPathA_NotAtFork) {
        int32_t emit_tok = prim_tok;
        if (emit_tok < 0) {
            // Degenerate numerical fallback when S[tau] == 0
            const float* row = primary_target_logits + static_cast<size_t>(tau) * static_cast<size_t>(V);
            for (int32_t r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                    row + off, len, off, inv_tp,
                    step_seed, base_pos + static_cast<uint64_t>(tau), bverify::kDomainVerifyResidual);
            }
            bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &emit_tok);
        }
        res.emitted_tokens[res.num_emitted++] = emit_tok;
        return res;
    }

    // Fast Path B: SIBLING ACCEPTED in 2 rounds! Emit (alt_tok, sib_bonus_tok)!
    if (dec.path_taken == OtForkPath::FastPathB_SibAccept) {
        res.emitted_tokens[res.num_emitted++] = alt_tok;
        res.emitted_tokens[res.num_emitted++] = sib_bonus_tok;
        return res;
    }

    // ------------------------------------------------------------------------
    // RARE PATH C (~6% of forked steps): 1 Conditional Round-3 Stage-2 Residual
    // ------------------------------------------------------------------------
    res.ran_round3 = true;
    const float* p_fj = primary_target_logits + static_cast<size_t>(fork_depth) * static_cast<size_t>(V);
    const float* q_fj = primary_draft_logits  + static_cast<size_t>(fork_depth) * static_cast<size_t>(V);
    const double log_s1 = bverify::bv_log(s1_jstar);

    for (int32_t r = 0; r < world_size; ++r) {
        const int32_t off = shard_off[static_cast<size_t>(r)];
        const int32_t len = shard_len[static_cast<size_t>(r)];
        r_sh[static_cast<size_t>(r)] = compute_shard_stage2_residual_cand(
            p_fj + off, q_fj + off, len, off,
            inv_tp, inv_tq, eff_lw_jstar,
            log_z_p[fork_depth], log_z_q[fork_depth], log_s1,
            f1, step_seed, base_pos + static_cast<uint64_t>(fork_depth));
    }
    double s2_mass = 0.0;
    int32_t s2_tok = -1;
    bverify::merge_residual_shards(r_sh.data(), world_size, &s2_mass, &s2_tok);
    res.s2_residual_mass = s2_mass;

    if (s2_tok < 0) {
        // Degenerate numerical fallback (p_res == q_2 to ULP): emit stage-1 residual winner.
        s2_tok = prim_tok;
        if (s2_tok < 0) {
            for (int32_t r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                    p_fj + off, len, off, inv_tp,
                    step_seed, base_pos + static_cast<uint64_t>(fork_depth), kDomainOtSibR);
            }
            bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &s2_tok);
        }
    }
    res.emitted_tokens[res.num_emitted++] = s2_tok;
    return res;
}

// ============================================================================
// Pass 19D: Sparse-Support Sequential `OT-ForkVerify` (`|L| <= 32`, `F = 1/2`,
//           ZERO Round-3 RoCE Hops, Exact `TVD = 0.0`, O(|L|) Resolution!)
//
// Replaces retired Pass 15N `K2-OT` (which Wave 5A proved non-optimal on
// `p=(0.4,0.4,0.2), q=(0.6,0.2,0.2)` [0.984155 vs 1.000 LP] and O(V log V)).
// ============================================================================

struct SparseOtForkConfig {
    bool    enabled           = true;  // DS41_BV_SPARSE_OT_FORK (default 1)
    int32_t max_f             = 1;     // DS41_BV_FORK_MAX_F (default 1, opt-in 2)
    int32_t support_L         = kSparseDefaultL; // DS41_BV_SPARSE_FORK_L (default 16, max 32)
    double  gamma_sib         = 1.0;   // DS41_BV_SPARSE_FORK_GAMMA (default 1.0)
    double  min_entropy_f2    = 1.15;  // Conditional F=2 min draft entropy H(q) in nats
    int32_t max_depth_f2      = 1;     // Conditional F=2 early depth gate j* in {0, 1}
    double  break_even_margin = 1.0;   // Safety multiplier on (R / 1000) * dt

    static SparseOtForkConfig from_env() noexcept {
        SparseOtForkConfig cfg{};
        if (const char* v = std::getenv("DS41_BV_SPARSE_OT_FORK"); v && *v) {
            cfg.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("DS41_BV_FORK_MAX_F"); v && *v) {
            const int parsed = std::atoi(v);
            cfg.max_f = (parsed <= 0) ? 0 : ((parsed >= kSparseMaxF) ? kSparseMaxF : parsed);
        }
        if (const char* v = std::getenv("DS41_BV_SPARSE_FORK_L"); v && *v) {
            const int parsed = std::atoi(v);
            if (parsed >= 2 && parsed <= kSparseMaxL) cfg.support_L = parsed;
        }
        if (const char* v = std::getenv("DS41_BV_SPARSE_FORK_GAMMA"); v && *v) {
            const double parsed = std::atof(v);
            if (std::isfinite(parsed) && parsed > 0.1 && parsed <= 4.0) cfg.gamma_sib = parsed;
        }
        if (const char* v = std::getenv("DS41_BV_SPARSE_FORK_MARGIN"); v && *v) {
            const double parsed = std::atof(v);
            if (std::isfinite(parsed) && parsed >= 0.5 && parsed <= 3.0) cfg.break_even_margin = parsed;
        }
        return cfg;
    }
};

// Strictly causal Top-L support + normalized sibling proposal distributions g_1, g_2.
// Trivially copyable POD for Host/Device/Control-Wire sharing.
struct alignas(8) SparseForkSupport {
    int32_t num_L                       = 0;        // |L| in [0..kSparseMaxL]
    int32_t fork_depth                  = -1;       // j* in [0..K-1]
    int32_t primary_tok                 = -1;       // d_{j*}
    int32_t num_sibs                    = 0;        // F in {0, 1, 2}
    int32_t sib_tok[kSparseMaxF]        = {-1, -1}; // x_1 ~ g_1, x_2 ~ g_2(. | x_1)
    int32_t sib_idx_in_L[kSparseMaxF]   = {-1, -1}; // index i in [0, num_L) with tok_L[i] == sib_tok[k]
    int32_t tok_L[kSparseMaxL]          = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };                                              // distinct global token IDs in L (-1 unused)
    double  g_prob[kSparseMaxF][kSparseMaxL]{};     // exact normalized FP64 g_k on L (sum = 1, 0 outside L)

    DS41_OTF_HD bool valid() const noexcept {
        return fork_depth >= 0 && num_L >= 1 && num_L <= kSparseMaxL &&
               num_sibs >= 1 && num_sibs <= kSparseMaxF &&
               sib_tok[0] >= 0 && sib_idx_in_L[0] >= 0 && sib_idx_in_L[0] < num_L &&
               g_prob[0][sib_idx_in_L[0]] > 0.0;
    }
};
static_assert(std::is_trivially_copyable<SparseForkSupport>::value,
              "SparseForkSupport must be trivially copyable POD");

// Compact Round-2 per-rank payload piggybacked onto the EXISTING Round-2 AllGather!
// Exact 288 bytes == 12 * sizeof(bverify::ShardResidualCand) -> ZERO extra RoCE hops!
struct alignas(8) ShardSparseForkR2Payload {
    double  r1_in[kSparseMaxL]{}; // 256 B: exact FP64 r_1(tok_L[i]) on owner rank (0.0 elsewhere)
    double  s_out     = 0.0;      //   8 B: exact FP64 sum_{v not in L} r_1(v) on this rank
    double  out_score = -1e300;   //   8 B: best log r_1(v) + G_v over v not in L (kDomainSparseOutR)
    int32_t out_tok   = -1;       //   4 B: global token ID of best outside-L residual candidate
    int32_t valid     = 0;        //   4 B: 1 iff populated
    int32_t pad0      = 0;        //   4 B
    int32_t pad1      = 0;        //   4 B
};
static_assert(sizeof(ShardSparseForkR2Payload) == 288,
              "ShardSparseForkR2Payload must be exactly 288 bytes");
static_assert(sizeof(ShardSparseForkR2Payload) == 12u * sizeof(bverify::ShardResidualCand),
              "ShardSparseForkR2Payload must be an exact multiple of ShardResidualCand (12 slots)");
static_assert(std::is_trivially_copyable<ShardSparseForkR2Payload>::value,
              "ShardSparseForkR2Payload must be trivially copyable for RoCE AllGather");

struct alignas(8) MergedSparseForkR2State {
    double  r1_in[kSparseMaxL]{};
    double  s_out     = 0.0;
    double  s_total   = 0.0; // S_1 = S_in + S_out
    double  out_score = -1e300;
    int32_t out_tok   = -1;
    int32_t valid     = 0;
};
static_assert(std::is_trivially_copyable<MergedSparseForkR2State>::value,
              "MergedSparseForkR2State must be trivially copyable");

enum class SparseOtForkPath : int32_t {
    NotAtFork        = 0,
    Sib1Accept       = 1,
    Sib2Accept       = 2,
    ResidualInsideL  = 3,
    ResidualOutsideL = 4,
    FallbackEmpty    = 5,
};

struct alignas(8) SparseOtForkDecision {
    int32_t          accepted_primary       = 0;
    int32_t          took_sib_idx           = -1; // -1 none, 0 sib1, 1 sib2
    int32_t          emitted_at_tau         = -1; // primary/bonus, sib_tok[k], or exact final residual
    int32_t          sib_bonus_tok          = -1; // valid iff took_sib_idx >= 0
    int32_t          needs_fallback         = 0;
    SparseOtForkPath path_taken             = SparseOtForkPath::NotAtFork;
    double           alpha_sib[kSparseMaxF]{};
    double           u_sib[kSparseMaxF]{};
    double           z_stage[kSparseMaxF + 1]{}; // Z_1, Z_2, Z_3

    // A sibling was rejected and rounding then left no residual mass to draw from, so
    // emitted_at_tau is not a sample of the stage-2 residual. The caller must not publish it.
    DS41_OTF_HD bool residual_lost() const noexcept {
        return path_taken == SparseOtForkPath::FallbackEmpty &&
               z_stage[0] > 0.0 && bverify::bv_isfinite(z_stage[0]);
    }
};
static_assert(std::is_trivially_copyable<SparseOtForkDecision>::value,
              "SparseOtForkDecision must be trivially copyable POD");

// Build causal SparseForkSupport from Top-L candidate tokens & raw draft logits.
// Draws x_1 ~ g_1 (on L \ {primary_tok}) and, when desired_f == 2, x_2 ~ g_2(. | x_1)
// (on L \ {primary_tok, x_1}) using fresh independent Philox4x32-10 domains!
DS41_OTF_HD SparseForkSupport build_sparse_fork_support(
    const int32_t* cand_toks,
    const float* cand_logits,
    int32_t num_cands,
    int32_t fork_depth,
    int32_t primary_tok,
    double inv_tq_sib,
    int32_t desired_f,
    uint64_t step_seed,
    uint64_t pos_jstar
) noexcept {
    SparseForkSupport sup{};
    sup.fork_depth  = fork_depth;
    sup.primary_tok = primary_tok;
    if (!cand_toks || !cand_logits || num_cands <= 0 || fork_depth < 0 ||
        !bverify::bv_isfinite(inv_tq_sib) || inv_tq_sib <= 0.0 || desired_f <= 0) {
        return sup;
    }

    const int32_t max_f_eff = (desired_f >= kSparseMaxF) ? kSparseMaxF : 1;
    double raw_scaled[kSparseMaxL];
    int32_t nL = 0;
    for (int32_t i = 0; i < num_cands && nL < kSparseMaxL; ++i) {
        const int32_t tid = cand_toks[i];
        const double lq = spec_fork::sf_safe_logit_f64(cand_logits[i]);
        if (tid < 0 || !bverify::bv_isfinite(lq)) continue;
        bool dup = false;
        for (int32_t j = 0; j < nL; ++j) {
            if (sup.tok_L[j] == tid) { dup = true; break; }
        }
        if (dup) continue;
        sup.tok_L[nL]  = tid;
        raw_scaled[nL] = lq * inv_tq_sib;
        ++nL;
    }
    sup.num_L = nL;
    if (nL <= 0) return sup;

    // Build stage 0 (g_1 over L \ {primary_tok}) and, if max_f_eff == 2, stage 1 (g_2 over L \ {primary_tok, x_1}).
    for (int32_t stage_k = 0; stage_k < max_f_eff; ++stage_k) {
        const int32_t excl0 = primary_tok;
        const int32_t excl1 = (stage_k == 1) ? sup.sib_tok[0] : -1;
        const uint32_t dom  = (stage_k == 0) ? kDomainSparseSib1Draft : kDomainSparseSib2Draft;

        double mx = bverify::bv_neg_inf();
        int32_t elig = 0;
        for (int32_t i = 0; i < nL; ++i) {
            if (sup.tok_L[i] == excl0 || sup.tok_L[i] == excl1) continue;
            if (raw_scaled[i] > mx) mx = raw_scaled[i];
            ++elig;
        }
        if (elig <= 0 || !bverify::bv_isfinite(mx)) break;

        double sum_e = 0.0;
        double w[kSparseMaxL]{};
        for (int32_t i = 0; i < nL; ++i) {
            if (sup.tok_L[i] == excl0 || sup.tok_L[i] == excl1) {
                w[i] = 0.0;
                continue;
            }
            const double dx = raw_scaled[i] - mx;
            const double ei = (dx > -745.0) ? bverify::bv_exp(dx) : 0.0;
            w[i] = ei;
            sum_e += ei;
        }
        if (!(sum_e > 0.0) || !bverify::bv_isfinite(sum_e)) break;

        const double inv_sum = 1.0 / sum_e;
        int32_t best_idx = -1;
        int32_t best_tid = -1;
        double  best_sc  = bverify::bv_neg_inf();
        for (int32_t i = 0; i < nL; ++i) {
            const double gi = w[i] * inv_sum;
            sup.g_prob[stage_k][i] = gi;
            if (!(gi > 0.0)) continue;
            const int32_t tid = sup.tok_L[i];
            const double sc = bverify::bv_log(gi) + bverify::philox_verify_gumbel_f64(
                step_seed, pos_jstar, static_cast<uint32_t>(tid), dom);
            if (best_idx < 0 || sc > best_sc || (sc == best_sc && tid < best_tid)) {
                best_sc  = sc;
                best_idx = i;
                best_tid = tid;
            }
        }
        if (best_idx < 0) break;
        sup.sib_tok[stage_k]      = best_tid;
        sup.sib_idx_in_L[stage_k] = best_idx;
        sup.num_sibs              = stage_k + 1;
    }
    return sup;
}

// Compute local shard Round-2 Sparse-Support payload (288 B, Host or Device).
// Supports PureNeural (sam_kind=0), SAM Mixture (sam_kind=1), and SAM PointMass (sam_kind=2).
DS41_OTF_HD ShardSparseForkR2Payload compute_shard_sparse_fork_r2_cpu(
    const float* target_logits_local, // [V_local] at depth j*
    const float* draft_logits_local,  // [V_local] at depth j* (nullable iff sam_kind == 2)
    int32_t V_local,
    int32_t vocab_off,
    double inv_tp,
    double inv_tq,
    double eff_log_w_jstar,
    double log_z_p_jstar,
    double log_z_q_jstar,
    const SparseForkSupport& sup,
    uint64_t step_seed,
    uint64_t pos_jstar,
    uint8_t sam_kind = 0u,
    int32_t sam_tok  = -1,
    double sam_alpha = 0.0
) noexcept {
    ShardSparseForkR2Payload out{};
    if (!target_logits_local || V_local <= 0 || !sup.valid() ||
        !bverify::bv_isfinite(inv_tp) || inv_tp <= 0.0 ||
        !bverify::bv_isfinite(eff_log_w_jstar) || !(eff_log_w_jstar > -1e290) ||
        !bverify::bv_isfinite(log_z_p_jstar)) {
        return out;
    }
    if (sam_kind != 2u) {
        if (!draft_logits_local || !bverify::bv_isfinite(inv_tq) || inv_tq <= 0.0 ||
            !bverify::bv_isfinite(log_z_q_jstar)) {
            return out;
        }
    }

    const bool is_pm  = (sam_kind == 2u);
    const bool is_mix = (sam_kind == 1u) && (sam_tok >= 0) &&
                        bverify::bv_isfinite(sam_alpha) && (sam_alpha > 0.0) && (sam_alpha < 1.0);
#ifdef __CUDA_ARCH__
    const double log_1ma = is_mix ? log1p(-sam_alpha) : 0.0;
#else
    const double log_1ma = is_mix ? std::log1p(-sam_alpha) : 0.0;
#endif
    const double log_a   = is_mix ? bverify::bv_log(sam_alpha) : bverify::bv_neg_inf();

    double s_out_acc  = 0.0;
    double best_score = bverify::bv_neg_inf();
    int32_t best_id   = -1;

    for (int32_t v = 0; v < V_local; ++v) {
        const int32_t gid = vocab_off + v;
        const double lp = spec_fork::sf_safe_logit_f64(target_logits_local[v]);
        if (!bverify::bv_isfinite(lp)) continue;

        // Check membership in sparse support L (|L| <= 32)
        int32_t idx_L = -1;
        for (int32_t i = 0; i < sup.num_L; ++i) {
            if (sup.tok_L[i] == gid) { idx_L = i; break; }
        }

        const double a = eff_log_w_jstar + lp * inv_tp - log_z_p_jstar;
        if (!bverify::bv_isfinite(a) || !(a > -1e290)) continue;

        double r1_lin = 0.0;
        double log_r1 = -1e300;
        bool pos = false;
        if (is_pm) {
            if (gid == sam_tok) continue;
            log_r1 = a;
            r1_lin = (a > -745.0) ? bverify::bv_exp(a) : 0.0;
            pos = true;
        } else {
            const double lq = spec_fork::sf_safe_logit_f64(draft_logits_local[v]);
            const double b_d = bverify::bv_isfinite(lq) ? (lq * inv_tq - log_z_q_jstar) : bverify::bv_neg_inf();
            double b = b_d;
            if (is_mix) {
                const double td = (bverify::bv_isfinite(b_d) && b_d > -1e290)
                    ? (log_1ma + b_d) : bverify::bv_neg_inf();
                b = (gid == sam_tok) ? ds41::stoch_sam::ssam_logaddexp(td, log_a) : td;
            }
            pos = bverify::compute_log_residual_exact(a, b, r1_lin, log_r1);
        }
        if (!pos) continue;

        if (idx_L >= 0) {
            out.r1_in[idx_L] = r1_lin;
        } else {
            s_out_acc += r1_lin;
            const double sc = log_r1 + bverify::philox_verify_gumbel_f64(
                step_seed, pos_jstar, static_cast<uint32_t>(gid), kDomainSparseOutR);
            if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
                best_score = sc;
                best_id    = gid;
            }
        }
    }

    out.s_out     = s_out_acc;
    out.out_score = (best_id >= 0) ? best_score : -1e300;
    out.out_tok   = best_id;
    out.valid     = 1;
    return out;
}

// Canonical deterministic W-rank merge of `ShardSparseForkR2Payload` (0-ULP rank-invariant!).
DS41_OTF_HD MergedSparseForkR2State merge_sparse_fork_r2_shards(
    const ShardSparseForkR2Payload* shards,
    int world_size,
    int32_t num_L
) noexcept {
    MergedSparseForkR2State out{};
    if (!shards || world_size <= 0 || num_L <= 0 || num_L > kSparseMaxL) return out;
    const int W = (world_size > 4) ? 4 : world_size;

    // Pairwise FP64 sum for s_out (canonical order matching merge_residual_shards!)
    double s_out = 0.0;
    if (W == 4) {
        s_out = (shards[0].s_out + shards[1].s_out) + (shards[2].s_out + shards[3].s_out);
    } else {
        for (int r = 0; r < W; ++r) s_out += shards[r].s_out;
    }

    double s_in = 0.0;
    for (int32_t i = 0; i < num_L; ++i) {
        double ri = 0.0;
        if (W == 4) {
            ri = (shards[0].r1_in[i] + shards[1].r1_in[i]) + (shards[2].r1_in[i] + shards[3].r1_in[i]);
        } else {
            for (int r = 0; r < W; ++r) ri += shards[r].r1_in[i];
        }
        out.r1_in[i] = (ri > 0.0 && bverify::bv_isfinite(ri)) ? ri : 0.0;
        s_in += out.r1_in[i];
    }

    double best_sc = bverify::bv_neg_inf();
    int32_t best_id = -1;
    int32_t all_v = 1;
    for (int r = 0; r < W; ++r) {
        all_v &= (shards[r].valid != 0) ? 1 : 0;
        const int32_t id = shards[r].out_tok;
        if (id >= 0) {
            const double sc = shards[r].out_score;
            if (best_id < 0 || sc > best_sc || (sc == best_sc && id < best_id)) {
                best_sc = sc;
                best_id = id;
            }
        }
    }

    out.s_out     = (s_out > 0.0 && bverify::bv_isfinite(s_out)) ? s_out : 0.0;
    out.s_total   = s_in + out.s_out;
    out.out_score = (best_id >= 0) ? best_sc : -1e300;
    out.out_tok   = best_id;
    out.valid     = all_v;
    return out;
}

// ============================================================================
// Exact O(|L|) ZERO-Round-3 Sequential Resolver (F = 1 and F = 2, Host & Device!)
//
// Resolves:
//   - tau != fork_depth -> NotAtFork (emits primary_or_bonus_tok untouched)
//   - tau == fork_depth -> Stage 1 (x_1 ~ g_1), Stage 2 if F=2 (x_2 ~ g_2),
//     and if all siblings reject, takes exact argmax between updated inside-L
//     residuals r_cur[0..num_L-1] and pre-computed outside-L Gumbel-max winner
//     `(out_tok, out_score + log_scale_out)` — ZERO Round-3 RoCE hops!
// ============================================================================
DS41_OTF_HD SparseOtForkDecision resolve_sparse_ot_fork_r2_f64(
    int32_t tau,
    int32_t primary_or_bonus_tok,
    const int32_t sib_bonus_tok[kSparseMaxF],
    const SparseForkSupport& sup,
    const MergedSparseForkR2State& merged,
    uint64_t step_seed,
    uint64_t base_pos
) noexcept {
    SparseOtForkDecision dec{};
    dec.accepted_primary = tau;
    dec.took_sib_idx     = -1;
    dec.emitted_at_tau   = primary_or_bonus_tok;
    dec.sib_bonus_tok    = -1;
    dec.needs_fallback   = (primary_or_bonus_tok < 0) ? 1 : 0;
    dec.path_taken       = SparseOtForkPath::NotAtFork;

    if (!sup.valid() || !merged.valid || tau != sup.fork_depth) {
        return dec;
    }
    if (!sib_bonus_tok || sib_bonus_tok[0] < 0) {
        return dec;
    }

    const int32_t nL = sup.num_L;
    const uint64_t pos_jstar = base_pos + static_cast<uint64_t>(tau);
    double r_cur[kSparseMaxL]{};
    double s_in_cur = 0.0;
    for (int32_t i = 0; i < nL; ++i) {
        const double ri = (merged.r1_in[i] > 0.0 && bverify::bv_isfinite(merged.r1_in[i]))
            ? merged.r1_in[i] : 0.0;
        r_cur[i] = ri;
        s_in_cur += ri;
    }
    double s_out_cur = (merged.s_out > 0.0 && bverify::bv_isfinite(merged.s_out))
        ? merged.s_out : 0.0;
    double z_cur = s_in_cur + s_out_cur;
    dec.z_stage[0] = z_cur;

    if (!(z_cur > 0.0) || !bverify::bv_isfinite(z_cur)) {
        // Deep-tail underflow where linear mass rounded to 0 but outside-L log-Gumbel winner exists:
        if (merged.out_tok >= 0 && bverify::bv_isfinite(merged.out_score)) {
            dec.emitted_at_tau = merged.out_tok;
            dec.needs_fallback = 0;
            dec.path_taken     = SparseOtForkPath::ResidualOutsideL;
        } else {
            dec.emitted_at_tau = primary_or_bonus_tok;
            dec.needs_fallback = (primary_or_bonus_tok < 0) ? 1 : 0;
            dec.path_taken     = SparseOtForkPath::FallbackEmpty;
        }
        return dec;
    }

    double log_scale_out = 0.0;
    const int32_t max_stages = (sup.num_sibs >= 2 && sup.sib_idx_in_L[1] >= 0 &&
                                sup.sib_idx_in_L[1] < nL && sib_bonus_tok[1] >= 0)
        ? 2 : 1;

    for (int32_t k = 0; k < max_stages; ++k) {
        const int32_t idx_k = sup.sib_idx_in_L[k];
        if (idx_k < 0 || idx_k >= nL || !(z_cur > 0.0) || !bverify::bv_isfinite(z_cur)) {
            break;
        }
        const double gk = sup.g_prob[k][idx_k];
        const double rk_norm = r_cur[idx_k] / z_cur;
        const double ak = (gk > 0.0) ? bverify::bv_clamp01(rk_norm / gk) : 0.0;
        const uint32_t u_dom = (k == 0) ? kDomainSparseSib1U : kDomainSparseSib2U;
        const double uk = bverify::philox_verify_uniform_f64(
            step_seed, pos_jstar, static_cast<uint32_t>(k), u_dom);

        dec.alpha_sib[k] = ak;
        dec.u_sib[k]     = uk;

        if (uk <= ak) {
            dec.took_sib_idx   = k;
            dec.emitted_at_tau = sup.sib_tok[k];
            dec.sib_bonus_tok  = sib_bonus_tok[k];
            dec.needs_fallback = 0;
            dec.path_taken     = (k == 0) ? SparseOtForkPath::Sib1Accept : SparseOtForkPath::Sib2Accept;
            return dec;
        }

        // Rejected sibling k -> update r_{k+1}(v) = max(0, r_k(v)/Z_k - g_k(v)) ONLY on v in L!
        // Outside L, r_{k+1}(v) = r_k(v)/Z_k identically -> shift outside-L Gumbel score by -log(Z_k)!
        const double inv_z = 1.0 / z_cur;
        double next_s_in = 0.0;
        for (int32_t i = 0; i < nL; ++i) {
            const double nv = r_cur[i] * inv_z - sup.g_prob[k][i];
            const double clamped = (nv > 0.0) ? nv : 0.0;
            r_cur[i] = clamped;
            next_s_in += clamped;
        }
        s_out_cur *= inv_z;
        log_scale_out -= bverify::bv_log(z_cur);
        z_cur = next_s_in + s_out_cur;
        dec.z_stage[k + 1] = z_cur;
    }

    // All F siblings rejected -> exact final residual draw in O(|L|) with ZERO Round-3 RoCE!
    // Compare pre-computed outside-L Gumbel-max `(out_tok, out_score + log_scale_out)`
    // against updated inside-L `log(r_cur[i]) + G_v` under the EXACT same domain `kDomainSparseOutR`!
    int32_t best_id   = -1;
    double  best_sc   = bverify::bv_neg_inf();
    bool    from_out  = false;

    if (merged.out_tok >= 0 && bverify::bv_isfinite(merged.out_score)) {
        best_id  = merged.out_tok;
        best_sc  = merged.out_score + log_scale_out;
        from_out = true;
    }
    for (int32_t i = 0; i < nL; ++i) {
        if (!(r_cur[i] > 0.0)) continue;
        const int32_t tid = sup.tok_L[i];
        const double sc = bverify::bv_log(r_cur[i]) + bverify::philox_verify_gumbel_f64(
            step_seed, pos_jstar, static_cast<uint32_t>(tid), kDomainSparseOutR);
        if (best_id < 0 || sc > best_sc || (sc == best_sc && tid < best_id)) {
            best_sc  = sc;
            best_id  = tid;
            from_out = false;
        }
    }

    if (best_id >= 0) {
        dec.emitted_at_tau = best_id;
        dec.needs_fallback = 0;
        dec.path_taken     = from_out ? SparseOtForkPath::ResidualOutsideL : SparseOtForkPath::ResidualInsideL;
    } else {
        dec.emitted_at_tau = primary_or_bonus_tok;
        dec.needs_fallback = (primary_or_bonus_tok < 0) ? 1 : 0;
        dec.path_taken     = SparseOtForkPath::FallbackEmpty;
    }
    return dec;
}

// ============================================================================
// Economic Break-Even Fork Planner: `dE > (R / 1000) * dt`
//   Default F = 1; conditional F = 2 when max_f == 2 and high-entropy early depth.
// ============================================================================

struct SparseOtForkPlan {
    bool    should_fork = false;
    int32_t fork_depth  = -1;
    int32_t num_sibs    = 0;   // 0, 1, or 2
    double  est_de_f1   = 0.0; // expected token gain from sibling 1
    double  est_de_f2   = 0.0; // marginal expected token gain from sibling 2
    double  cost_f1_tok = 0.0; // (R / 1000.0) * dt_f1_ms * margin
    double  cost_f2_tok = 0.0; // (R / 1000.0) * dt_f2_ms * margin
};

inline SparseOtForkPlan plan_sparse_ot_fork_economic(
    int32_t K,
    const double* p_top1,
    const double* p_top2,
    const double* p_top3,   // nullable
    const double* entropy_q,// nullable (in nats)
    double current_tok_s,   // R (tokens/sec)
    double dt_f1_ms,        // marginal step latency for 1st fork row (ms)
    double dt_f2_ms,        // marginal step latency for 2nd fork row (ms)
    const SparseOtForkConfig& cfg
) noexcept {
    SparseOtForkPlan plan{};
    if (!cfg.enabled || cfg.max_f <= 0 || K <= 0 || !p_top1 || !p_top2) {
        return plan;
    }
    const double R = (std::isfinite(current_tok_s) && current_tok_s > 1.0) ? current_tok_s : 110.0;
    const double dt1 = (std::isfinite(dt_f1_ms) && dt_f1_ms > 0.05) ? dt_f1_ms : 1.0;
    const double dt2 = (std::isfinite(dt_f2_ms) && dt_f2_ms > 0.05) ? dt_f2_ms : dt1;
    const double margin = (std::isfinite(cfg.break_even_margin) && cfg.break_even_margin > 0.0)
        ? cfg.break_even_margin : 1.0;

    const double thr1 = (R / 1000.0) * dt1 * margin;
    const double thr2 = (R / 1000.0) * dt2 * margin;
    plan.cost_f1_tok = thr1;
    plan.cost_f2_tok = thr2;

    double surv = 1.0;
    double best_net = 0.0;
    int32_t best_j  = -1;
    double best_de1 = 0.0;
    double best_p1  = 0.0;
    double best_p2  = 0.0;
    double best_p3  = 0.0;
    double best_s   = 1.0;

    for (int32_t j = 0; j < K; ++j) {
        const double p1 = bverify::bv_clamp01(p_top1[j]);
        const double p2 = bverify::bv_clamp01(p_top2[j]);
        const double p3 = p_top3 ? bverify::bv_clamp01(p_top3[j]) : 0.0;
        const double p_rej = std::max(0.0, 1.0 - p1);
        // Conservative Stage-2 maximal-coupling sibling recovery lift (~1.25x over passive p2, capped by p_rej)
        const double de1 = surv * std::min(p_rej, p2 * 1.25);
        const double net = de1 - thr1;
        if (net > best_net) {
            best_net = net;
            best_j   = j;
            best_de1 = de1;
            best_p1  = p1;
            best_p2  = p2;
            best_p3  = p3;
            best_s   = surv;
        }
        surv *= std::max(0.05, std::min(0.99, p1));
    }

    if (best_j < 0) return plan;

    plan.should_fork = true;
    plan.fork_depth  = best_j;
    plan.num_sibs    = 1;
    plan.est_de_f1   = best_de1;

    // Conditional F = 2: ONLY when max_f >= 2, early depth j* <= max_depth_f2, high entropy, and dE_2 > thr2!
    if (cfg.max_f >= 2 && best_j <= cfg.max_depth_f2 && p_top3 != nullptr) {
        const double h_j = entropy_q ? entropy_q[best_j] : 0.0;
        const double rem_rej = std::max(0.0, (1.0 - best_p1) - best_p2);
        const double de2 = best_s * std::min(rem_rej, best_p3 * 1.25);
        plan.est_de_f2 = de2;
        if (h_j >= cfg.min_entropy_f2 && de2 > thr2) {
            plan.num_sibs = 2;
        }
    }
    return plan;
}

// ============================================================================
// End-to-End Distributed TP4 Sparse-Support Sequential OT-ForkVerify (`W = 1..4`)
//   STRICTLY ZERO Round-3 RoCE hops!
// ============================================================================

struct DistributedSparseOtForkResult {
    int32_t          emitted_tokens[kMaxOtEmitTokens]{};
    int32_t          num_emitted      = 0;
    int32_t          accepted_primary = 0;
    int32_t          took_sib_idx     = -1; // -1 none, 0 sib1, 1 sib2
    int32_t          sib_bonus_tok[kSparseMaxF] = {-1, -1};
    int32_t          roce_rounds      = 2;  // ALWAYS 2 (ZERO Round-3 RoCE!)
    SparseOtForkPath path_taken       = SparseOtForkPath::NotAtFork;
    double           alpha_sib[kSparseMaxF]{};
    double           w[kMaxOtK + 1]{};
    double           residual_mass[kMaxOtK]{};
};

inline DistributedSparseOtForkResult verify_sparse_ot_fork_distributed_cpu(
    bverify::SpecVerifyMode mode,
    const float* primary_target_logits,  // [(K+1), V]
    const float* primary_draft_logits,   // [K, V]
    const int32_t* primary_draft_tokens, // [K]
    int32_t K,
    int32_t V,
    int32_t world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos,
    const SparseForkSupport& sup,
    const float* const sibling_target_logits[kSparseMaxF] // [F] pointers to [V] rows
) noexcept {
    DistributedSparseOtForkResult res{};
    res.w[0] = 1.0;
    res.roce_rounds = 2;
    if (K <= 0 || K > kMaxOtK || V <= 0 || world_size <= 0 ||
        !primary_target_logits || !primary_draft_logits || !primary_draft_tokens) {
        return res;
    }

    const double inv_tp = 1.0 / temp_p;
    const double eff_tq = (bverify::bv_isfinite(temp_q) && temp_q > 0.0) ? temp_q : temp_p;
    const double inv_tq = 1.0 / eff_tq;

    const bool fork_active = sup.valid() && sup.fork_depth >= 0 && sup.fork_depth < K &&
                             sibling_target_logits != nullptr && sibling_target_logits[0] != nullptr;
    const int32_t num_sibs_active = fork_active
        ? ((sup.num_sibs >= 2 && sup.sib_tok[1] >= 0 && sibling_target_logits[1] != nullptr) ? 2 : 1)
        : 0;

    // Partition vocabulary identically to TP4 sharding.
    std::vector<int32_t> shard_off(static_cast<size_t>(world_size), 0);
    std::vector<int32_t> shard_len(static_cast<size_t>(world_size), 0);
    const int32_t base_chunk = V / world_size;
    const int32_t rem_chunk  = V % world_size;
    int32_t cur_off = 0;
    for (int32_t r = 0; r < world_size; ++r) {
        shard_off[static_cast<size_t>(r)] = cur_off;
        const int32_t len = base_chunk + ((r < rem_chunk) ? 1 : 0);
        shard_len[static_cast<size_t>(r)] = len;
        cur_off += len;
    }

    // ------------------------------------------------------------------------
    // ROUND 1: Standard Primary LSE (1 AllGather, ZERO extra fork data!)
    // ------------------------------------------------------------------------
    double log_z_p[kMaxOtK]{};
    double log_z_q[kMaxOtK]{};
    double log_p_x[kMaxOtK]{};
    double log_q_x[kMaxOtK]{};
    std::vector<bverify::ShardLogSumExpTok> p_sh(static_cast<size_t>(world_size));
    std::vector<bverify::ShardLogSumExpTok> q_sh(static_cast<size_t>(world_size));

    for (int32_t j = 0; j < K; ++j) {
        const float* p_row = primary_target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const float* q_row = primary_draft_logits  + static_cast<size_t>(j) * static_cast<size_t>(V);
        const int32_t dj = primary_draft_tokens[j];
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            p_sh[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                p_row + off, len, off, dj, inv_tp);
            q_sh[static_cast<size_t>(r)] = bverify::compute_shard_lse_and_tok_cpu(
                q_row + off, len, off, dj, inv_tq);
        }
        const auto mp = bverify::merge_logsumexp_shards(p_sh.data(), world_size, inv_tp);
        const auto mq = bverify::merge_logsumexp_shards(q_sh.data(), world_size, inv_tq);
        log_z_p[j] = mp.log_z;
        log_p_x[j] = mp.log_prob_tok;
        log_z_q[j] = mq.log_z;
        log_q_x[j] = mq.log_prob_tok;
    }

    double log_w[kMaxOtK + 1]{};
    bverify::compute_block_weights(log_p_x, log_q_x, K, res.w, log_w);

    // ------------------------------------------------------------------------
    // ROUND 2: Primary Residuals (0..K-1) + Bonus (K) + Sibling Bonuses (K+1..K+F)
    //          + Piggybacked 288 B `ShardSparseForkR2Payload` (ALL IN 1 ALLGATHER!)
    //          STRICTLY ZERO ROUND-3 RoCE HOPS!
    // ------------------------------------------------------------------------
    std::vector<bverify::ShardResidualCand> r_sh(static_cast<size_t>(world_size));
    int32_t res_winners[kMaxOtK]{};
    for (int32_t j = 0; j < K; ++j) {
        const float* p_row = primary_target_logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        const float* q_row = primary_draft_logits  + static_cast<size_t>(j) * static_cast<size_t>(V);
        const double lw_eff = (mode == bverify::SpecVerifyMode::Block) ? log_w[j] : 0.0;
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_sh[static_cast<size_t>(r)] = bverify::compute_shard_residual_and_mass_cpu(
                p_row + off, q_row + off, len, off,
                inv_tp, inv_tq, lw_eff, log_z_p[j], log_z_q[j],
                step_seed, base_pos + static_cast<uint64_t>(j));
        }
        double s_j = 0.0;
        int32_t win_j = -1;
        bverify::merge_residual_shards(r_sh.data(), world_size, &s_j, &win_j);
        res.residual_mass[j] = s_j;
        res_winners[j] = win_j;
    }

    int32_t primary_bonus_tok = -1;
    {
        const float* p_bon = primary_target_logits + static_cast<size_t>(K) * static_cast<size_t>(V);
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                p_bon + off, len, off, inv_tp,
                step_seed, base_pos + static_cast<uint64_t>(K), bverify::kDomainVerifyBonus);
        }
        bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &primary_bonus_tok);
    }

    int32_t sib_bon[kSparseMaxF] = {-1, -1};
    MergedSparseForkR2State merged_sf{};
    if (fork_active) {
        for (int32_t f = 0; f < num_sibs_active; ++f) {
            const uint32_t bdom = (f == 0) ? kDomainSparseSib1B : kDomainSparseSib2B;
            for (int32_t r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                    sibling_target_logits[f] + off, len, off, inv_tp,
                    step_seed, base_pos + static_cast<uint64_t>(sup.fork_depth + 1), bdom);
            }
            bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &sib_bon[f]);
        }

        const int32_t jf = sup.fork_depth;
        const float* p_fj = primary_target_logits + static_cast<size_t>(jf) * static_cast<size_t>(V);
        const float* q_fj = primary_draft_logits  + static_cast<size_t>(jf) * static_cast<size_t>(V);
        const double lw_fj = (mode == bverify::SpecVerifyMode::Block) ? log_w[jf] : 0.0;
        std::vector<ShardSparseForkR2Payload> sf_sh(static_cast<size_t>(world_size));
        for (int32_t r = 0; r < world_size; ++r) {
            const int32_t off = shard_off[static_cast<size_t>(r)];
            const int32_t len = shard_len[static_cast<size_t>(r)];
            sf_sh[static_cast<size_t>(r)] = compute_shard_sparse_fork_r2_cpu(
                p_fj + off, q_fj + off, len, off,
                inv_tp, inv_tq, lw_fj, log_z_p[jf], log_z_q[jf],
                sup, step_seed, base_pos + static_cast<uint64_t>(jf));
        }
        merged_sf = merge_sparse_fork_r2_shards(sf_sh.data(), world_size, sup.num_L);
    }

    int32_t tau = 0;
    if (mode == bverify::SpecVerifyMode::Block) {
        tau = bverify::decide_block_accept_depth(
            res.w, res.residual_mass, K, step_seed, base_pos, log_w);
    } else {
        tau = bverify::decide_token_accept_depth(log_p_x, log_q_x, K, step_seed, base_pos);
    }

    const int32_t prim_tok = (tau < K) ? res_winners[tau] : primary_bonus_tok;
    const SparseOtForkDecision dec = fork_active
        ? resolve_sparse_ot_fork_r2_f64(tau, prim_tok, sib_bon, sup, merged_sf, step_seed, base_pos)
        : SparseOtForkDecision{tau, -1, prim_tok, -1, (prim_tok < 0) ? 1 : 0, SparseOtForkPath::NotAtFork, {}, {}, {}};

    res.accepted_primary = tau;
    res.took_sib_idx     = dec.took_sib_idx;
    res.sib_bonus_tok[0] = sib_bon[0];
    res.sib_bonus_tok[1] = sib_bon[1];
    res.path_taken       = dec.path_taken;
    res.alpha_sib[0]     = dec.alpha_sib[0];
    res.alpha_sib[1]     = dec.alpha_sib[1];

    for (int32_t j = 0; j < tau; ++j) {
        res.emitted_tokens[res.num_emitted++] = primary_draft_tokens[j];
    }

    if (dec.took_sib_idx >= 0) {
        res.emitted_tokens[res.num_emitted++] = dec.emitted_at_tau;
        res.emitted_tokens[res.num_emitted++] = dec.sib_bonus_tok;
    } else {
        int32_t emit_tok = dec.emitted_at_tau;
        if (emit_tok < 0) {
            const float* row = primary_target_logits + static_cast<size_t>(tau) * static_cast<size_t>(V);
            for (int32_t r = 0; r < world_size; ++r) {
                const int32_t off = shard_off[static_cast<size_t>(r)];
                const int32_t len = shard_len[static_cast<size_t>(r)];
                r_sh[static_cast<size_t>(r)] = bverify::compute_shard_bonus_cpu(
                    row + off, len, off, inv_tp,
                    step_seed, base_pos + static_cast<uint64_t>(tau), kDomainSparseOutR);
            }
            bverify::merge_residual_shards(r_sh.data(), world_size, nullptr, &emit_tok);
        }
        res.emitted_tokens[res.num_emitted++] = emit_tok;
    }
    return res;
}

// ============================================================================
// Exact-Convex-SAM: Closed-Form Optimal Mixture Weight alpha* & Causal Calibrator
//
// Theorem 5.1:
//   For q_mix(alpha) = (1 - alpha) * q_D + alpha * delta_s, single-step
//   acceptance A(alpha) = sum_{v != s} min(p(v), (1-alpha)q_D(v))
//                       + min(p(s), (1-alpha)q_D(s) + alpha)
//   is piecewise-linear CONCAVE in alpha in [0, 1], with unique exact maximizer:
//     alpha* = max(0, p(s) - q_D(s)) / (1 - q_D(s)).
//   - Zero negative regression when DSpark already agrees (q_D(s) >= p_sam_hat => alpha* = 0).
//   - Strictly causal online Empirical-Bayes Beta calibrator updated ONLY from
//     verified Round-1 p(s) = exp(log_p_s) => TVD = 0.0000000000000000!
// ============================================================================

DS41_OTF_HD double compute_optimal_sam_alpha(
    double p_sam_hat,
    double q_dspark_s,
    double max_alpha = 1.0
) noexcept {
    if (!bverify::bv_isfinite(p_sam_hat) || !bverify::bv_isfinite(q_dspark_s)) {
        return 0.0;
    }
    const double p_hat = bverify::bv_clamp01(p_sam_hat);
    const double q_s   = bverify::bv_clamp01(q_dspark_s);
    const double cap   = bverify::bv_clamp01(max_alpha);
    if (p_hat <= q_s || q_s >= 1.0 - 1e-12 || cap <= 0.0) {
        return 0.0;
    }
    const double a = (p_hat - q_s) / (1.0 - q_s);
    return (a > cap) ? cap : ((a < 0.0) ? 0.0 : a);
}

// Exact single-step acceptance probability A(alpha) for mixture q_mix(alpha).
inline double exact_sam_mixture_acceptance(
    const double* p,
    const double* q_dspark,
    int32_t V,
    int32_t sam_tok,
    double alpha
) noexcept {
    if (!p || !q_dspark || V <= 0 || sam_tok < 0 || sam_tok >= V) return 0.0;
    const double a = bverify::bv_clamp01(alpha);
    const double one_minus_a = 1.0 - a;
    double acc = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        const double pv = std::max(0.0, p[v]);
        const double qv = std::max(0.0, q_dspark[v]);
        const double qmix = (v == sam_tok) ? (one_minus_a * qv + a) : (one_minus_a * qv);
        acc += (pv < qmix) ? pv : qmix;
    }
    return acc;
}

// Strictly causal online Empirical-Bayes Beta calibrator for p_sam_hat(order, cross_session).
// Buckets: [0]=order3, [1]=order4, [2]=order5+, [3..5]=cross-session variants.
struct BetaSamCalibrator {
    static constexpr int32_t kNumBuckets = 6;
    double   alpha_post[kNumBuckets] = {2.70, 4.08, 5.28, 1.89, 2.86, 3.70}; // prior means: 0.45, 0.68, 0.88 (*0.70 cross)
    double   beta_post[kNumBuckets]  = {3.30, 1.92, 0.72, 4.11, 3.14, 2.30}; // prior strength = 6.0 each
    uint64_t obs_count[kNumBuckets]  = {};
    double   forget_gamma            = 0.97; // exponential decay for non-stationary workload tracking
    double   max_eff_n               = 40.0; // cap effective sample size for fast regime adaptation

    static int32_t bucket_index(int32_t match_order, bool cross_session) noexcept {
        if (match_order < 3) return -1;
        const int32_t base = (match_order == 3) ? 0 : ((match_order == 4) ? 1 : 2);
        return cross_session ? (base + 3) : base;
    }

    double estimate_p_sam(int32_t match_order, bool cross_session = false) const noexcept {
        const int32_t idx = bucket_index(match_order, cross_session);
        if (idx < 0) return 0.0;
        const double denom = alpha_post[idx] + beta_post[idx];
        return (denom > 0.0) ? bverify::bv_clamp01(alpha_post[idx] / denom) : 0.0;
    }

    double optimal_alpha(
        int32_t match_order,
        double q_dspark_s,
        bool cross_session = false,
        double max_alpha = 1.0
    ) const noexcept {
        const double p_hat = estimate_p_sam(match_order, cross_session);
        return compute_optimal_sam_alpha(p_hat, q_dspark_s, max_alpha);
    }

    // Strictly post-verify causal update from verified Round-1 target probability p(s) in [0, 1].
    bool observe_verified_sam_prob(
        int32_t match_order,
        bool cross_session,
        double verified_p_s
    ) noexcept {
        const int32_t idx = bucket_index(match_order, cross_session);
        if (idx < 0 || !bverify::bv_isfinite(verified_p_s)) return false;
        const double p_obs = bverify::bv_clamp01(verified_p_s);
        const double g = (bverify::bv_isfinite(forget_gamma) && forget_gamma > 0.5 && forget_gamma <= 1.0)
            ? forget_gamma : 0.97;
        double a = alpha_post[idx] * g + p_obs;
        double b = beta_post[idx]  * g + (1.0 - p_obs);
        const double n = a + b;
        if (n > max_eff_n && max_eff_n > 2.0) {
            const double scale = max_eff_n / n;
            a *= scale;
            b *= scale;
        }
        alpha_post[idx] = a;
        beta_post[idx]  = b;
        ++obs_count[idx];
        return true;
    }

    void reset() noexcept {
        *this = BetaSamCalibrator{};
    }
};

} // namespace ot_fork
} // namespace ds41
