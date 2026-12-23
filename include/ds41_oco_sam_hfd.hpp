#pragma once
// ============================================================================
// include/ds41_oco_sam_hfd.hpp — Pass 25B (Wave 7B Action 5)
//   Strictly Per-Request (`BINV = 1` Exact!), Provably Lossless (`TVD = 0.0`)
//   Online Speculation Boosters:
//
//   1. Online Per-Request Gumbel-Calibration OCO (`DS41_OCO_GUMBEL_CAL=1`,
//      `DS41_OCO_LOGIT_TEMP=1`, default OFF — opt-in =1):
//      - Per-depth `(tau_j, bias_j)` inside `RequestSpecState`, bounded to
//        `tau_j in [0.65, 1.50]`, `bias_j in [-0.50, +0.50]`, updated ONLY
//        from that request's own committed `(draft_p_top1, accepted)` outcomes
//        via bounded Exponentiated-Gradient / OCO (`O(1)` CPU, `< 200 ns/step`).
//      - Feeds calibrated survival probabilities into `select_dynamic_renewal_tree`
//        (adapting `K` and `F` within <= 8 steps across `<think>` regime shifts)
//        and feeds bounded `inv_tau` into DSpark Markov proposal logits.
//
//   2. Continuous `SAM/TAGE` Soft-Prior Fusion (`DS41_SAM_SOFT_PRIOR=1`,
//      default OFF):
//      - SAM history matches use w_sam * log(1 + L_sam). TAGE/RAS hints
//        must pass min_tage_conf and use w_sam * log(1 + max(1, L_tage)) * c_tage.
//        Only the stronger bounded boost applies to DSpark proposal logits.
//      - Compact 2 KiB GPU-resident `DeviceSamSoftPriorTable` enables causal
//        multi-depth `j = 0..K-1` lookup inside the CUDA Graph with 0 extra
//        RoCE hops and a single 4-byte scalar logit update on the owning rank.
//
//   3. Smart `<think>` Guard for Dead HFD-1214 Fast-Weights
//      (`DS41_HFD_THINK_GUARD=1`, default ON):
//      - Strictly per-request online hit-rate & gain gate (`HfdThinkGuard`)
//        detecting dead/unupdated or noisy HFD fast-weights (especially during
//        Shared-Gumbel `<think>` decode where `F_s` is unupdated and each depth
//        otherwise burns 2 kernel launches + ~2.3 MB/depth L2/DRAM traffic).
//      - Auto-bypasses HFD recall & update when empirical hit rate / gain is
//        below threshold, with periodic re-probing so HFD reactivates whenever
//        it genuinely lifts acceptance.
// ============================================================================

#include "ds41_block_verify.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_P25B_HD __host__ __device__ __forceinline__
#else
#define DS41_P25B_HD inline
#endif

namespace ds41 {
namespace p25b {

// ============================================================================
// Portable Math & Environment Parsing Helpers
// ============================================================================

static constexpr int32_t kMaxOcoDepths       = 8;    // matches kMaxSpecK = 8
static constexpr int32_t kSoftPriorCtxLen    = 5;    // causal 2..5-gram window
static constexpr int32_t kSoftPriorMinOrder  = 2;    // bigram+ continuous soft prior!
static constexpr int32_t kSoftPriorTableSize = 128;  // power of 2 (128 * 16 B = 2 KiB)
static constexpr int32_t kSoftPriorTableMask = kSoftPriorTableSize - 1;
static constexpr float   kSoftPriorHardCap   = 3.5f; // strict safety ceiling on |delta_sam|

DS41_P25B_HD bool p25b_isfinite_f32(float x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_P25B_HD bool p25b_isfinite_f64(double x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_P25B_HD float p25b_clamp_f32(float x, float lo, float hi) noexcept {
    if (!p25b_isfinite_f32(x)) return lo;
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

DS41_P25B_HD double p25b_clamp_f64(double x, double lo, double hi) noexcept {
    if (!p25b_isfinite_f64(x)) return lo;
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

DS41_P25B_HD float p25b_expf(float x) noexcept {
#ifdef __CUDACC__
    return expf(x);
#else
    return std::exp(x);
#endif
}

DS41_P25B_HD float p25b_logf(float x) noexcept {
#ifdef __CUDACC__
    return logf(x);
#else
    return std::log(x);
#endif
}

DS41_P25B_HD float p25b_sigmoidf(float z) noexcept {
    const float c = p25b_clamp_f32(z, -12.0f, 12.0f);
    return 1.0f / (1.0f + p25b_expf(-c));
}

DS41_P25B_HD uint64_t p25b_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char buf[16]{};
    size_t n = 0;
    while (v[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
        std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
        std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
        return false;
    }
    return default_val;
}

inline float parse_env_float(const char* name, float default_val, float lo, float hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    if (end == v || !std::isfinite(val) || val < lo || val > hi) return default_val;
    return val;
}

inline uint32_t parse_env_u32(const char* name, uint32_t default_val, uint32_t lo, uint32_t hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || val < static_cast<unsigned long>(lo) || val > static_cast<unsigned long>(hi)) {
        return default_val;
    }
    return static_cast<uint32_t>(val);
}

// ============================================================================
// Feature 1: Online Per-Request Gumbel-Calibration OCO
//   Env: `DS41_OCO_GUMBEL_CAL=1` (default OFF)
//        `DS41_OCO_LOGIT_TEMP=1` (default OFF)
//
// Strictly per-request inside `RequestSpecState` (zero global mutable state ->
// `BINV = 1` solo == C8 bit-exact!). Frozen at draft start, updated once post-
// verify ONLY on observed reached depths `j in [0..min(accepted, k_verified-1)]`.
// ============================================================================

struct OcoGumbelConfig {
    bool  enabled             = true;  // DS41_OCO_GUMBEL_CAL (from_env default 0)
    bool  logit_temp_enabled  = true;  // DS41_OCO_LOGIT_TEMP (from_env default 0)
    float tau_min             = 0.65f; // strict lower bound on tau_j
    float tau_max             = 1.50f; // strict upper bound on tau_j
    float bias_min            = -0.50f;// strict lower bound on bias_j
    float bias_max            = +0.50f;// strict upper bound on bias_j
    float eta_tau             = 0.15f; // EG multiplicative LR on log(tau_j)
    float eta_bias            = 0.22f; // projected OCO LR on bias_j
    float eta_tau_glob        = 0.16f; // fast regime-tracking LR for shared tau_glob
    float eta_bias_glob       = 0.24f; // fast regime-tracking LR for shared bias_glob
    float reg_tau             = 0.015f;// mild pull toward tau=1.0 for 100K stability
    float reg_bias            = 0.015f;// mild pull toward bias=0.0
    float depth_prior_k       = 3.0f;  // empirical-Bayes shrinkage n_j / (n_j + k)
    float logit_temp_strength = 0.50f; // smooth proposal temperature scaling damping

    static OcoGumbelConfig from_env() noexcept {
        // Pass 26C: Default OFF (opt-in =1) after 29-episode live DS41TRC2 CV proved:
        //   1. `OCO_LOGIT_TEMP=1` adds noisy [0.91..1.15] logit swings before `score_top16_bayes`
        //      (-0.0013 E[acc] / -0.0028 MP5).
        //   2. Once `score_top16_bayes` is recalibrated to ECE=0.0032, online `OCO_GUMBEL_CAL=1`
        //      adds finite-sample gradient variance on tree posteriors (-0.07 tok/s).
        OcoGumbelConfig c{};
        c.enabled            = parse_env_bool("DS41_OCO_GUMBEL_CAL", false);
        c.logit_temp_enabled = parse_env_bool("DS41_OCO_LOGIT_TEMP", false);
        c.eta_tau            = parse_env_float("DS41_OCO_ETA_TAU", c.eta_tau, 0.01f, 0.80f);
        c.eta_bias           = parse_env_float("DS41_OCO_ETA_BIAS", c.eta_bias, 0.01f, 0.80f);
        c.logit_temp_strength = parse_env_float(
            "DS41_OCO_LOGIT_TEMP_STRENGTH", c.logit_temp_strength, 0.0f, 1.0f);
        return c;
    }
};

struct OcoGumbelCalibrator {
    static constexpr float kHardTauMin  = 0.65f;
    static constexpr float kHardTauMax  = 1.50f;
    static constexpr float kHardBiasMin = -0.50f;
    static constexpr float kHardBiasMax = +0.50f;

    OcoGumbelConfig cfg{};
    float    log_tau_min = -0.43078292f; // log(0.65)
    float    log_tau_max = +0.40546511f; // log(1.50)

    // Hierarchical bounded Exponentiated-Gradient / OCO parameters:
    //   log_tau_eff[j] = clamp(log_tau_glob + log_tau_rel[j], log(0.65), log(1.50))
    //   bias_eff[j]    = clamp(bias_glob + bias_rel[j], -0.50, +0.50)
    // Shared (log_tau_glob, bias_glob) tracks <think> regime shifts in <= 6 steps even
    // for unreached tail depths, while (log_tau_rel[j], bias_rel[j]) captures depth slope!
    float    log_tau_rel[kMaxOcoDepths]{};
    float    bias_rel[kMaxOcoDepths]{};
    float    tau[kMaxOcoDepths]{};
    float    inv_tau[kMaxOcoDepths]{};
    float    bias[kMaxOcoDepths]{};
    uint32_t obs_depth[kMaxOcoDepths]{};
    float    log_tau_glob = 0.0f;
    float    tau_glob     = 1.0f;
    float    bias_glob    = 0.0f;

    // Frozen snapshot captured once at draft start (strictly causal during step t!)
    float    frozen_tau[kMaxOcoDepths]{};
    float    frozen_inv_tau[kMaxOcoDepths]{};
    float    frozen_bias[kMaxOcoDepths]{};
    bool     step_frozen      = false;

    uint64_t total_obs   = 0u;
    uint64_t total_steps = 0u;

    OcoGumbelCalibrator() noexcept { reset(OcoGumbelConfig{}); }

    void recompute_cached_depth_params() noexcept {
        tau_glob = p25b_clamp_f32(p25b_expf(log_tau_glob), cfg.tau_min, cfg.tau_max);
        for (int32_t j = 0; j < kMaxOcoDepths; ++j) {
            const float lt = p25b_clamp_f32(log_tau_glob + log_tau_rel[j], log_tau_min, log_tau_max);
            const float tj = (lt == 0.0f) ? 1.0f : p25b_clamp_f32(p25b_expf(lt), cfg.tau_min, cfg.tau_max);
            tau[j]     = tj;
            inv_tau[j] = (tj == 1.0f) ? 1.0f : (1.0f / tj);
            bias[j]    = p25b_clamp_f32(bias_glob + bias_rel[j], cfg.bias_min, cfg.bias_max);
        }
    }

    void reset(const OcoGumbelConfig& new_cfg = OcoGumbelConfig{}) noexcept {
        cfg = new_cfg;
        cfg.tau_min  = p25b_clamp_f32(cfg.tau_min,  kHardTauMin, 1.0f);
        cfg.tau_max  = p25b_clamp_f32(cfg.tau_max,  1.0f, kHardTauMax);
        cfg.bias_min = p25b_clamp_f32(cfg.bias_min, kHardBiasMin, 0.0f);
        cfg.bias_max = p25b_clamp_f32(cfg.bias_max, 0.0f, kHardBiasMax);
        log_tau_min  = p25b_logf(cfg.tau_min);
        log_tau_max  = p25b_logf(cfg.tau_max);
        for (int32_t j = 0; j < kMaxOcoDepths; ++j) {
            log_tau_rel[j]    = 0.0f;
            bias_rel[j]       = 0.0f;
            tau[j]            = 1.0f;
            inv_tau[j]        = 1.0f;
            bias[j]           = 0.0f;
            obs_depth[j]      = 0u;
            frozen_tau[j]     = 1.0f;
            frozen_inv_tau[j] = 1.0f;
            frozen_bias[j]    = 0.0f;
        }
        log_tau_glob = 0.0f;
        tau_glob     = 1.0f;
        bias_glob    = 0.0f;
        step_frozen  = false;
        total_obs    = 0u;
        total_steps  = 0u;
    }

    void freeze_for_step() noexcept {
        for (int32_t j = 0; j < kMaxOcoDepths; ++j) {
            frozen_tau[j]     = tau[j];
            frozen_inv_tau[j] = inv_tau[j];
            frozen_bias[j]    = bias[j];
        }
        step_frozen = true;
    }

    void end_step() noexcept {
        step_frozen = false;
    }

    static int32_t clamp_depth(int32_t j) noexcept {
        if (j <= 0) return 0;
        return (j >= kMaxOcoDepths) ? (kMaxOcoDepths - 1) : j;
    }

    // Effective per-depth temperature tau_j in [0.65, 1.50] using frozen snapshot when step_frozen.
    float effective_tau(int32_t j) const noexcept {
        if (!cfg.enabled) return 1.0f;
        const int32_t dj = clamp_depth(j);
        return step_frozen ? frozen_tau[dj] : tau[dj];
    }

    // Effective per-depth logit bias_j in [-0.50, +0.50] using frozen snapshot when step_frozen.
    float effective_bias(int32_t j) const noexcept {
        if (!cfg.enabled) return 0.0f;
        const int32_t dj = clamp_depth(j);
        return step_frozen ? frozen_bias[dj] : bias[dj];
    }

    // Calibrated per-depth acceptance probability: sigmoid(logit(p_raw) / tau_j + bias_j).
    // Strictly exact identity when tau_j == 1.0f && bias_j == 0.0f or disabled!
    float calibrate_prob(int32_t j, float p_raw) const noexcept {
        if (!p25b_isfinite_f32(p_raw)) return 0.0f;
        const float p0 = p25b_clamp_f32(p_raw, 0.0f, 1.0f);
        if (!cfg.enabled) return p0;
        const int32_t dj = clamp_depth(j);
        const float itj = step_frozen ? frozen_inv_tau[dj] : inv_tau[dj];
        const float bj  = step_frozen ? frozen_bias[dj]    : bias[dj];
        if (itj == 1.0f && bj == 0.0f) return p0;
        const float pc = p25b_clamp_f32(p0, 1e-4f, 1.0f - 1e-4f);
        const float logit_p = p25b_logf(pc / (1.0f - pc));
        return p25b_sigmoidf(logit_p * itj + bj);
    }

    // Calibrate renewal-tree `(pi_prim, pi_fork1, pi_fork2)` arrays while preserving simplex sum <= 1.0!
    void calibrate_tree_probs(
        int32_t k_avail,
        const double* in_p0,
        const double* in_p1,
        const double* in_p2,
        double* out_p0,
        double* out_p1,
        double* out_p2
    ) const noexcept {
        const int32_t k_lim = (k_avail < 0) ? 0
            : ((k_avail > kMaxOcoDepths) ? kMaxOcoDepths : k_avail);
        const float* it_arr = step_frozen ? frozen_inv_tau : inv_tau;
        const float* b_arr  = step_frozen ? frozen_bias    : bias;
        for (int32_t j = 0; j < k_lim; ++j) {
            const double p0_raw = (in_p0 && p25b_isfinite_f64(in_p0[j])) ? p25b_clamp_f64(in_p0[j], 0.0, 1.0) : 0.0;
            const double p1_raw = (in_p1 && p25b_isfinite_f64(in_p1[j])) ? p25b_clamp_f64(in_p1[j], 0.0, 1.0) : 0.0;
            const double p2_raw = (in_p2 && p25b_isfinite_f64(in_p2[j])) ? p25b_clamp_f64(in_p2[j], 0.0, 1.0) : 0.0;

            const float itj = cfg.enabled ? it_arr[j] : 1.0f;
            const float bj  = cfg.enabled ? b_arr[j]  : 0.0f;
            if (itj == 1.0f && bj == 0.0f) {
                if (out_p0) out_p0[j] = p0_raw;
                if (out_p1) out_p1[j] = p1_raw;
                if (out_p2) out_p2[j] = p2_raw;
                continue;
            }

            const float pc = p25b_clamp_f32(static_cast<float>(p0_raw), 1e-4f, 1.0f - 1e-4f);
            const float logit_p = p25b_logf(pc / (1.0f - pc));
            const double p0_cal = static_cast<double>(p25b_sigmoidf(logit_p * itj + bj));
            const double rem_old = (1.0 - p0_raw > 1e-6) ? (1.0 - p0_raw) : 1e-6;
            const double rem_new = (1.0 - p0_cal > 0.0) ? (1.0 - p0_cal) : 0.0;
            const double scale   = p25b_clamp_f64(rem_new / rem_old, 0.50, 1.35);
            const double p1_cal  = p25b_clamp_f64(p1_raw * scale, 0.0, rem_new);
            const double rem2    = (rem_new - p1_cal > 0.0) ? (rem_new - p1_cal) : 0.0;
            const double p2_cal  = p25b_clamp_f64(p2_raw * scale, 0.0, rem2);
            if (out_p0) out_p0[j] = p0_cal;
            if (out_p1) out_p1[j] = p1_cal;
            if (out_p2) out_p2[j] = p2_cal;
        }
    }

    // Frozen per-request Markov proposal logit inverse temperature scale `1 / tau_eff`.
    // Strictly lossless under Shared-Gumbel AND BlockVerify (both use the same scaled proposal!).
    float proposal_inv_temp(int32_t j = 0) const noexcept {
        if (!cfg.enabled || !cfg.logit_temp_enabled) return 1.0f;
        const int32_t dj = clamp_depth(j);
        const float raw_inv = step_frozen ? frozen_inv_tau[dj] : inv_tau[dj];
        if (raw_inv == 1.0f) return 1.0f;
        const float s = p25b_clamp_f32(cfg.logit_temp_strength, 0.0f, 1.0f);
        const float blended = 1.0f + s * (raw_inv - 1.0f);
        return p25b_clamp_f32(blended, 1.0f / kHardTauMax, 1.0f / kHardTauMin);
    }

    // Strictly post-verify single-step OCO update from THIS request's own committed outcomes!
    // Conditions ONLY on reached depths `j in [0 .. min(accepted_primary, k_verified - 1)]`
    // so conditional acceptance P(accept_j | reached_j) is unbiased and strictly causal.
    // O(K) floating-point ops (< 100 ns/step on CPU!).
    void observe_step_outcomes(
        int32_t k_verified,
        int32_t accepted_primary,
        const float* draft_p_top1
    ) noexcept {
        if (!cfg.enabled || !draft_p_top1 || k_verified <= 0) return;
        const int32_t k_lim = (k_verified > kMaxOcoDepths) ? kMaxOcoDepths : k_verified;
        const int32_t acc   = (accepted_primary < 0) ? 0 : ((accepted_primary > k_lim) ? k_lim : accepted_primary);
        // Reached depths: every accepted depth 0..acc-1 PLUS the first rejected depth acc (if acc < k_lim).
        const int32_t n_reached = (acc < k_lim) ? (acc + 1) : k_lim;

        float sum_g_tau_glob  = 0.0f;
        float sum_g_bias_glob = 0.0f;
        int32_t n_valid = 0;

        for (int32_t j = 0; j < n_reached; ++j) {
            const float p_raw = draft_p_top1[j];
            if (!p25b_isfinite_f32(p_raw) || p_raw < 0.0f) continue;
            const float pc = p25b_clamp_f32(p_raw, 1e-4f, 1.0f - 1e-4f);
            const float logit_p = p25b_logf(pc / (1.0f - pc));
            const float y = (j < acc) ? 1.0f : 0.0f;

            // Evaluate current effective calibration at depth j (cached inv_tau[j] & bias[j]!)
            const float p_hat = p25b_sigmoidf(logit_p * inv_tau[j] + bias[j]);
            const float err = p_hat - y;
            const float g_log_tau = p25b_clamp_f32(err * (-logit_p * inv_tau[j]), -4.0f, 4.0f);

            // Accumulate shared regime gradient + update bounded per-depth residual
            sum_g_tau_glob  += g_log_tau;
            sum_g_bias_glob += err;
            ++n_valid;

            const float rel_tau_cap  = 0.18f;
            const float rel_bias_cap = 0.18f;
            log_tau_rel[j] = p25b_clamp_f32(
                log_tau_rel[j] - 0.5f * cfg.eta_tau * g_log_tau - 0.04f * log_tau_rel[j],
                -rel_tau_cap, rel_tau_cap);
            bias_rel[j] = p25b_clamp_f32(
                bias_rel[j] - 0.5f * cfg.eta_bias * err - 0.04f * bias_rel[j],
                -rel_bias_cap, rel_bias_cap);
            ++obs_depth[j];
            ++total_obs;
        }

        if (n_valid > 0) {
            // Wald-unbiased normalization (fixed denominator 1/3.0f, NOT 1/n_valid!):
            // By Wald's identity, E[sum_{j=0}^{N-1} (p_hat - y_j)] == 0 iff p_hat == p_true!
            // Dividing by random stopping time N would overweight short rejected prefixes (N=1).
            constexpr float kWaldScale = 1.0f / 3.0f;
            const float g_tg  = p25b_clamp_f32(sum_g_tau_glob  * kWaldScale, -3.0f, 3.0f);
            const float g_bg  = p25b_clamp_f32(sum_g_bias_glob * kWaldScale, -2.0f, 2.0f);
            log_tau_glob = p25b_clamp_f32(
                log_tau_glob - cfg.eta_tau_glob * g_tg - cfg.reg_tau * log_tau_glob,
                log_tau_min, log_tau_max);
            bias_glob = p25b_clamp_f32(
                bias_glob - cfg.eta_bias_glob * g_bg - cfg.reg_bias * bias_glob,
                cfg.bias_min, cfg.bias_max);
            recompute_cached_depth_params();
        }
        ++total_steps;
    }

    // Convenience overload accepting FP64 `pi_primary` array (as returned by `get_last_draft_top8_fork`).
    void observe_step_outcomes_f64(
        int32_t k_verified,
        int32_t accepted_primary,
        const double* draft_p_top1_f64
    ) noexcept {
        if (!draft_p_top1_f64 || k_verified <= 0) return;
        float tmp[kMaxOcoDepths]{};
        const int32_t k_lim = (k_verified > kMaxOcoDepths) ? kMaxOcoDepths : k_verified;
        for (int32_t j = 0; j < k_lim; ++j) {
            tmp[j] = p25b_isfinite_f64(draft_p_top1_f64[j])
                ? static_cast<float>(draft_p_top1_f64[j])
                : -1.0f;
        }
        observe_step_outcomes(k_lim, accepted_primary, tmp);
    }

    // Deterministic FNV-1a 64-bit digest of all mutable OCO state (for BINV=1 parity checks).
    uint64_t digest_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](const void* ptr, size_t n) noexcept {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
        };
        mix(log_tau_rel, sizeof(log_tau_rel));
        mix(bias_rel, sizeof(bias_rel));
        mix(tau, sizeof(tau));
        mix(bias, sizeof(bias));
        mix(obs_depth, sizeof(obs_depth));
        mix(&log_tau_glob, sizeof(log_tau_glob));
        mix(&bias_glob, sizeof(bias_glob));
        mix(&total_obs, sizeof(total_obs));
        mix(&total_steps, sizeof(total_steps));
        return h;
    }
};

// ============================================================================
// Feature 2: Continuous `SAM/TAGE` Soft-Prior Fusion into DSpark Proposal Logits
//   Env: `DS41_SAM_SOFT_PRIOR=1` (default OFF)
//        `DS41_SAM_SOFT_PRIOR_W=1.25`
//        `DS41_SAM_SOFT_PRIOR_MAX=3.0`
//
// Strictly per-request (built ONLY from this request's committed history and
// per-request TAGE/RAS state -> BINV = 1!) and strictly modifies ONLY DSpark's
// proposal logits (NEVER target logits -> provably TVD = 0.0 at T = 0 & T > 0!).
// ============================================================================

struct SamSoftPriorConfig {
    bool    enabled        = false; // DS41_SAM_SOFT_PRIOR (opt-in)
    int32_t min_match_len  = 2;     // L_sam >= 2 activates continuous soft boost
    float   w_sam          = 1.25f; // log-odds boost slope: delta = min(delta_max, w_sam * log(1 + L))
    float   delta_max      = 3.00f; // strict upper cap on boost (<= kSoftPriorHardCap)
    float   min_tage_conf  = 0.35f; // TAGE confidence threshold for soft boost
    size_t  max_scan       = 512u;  // recent committed history scan window (< 4 us on CPU)

    static SamSoftPriorConfig from_env() noexcept {
        // Pass 26C: Default OFF (opt-in =1) after 29-episode live DS41TRC2 evaluation proved
        // L>=2 w=1.25 fires on 20.0% of tokens at only 49.7% precision (below DSpark's 59.3%),
        // regressing E[acc] by -0.0042 and MP5 by -0.0042.
        SamSoftPriorConfig c{};
        c.enabled       = parse_env_bool("DS41_SAM_SOFT_PRIOR", false);
        c.w_sam         = parse_env_float("DS41_SAM_SOFT_PRIOR_W", c.w_sam, 0.0f, 3.0f);
        c.delta_max     = parse_env_float("DS41_SAM_SOFT_PRIOR_MAX", c.delta_max, 0.0f, kSoftPriorHardCap);
        c.min_tage_conf = parse_env_float("DS41_SAM_SOFT_PRIOR_TAGE_MIN", c.min_tage_conf, 0.05f, 1.0f);
        return c;
    }
};

// Apply confidence before the cap so long, weak provider matches stay bounded.
DS41_P25B_HD float bounded_soft_prior_delta(
    int32_t length, float confidence, const SamSoftPriorConfig& cfg
) noexcept {
    const float dmax = p25b_clamp_f32(cfg.delta_max, 0.0f, kSoftPriorHardCap);
    const float w = p25b_clamp_f32(cfg.w_sam, 0.0f, 3.0f);
    if (dmax <= 0.0f || w <= 0.0f) return 0.0f;
    const float delta = w * p25b_logf(1.0f + static_cast<float>(length)) * confidence;
    return p25b_clamp_f32(delta, 0.0f, dmax);
}

DS41_P25B_HD float compute_sam_soft_prior_delta(
    int32_t match_len, const SamSoftPriorConfig& cfg
) noexcept {
    if (!cfg.enabled || match_len < 1 || match_len < cfg.min_match_len) return 0.0f;
    return bounded_soft_prior_delta(match_len, 1.0f, cfg);
}

DS41_P25B_HD float compute_tage_soft_prior_delta(
    int32_t provider_len, float confidence, const SamSoftPriorConfig& cfg
) noexcept {
    if (!cfg.enabled || !p25b_isfinite_f32(confidence) || confidence < cfg.min_tage_conf) return 0.0f;
    return bounded_soft_prior_delta(provider_len > 0 ? provider_len : 1,
                                    p25b_clamp_f32(confidence, 0.0f, 1.0f), cfg);
}

// Host+device bit-identical hash of last `order` tokens in `ctx[0..ctx_len-1]` (order >= 2!).
// Guaranteed non-zero so `key_hash == 0ULL` unambiguously marks an empty slot.
DS41_P25B_HD uint64_t soft_prior_ngram_hash(
    const int32_t* ctx,
    int32_t ctx_len,
    int32_t order
) noexcept {
    if (!ctx || order < kSoftPriorMinOrder || ctx_len < order) return 0ULL;
    uint64_t h = p25b_splitmix64(static_cast<uint64_t>(order) * 0x517CC1B727220A95ULL ^ 0x53504632ULL);
    const int32_t start = ctx_len - order;
    for (int32_t i = 0; i < order; ++i) {
        const uint64_t tk = static_cast<uint64_t>(static_cast<uint32_t>(ctx[start + i]));
        h = p25b_splitmix64(h ^ (tk + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
    }
    return (h == 0ULL) ? 1ULL : h;
}

struct alignas(8) SoftPriorHashEntry {
    uint64_t key_hash;  // 0 => empty
    int32_t  sam_tok;   // >= 0
    float    delta;     // bounded log-odds boost in (0, delta_max]
};

static_assert(sizeof(SoftPriorHashEntry) == 16, "SoftPriorHashEntry must be 16 bytes");

// Compact 2 KiB GPU-resident causal soft-prior table per slot (trivially copyable POD!).
// Enables O(1) causal 2..5-gram + TAGE/RAS soft-prior boost at every draft depth j = 0..K-1
// directly inside the CUDA Graph with ZERO extra RoCE hops!
struct alignas(8) DeviceSamSoftPriorTable {
    uint32_t active;                      // 1 if soft-prior boost is active for this slot
    uint32_t max_order;                   // max n-gram order populated (<= kSoftPriorCtxLen)
    int32_t  init_ctx[kSoftPriorCtxLen];  // committed prefix tail ending with last_token
    int32_t  init_ctx_len;                // valid entries in init_ctx [0..kSoftPriorCtxLen]
    int32_t  tage_tok0;                   // optional pre-queried depth-0 TAGE/RAS token (-1 if none)
    float    tage_delta0;                 // bounded depth-0 TAGE/RAS log-odds boost
    int32_t  pad0;
    // Optional pre-queried causal TAGE/RAS chain along committed prefix
    int32_t  chain_expected_prev[bverify::kBvMaxK];
    int32_t  chain_tok[bverify::kBvMaxK];
    float    chain_delta[bverify::kBvMaxK];
    // Open-addressed linear-probing causal 2..5-gram table (longest match: 5 -> 4 -> 3 -> 2)
    SoftPriorHashEntry table[kSoftPriorTableSize];
};

static_assert(std::is_trivially_copyable<DeviceSamSoftPriorTable>::value,
              "DeviceSamSoftPriorTable must be trivially copyable for H2D/ctrl staging");

DS41_P25B_HD void soft_prior_table_clear(DeviceSamSoftPriorTable& tbl) noexcept {
    tbl.active       = 0u;
    tbl.max_order    = kSoftPriorCtxLen;
    tbl.init_ctx_len = 0;
    tbl.tage_tok0    = -1;
    tbl.tage_delta0  = 0.0f;
    tbl.pad0         = 0;
    for (int32_t i = 0; i < kSoftPriorCtxLen; ++i) tbl.init_ctx[i] = -1;
    for (int32_t j = 0; j < bverify::kBvMaxK; ++j) {
        tbl.chain_expected_prev[j] = -1;
        tbl.chain_tok[j]           = -1;
        tbl.chain_delta[j]         = 0.0f;
    }
    for (int32_t i = 0; i < kSoftPriorTableSize; ++i) {
        tbl.table[i].key_hash = 0ULL;
        tbl.table[i].sam_tok  = -1;
        tbl.table[i].delta    = 0.0f;
    }
}

DS41_P25B_HD void soft_prior_push_ctx_tok(
    int32_t* ctx,
    int32_t& ctx_len,
    int32_t tok
) noexcept {
    if (ctx_len < kSoftPriorCtxLen) {
        ctx[ctx_len++] = tok;
    } else {
        for (int32_t i = 0; i + 1 < kSoftPriorCtxLen; ++i) {
            ctx[i] = ctx[i + 1];
        }
        ctx[kSoftPriorCtxLen - 1] = tok;
    }
}

inline bool soft_prior_table_insert(
    DeviceSamSoftPriorTable& tbl,
    uint64_t key_hash,
    int32_t sam_tok,
    float delta
) noexcept {
    if (key_hash == 0ULL || sam_tok < 0 || !p25b_isfinite_f32(delta) || !(delta > 0.0f)) return false;
    const float d_safe = p25b_clamp_f32(delta, 0.0f, kSoftPriorHardCap);
    const uint32_t start = static_cast<uint32_t>(key_hash) & static_cast<uint32_t>(kSoftPriorTableMask);
    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint32_t idx = (start + p) & static_cast<uint32_t>(kSoftPriorTableMask);
        auto& e = tbl.table[idx];
        if (e.key_hash == 0ULL || e.key_hash == key_hash) {
            e.key_hash = key_hash;
            e.sam_tok  = sam_tok;
            e.delta    = d_safe;
            return true;
        }
    }
    // Evict start slot (most recent occurrence in request history wins)
    tbl.table[start].key_hash = key_hash;
    tbl.table[start].sam_tok  = sam_tok;
    tbl.table[start].delta    = d_safe;
    return true;
}

// Host+device bit-identical causal lookup at depth `depth_j` given ONLY prefix `ctx[0..ctx_len-1]`.
// Returns true iff a valid `(out_tok >= 0, out_delta > 0)` boost was found.
DS41_P25B_HD bool lookup_sam_soft_prior(
    const DeviceSamSoftPriorTable& tbl,
    const int32_t* ctx,
    int32_t ctx_len,
    int32_t depth_j,
    int32_t& out_tok,
    float& out_delta
) noexcept {
    out_tok   = -1;
    out_delta = 0.0f;
    if (tbl.active == 0u) return false;

    int32_t best_tok = -1;
    float   best_del = 0.0f;

    // 1. Longest-match 5 -> 4 -> 3 -> 2 in strictly per-request committed history table
    if (ctx && ctx_len >= kSoftPriorMinOrder) {
        const int32_t max_ord = (static_cast<int32_t>(tbl.max_order) < kSoftPriorCtxLen)
            ? static_cast<int32_t>(tbl.max_order) : kSoftPriorCtxLen;
        for (int32_t ord = max_ord; ord >= kSoftPriorMinOrder; --ord) {
            if (ctx_len < ord) continue;
            const uint64_t kh = soft_prior_ngram_hash(ctx, ctx_len, ord);
            const uint32_t start = static_cast<uint32_t>(kh) & static_cast<uint32_t>(kSoftPriorTableMask);
            for (uint32_t p = 0u; p < 8u; ++p) {
                const uint32_t idx = (start + p) & static_cast<uint32_t>(kSoftPriorTableMask);
                const auto& e = tbl.table[idx];
                if (e.key_hash == 0ULL) break;
                if (e.key_hash == kh && e.sam_tok >= 0 && e.delta > 0.0f) {
                    best_tok = e.sam_tok;
                    best_del = e.delta;
                    break;
                }
            }
            if (best_tok >= 0) break;
        }
    }

    // 2. Depth-0 pre-queried TAGE/RAS hint (takes stronger boost if available)
    if (depth_j == 0 && tbl.tage_tok0 >= 0 && tbl.tage_delta0 > best_del) {
        best_tok = tbl.tage_tok0;
        best_del = tbl.tage_delta0;
    }

    // 3. Causal pre-queried TAGE/RAS chain if actual drafted prev_tok matches expected_prev
    if (depth_j >= 0 && depth_j < bverify::kBvMaxK && ctx && ctx_len >= 1) {
        const int32_t prev_tok = ctx[ctx_len - 1];
        if (tbl.chain_tok[depth_j] >= 0 &&
            tbl.chain_expected_prev[depth_j] == prev_tok &&
            tbl.chain_delta[depth_j] > best_del) {
            best_tok = tbl.chain_tok[depth_j];
            best_del = tbl.chain_delta[depth_j];
        }
    }

    if (best_tok >= 0 && best_del > 0.0f) {
        out_tok   = best_tok;
        out_delta = p25b_clamp_f32(best_del, 0.0f, kSoftPriorHardCap);
        return true;
    }
    return false;
}

// Build strictly per-request `DeviceSamSoftPriorTable` on CPU from committed history + `last_token`.
// Zero cross-request state -> BINV = 1 bit-exact!
inline void build_sam_soft_prior_table_from_history(
    DeviceSamSoftPriorTable& tbl,
    const int32_t* hist,
    size_t hist_len,
    int32_t last_token,
    const SamSoftPriorConfig& cfg = SamSoftPriorConfig{},
    int32_t tage_tok0 = -1,
    int32_t tage_len0 = 0,
    float tage_conf0 = 0.0f
) noexcept {
    soft_prior_table_clear(tbl);
    if (!cfg.enabled) return;

    // Populate init_ctx with last (kSoftPriorCtxLen - 1) committed tokens + last_token
    const size_t take_hist = (hist && hist_len > 0u)
        ? std::min<size_t>(hist_len, static_cast<size_t>(kSoftPriorCtxLen - 1))
        : 0u;
    for (size_t i = 0; i < take_hist; ++i) {
        tbl.init_ctx[tbl.init_ctx_len++] = hist[hist_len - take_hist + i];
    }
    if (last_token >= 0) {
        soft_prior_push_ctx_tok(tbl.init_ctx, tbl.init_ctx_len, last_token);
    }

    bool any_inserted = false;

    // Depth-0 TAGE/RAS hint (strictly per-request!)
    if (tage_tok0 >= 0) {
        const float d0 = compute_tage_soft_prior_delta(tage_len0, tage_conf0, cfg);
        if (d0 > 0.0f) {
            tbl.tage_tok0   = tage_tok0;
            tbl.tage_delta0 = d0;
            any_inserted    = true;
        }
    }

    // Populate causal 2..5-gram transitions from recent committed history window
    if (hist && hist_len >= static_cast<size_t>(kSoftPriorMinOrder)) {
        const size_t scan_start = (hist_len > cfg.max_scan) ? (hist_len - cfg.max_scan) : 0u;
        const size_t scan_n = hist_len - scan_start;
        // Stack buffer for common <= 513 window (zero heap alloc on hot path!)
        int32_t stack_buf[516];
        std::vector<int32_t> heap_buf;
        int32_t* buf = stack_buf;
        const size_t total_n = scan_n + ((last_token >= 0) ? 1u : 0u);
        if (total_n > 516u) {
            heap_buf.resize(total_n);
            buf = heap_buf.data();
        }
        for (size_t i = 0; i < scan_n; ++i) buf[i] = hist[scan_start + i];
        if (last_token >= 0) buf[scan_n] = last_token;

        const float d2 = compute_sam_soft_prior_delta(2, cfg);
        const float d3 = compute_sam_soft_prior_delta(3, cfg);
        const float d4 = compute_sam_soft_prior_delta(4, cfg);
        const float d5 = compute_sam_soft_prior_delta(5, cfg);

        for (size_t pos = static_cast<size_t>(kSoftPriorMinOrder); pos < total_n; ++pos) {
            const int32_t next_tok = buf[pos];
            if (next_tok < 0) continue;
            if (d2 > 0.0f && pos >= 2u) {
                any_inserted |= soft_prior_table_insert(
                    tbl, soft_prior_ngram_hash(buf + pos - 2u, 2, 2), next_tok, d2);
            }
            if (d3 > 0.0f && pos >= 3u) {
                any_inserted |= soft_prior_table_insert(
                    tbl, soft_prior_ngram_hash(buf + pos - 3u, 3, 3), next_tok, d3);
            }
            if (d4 > 0.0f && pos >= 4u) {
                any_inserted |= soft_prior_table_insert(
                    tbl, soft_prior_ngram_hash(buf + pos - 4u, 4, 4), next_tok, d4);
            }
            if (d5 > 0.0f && pos >= 5u) {
                any_inserted |= soft_prior_table_insert(
                    tbl, soft_prior_ngram_hash(buf + pos - 5u, 5, 5), next_tok, d5);
            }
        }
    }

    tbl.active = any_inserted ? 1u : 0u;
}

// Reference CPU in-place application of continuous SAM soft-prior onto proposal logits.
// Preserves -inf masks and strictly caps boost <= kSoftPriorHardCap.
inline bool apply_sam_soft_prior_logits_cpu(
    float* proposal_logits,
    int32_t V,
    int32_t t_sam,
    float delta
) noexcept {
    if (!proposal_logits || V <= 0 || t_sam < 0 || t_sam >= V) return false;
    if (!p25b_isfinite_f32(delta) || !(delta > 0.0f)) return false;
    if (!p25b_isfinite_f32(proposal_logits[t_sam])) return false;
    proposal_logits[t_sam] += p25b_clamp_f32(delta, 0.0f, kSoftPriorHardCap);
    return true;
}

// ============================================================================
// Feature 3: Smart `<think>` Guard for Dead HFD-1214 Fast-Weights
//   Env: `DS41_HFD_THINK_GUARD=1` (default ON)
//
// Strictly per-request inside `RequestSpecState` (zero global state -> BINV=1!).
// Measures empirical HFD utility per decode step and automatically bypasses
// dead/unupdated or noisy HFD fast-weights (saving 2*K GPU kernel launches and
// ~2.3*K MB/step of L2/DRAM traffic during `<think>` decode!), while keeping
// HFD active whenever it genuinely lifts acceptance.
// ============================================================================

struct HfdThinkGuardConfig {
    bool     enabled                 = true;  // DS41_HFD_THINK_GUARD (default 1)
    uint32_t warmup_steps_unupdated  = 3u;    // fast bypass if F_s never updated (Shared-Gumbel!)
    uint32_t warmup_steps_updated    = 8u;    // allow warmup when BV distillation updates F_s
    float    min_hit_rate_normal     = 0.14f; // minimum prompt/HFD token hit rate outside <think>
    float    min_hit_rate_think      = 0.24f; // stricter hit-rate bar during <think> phase
    float    neg_gain_margin         = 0.02f; // bypass if bypass_acc > active_acc + margin
    uint32_t probe_interval          = 32u;   // periodic re-probe cadence when bypassed (0=never)
    uint32_t probe_duration          = 2u;    // steps per re-probe
    float    ema_alpha               = 0.20f; // online hit-rate & acceptance EMA smoothing

    static HfdThinkGuardConfig from_env() noexcept {
        HfdThinkGuardConfig c{};
        c.enabled                = parse_env_bool("DS41_HFD_THINK_GUARD", true);
        c.warmup_steps_unupdated = parse_env_u32("DS41_HFD_GUARD_WARMUP_UNUPD", c.warmup_steps_unupdated, 0u, 64u);
        c.warmup_steps_updated   = parse_env_u32("DS41_HFD_GUARD_WARMUP_UPD", c.warmup_steps_updated, 1u, 128u);
        c.min_hit_rate_normal    = parse_env_float("DS41_HFD_GUARD_MIN_HIT", c.min_hit_rate_normal, 0.0f, 1.0f);
        c.min_hit_rate_think     = parse_env_float("DS41_HFD_GUARD_THINK_MIN_HIT", c.min_hit_rate_think, 0.0f, 1.0f);
        c.probe_interval         = parse_env_u32("DS41_HFD_GUARD_PROBE_INT", c.probe_interval, 0u, 1024u);
        return c;
    }
};

struct HfdThinkGuard {
    static constexpr int32_t kBloomWords = 16; // 1024-bit per-request prompt token Bloom filter (128 B)

    HfdThinkGuardConfig cfg{};
    uint64_t prompt_bloom[kBloomWords]{};
    uint32_t prompt_primed_tokens = 0u;

    uint32_t steps_total        = 0u;
    uint32_t steps_hfd_active   = 0u;
    uint32_t steps_hfd_bypassed = 0u;
    uint32_t hfd_update_count   = 0u;
    uint32_t probe_countdown    = 0u;
    uint32_t probe_remaining    = 0u;

    bool     in_think_phase     = false;
    bool     bypassed           = false;
    bool     frozen_allow_hfd   = true;
    bool     step_frozen        = false;

    float    ema_hit_rate       = 0.50f;
    float    ema_acc_active     = 0.50f;
    float    ema_acc_bypass     = 0.50f;
    uint64_t saved_launches     = 0u;
    uint64_t saved_bytes        = 0u;

    HfdThinkGuard() noexcept { reset(HfdThinkGuardConfig{}); }

    void reset(const HfdThinkGuardConfig& new_cfg = HfdThinkGuardConfig{}) noexcept {
        cfg = new_cfg;
        for (int32_t i = 0; i < kBloomWords; ++i) prompt_bloom[i] = 0ULL;
        prompt_primed_tokens = 0u;
        steps_total          = 0u;
        steps_hfd_active     = 0u;
        steps_hfd_bypassed   = 0u;
        hfd_update_count     = 0u;
        probe_countdown      = 0u;
        probe_remaining      = 0u;
        in_think_phase       = false;
        bypassed             = false;
        frozen_allow_hfd     = true;
        step_frozen          = false;
        ema_hit_rate         = 0.50f;
        ema_acc_active       = 0.50f;
        ema_acc_bypass       = 0.50f;
        saved_launches       = 0u;
        saved_bytes          = 0u;
    }

    // Record prompt tokens that primed HFD `b_s` (strictly per-request, O(N) bit sets).
    void prime_prompt_tokens(const int32_t* prompt_tokens, int32_t num_tokens) noexcept {
        if (!prompt_tokens || num_tokens <= 0) return;
        for (int32_t i = 0; i < num_tokens; ++i) {
            if (prompt_tokens[i] < 0) continue;
            const uint64_t h1 = p25b_splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(prompt_tokens[i])) ^ 0x48464431ULL);
            const uint64_t h2 = p25b_splitmix64(h1 ^ 0x48464432ULL);
            const uint32_t b1 = static_cast<uint32_t>(h1 & 1023u);
            const uint32_t b2 = static_cast<uint32_t>(h2 & 1023u);
            prompt_bloom[b1 >> 6] |= (1ULL << (b1 & 63u));
            prompt_bloom[b2 >> 6] |= (1ULL << (b2 & 63u));
            ++prompt_primed_tokens;
        }
    }

    bool bloom_contains(int32_t tok) const noexcept {
        if (tok < 0 || prompt_primed_tokens == 0u) return false;
        const uint64_t h1 = p25b_splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok)) ^ 0x48464431ULL);
        const uint64_t h2 = p25b_splitmix64(h1 ^ 0x48464432ULL);
        const uint32_t b1 = static_cast<uint32_t>(h1 & 1023u);
        const uint32_t b2 = static_cast<uint32_t>(h2 & 1023u);
        return ((prompt_bloom[b1 >> 6] & (1ULL << (b1 & 63u))) != 0ULL) &&
               ((prompt_bloom[b2 >> 6] & (1ULL << (b2 & 63u))) != 0ULL);
    }

    void set_think_phase(bool in_think) noexcept {
        if (in_think_phase && !in_think && bypassed) {
            // Exited `<think>`: schedule an immediate probe on the answer/code phase!
            probe_countdown = 0u;
            probe_remaining = std::max<uint32_t>(1u, cfg.probe_duration);
        }
        in_think_phase = in_think;
    }

    // Freeze decision at draft start (strictly causal: immutable during step t!).
    // Returns true iff HFD recall (and BV update if applicable) should run for this request on step t.
    bool freeze_for_step(bool hfd_can_update_this_step) noexcept {
        step_frozen = true;
        if (!cfg.enabled) {
            frozen_allow_hfd = true;
            return true;
        }
        if (!bypassed) {
            frozen_allow_hfd = true;
            return true;
        }
        // Bypassed: allow periodic re-probe (only when updatable or exited <think>!)
        if (probe_remaining > 0u) {
            frozen_allow_hfd = true;
            return true;
        }
        if (cfg.probe_interval > 0u && hfd_can_update_this_step && probe_countdown == 0u) {
            probe_remaining  = std::max<uint32_t>(1u, cfg.probe_duration);
            frozen_allow_hfd = true;
            return true;
        }
        frozen_allow_hfd = false;
        return false;
    }

    bool allow_hfd_this_step() const noexcept {
        return cfg.enabled ? (step_frozen ? frozen_allow_hfd : !bypassed) : true;
    }

    // Strictly post-verify update from THIS request's committed tokens and acceptance outcome!
    // `hfd_updated_this_step`: true iff BlockVerify actually updated `F_s`/`b_s` this step.
    // `hfd_hit_override`: optional explicit hit rate in [0, 1] (pass < 0 to infer from prompt Bloom / acceptance).
    void observe_step(
        int32_t k_drafted,
        int32_t accepted_drafts,
        const int32_t* emitted_tokens,
        int32_t num_emitted,
        bool hfd_updated_this_step,
        int32_t v_local = 32320,
        int32_t hfd_rank = 32,
        float hfd_hit_override = -1.0f
    ) noexcept {
        const bool was_active = step_frozen ? frozen_allow_hfd : !bypassed;
        step_frozen = false;
        ++steps_total;
        if (hfd_updated_this_step) ++hfd_update_count;

        // 1. Empirical step acceptance rate
        const float step_acc = (k_drafted > 0)
            ? p25b_clamp_f32(static_cast<float>(accepted_drafts) / static_cast<float>(k_drafted), 0.0f, 1.0f)
            : 0.0f;

        // 2. Empirical HFD hit rate on committed tokens (explicit override or prompt Bloom + acceptance proxy)
        float step_hit = 0.0f;
        if (p25b_isfinite_f32(hfd_hit_override) && hfd_hit_override >= 0.0f) {
            step_hit = p25b_clamp_f32(hfd_hit_override, 0.0f, 1.0f);
        } else if (emitted_tokens && num_emitted > 0 && prompt_primed_tokens > 0u) {
            int32_t hits = 0;
            for (int32_t i = 0; i < num_emitted; ++i) {
                if (bloom_contains(emitted_tokens[i])) ++hits;
            }
            const float bloom_rate = static_cast<float>(hits) / static_cast<float>(num_emitted);
            // If HFD F_s is actively updated via BlockVerify, credit associative learning via acceptance too
            step_hit = (hfd_update_count > 0u)
                ? std::max(bloom_rate, 0.5f * bloom_rate + 0.5f * step_acc)
                : bloom_rate;
        } else {
            step_hit = (hfd_update_count > 0u) ? step_acc : 0.0f;
        }

        const float a = p25b_clamp_f32(cfg.ema_alpha, 0.02f, 0.80f);
        ema_hit_rate = (steps_total == 1u) ? step_hit : ((1.0f - a) * ema_hit_rate + a * step_hit);

        if (was_active) {
            ++steps_hfd_active;
            ema_acc_active = (steps_hfd_active == 1u)
                ? step_acc
                : ((1.0f - a) * ema_acc_active + a * step_acc);
            if (probe_remaining > 0u) {
                --probe_remaining;
                if (probe_remaining == 0u) {
                    probe_countdown = cfg.probe_interval;
                }
            }
        } else {
            ++steps_hfd_bypassed;
            ema_acc_bypass = (steps_hfd_bypassed == 1u)
                ? step_acc
                : ((1.0f - a) * ema_acc_bypass + a * step_acc);
            if (probe_countdown > 0u) --probe_countdown;
            // Record exact saved GPU work: 2 kernel launches/depth + (F_s + b_s + logits_rw) bytes/depth!
            if (k_drafted > 0) {
                saved_launches += static_cast<uint64_t>(2 * k_drafted);
                const uint64_t bytes_per_depth =
                    static_cast<uint64_t>(std::max<int32_t>(0, v_local)) *
                    (static_cast<uint64_t>(std::max<int32_t>(1, hfd_rank) + 1) * sizeof(uint16_t) + 2u * sizeof(float));
                saved_bytes += static_cast<uint64_t>(k_drafted) * bytes_per_depth;
            }
        }

        if (!cfg.enabled) {
            bypassed = false;
            return;
        }

        // 3. Online gate decision (strictly causal: takes effect on step t + 1!)
        const uint32_t warmup = (hfd_update_count > 0u)
            ? cfg.warmup_steps_updated
            : cfg.warmup_steps_unupdated;
        if (steps_total < warmup) {
            bypassed = false;
            return;
        }

        const float hit_thresh = in_think_phase ? cfg.min_hit_rate_think : cfg.min_hit_rate_normal;
        const bool low_hit = (ema_hit_rate < hit_thresh);
        const bool neg_interference =
            (steps_hfd_active >= 4u && steps_hfd_bypassed >= 4u) &&
            (ema_acc_bypass > ema_acc_active + cfg.neg_gain_margin);
        const bool dead_unupdated_think =
            (hfd_update_count == 0u) && in_think_phase && (steps_total >= warmup);

        if (low_hit || neg_interference || dead_unupdated_think) {
            if (!bypassed) {
                bypassed        = true;
                probe_countdown = cfg.probe_interval;
                probe_remaining = 0u;
            }
        } else if (bypassed && was_active &&
                   ema_hit_rate >= hit_thresh + 0.05f &&
                   !(steps_hfd_bypassed >= 4u && ema_acc_bypass > ema_acc_active)) {
            // Probe confirmed HFD is genuinely helping again -> re-enable!
            bypassed        = false;
            probe_countdown = 0u;
            probe_remaining = 0u;
        }
    }

    uint64_t digest_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](const void* ptr, size_t n) noexcept {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
        };
        mix(prompt_bloom, sizeof(prompt_bloom));
        mix(&prompt_primed_tokens, sizeof(prompt_primed_tokens));
        mix(&steps_total, sizeof(steps_total));
        mix(&steps_hfd_active, sizeof(steps_hfd_active));
        mix(&steps_hfd_bypassed, sizeof(steps_hfd_bypassed));
        mix(&hfd_update_count, sizeof(hfd_update_count));
        mix(&probe_countdown, sizeof(probe_countdown));
        mix(&probe_remaining, sizeof(probe_remaining));
        const uint8_t flags = static_cast<uint8_t>(
            (in_think_phase ? 1u : 0u) | (bypassed ? 2u : 0u));
        mix(&flags, sizeof(flags));
        mix(&ema_hit_rate, sizeof(ema_hit_rate));
        mix(&ema_acc_active, sizeof(ema_acc_active));
        mix(&ema_acc_bypass, sizeof(ema_acc_bypass));
        return h;
    }
};

// ============================================================================
// Estimated Exact HFD-1214 Per-Step Overhead Helper (for Diagnostics & Tests)
// ============================================================================

struct HfdStepOverheadEstimate {
    int32_t  kernel_launches = 0;   // 2 * K (recall) + optional 1 (BV update)
    uint64_t recall_bytes    = 0u;  // K * V_local * ((rank + 1) * 2 + 8)
    uint64_t update_bytes    = 0u;  // V_local * ((rank + 1) * 4 + 2 * M * 4)
    double   est_gb10_ms     = 0.0; // at ~273 GB/s LPDDR5X or ~1.2 TB/s L2
};

inline HfdStepOverheadEstimate estimate_hfd_step_overhead(
    int32_t K,
    int32_t V_local = 32320,
    int32_t rank = 32,
    bool include_bv_update = false,
    double eff_bw_gb_s = 600.0 // L2-warm GB10 effective bandwidth
) noexcept {
    HfdStepOverheadEstimate est{};
    if (K <= 0 || V_local <= 0 || rank <= 0) return est;
    est.kernel_launches = 2 * K + (include_bv_update ? 1 : 0);
    const uint64_t f_b_bytes = static_cast<uint64_t>(V_local) * static_cast<uint64_t>(rank + 1) * 2u;
    const uint64_t logit_rw  = static_cast<uint64_t>(V_local) * 8u; // read + write FP32
    est.recall_bytes = static_cast<uint64_t>(K) * (f_b_bytes + logit_rw);
    if (include_bv_update) {
        est.update_bytes = 2u * f_b_bytes + static_cast<uint64_t>(K) * logit_rw;
    }
    const double total_gb = static_cast<double>(est.recall_bytes + est.update_bytes) / 1e9;
    const double launch_ms = static_cast<double>(est.kernel_launches) * 0.005; // ~5 us/launch
    const double bw_ms = (eff_bw_gb_s > 0.0) ? ((total_gb / eff_bw_gb_s) * 1000.0) : 0.0;
    est.est_gb10_ms = launch_ms + bw_ms;
    return est;
}

} // namespace p25b
} // namespace ds41
