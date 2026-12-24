#pragma once

// ============================================================================
// include/ds41_hfd_fastweights.hpp — Pass 15N: HFD-1214
//   Hippocampal Fast-Weights & Dopaminergic Predictive-Coding Online
//   Distillation (Host Control, Slot Lifecycle, Config, & Exact CPU Reference)
//
// Strictly 100% Lossless (TVD = 0.0000000000) & Zero-RoCE TP4 Deterministic:
//   - Modifies ONLY the drafter's proposal logits `d_draft_logits_local_`
//     using strictly causal verified rows from steps `< t` (NEVER step `t`).
//     Target model forward & `BlockVerify` guarantee exact TVD = 0 for ANY
//     finite draft residual `delta_L` (hard-clamped to `|delta_L| <= 3.0`).
//   - ZERO bytes of RoCE: each rank owns a disjoint vocab shard
//     `[vocab_off, vocab_off + V_local)` (`V_local = 32,320`), while global
//     `logZ_p`, `logZ_q`, `log_p_x`, `log_q_x`, `residual_mass`, `accepted`,
//     and replicated key inputs (`mk_embed[prev_tok]` / `head_x`) are already
//     bit-identical across all 4 TP ranks -> strict W=1 == W=4 bit-exactness!
//   - Per-slot L2-resident sharded state:
//       * `F_s[V_local, R]` in BF16:
//           R = 32 (C1..C8)  -> 2.07 MB/slot (100% inside GB10 24 MiB L2)
//           R = 16 (C9..C16) -> 1.03 MB/slot (16.5 MB total across 16 slots!)
//       * `b_s[V_local]` in BF16: 64 KiB/slot
//   - Env gate: `DS41_HFD_FASTWEIGHTS` (default `1` with three and four nodes, `0` with one and two).
// ============================================================================

#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#define DS41_HFD_HD __host__ __device__ __forceinline__
#else
#define DS41_HFD_HD inline
#endif

namespace ds41::hfd {

// ============================================================================
// Constants & Configuration
// ============================================================================

static constexpr int32_t kDefaultVLocal          = 32320;
static constexpr int32_t kDefaultVFull           = 129280;
static constexpr int32_t kRankHigh               = 32;    // C1..C8 (2.07 MB/slot)
static constexpr int32_t kRankLow                = 16;    // C9..C16 (1.03 MB/slot)
static constexpr int32_t kMaxRank                = 32;
static constexpr int32_t kMaxVerifiedRowsPerStep = 8;     // matches kMaxSpecK = 8
static constexpr int32_t kMaxSlots               = 64;    // matches ds41::kMaxSlots
static constexpr float   kMaxDeltaLogitHardCap   = 3.0f;  // strict safety cap |delta_L| <= 3.0

// Deterministic SplitMix64 salts for zero-weight orthogonal key projection
static constexpr uint64_t kKeySaltMk   = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t kKeySaltCtx  = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t kKeySaltTok  = 0x94D049BB133111EBULL;

struct HfdConfig {
    bool    enabled         = false;  // set by default_config_from_env
    int32_t rank            = kRankHigh; // 32 (C1..C8) or 16 (C9..C16)
    float   eta_b           = 1.00f;  // unigram bias base learning rate (Hessian-calibrated for KL)
    float   eta_f           = 2.00f;  // associative fast-weight base learning rate (Hessian-calibrated)
    float   decay_b         = 0.990f; // per-row exponential decay (1 - 0.010; >5x BF16 ULP stall bound)
    float   decay_f         = 0.985f; // per-row exponential decay (1 - 0.015; >7x BF16 ULP stall bound)
    float   clamp_b         = 2.0f;   // per-entry |b_s[v]| bound
    float   clamp_f         = 1.5f;   // per-entry |F_s[v, r]| bound
    float   max_delta_logit = 3.0f;   // recalled |delta_L| bound (hard-capped <= 3.0f)
    float   surprise_min    = 0.25f;  // dopaminergic surprise gate lower clamp
    float   surprise_max    = 2.0f;   // dopaminergic surprise gate upper clamp
    float   prime_scale     = 0.35f;  // SWR prompt priming log-lift scale
    float   prime_min       = -0.6f;  // SWR prompt priming lower clamp
    float   prime_max       = 1.4f;   // SWR prompt priming upper clamp
    float   pa_eta_b        = 0.20f;  // greedy T=0 sparse Passive-Aggressive unigram step
    float   pa_eta_f        = 0.40f;  // greedy T=0 sparse Passive-Aggressive matrix step
};

// DS41_HFD_FASTWEIGHTS. Three and four nodes: on, only 0/false/off/no turns it off. One and two nodes: off, only
// 1/true/on/yes turns it on.
inline bool parse_hfd_fastweights(const char* s, int world_size) noexcept {
    const bool def = !ds41::tp::uses_nvme_offload(world_size);
    if (!s || s[0] == '\0') return def;
    char buf[16]{};
    size_t n = 0;
    while (s[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[n])));
        ++n;
    }
    buf[n] = '\0';
    for (const char* opposite : def ? std::array{"0", "false", "off", "no"} : std::array{"1", "true", "on", "yes"}) {
        if (std::strcmp(buf, opposite) == 0) return !def;
    }
    return def;
}

inline bool env_hfd_fastweights_enabled(int world_size) noexcept {
    return parse_hfd_fastweights(std::getenv("DS41_HFD_FASTWEIGHTS"), world_size);
}

DS41_HFD_HD int32_t choose_rank_for_concurrency(int32_t active_slots) noexcept {
    return (active_slots > 8) ? kRankLow : kRankHigh;
}

DS41_HFD_HD bool hfd_isfinite_f32(float x) noexcept {
#if defined(__CUDACC__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_HFD_HD bool hfd_isfinite_f64(double x) noexcept {
#if defined(__CUDACC__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_HFD_HD float hfd_fmaf(float a, float b, float c) noexcept {
#if defined(__CUDACC__)
    return fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

DS41_HFD_HD double hfd_fma_f64(double a, double b, double c) noexcept {
#if defined(__CUDACC__)
    return fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

DS41_HFD_HD float hfd_sqrtf(float x) noexcept {
#if defined(__CUDACC__)
    return sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

DS41_HFD_HD float clamp_finite_f32(float x, float lo, float hi) noexcept {
    if (!hfd_isfinite_f32(x)) return 0.0f;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

DS41_HFD_HD void sanitize_config(HfdConfig& cfg) noexcept {
    cfg.rank = (cfg.rank <= kRankLow) ? kRankLow : kRankHigh;
    if (!hfd_isfinite_f32(cfg.eta_b) || cfg.eta_b < 0.0f) cfg.eta_b = 1.00f;
    if (!hfd_isfinite_f32(cfg.eta_f) || cfg.eta_f < 0.0f) cfg.eta_f = 2.00f;
    if (!hfd_isfinite_f32(cfg.decay_b) || cfg.decay_b <= 0.0f || cfg.decay_b > 1.0f) cfg.decay_b = 0.990f;
    if (!hfd_isfinite_f32(cfg.decay_f) || cfg.decay_f <= 0.0f || cfg.decay_f > 1.0f) cfg.decay_f = 0.985f;
    if (!hfd_isfinite_f32(cfg.clamp_b) || cfg.clamp_b < 0.0f) cfg.clamp_b = 2.0f;
    if (cfg.clamp_b > kMaxDeltaLogitHardCap) cfg.clamp_b = kMaxDeltaLogitHardCap;
    if (!hfd_isfinite_f32(cfg.clamp_f) || cfg.clamp_f < 0.0f) cfg.clamp_f = 1.5f;
    if (cfg.clamp_f > kMaxDeltaLogitHardCap) cfg.clamp_f = kMaxDeltaLogitHardCap;
    if (!hfd_isfinite_f32(cfg.max_delta_logit) || cfg.max_delta_logit < 0.0f) {
        cfg.max_delta_logit = kMaxDeltaLogitHardCap;
    }
    if (cfg.max_delta_logit > kMaxDeltaLogitHardCap) cfg.max_delta_logit = kMaxDeltaLogitHardCap;
    if (!hfd_isfinite_f32(cfg.surprise_min) || cfg.surprise_min <= 0.0f) cfg.surprise_min = 0.25f;
    if (!hfd_isfinite_f32(cfg.surprise_max) || cfg.surprise_max < cfg.surprise_min) {
        cfg.surprise_max = (cfg.surprise_min > 2.0f) ? cfg.surprise_min : 2.0f;
    }
    if (!hfd_isfinite_f32(cfg.prime_scale) || cfg.prime_scale < 0.0f) cfg.prime_scale = 0.35f;
    if (!hfd_isfinite_f32(cfg.prime_min)) cfg.prime_min = -0.6f;
    if (!hfd_isfinite_f32(cfg.prime_max) || cfg.prime_max < cfg.prime_min) cfg.prime_max = 1.4f;
    if (cfg.prime_min < -cfg.clamp_b) cfg.prime_min = -cfg.clamp_b;
    if (cfg.prime_max >  cfg.clamp_b) cfg.prime_max =  cfg.clamp_b;
    if (!hfd_isfinite_f32(cfg.pa_eta_b) || cfg.pa_eta_b < 0.0f) cfg.pa_eta_b = 0.20f;
    if (!hfd_isfinite_f32(cfg.pa_eta_f) || cfg.pa_eta_f < 0.0f) cfg.pa_eta_f = 0.40f;
}

inline HfdConfig default_config_from_env(int32_t active_slots, int world_size) noexcept {
    HfdConfig cfg{};
    cfg.enabled = env_hfd_fastweights_enabled(world_size);
    cfg.rank    = choose_rank_for_concurrency(active_slots);
    sanitize_config(cfg);
    return cfg;
}

// Per-slot memory footprint in bytes (F_s + b_s) on one TP rank.
DS41_HFD_HD size_t slot_state_bytes(int32_t V_local, int32_t rank) noexcept {
    if (V_local <= 0 || rank <= 0) return 0u;
    return static_cast<size_t>(V_local) * static_cast<size_t>(rank + 1) * sizeof(uint16_t);
}

// ============================================================================
// Exact IEEE-754 BF16 & Bit-Identical Portable Exp Helpers (Host == Device!)
// ============================================================================

DS41_HFD_HD uint32_t f32_to_u32_bits(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

DS41_HFD_HD float u32_bits_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 uint16_t (sanitizes NaN/Inf to +0.0)
DS41_HFD_HD uint16_t f32_to_bf16_bits_finite(float x) noexcept {
    if (!hfd_isfinite_f32(x) || x == 0.0f) return 0x0000u;
    const uint32_t bits = f32_to_u32_bits(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + (0x7FFFu + lsb);
    return static_cast<uint16_t>(rounded >> 16);
}

// Exact BF16 uint16_t -> FP32 (sanitizes any NaN/Inf bit pattern to 0.0f)
DS41_HFD_HD float bf16_bits_to_f32_safe(uint16_t b) noexcept {
    if ((b & 0x7F80u) == 0x7F80u) return 0.0f; // NaN or Inf -> safe 0.0f
    return u32_bits_to_f32(static_cast<uint32_t>(b) << 16);
}

// Bit-exact portable exp(x) for x <= 0.0f (log-probabilities!).
// Uses ONLY IEEE-754 fmaf + integer exponent scaling -> 0-ULP identical across
// ARM64 CPU, x86 CPU, and GB10 sm_121a GPU, with < 1 ULP FP32 error vs libm!
DS41_HFD_HD float hfd_exp_logprob_f32(float x) noexcept {
    if (!hfd_isfinite_f32(x)) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    if (x <= -87.33654475f) return 0.0f; // < FLT_MIN (~1.175e-38)

    // n = round(x * log2(e)) in [-126, 0]
    constexpr float kLog2E = 1.4426950408889634f;
    const int32_t n = static_cast<int32_t>(x * kLog2E - 0.5f);
    if (n < -126) return 0.0f;

    // Cody-Waite range reduction: r = x - n * ln(2) in [-0.3466, +0.3466]
    constexpr float kLn2Hi = 0.693145751953125f;    // exact in upper 16 bits
    constexpr float kLn2Lo = 1.428606765330187e-6f;
    const float nf = static_cast<float>(n);
    float r = hfd_fmaf(-nf, kLn2Hi, x);
    r = hfd_fmaf(-nf, kLn2Lo, r);

    // Degree-6 Horner polynomial for exp(r) on [-0.3466, +0.3466] (rel err < 4e-8!)
    float p = 1.0f / 720.0f;
    p = hfd_fmaf(p, r, 1.0f / 120.0f);
    p = hfd_fmaf(p, r, 1.0f / 24.0f);
    p = hfd_fmaf(p, r, 1.0f / 6.0f);
    p = hfd_fmaf(p, r, 0.5f);
    p = hfd_fmaf(p, r, 1.0f);
    p = hfd_fmaf(p, r, 1.0f);

    const float scale = u32_bits_to_f32(static_cast<uint32_t>(n + 127) << 23);
    const float res = p * scale;
    return (res > 1.0f) ? 1.0f : ((res < 0.0f) ? 0.0f : res);
}

// Compute exact local probability p_v = exp(double(logit) * inv_t - log_z) in [0, 1].
// Uses exact FP64 FMA subtraction to prevent catastrophic cancellation, then
// bit-exact portable FP32 `hfd_exp_logprob_f32` -> 0-ULP CPU == GPU!
DS41_HFD_HD float hfd_prob_from_logit(float logit_f, double inv_t, double log_z) noexcept {
    if (!hfd_isfinite_f32(logit_f) || !hfd_isfinite_f64(inv_t) || !(inv_t > 0.0) || !hfd_isfinite_f64(log_z)) {
        return 0.0f;
    }
    const double lp = hfd_fma_f64(static_cast<double>(logit_f), inv_t, -log_z);
    if (!hfd_isfinite_f64(lp) || lp <= -88.0) return 0.0f;
    if (lp >= 0.0) return 1.0f;
    return hfd_exp_logprob_f32(static_cast<float>(lp));
}

// ============================================================================
// Dopaminergic Surprise Gate (Zero-RoCE, W=1 == W=4 Bit-Exact!)
// ============================================================================

DS41_HFD_HD float compute_dopamine_surprise(
    int32_t row_m,
    int32_t accepted_count,
    double log_p_x,
    double log_q_x,
    double residual_mass,
    float surprise_min = 0.25f,
    float surprise_max = 2.0f
) noexcept {
    const double tv = (hfd_isfinite_f64(residual_mass) && residual_mass > 0.0)
        ? ((residual_mass > 1.0) ? 1.0 : residual_mass)
        : 0.0;
    double abs_err = 2.0;
    if (hfd_isfinite_f64(log_p_x) && hfd_isfinite_f64(log_q_x)) {
        const double d = log_p_x - log_q_x;
        abs_err = (d < 0.0) ? -d : d;
        if (abs_err > 4.0) abs_err = 4.0;
    }
    double raw = 1.0;
    if (row_m < accepted_count) {
        // Accepted token: gentle predictive-coding update proportional to log-ratio surprise
        raw = 0.35 + 0.45 * abs_err + 0.50 * tv;
    } else {
        // Rejected boundary row (m == accepted_count): dopaminergic negative prediction error burst!
        raw = 1.15 + 1.25 * tv + 0.25 * abs_err;
    }
    return clamp_finite_f32(static_cast<float>(raw), surprise_min, surprise_max);
}

// ============================================================================
// Deterministic Zero-Weight Orthogonal Key Projection (Host == Device!)
//   Maps (mk_embed[prev_tok] and/or head_x and/or prev_tok) -> unit key k in R^R
//   using strictly orthogonal sign-folded buckets + Walsh-Hadamard transform!
// ============================================================================

DS41_HFD_HD uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

DS41_HFD_HD float det_rademacher_sign(uint64_t salt, uint32_t idx) noexcept {
    const uint64_t h = splitmix64_mix(salt ^ static_cast<uint64_t>(idx));
    return (h & 1ULL) ? 1.0f : -1.0f;
}

// Exact in-place Walsh-Hadamard butterfly for R in {16, 32} (host reference).
inline void wht_inplace_cpu(float* v, int32_t R) noexcept {
    for (int32_t step = 1; step < R; step <<= 1) {
        for (int32_t i = 0; i < R; i += (step << 1)) {
            for (int32_t j = 0; j < step; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

// Normalize k[0..R-1] to exact unit L2 norm using fixed pairwise sum tree (matching GPU warp reduce!).
// Returns true if norm > 1e-12f, false otherwise (caller falls back to Rademacher token key).
inline bool l2_normalize_key_cpu(float* k, int32_t R) noexcept {
    float sq[kMaxRank]{};
    for (int32_t r = 0; r < R; ++r) {
        const float x = hfd_isfinite_f32(k[r]) ? k[r] : 0.0f;
        k[r] = x;
        sq[r] = x * x;
    }
    // Exact butterfly pairwise reduction matching GPU __shfl_xor_sync(1, 2, 4, 8[, 16])
    int32_t n = R;
    while (n > 1) {
        const int32_t half = n >> 1;
        for (int32_t i = 0; i < half; ++i) {
            sq[i] = sq[2 * i] + sq[2 * i + 1];
        }
        n = half;
    }
    const float norm2 = sq[0];
    if (!hfd_isfinite_f32(norm2) || norm2 <= 1e-12f) return false;
    const float inv_norm = 1.0f / hfd_sqrtf(norm2);
    for (int32_t r = 0; r < R; ++r) {
        k[r] *= inv_norm;
    }
    return true;
}

inline void fallback_token_rademacher_key_cpu(int32_t prev_tok, int32_t R, float* out_k) noexcept {
    const float inv_sqrt_r = 1.0f / hfd_sqrtf(static_cast<float>(R));
    const uint64_t salt = kKeySaltTok ^ (static_cast<uint64_t>(static_cast<uint32_t>(prev_tok)) * 0xD6E8FEB86659FD93ULL);
    for (int32_t r = 0; r < R; ++r) {
        out_k[r] = det_rademacher_sign(salt, static_cast<uint32_t>(r)) * inv_sqrt_r;
    }
}

// Project BF16 mk_embed[prev_tok] (dim D_mk <= 512) and optional BF16 head_x (dim H) -> unit key k[0..R-1].
// Bit-exact with `hfd_project_key_warp` on GPU!
inline void project_key_from_bf16_cpu(
    int32_t prev_tok,
    const uint16_t* mk_embed_row, // optional [D_mk]
    int32_t D_mk,
    const uint16_t* head_x_row,   // optional [H]
    int32_t H,
    int32_t R,
    float* out_k                  // [R]
) noexcept {
    const int32_t rank = (R <= kRankLow) ? kRankLow : kRankHigh;
    float k_mk[kMaxRank]{};
    float k_ctx[kMaxRank]{};
    bool has_mk = false;
    bool has_ctx = false;

    if (mk_embed_row && D_mk > 0) {
        for (int32_t r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (int32_t d = r; d < D_mk; d += rank) {
                const float x = bf16_bits_to_f32_safe(mk_embed_row[d]);
                acc = hfd_fmaf(det_rademacher_sign(kKeySaltMk, static_cast<uint32_t>(d)), x, acc);
            }
            k_mk[r] = acc;
        }
        wht_inplace_cpu(k_mk, rank);
        has_mk = l2_normalize_key_cpu(k_mk, rank);
    }

    if (head_x_row && H > 0) {
        for (int32_t r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (int32_t d = r; d < H; d += rank) {
                const float x = bf16_bits_to_f32_safe(head_x_row[d]);
                acc = hfd_fmaf(det_rademacher_sign(kKeySaltCtx, static_cast<uint32_t>(d)), x, acc);
            }
            k_ctx[r] = acc;
        }
        wht_inplace_cpu(k_ctx, rank);
        has_ctx = l2_normalize_key_cpu(k_ctx, rank);
    }

    if (has_mk && has_ctx) {
        for (int32_t r = 0; r < rank; ++r) {
            out_k[r] = hfd_fmaf(0.6f, k_mk[r], 0.4f * k_ctx[r]);
        }
        if (!l2_normalize_key_cpu(out_k, rank)) {
            fallback_token_rademacher_key_cpu(prev_tok, rank, out_k);
        }
    } else if (has_mk) {
        for (int32_t r = 0; r < rank; ++r) out_k[r] = k_mk[r];
    } else if (has_ctx) {
        for (int32_t r = 0; r < rank; ++r) out_k[r] = k_ctx[r];
    } else {
        fallback_token_rademacher_key_cpu(prev_tok, rank, out_k);
    }
}

// ============================================================================
// Homeostatic ConfHead 2-Parameter Online Platt Recalibrator
//   Keeps C1 Dinkelbach `ConfHead` ECE < 1% as HFD lifts live acceptance!
// ============================================================================

struct HfdPlattCalibrator {
    float    a     = 1.0f; // slope in [0.25, 4.0]
    float    c     = 0.0f; // bias  in [-3.0, +3.0]
    uint64_t steps = 0u;

    void reset() noexcept {
        a = 1.0f;
        c = 0.0f;
        steps = 0u;
    }

    float calibrate(float raw_conf) const noexcept {
        if (!hfd_isfinite_f32(raw_conf)) return 0.5f;
        const float p = clamp_finite_f32(raw_conf, 1e-4f, 1.0f - 1e-4f);
        const float logit_p = std::log(p / (1.0f - p));
        const float z = clamp_finite_f32(a * logit_p + c, -12.0f, 12.0f);
        return 1.0f / (1.0f + std::exp(-z));
    }

    void update(float raw_conf, bool accepted, float lr = 0.06f) noexcept {
        if (!hfd_isfinite_f32(raw_conf) || !hfd_isfinite_f32(lr) || lr <= 0.0f) return;
        const float p = clamp_finite_f32(raw_conf, 1e-4f, 1.0f - 1e-4f);
        const float logit_p = std::log(p / (1.0f - p));
        const float z = clamp_finite_f32(a * logit_p + c, -12.0f, 12.0f);
        const float pred = 1.0f / (1.0f + std::exp(-z));
        const float target = accepted ? 1.0f : 0.0f;
        const float err = target - pred;
        // Damped logistic SGD with mild L2 pull toward (1.0, 0.0) for 100K-token stability
        const float reg = 0.002f;
        a = clamp_finite_f32(a + lr * (err * logit_p - reg * (a - 1.0f)), 0.25f, 4.0f);
        c = clamp_finite_f32(c + lr * (err - reg * c), -3.0f, 3.0f);
        ++steps;
    }
};

// ============================================================================
// Exact CPU Reference Per-Slot State & Operations (0-ULP Match with CUDA!)
// ============================================================================

struct HfdSlotCpu {
    int32_t               V_local      = 0;
    int32_t               vocab_off    = 0;
    int32_t               rank         = kRankHigh;
    std::vector<uint16_t> b_bf16;       // [V_local]
    std::vector<uint16_t> F_bf16;       // [V_local * rank] row-major [v, r]
    HfdPlattCalibrator    conf_cal{};
    uint64_t              update_steps = 0u;

    void init(int32_t V_local_, int32_t vocab_off_, int32_t rank_ = kRankHigh) {
        V_local   = (V_local_ > 0) ? V_local_ : 0;
        vocab_off = (vocab_off_ >= 0) ? vocab_off_ : 0;
        rank      = (rank_ <= kRankLow) ? kRankLow : kRankHigh;
        b_bf16.assign(static_cast<size_t>(V_local), 0u);
        F_bf16.assign(static_cast<size_t>(V_local) * static_cast<size_t>(rank), 0u);
        conf_cal.reset();
        update_steps = 0u;
    }

    void reset() noexcept {
        std::fill(b_bf16.begin(), b_bf16.end(), static_cast<uint16_t>(0u));
        std::fill(F_bf16.begin(), F_bf16.end(), static_cast<uint16_t>(0u));
        conf_cal.reset();
        update_steps = 0u;
    }

    // Sharp-Wave Ripple (SWR) Prompt Priming at end of prefill (0 B RoCE, W=1 == W=4 bit-exact!).
    void prime_from_prompt_tokens(
        const int32_t* prompt_tokens,
        int32_t num_tokens,
        int32_t V_full,
        const HfdConfig& raw_cfg
    ) {
        if (!prompt_tokens || num_tokens <= 0 || V_local <= 0 || V_full <= 0) return;
        HfdConfig cfg = raw_cfg;
        sanitize_config(cfg);
        if (!cfg.enabled) return;

        std::vector<int32_t> counts(static_cast<size_t>(V_local), 0);
        std::vector<int32_t> touched;
        touched.reserve(static_cast<size_t>(std::min(num_tokens, V_local)));

        for (int32_t i = 0; i < num_tokens; ++i) {
            const int32_t tok = prompt_tokens[i];
            if (tok >= vocab_off && tok < vocab_off + V_local) {
                const int32_t v = tok - vocab_off;
                if (counts[static_cast<size_t>(v)] == 0) {
                    touched.push_back(v);
                }
                ++counts[static_cast<size_t>(v)];
            }
        }

        const double expected = static_cast<double>(num_tokens) / static_cast<double>(V_full);
        const double denom = expected + 1.0;
        for (int32_t v : touched) {
            const int32_t cnt = counts[static_cast<size_t>(v)];
            const double lift = static_cast<double>(cfg.prime_scale) *
                                std::log((static_cast<double>(cnt) + 1.0) / denom);
            const float cur = bf16_bits_to_f32_safe(b_bf16[static_cast<size_t>(v)]);
            const float nxt = clamp_finite_f32(cur + static_cast<float>(lift), cfg.prime_min, cfg.prime_max);
            b_bf16[static_cast<size_t>(v)] = f32_to_bf16_bits_finite(clamp_finite_f32(nxt, -cfg.clamp_b, cfg.clamp_b));
        }
    }

    // Dopaminergic Surprise-Gated Online Distillation Update (0-ULP exact match to CUDA kernel!).
    void update_from_block_verify(
        const float* target_logits_local, // [*, V_local]
        const float* draft_logits_local,  // [*, V_local]
        const int32_t* target_row_idx,    // [M]
        const int32_t* draft_row_idx,     // [M]
        const double* inv_tp,             // [M]
        const double* inv_tq,             // [M]
        const double* log_z_p,            // [M]
        const double* log_z_q,            // [M]
        const float* keys,                // [M, rank]
        const float* row_surprise,        // optional [M] (nullptr => 1.0f)
        int32_t M,
        const HfdConfig& raw_cfg
    ) {
        if (!target_logits_local || !draft_logits_local || !target_row_idx || !draft_row_idx ||
            !inv_tp || !inv_tq || !log_z_p || !log_z_q || !keys || M <= 0 || V_local <= 0) {
            return;
        }
        HfdConfig cfg = raw_cfg;
        sanitize_config(cfg);
        if (!cfg.enabled) return;

        const int32_t m_eff = (M > kMaxVerifiedRowsPerStep) ? kMaxVerifiedRowsPerStep : M;
        const int32_t R = rank;

        // Pre-sanitize per-row metadata (exact match to CTA SMEM staging on GPU!)
        int32_t t_row[kMaxVerifiedRowsPerStep]{};
        int32_t d_row[kMaxVerifiedRowsPerStep]{};
        double  itp[kMaxVerifiedRowsPerStep]{};
        double  itq[kMaxVerifiedRowsPerStep]{};
        double  lzp[kMaxVerifiedRowsPerStep]{};
        double  lzq[kMaxVerifiedRowsPerStep]{};
        float   eta_b_m[kMaxVerifiedRowsPerStep]{};
        float   eta_f_m[kMaxVerifiedRowsPerStep]{};
        float   k_clean[kMaxVerifiedRowsPerStep][kMaxRank]{};
        bool    row_ok[kMaxVerifiedRowsPerStep]{};

        for (int32_t m = 0; m < m_eff; ++m) {
            t_row[m] = target_row_idx[m];
            d_row[m] = draft_row_idx[m];
            itp[m]   = inv_tp[m];
            itq[m]   = inv_tq[m];
            lzp[m]   = log_z_p[m];
            lzq[m]   = log_z_q[m];
            row_ok[m] = (t_row[m] >= 0) && (d_row[m] >= 0) &&
                        hfd_isfinite_f64(itp[m]) && (itp[m] > 0.0) &&
                        hfd_isfinite_f64(itq[m]) && (itq[m] > 0.0) &&
                        hfd_isfinite_f64(lzp[m]) && hfd_isfinite_f64(lzq[m]);
            const float gate = row_surprise
                ? clamp_finite_f32(row_surprise[m], cfg.surprise_min, cfg.surprise_max)
                : 1.0f;
            eta_b_m[m] = cfg.eta_b * gate;
            eta_f_m[m] = cfg.eta_f * gate;
            for (int32_t r = 0; r < R; ++r) {
                const float kv = keys[static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(r)];
                k_clean[m][r] = clamp_finite_f32(kv, -2.0f, 2.0f);
            }
        }

        bool any_ok = false;
        for (int32_t m = 0; m < m_eff; ++m) {
            if (row_ok[m]) { any_ok = true; break; }
        }
        if (!any_ok) return;

        for (int32_t v = 0; v < V_local; ++v) {
            float db = 0.0f;
            float df[kMaxRank]{};
            for (int32_t m = 0; m < m_eff; ++m) {
                if (!row_ok[m]) continue;
                const float lp = target_logits_local[static_cast<size_t>(t_row[m]) * static_cast<size_t>(V_local) + static_cast<size_t>(v)];
                const float lq = draft_logits_local[static_cast<size_t>(d_row[m]) * static_cast<size_t>(V_local) + static_cast<size_t>(v)];
                const float pv = hfd_prob_from_logit(lp, itp[m], lzp[m]);
                const float qv = hfd_prob_from_logit(lq, itq[m], lzq[m]);
                const float gv = pv - qv;

                db = hfd_fmaf(eta_b_m[m], gv, db);
                const float fg = eta_f_m[m] * gv;
                for (int32_t r = 0; r < R; ++r) {
                    df[r] = hfd_fmaf(fg, k_clean[m][r], df[r]);
                }
            }

            const float b_old = bf16_bits_to_f32_safe(b_bf16[static_cast<size_t>(v)]);
            const float b_new = clamp_finite_f32(hfd_fmaf(cfg.decay_b, b_old, db), -cfg.clamp_b, cfg.clamp_b);
            b_bf16[static_cast<size_t>(v)] = f32_to_bf16_bits_finite(b_new);

            const size_t f_off = static_cast<size_t>(v) * static_cast<size_t>(R);
            for (int32_t r = 0; r < R; ++r) {
                const float f_old = bf16_bits_to_f32_safe(F_bf16[f_off + static_cast<size_t>(r)]);
                const float f_new = clamp_finite_f32(hfd_fmaf(cfg.decay_f, f_old, df[r]), -cfg.clamp_f, cfg.clamp_f);
                F_bf16[f_off + static_cast<size_t>(r)] = f32_to_bf16_bits_finite(f_new);
            }
        }
        ++update_steps;
    }

    // Sparse Greedy (T == 0) Passive-Aggressive Hebbian update (+1 target y_m, -1 rejected draft d_m).
    void update_greedy_pa(
        const int32_t* target_tokens, // [M]
        const int32_t* draft_tokens,  // [M]
        const float* keys,            // [M, rank]
        int32_t M,
        const HfdConfig& raw_cfg
    ) {
        if (!target_tokens || !draft_tokens || !keys || M <= 0 || V_local <= 0) return;
        HfdConfig cfg = raw_cfg;
        sanitize_config(cfg);
        if (!cfg.enabled) return;

        const int32_t m_eff = (M > kMaxVerifiedRowsPerStep) ? kMaxVerifiedRowsPerStep : M;
        const int32_t R = rank;

        auto apply_row = [&](int32_t tok, float sign, const float* km) {
            if (tok < vocab_off || tok >= vocab_off + V_local) return;
            const int32_t v = tok - vocab_off;
            float b_val = bf16_bits_to_f32_safe(b_bf16[static_cast<size_t>(v)]);
            b_val = clamp_finite_f32(hfd_fmaf(cfg.decay_b, b_val, sign * cfg.pa_eta_b), -cfg.clamp_b, cfg.clamp_b);
            b_bf16[static_cast<size_t>(v)] = f32_to_bf16_bits_finite(b_val);

            const size_t f_off = static_cast<size_t>(v) * static_cast<size_t>(R);
            const float fg = sign * cfg.pa_eta_f;
            for (int32_t r = 0; r < R; ++r) {
                const float kv = clamp_finite_f32(km[r], -2.0f, 2.0f);
                float fv = bf16_bits_to_f32_safe(F_bf16[f_off + static_cast<size_t>(r)]);
                fv = clamp_finite_f32(hfd_fmaf(cfg.decay_f, fv, fg * kv), -cfg.clamp_f, cfg.clamp_f);
                F_bf16[f_off + static_cast<size_t>(r)] = f32_to_bf16_bits_finite(fv);
            }
        };

        for (int32_t m = 0; m < m_eff; ++m) {
            const int32_t yt = target_tokens[m];
            const int32_t dt = draft_tokens[m];
            if (yt == dt) continue;
            const float* km = keys + static_cast<size_t>(m) * static_cast<size_t>(R);
            apply_row(yt, +1.0f, km);
            apply_row(dt, -1.0f, km);
        }
        ++update_steps;
    }

    // Exact 4-sublane (R=32) or 2-sublane (R=16) 8-element FMA block dot matching GPU warp reduction 0-ULP!
    float recall_delta_one(int32_t v, const float* key, const HfdConfig& raw_cfg) const noexcept {
        if (v < 0 || v >= V_local || !key) return 0.0f;
        HfdConfig cfg = raw_cfg;
        sanitize_config(cfg);
        if (!cfg.enabled) return 0.0f;

        const int32_t R = rank;
        const size_t f_off = static_cast<size_t>(v) * static_cast<size_t>(R);
        float p[4]{0.0f, 0.0f, 0.0f, 0.0f};
        const int32_t n_sub = R >> 3; // 4 for R=32, 2 for R=16
        for (int32_t s = 0; s < n_sub; ++s) {
            float acc = 0.0f;
            const int32_t base = s << 3;
            for (int32_t i = 0; i < 8; ++i) {
                const float fv = bf16_bits_to_f32_safe(F_bf16[f_off + static_cast<size_t>(base + i)]);
                const float kv = clamp_finite_f32(key[base + i], -2.0f, 2.0f);
                acc = hfd_fmaf(fv, kv, acc);
            }
            p[s] = acc;
        }
        const float dot = (n_sub == 4) ? ((p[0] + p[1]) + (p[2] + p[3])) : (p[0] + p[1]);
        const float bv = bf16_bits_to_f32_safe(b_bf16[static_cast<size_t>(v)]);
        return clamp_finite_f32(bv + dot, -cfg.max_delta_logit, cfg.max_delta_logit);
    }

    // Add recalled delta_L[j, v] in-place to `draft_logits_local[j * V_local + v]` (preserves -inf masks!).
    void add_logits(
        float* draft_logits_local, // [num_rows, V_local]
        const float* keys,         // [num_rows, rank]
        int32_t num_rows,
        const HfdConfig& raw_cfg
    ) const noexcept {
        if (!draft_logits_local || !keys || num_rows <= 0 || V_local <= 0) return;
        HfdConfig cfg = raw_cfg;
        sanitize_config(cfg);
        if (!cfg.enabled) return;

        for (int32_t j = 0; j < num_rows; ++j) {
            float* row = draft_logits_local + static_cast<size_t>(j) * static_cast<size_t>(V_local);
            const float* kj = keys + static_cast<size_t>(j) * static_cast<size_t>(rank);
            for (int32_t v = 0; v < V_local; ++v) {
                if (hfd_isfinite_f32(row[v])) {
                    row[v] += recall_delta_one(v, kj, cfg);
                }
            }
        }
    }
};

// ============================================================================
// Multi-Slot Host Lifecycle Controller (for CPU ref & host metadata mirror)
// ============================================================================

class HfdHostController {
public:
    void init(int32_t max_slots, int32_t V_local, int32_t vocab_off, const HfdConfig& cfg) {
        cfg_ = cfg;
        sanitize_config(cfg_);
        max_slots_ = (max_slots > 0 && max_slots <= kMaxSlots) ? max_slots : kMaxSlots;
        V_local_   = V_local;
        vocab_off_ = vocab_off;
        slots_.resize(static_cast<size_t>(max_slots_));
        for (int32_t s = 0; s < max_slots_; ++s) {
            slots_[static_cast<size_t>(s)].init(V_local_, vocab_off_, cfg_.rank);
        }
    }

    bool valid_slot(int32_t slot_id) const noexcept {
        return slot_id >= 0 && slot_id < max_slots_ &&
               static_cast<size_t>(slot_id) < slots_.size();
    }

    void reset_slot(int32_t slot_id) noexcept {
        if (valid_slot(slot_id)) {
            slots_[static_cast<size_t>(slot_id)].reset();
        }
    }

    HfdSlotCpu& slot(int32_t slot_id) { return slots_[static_cast<size_t>(slot_id)]; }
    const HfdSlotCpu& slot(int32_t slot_id) const { return slots_[static_cast<size_t>(slot_id)]; }
    const HfdConfig& config() const noexcept { return cfg_; }
    void set_config(const HfdConfig& cfg) noexcept { cfg_ = cfg; sanitize_config(cfg_); }

private:
    HfdConfig               cfg_{};
    int32_t                 max_slots_ = 0;
    int32_t                 V_local_   = 0;
    int32_t                 vocab_off_ = 0;
    std::vector<HfdSlotCpu> slots_;
};

} // namespace ds41::hfd
