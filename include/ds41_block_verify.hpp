#pragma once
// ============================================================================
// include/ds41_block_verify.hpp — Pass 8C Distributed Exact Block Verification
//   (Sun et al., NeurIPS 2024 / ICLR 2025 & Leviathan et al. 2023)
//
// Strictly 100% mathematically lossless exact target distribution `p` at T > 0
// across TP4 with ZERO full-vocab AllGather!
//
// Key guarantees:
//  1. Independent Philox4x32-10 domains (NEVER reuses draft Gumbel noise!):
//       - Draft draw:         0x44533431u ("DS41") with per-step seed
//       - Verify uniforms:    0x42565531u ("BVU1")
//       - Residual Gumbel:    0x42565231u ("BVR1")
//       - Bonus Gumbel:       0x42564231u ("BVB1")
//     Plus SplitMix64 per-step seed mixing (`derive_step_seed`) so rejected
//     draft positions on step t NEVER leak conditioned randomness into step t+1.
//  2. Canonical FP64 logsumexp & residual mass merges across ranks 0..W-1
//     guarantee 0-ULP bit-identical decisions across all 4 TP ranks.
//  3. Log-domain residual `a + log(-expm1(b - a))` eliminates catastrophic
//     cancellation when w_i * p_i(v) ~= q_i(v) and prevents underflow.
//  4. Clean fallback to Shared Gumbel (`DS41_SPEC_VERIFY_MODE=gumbel`, default)
//     whenever `T == 0`, `top_p < 1.0`, `top_k > 0`, or copy/non-DSpark draft.
// ============================================================================

#include "ds41_sampler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#define DS41_BV_HD __host__ __device__ __forceinline__
#else
#define DS41_BV_HD inline
#endif

namespace ds41 {
namespace bverify {

static constexpr int kBvMaxK = 8; // Matches kMaxSpecK = 8 (w[0..8], residual_mass[0..7])

// Portable host+device FP64 math helpers (zero host/device divergence)
DS41_BV_HD bool bv_isfinite(double x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_BV_HD double bv_exp(double x) noexcept {
#ifdef __CUDACC__
    return exp(x);
#else
    return std::exp(x);
#endif
}

DS41_BV_HD double bv_expm1(double x) noexcept {
#ifdef __CUDACC__
    return expm1(x);
#else
    return std::expm1(x);
#endif
}

DS41_BV_HD double bv_log(double x) noexcept {
#ifdef __CUDACC__
    return log(x);
#else
    return std::log(x);
#endif
}

DS41_BV_HD double bv_clamp01(double x) noexcept {
    if (!bv_isfinite(x)) return 0.0;
    return (x < 0.0) ? 0.0 : ((x > 1.0) ? 1.0 : x);
}

DS41_BV_HD double bv_neg_inf() noexcept {
#ifdef __CUDACC__
    return -static_cast<double>(INFINITY);
#else
    return -std::numeric_limits<double>::infinity();
#endif
}

DS41_BV_HD double bv_pos_inf() noexcept {
#ifdef __CUDACC__
    return static_cast<double>(INFINITY);
#else
    return std::numeric_limits<double>::infinity();
#endif
}

// ============================================================================
// Verification Mode & Env Parsing (`DS41_SPEC_VERIFY_MODE=gumbel|token|block`)
// ============================================================================

enum class SpecVerifyMode : int32_t {
    Gumbel = 0, // Default: Shared Philox4x32 Gumbel-Max (strict seeded 0-ULP target parity)
    Token  = 1, // Exact Leviathan et al. token-level maximal-coupling rejection sampling
    Block  = 2, // Exact Sun et al. (2024 / ICLR'25) optimal block verification
};

inline const char* spec_verify_mode_name(SpecVerifyMode m) noexcept {
    switch (m) {
        case SpecVerifyMode::Token:  return "token";
        case SpecVerifyMode::Block:  return "block";
        case SpecVerifyMode::Gumbel:
        default:                     return "gumbel";
    }
}

inline SpecVerifyMode parse_spec_verify_mode(const char* s) noexcept {
    if (!s || s[0] == '\0') return SpecVerifyMode::Gumbel;
    char buf[32]{};
    size_t n = 0;
    while (s[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "block") == 0 || std::strcmp(buf, "2") == 0) {
        return SpecVerifyMode::Block;
    }
    if (std::strcmp(buf, "token") == 0 || std::strcmp(buf, "1") == 0) {
        return SpecVerifyMode::Token;
    }
    return SpecVerifyMode::Gumbel;
}

enum class SpecVerifyPolicy : int32_t {
    Gumbel  = 0, // Always Shared-Gumbel (default)
    Token   = 1, // Always Leviathan TokenVerify
    Block   = 2, // Always Sun et al. BlockVerify
    C1Block = 3, // Pass 19A: BlockVerify when active_reqs == 1 && temp > 0, Shared-Gumbel when active_reqs >= 2
};

inline const char* spec_verify_policy_name(SpecVerifyPolicy p) noexcept {
    switch (p) {
        case SpecVerifyPolicy::Token:   return "token";
        case SpecVerifyPolicy::Block:   return "block";
        case SpecVerifyPolicy::C1Block: return "c1_block";
        case SpecVerifyPolicy::Gumbel:
        default:                        return "gumbel";
    }
}

inline SpecVerifyPolicy parse_spec_verify_policy(const char* s) noexcept {
    if (!s || s[0] == '\0') return SpecVerifyPolicy::Gumbel;
    char buf[32]{};
    size_t n = 0;
    while (s[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "c1_block") == 0 || std::strcmp(buf, "c1block") == 0 ||
        std::strcmp(buf, "3") == 0) {
        return SpecVerifyPolicy::C1Block;
    }
    if (std::strcmp(buf, "block") == 0 || std::strcmp(buf, "2") == 0) {
        return SpecVerifyPolicy::Block;
    }
    if (std::strcmp(buf, "token") == 0 || std::strcmp(buf, "1") == 0) {
        return SpecVerifyPolicy::Token;
    }
    return SpecVerifyPolicy::Gumbel;
}

inline SpecVerifyPolicy parse_spec_verify_policy_env() noexcept {
    return parse_spec_verify_policy(std::getenv("DS41_SPEC_VERIFY_MODE"));
}

inline SpecVerifyMode resolve_step_verify_mode(
    SpecVerifyPolicy policy,
    int32_t active_reqs
) noexcept {
    switch (policy) {
        case SpecVerifyPolicy::Token:
            return SpecVerifyMode::Token;
        case SpecVerifyPolicy::Block:
            return SpecVerifyMode::Block;
        case SpecVerifyPolicy::C1Block:
            return (active_reqs == 1) ? SpecVerifyMode::Block : SpecVerifyMode::Gumbel;
        case SpecVerifyPolicy::Gumbel:
        default:
            return SpecVerifyMode::Gumbel;
    }
}

inline SpecVerifyMode parse_spec_verify_mode_env() noexcept {
    return parse_spec_verify_mode(std::getenv("DS41_SPEC_VERIFY_MODE"));
}

// Per-request monotonic step seed mixer (SplitMix64): ensures step t+1 uses
// completely independent Philox randomness even at positions whose draft tokens
// were rejected (and conditioned upon by block verification) on step t!
DS41_BV_HD uint64_t derive_step_seed(uint64_t base_seed, uint64_t step_counter) noexcept {
    uint64_t z = base_seed ^ (step_counter * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Eligibility check for exact distributed Token/Block verification.
// Cleanly falls back to Shared Gumbel / greedy whenever T <= 0, top_p < 1, or top_k > 0.
inline bool can_use_exact_verify(SpecVerifyMode mode, const SampleParams& sp) noexcept {
    if (mode == SpecVerifyMode::Gumbel) return false;
    if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f) return false;
    if (!std::isfinite(sp.top_p) || sp.top_p < 1.0f) return false;
    if (sp.top_k > 0) return false;
    return true;
}

// ============================================================================
// Independent Philox4x32-10 Domain Helpers (Host + Device Bit-Identical!)
//
// Strictly disjoint `c3` domain salts from draft Gumbel (`0x44533431u` "DS41").
// ============================================================================

static constexpr uint32_t kDomainDraftGumbel    = 0x44533431u; // "DS41" (existing draft/gumbel)
static constexpr uint32_t kDomainVerifyUniform  = 0x42565531u; // "BVU1" (accept/reject uniforms)
static constexpr uint32_t kDomainVerifyResidual = 0x42565231u; // "BVR1" (residual Gumbel-max)
static constexpr uint32_t kDomainVerifyBonus    = 0x42564231u; // "BVB1" (bonus-token Gumbel-max)

// Returns exact 52-bit pseudorandom integer in [0, 2^52 - 1] from Philox4x32-10
// under explicit `domain` salt (bit-identical on CPU and CUDA GPU).
DS41_BV_HD uint64_t philox_verify_u64(
    uint64_t seed,
    uint64_t pos,
    uint32_t id,
    uint32_t domain = kDomainVerifyUniform
) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = domain;
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
}

// Strictly open (0, 1) IEEE-754 FP64 uniform in [2^-53, 1 - 2^-53].
DS41_BV_HD double philox_verify_uniform_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t id,
    uint32_t domain = kDomainVerifyUniform
) noexcept {
    const uint64_t bits52 = philox_verify_u64(seed, pos, id, domain);
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0; // 2^-52
    return (static_cast<double>(bits52) + 0.5) * kInv2p52;
}

// Exact FP64 Gumbel(0, 1) = -log(-log(u)) under independent verify domain.
DS41_BV_HD double philox_verify_gumbel_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t token_id,
    uint32_t domain = kDomainVerifyResidual
) noexcept {
    const double u = philox_verify_uniform_f64(seed, pos, token_id, domain);
#ifdef __CUDACC__
    return -log(-log(u));
#else
    return -std::log(-std::log(u));
#endif
}

// ============================================================================
// Distributed Scalar Reduction Records (Trivially Copyable for RoCE Exchange)
// ============================================================================

struct ShardLogSumExpTok {
    double  max_x     = -1e300; // local max_v (logit[v] * inv_temp)
    double  sum_exp   = 0.0;    // local sum_v exp(logit[v] * inv_temp - max_x)
    double  tok_logit = -1e300; // raw logit of drafted token X (valid iff tok_found != 0)
    int32_t tok_found = 0;      // 1 on owner rank of X, 0 on other ranks
    int32_t pad       = 0;
};
static_assert(sizeof(ShardLogSumExpTok) == 32, "ShardLogSumExpTok must be 32 bytes");

struct MergedLogSumExpTok {
    double log_z        = 0.0;
    double log_prob_tok = -1e300;
    bool   valid        = false;
};

struct ShardResidualCand {
    double  res_mass  = 0.0;    // local S_{j,local} = sum_{v in shard} max(0, w_j p_j(v) - q_j(v))
    double  res_score = -1e300; // local max_{v: r>0} (log r(v) + g_v), or bonus score when bonus row
    int32_t res_id    = -1;     // global token ID of local winner (-1 if no r(v) > 0 in shard)
    int32_t pad       = 0;
};
static_assert(sizeof(ShardResidualCand) == 24, "ShardResidualCand must be 24 bytes");

// ============================================================================
// Canonical Distributed LogSumExp Merge (0-ULP Rank-Invariant!)
// ============================================================================

DS41_BV_HD void merge_logsumexp2(
    double m_a, double s_a,
    double m_b, double s_b,
    double& out_m, double& out_s
) noexcept {
    const bool va = (s_a > 0.0) && (m_a > -1e290);
    const bool vb = (s_b > 0.0) && (m_b > -1e290);
    if (!va && !vb) {
        out_m = -1e300;
        out_s = 0.0;
        return;
    }
    if (!va) { out_m = m_b; out_s = s_b; return; }
    if (!vb) { out_m = m_a; out_s = s_a; return; }
    if (m_a >= m_b) {
        out_m = m_a;
#ifdef __CUDACC__
        out_s = s_a + s_b * exp(m_b - m_a);
#else
        out_s = s_a + s_b * std::exp(m_b - m_a);
#endif
    } else {
        out_m = m_b;
#ifdef __CUDACC__
        out_s = s_b + s_a * exp(m_a - m_b);
#else
        out_s = s_b + s_a * std::exp(m_a - m_b);
#endif
    }
}

// Canonical 4-way pairwise merge: ((r0, r1), (r2, r3)) -> 0-ULP identical on all ranks!
DS41_BV_HD void merge_logsumexp4(
    double m0, double s0,
    double m1, double s1,
    double m2, double s2,
    double m3, double s3,
    double& out_m, double& out_s
) noexcept {
    double m01 = -1e300, s01 = 0.0;
    double m23 = -1e300, s23 = 0.0;
    merge_logsumexp2(m0, s0, m1, s1, m01, s01);
    merge_logsumexp2(m2, s2, m3, s3, m23, s23);
    merge_logsumexp2(m01, s01, m23, s23, out_m, out_s);
}

DS41_BV_HD MergedLogSumExpTok merge_logsumexp_shards(
    const ShardLogSumExpTok* shards,
    int world_size,
    double inv_temp
) noexcept {
    MergedLogSumExpTok out{};
    if (!shards || world_size <= 0 || !bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        return out;
    }
    double m = -1e300;
    double s = 0.0;
    if (world_size == 4) {
        merge_logsumexp4(
            shards[0].max_x, shards[0].sum_exp,
            shards[1].max_x, shards[1].sum_exp,
            shards[2].max_x, shards[2].sum_exp,
            shards[3].max_x, shards[3].sum_exp,
            m, s);
    } else {
        for (int r = 0; r < world_size; ++r) {
            merge_logsumexp2(m, s, shards[r].max_x, shards[r].sum_exp, m, s);
        }
    }
    if (!(s > 0.0) || !bv_isfinite(m) || !bv_isfinite(s)) {
        return out;
    }
    out.log_z = m + bv_log(s);
    out.valid = bv_isfinite(out.log_z);

    double tok_logit = bv_neg_inf();
    bool found = false;
    for (int r = 0; r < world_size; ++r) {
        if (shards[r].tok_found != 0) {
            tok_logit = shards[r].tok_logit;
            found = true;
            break;
        }
    }
    if (found && bv_isfinite(tok_logit) && out.valid) {
        out.log_prob_tok = tok_logit * inv_temp - out.log_z;
    } else {
        out.log_prob_tok = bv_neg_inf();
    }
    return out;
}

// Shifted exact log-probability merge for full-vocabulary prompt_logprobs: computes
// `(tok_logit * inv_temp - m) - log(s)` instead of `tok_logit * inv_temp - (m + log(s))`
// so extreme finite logits (e.g. 1e20f) never suffer FP64 catastrophic cancellation.
// Leaves `merge_logsumexp_shards` bitwise unchanged for existing 0-ULP speculative verification.
DS41_BV_HD MergedLogSumExpTok merge_logsumexp_shards_exact_shifted(
    const ShardLogSumExpTok* shards,
    int world_size,
    double inv_temp
) noexcept {
    MergedLogSumExpTok out{};
    if (!shards || world_size <= 0 || !bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        return out;
    }
    double m = -1e300;
    double s = 0.0;
    if (world_size == 4) {
        merge_logsumexp4(
            shards[0].max_x, shards[0].sum_exp,
            shards[1].max_x, shards[1].sum_exp,
            shards[2].max_x, shards[2].sum_exp,
            shards[3].max_x, shards[3].sum_exp,
            m, s);
    } else {
        for (int r = 0; r < world_size; ++r) {
            merge_logsumexp2(m, s, shards[r].max_x, shards[r].sum_exp, m, s);
        }
    }
    if (!(s > 0.0) || !bv_isfinite(m) || !bv_isfinite(s)) {
        return out;
    }
    const double log_s = bv_log(s);
    out.log_z = m + log_s;
    out.valid = bv_isfinite(log_s) && bv_isfinite(out.log_z);

    double tok_logit = bv_neg_inf();
    bool found = false;
    for (int r = 0; r < world_size; ++r) {
        if (shards[r].tok_found != 0) {
            tok_logit = shards[r].tok_logit;
            found = true;
            break;
        }
    }
    if (found && bv_isfinite(tok_logit) && out.valid) {
        const double scaled_tok = tok_logit * inv_temp;
        out.log_prob_tok = (scaled_tok - m) - log_s;
    } else {
        out.log_prob_tok = bv_neg_inf();
    }
    return out;
}

// Canonical merge of per-rank ShardResidualCand across ranks 0..world_size-1.
// Pairwise sum for `S` (0-ULP rank-invariant), canonical (score desc, token_id asc) argmax!
DS41_BV_HD void merge_residual_shards(
    const ShardResidualCand* shards,
    int world_size,
    double* out_S,
    int32_t* out_best_id,
    double* out_best_score = nullptr
) noexcept {
    double total_s = 0.0;
    if (shards && world_size == 4) {
        total_s = (shards[0].res_mass + shards[1].res_mass) +
                  (shards[2].res_mass + shards[3].res_mass);
    } else if (shards && world_size > 0) {
        for (int r = 0; r < world_size; ++r) total_s += shards[r].res_mass;
    }
    if (out_S) *out_S = total_s;

    int32_t best_id = -1;
    double best_score = bv_neg_inf();
    if (shards) {
        for (int r = 0; r < world_size; ++r) {
            if (shards[r].res_id < 0) continue;
            const double sc = shards[r].res_score;
            const int32_t id = shards[r].res_id;
            if (best_id < 0 || sc > best_score || (sc == best_score && id < best_id)) {
                best_score = sc;
                best_id = id;
            }
        }
    }
    if (out_best_id) *out_best_id = best_id;
    if (out_best_score) *out_best_score = best_score;
}

// ============================================================================
// Exact Block-Verify Weights & Stopping Decisions (Leviathan Token & Sun Block)
// ============================================================================

// Computes Sun et al. (2024) cumulative ratio weights in log-space (overflow-free):
//   w[0] = 1.0,  log_w[0] = 0.0
//   w[i] = min(1.0, w[i-1] * p_{i-1}(X_{i-1}) / q_{i-1}(X_{i-1}))  for i = 1..K.
// Output arrays `out_w` and `out_log_w` must have length >= K + 1.
DS41_BV_HD void compute_block_weights(
    const double* log_p_x,
    const double* log_q_x,
    int K,
    double* out_w,
    double* out_log_w
) noexcept {
    out_w[0] = 1.0;
    out_log_w[0] = 0.0;
    for (int i = 1; i <= K; ++i) {
        const double lp = log_p_x[i - 1];
        const double lq = log_q_x[i - 1];
        if (!bv_isfinite(out_log_w[i - 1]) || !bv_isfinite(lp)) {
            out_log_w[i] = bv_neg_inf();
            out_w[i] = 0.0;
            continue;
        }
        double log_ratio = 0.0;
        if (bv_isfinite(lq)) {
            log_ratio = lp - lq;
        } else {
            // q(X) == 0 while p(X) > 0 => ratio = +inf, capped at w = 1.0
            log_ratio = bv_pos_inf();
        }
        const double cand = out_log_w[i - 1] + log_ratio;
        if (cand >= 0.0) {
            out_log_w[i] = 0.0;
            out_w[i] = 1.0;
        } else {
            out_log_w[i] = cand;
            const double wv = bv_exp(cand);
            out_w[i] = bv_isfinite(wv) ? bv_clamp01(wv) : 0.0;
        }
    }
}

// Leviathan et al. (2023) Exact Token-Level Maximal-Coupling Stopping Depth
// using precomputed independent verify uniforms `u_acc[0..K-1]`.
DS41_BV_HD int32_t decide_token_accept_depth_from_u(
    const double* log_p_x,
    const double* log_q_x,
    int K,
    const double* u_acc
) noexcept {
    int32_t a = 0;
    for (int j = 0; j < K; ++j) {
        const double u = u_acc[j];
        const double lp = log_p_x[j];
        const double lq = log_q_x[j];
        if (!bv_isfinite(lp)) break; // p(X_j) == 0 => reject
        double acc_prob = 1.0;
        if (bv_isfinite(lq)) {
            const double diff = lp - lq;
            if (diff < 0.0) {
                acc_prob = bv_exp(diff);
            }
        }
        if (u <= acc_prob) {
            ++a;
        } else {
            break;
        }
    }
    return a;
}

// Leviathan et al. (2023) Exact Token-Level Maximal-Coupling Stopping Depth:
// Accepts j iff u_j <= min(1, p_j(X_j) / q_j(X_j)) using independent domain `BVU1`.
// Returns `a` in [0, K] (number of accepted draft tokens).
DS41_BV_HD int32_t decide_token_accept_depth(
    const double* log_p_x,
    const double* log_q_x,
    int K,
    uint64_t step_seed,
    uint64_t base_pos
) noexcept {
    int32_t a = 0;
    for (int j = 0; j < K; ++j) {
        const double u = philox_verify_uniform_f64(
            step_seed, base_pos, static_cast<uint32_t>(j), kDomainVerifyUniform);
        const double lp = log_p_x[j];
        const double lq = log_q_x[j];
        if (!bv_isfinite(lp)) break; // p(X_j) == 0 => reject
        double acc_prob = 1.0;
        if (bv_isfinite(lq)) {
            const double diff = lp - lq;
            if (diff < 0.0) {
                acc_prob = bv_exp(diff);
            }
        }
        if (u <= acc_prob) {
            ++a;
        } else {
            break;
        }
    }
    return a;
}

// Sun et al. (NeurIPS 2024 / ICLR 2025) Exact Optimal Block Verification Stopping Depth
// using precomputed independent verify uniforms `u_acc[1..K]`.
DS41_BV_HD int32_t decide_block_accept_depth_from_u(
    const double* w,
    const double* S,
    int K,
    const double* u_acc,
    const double* log_w = nullptr
) noexcept {
    if (K <= 0) return 0;
    for (int i = K; i >= 1; --i) {
        double h_i = 0.0;
        if (i == K) {
            h_i = bv_isfinite(w[K]) ? bv_clamp01(w[K]) : 0.0;
        } else {
            const double si = (bv_isfinite(S[i]) && S[i] > 0.0) ? S[i] : 0.0;
            double one_minus_w = 1.0;
            if (log_w != nullptr) {
                const double lw = log_w[i];
                if (bv_isfinite(lw)) {
                    one_minus_w = (lw >= 0.0) ? 0.0 : bv_clamp01(-bv_expm1(lw));
                } else {
                    one_minus_w = 1.0;
                }
            } else {
                const double wi = bv_isfinite(w[i]) ? bv_clamp01(w[i]) : 0.0;
                one_minus_w = 1.0 - wi;
            }
            const double denom = si + one_minus_w;
            if (si > 0.0 && denom > 0.0) {
                const double ratio = si / denom;
                h_i = (ratio > 1.0) ? 1.0 : ratio;
            } else {
                h_i = 0.0;
            }
        }
        if (u_acc[i] <= h_i) {
            return i;
        }
    }
    return 0;
}

// Sun et al. (NeurIPS 2024 / ICLR 2025) Exact Optimal Block Verification Stopping Depth:
//   h_K = w[K]
//   h_i = S[i] / (S[i] + 1 - w[i])  for i = 1..K-1, where S[i] = sum_v max(0, w[i] p_i(v) - q_i(v))
//   tau = max({0} U {i in 1..K : eta_i <= h_i})  using independent domain `BVU1`.
//
// `w` has length K + 1 (w[0..K]).
// `S` has length K (S[0..K-1]; S[1..K-1] are used for h_1..h_{K-1}).
// Optional `log_w` (length K + 1): when non-null, computes `1 - w[i] = -expm1(log_w[i])`
// in log-space to avoid catastrophic cancellation when w[i] ~= 1 (Pass 10B/11B!).
// Returns `tau` in [0, K] (number of accepted draft tokens).
DS41_BV_HD int32_t decide_block_accept_depth(
    const double* w,
    const double* S,
    int K,
    uint64_t step_seed,
    uint64_t base_pos,
    const double* log_w = nullptr
) noexcept {
    if (K <= 0) return 0;
    for (int i = K; i >= 1; --i) {
        double h_i = 0.0;
        if (i == K) {
            h_i = bv_isfinite(w[K]) ? bv_clamp01(w[K]) : 0.0;
        } else {
            const double si = (bv_isfinite(S[i]) && S[i] > 0.0) ? S[i] : 0.0;
            double one_minus_w = 1.0;
            if (log_w != nullptr) {
                const double lw = log_w[i];
                if (bv_isfinite(lw)) {
                    one_minus_w = (lw >= 0.0) ? 0.0 : bv_clamp01(-bv_expm1(lw));
                } else {
                    one_minus_w = 1.0;
                }
            } else {
                const double wi = bv_isfinite(w[i]) ? bv_clamp01(w[i]) : 0.0;
                one_minus_w = 1.0 - wi;
            }
            const double denom = si + one_minus_w;
            if (si > 0.0 && denom > 0.0) {
                const double ratio = si / denom;
                h_i = (ratio > 1.0) ? 1.0 : ratio;
            } else {
                h_i = 0.0;
            }
        }
        const double eta = philox_verify_uniform_f64(
            step_seed, base_pos, static_cast<uint32_t>(i), kDomainVerifyUniform);
        if (eta <= h_i) {
            return i;
        }
    }
    return 0;
}

// ============================================================================
// Exact Log-Domain Residual Computation Helper (Host + Device Shared Math!)
//
// Given:
//   a = log_w + L_p(v) * inv_T_p - logZ_p  (= log(w * p(v)))
//   b =         L_q(v) * inv_T_q - logZ_q  (= log(q(v)))
// Returns true iff r(v) = w * p(v) - q(v) > 0, and outputs:
//   out_r_lin = exp(a) * (-expm1(b - a))   (exact linear residual for S_i)
//   out_log_r = a + log(-expm1(b - a))     (exact log residual for Gumbel-max)
// Zero catastrophic cancellation when w*p(v) ~= q(v), zero underflow in log_r!
// ============================================================================

DS41_BV_HD bool compute_log_residual_exact(
    double a,
    double b,
    double& out_r_lin,
    double& out_log_r
) noexcept {
#ifdef __CUDACC__
    const bool a_ok = isfinite(a) && (a > -1e290);
#else
    const bool a_ok = std::isfinite(a) && (a > -1e290);
#endif
    if (!a_ok || !(a > b)) {
        out_r_lin = 0.0;
        out_log_r = -1e300;
        return false;
    }
    // When b == -inf or b - a <= -40.0, exp(b - a) < 2^-57 < 0.5 ULP of 1.0 -> -expm1(b - a) == 1.0 exactly!
    double one_minus_e = 1.0;
    if (b > -1e290) {
        const double diff = b - a; // strictly < 0.0
        if (diff > -40.0) {
#ifdef __CUDACC__
            one_minus_e = -expm1(diff);
#else
            one_minus_e = -std::expm1(diff);
#endif
        }
    }
    if (!(one_minus_e > 0.0)) {
        out_r_lin = 0.0;
        out_log_r = -1e300;
        return false;
    }
#ifdef __CUDACC__
    out_r_lin = (a > -745.0) ? (exp(a) * one_minus_e) : 0.0;
    out_log_r = a + log(one_minus_e);
#else
    out_r_lin = (a > -745.0) ? (std::exp(a) * one_minus_e) : 0.0;
    out_log_r = a + std::log(one_minus_e);
#endif
    return true;
}

// ============================================================================
// Host CPU Reference Implementations (Shard & End-to-End W=1 / W=4)
// ============================================================================

inline ShardLogSumExpTok compute_shard_lse_and_tok_cpu(
    const float* logits_local,
    int32_t V_local,
    int32_t vocab_off,
    int32_t tok_id,
    double inv_temp
) noexcept {
    ShardLogSumExpTok out{};
    if (!logits_local || V_local <= 0 || !std::isfinite(inv_temp) || inv_temp <= 0.0) {
        return out;
    }
    double max_x = -std::numeric_limits<double>::infinity();
    for (int32_t v = 0; v < V_local; ++v) {
        const float lf = logits_local[v];
        if (std::isfinite(lf)) {
            const double x = static_cast<double>(lf) * inv_temp;
            if (x > max_x) max_x = x;
        }
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_x)) {
        for (int32_t v = 0; v < V_local; ++v) {
            const float lf = logits_local[v];
            if (std::isfinite(lf)) {
                const double dx = static_cast<double>(lf) * inv_temp - max_x;
                if (dx > -745.0) sum_exp += std::exp(dx);
            }
        }
    }
    out.max_x = std::isfinite(max_x) ? max_x : -1e300;
    out.sum_exp = sum_exp;
    if (tok_id >= vocab_off && tok_id < vocab_off + V_local) {
        out.tok_found = 1;
        const float lf = logits_local[tok_id - vocab_off];
        out.tok_logit = std::isfinite(lf) ? static_cast<double>(lf) : -std::numeric_limits<double>::infinity();
    } else {
        out.tok_found = 0;
        out.tok_logit = -1e300;
    }
    return out;
}

inline ShardResidualCand compute_shard_residual_and_mass_cpu(
    const float* target_logits_local,
    const float* draft_logits_local,
    int32_t V_local,
    int32_t vocab_off,
    double inv_temp_p,
    double inv_temp_q,
    double log_w,
    double log_z_p,
    double log_z_q,
    uint64_t step_seed,
    uint64_t pos
) noexcept {
    ShardResidualCand out{};
    if (!target_logits_local || !draft_logits_local || V_local <= 0 || !std::isfinite(log_w)) {
        return out;
    }
    double s_acc = 0.0;
    double best_score = -std::numeric_limits<double>::infinity();
    int32_t best_id = -1;

    for (int32_t v = 0; v < V_local; ++v) {
        const float lp_f = target_logits_local[v];
        if (!std::isfinite(lp_f)) continue;
        const double a = log_w + static_cast<double>(lp_f) * inv_temp_p - log_z_p;
        const float lq_f = draft_logits_local[v];
        const double b = std::isfinite(lq_f)
            ? (static_cast<double>(lq_f) * inv_temp_q - log_z_q)
            : -std::numeric_limits<double>::infinity();
        double r_lin = 0.0;
        double log_r = -1e300;
        if (!compute_log_residual_exact(a, b, r_lin, log_r)) continue;
        s_acc += r_lin;
        const int32_t gid = vocab_off + v;
        const double sc = log_r + philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(gid), kDomainVerifyResidual);
        if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
            best_score = sc;
            best_id = gid;
        }
    }
    out.res_mass = s_acc;
    out.res_score = (best_id >= 0) ? best_score : -1e300;
    out.res_id = best_id;
    return out;
}

inline ShardResidualCand compute_shard_bonus_cpu(
    const float* target_logits_local,
    int32_t V_local,
    int32_t vocab_off,
    double inv_temp_p,
    uint64_t step_seed,
    uint64_t pos,
    uint32_t domain = kDomainVerifyBonus
) noexcept {
    ShardResidualCand out{};
    if (!target_logits_local || V_local <= 0) return out;
    double best_score = -std::numeric_limits<double>::infinity();
    int32_t best_id = -1;
    for (int32_t v = 0; v < V_local; ++v) {
        const float lp_f = target_logits_local[v];
        const double l = std::isfinite(lp_f) ? static_cast<double>(lp_f) : -1e300;
        const int32_t gid = vocab_off + v;
        const double sc = l * inv_temp_p + philox_verify_gumbel_f64(
            step_seed, pos, static_cast<uint32_t>(gid), domain);
        if (best_id < 0 || sc > best_score || (sc == best_score && gid < best_id)) {
            best_score = sc;
            best_id = gid;
        }
    }
    out.res_mass = 0.0;
    out.res_score = (best_id >= 0) ? best_score : -1e300;
    out.res_id = best_id;
    return out;
}

// End-to-end distributed CPU verification across `world_size` (1..4) shards!
// Used for statistical exactness proofs & W=1 == W=4 bit-exactness verification.
struct CpuVerifyResult {
    int32_t accepted_drafts = 0; // a in [0, K]
    int32_t final_token     = -1;
    std::vector<double> log_z_p;
    std::vector<double> log_z_q;
    std::vector<double> w;
    std::vector<double> S;
};

inline CpuVerifyResult verify_block_distributed_cpu(
    SpecVerifyMode mode,
    const float* target_logits, // [(K+1), V]
    const float* draft_logits,  // [K, V]
    const int32_t* draft_tokens,// [K]
    int K,
    int V,
    int world_size,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos
) {
    CpuVerifyResult res{};
    if (K <= 0 || V <= 0 || world_size <= 0 || !target_logits || !draft_logits || !draft_tokens) {
        return res;
    }
    const double inv_tp = 1.0 / temp_p;
    const double inv_tq = 1.0 / temp_q;
    const int base_chunk = V / world_size;
    const int rem_chunk = V % world_size;

    auto shard_range = [&](int r, int& off, int& len) {
        off = r * base_chunk + std::min(r, rem_chunk);
        len = base_chunk + ((r < rem_chunk) ? 1 : 0);
    };

    res.log_z_p.assign(static_cast<size_t>(K), 0.0);
    res.log_z_q.assign(static_cast<size_t>(K), 0.0);
    std::vector<double> log_p_x(static_cast<size_t>(K), -1e300);
    std::vector<double> log_q_x(static_cast<size_t>(K), -1e300);

    // Round 1: sharded logsumexp + drafted token logit (zero vocab gather!)
    std::vector<ShardLogSumExpTok> sh_p(static_cast<size_t>(world_size));
    std::vector<ShardLogSumExpTok> sh_q(static_cast<size_t>(world_size));
    for (int j = 0; j < K; ++j) {
        const float* p_row = target_logits + static_cast<size_t>(j) * V;
        const float* q_row = draft_logits + static_cast<size_t>(j) * V;
        const int32_t xj = draft_tokens[j];
        for (int r = 0; r < world_size; ++r) {
            int off = 0, len = 0;
            shard_range(r, off, len);
            sh_p[static_cast<size_t>(r)] = compute_shard_lse_and_tok_cpu(p_row + off, len, off, xj, inv_tp);
            sh_q[static_cast<size_t>(r)] = compute_shard_lse_and_tok_cpu(q_row + off, len, off, xj, inv_tq);
        }
        const auto mp = merge_logsumexp_shards(sh_p.data(), world_size, inv_tp);
        const auto mq = merge_logsumexp_shards(sh_q.data(), world_size, inv_tq);
        res.log_z_p[static_cast<size_t>(j)] = mp.log_z;
        res.log_z_q[static_cast<size_t>(j)] = mq.log_z;
        log_p_x[static_cast<size_t>(j)] = mp.log_prob_tok;
        log_q_x[static_cast<size_t>(j)] = mq.log_prob_tok;
    }

    res.w.assign(static_cast<size_t>(K + 1), 1.0);
    std::vector<double> log_w(static_cast<size_t>(K + 1), 0.0);
    compute_block_weights(log_p_x.data(), log_q_x.data(), K, res.w.data(), log_w.data());
    res.S.assign(static_cast<size_t>(K), 0.0);

    std::vector<ShardResidualCand> sh_res(static_cast<size_t>(world_size));

    if (mode == SpecVerifyMode::Token) {
        const int32_t a = decide_token_accept_depth(log_p_x.data(), log_q_x.data(), K, step_seed, base_pos);
        res.accepted_drafts = a;
        if (a == K) {
            const float* p_bon = target_logits + static_cast<size_t>(K) * V;
            for (int r = 0; r < world_size; ++r) {
                int off = 0, len = 0;
                shard_range(r, off, len);
                sh_res[static_cast<size_t>(r)] = compute_shard_bonus_cpu(
                    p_bon + off, len, off, inv_tp, step_seed, base_pos + static_cast<uint64_t>(K));
            }
            merge_residual_shards(sh_res.data(), world_size, nullptr, &res.final_token);
        } else {
            const float* p_row = target_logits + static_cast<size_t>(a) * V;
            const float* q_row = draft_logits + static_cast<size_t>(a) * V;
            for (int r = 0; r < world_size; ++r) {
                int off = 0, len = 0;
                shard_range(r, off, len);
                sh_res[static_cast<size_t>(r)] = compute_shard_residual_and_mass_cpu(
                    p_row + off, q_row + off, len, off, inv_tp, inv_tq,
                    0.0 /* log(1.0) */, res.log_z_p[static_cast<size_t>(a)],
                    res.log_z_q[static_cast<size_t>(a)],
                    step_seed, base_pos + static_cast<uint64_t>(a));
            }
            double s_a = 0.0;
            merge_residual_shards(sh_res.data(), world_size, &s_a, &res.final_token);
            res.S[static_cast<size_t>(a)] = s_a;
            if (res.final_token < 0) {
                // Ultra-rare numerical underflow fallback (p_a ~= q_a): exact draw from p_a
                for (int r = 0; r < world_size; ++r) {
                    int off = 0, len = 0;
                    shard_range(r, off, len);
                    sh_res[static_cast<size_t>(r)] = compute_shard_bonus_cpu(
                        p_row + off, len, off, inv_tp, step_seed,
                        base_pos + static_cast<uint64_t>(a), kDomainVerifyResidual);
                }
                merge_residual_shards(sh_res.data(), world_size, nullptr, &res.final_token);
            }
        }
        return res;
    }

    // Exact Block Verification (Sun et al. 2024 / ICLR'25):
    // Round 2 computes S_j AND local residual Gumbel-max winners for j=0..K-1 plus bonus j=K in 1 pass!
    std::vector<int32_t> cand_tok(static_cast<size_t>(K + 1), -1);
    for (int j = 0; j < K; ++j) {
        const float* p_row = target_logits + static_cast<size_t>(j) * V;
        const float* q_row = draft_logits + static_cast<size_t>(j) * V;
        for (int r = 0; r < world_size; ++r) {
            int off = 0, len = 0;
            shard_range(r, off, len);
            sh_res[static_cast<size_t>(r)] = compute_shard_residual_and_mass_cpu(
                p_row + off, q_row + off, len, off, inv_tp, inv_tq,
                log_w[static_cast<size_t>(j)],
                res.log_z_p[static_cast<size_t>(j)],
                res.log_z_q[static_cast<size_t>(j)],
                step_seed, base_pos + static_cast<uint64_t>(j));
        }
        merge_residual_shards(
            sh_res.data(), world_size,
            &res.S[static_cast<size_t>(j)],
            &cand_tok[static_cast<size_t>(j)]);
    }
    {
        const float* p_bon = target_logits + static_cast<size_t>(K) * V;
        for (int r = 0; r < world_size; ++r) {
            int off = 0, len = 0;
            shard_range(r, off, len);
            sh_res[static_cast<size_t>(r)] = compute_shard_bonus_cpu(
                p_bon + off, len, off, inv_tp, step_seed, base_pos + static_cast<uint64_t>(K));
        }
        merge_residual_shards(sh_res.data(), world_size, nullptr, &cand_tok[static_cast<size_t>(K)]);
    }

    const int32_t a = decide_block_accept_depth(res.w.data(), res.S.data(), K, step_seed, base_pos, log_w.data());
    res.accepted_drafts = a;
    res.final_token = cand_tok[static_cast<size_t>(a)];
    if (res.final_token < 0) {
        const float* p_row = target_logits + static_cast<size_t>(a) * V;
        for (int r = 0; r < world_size; ++r) {
            int off = 0, len = 0;
            shard_range(r, off, len);
            sh_res[static_cast<size_t>(r)] = compute_shard_bonus_cpu(
                p_row + off, len, off, inv_tp, step_seed,
                base_pos + static_cast<uint64_t>(a), kDomainVerifyResidual);
        }
        merge_residual_shards(sh_res.data(), world_size, nullptr, &res.final_token);
    }
    return res;
}

// ============================================================================
// Pass 12C: GPU-Resident 2-Round Distributed Block-Verify Records
//   (Trivially copyable POD structs shared across Host & CUDA Device)
// ============================================================================

struct DeviceBlockVerifyR1Slot {
    double  log_z_p[kBvMaxK]{};      // global FP64 logZ_p[0..K-1]
    double  log_z_q[kBvMaxK]{};      // global FP64 logZ_q[0..K-1]
    double  log_p_x[kBvMaxK]{};      // global FP64 log p_j(X_j)
    double  log_q_x[kBvMaxK]{};      // global FP64 log q_j(X_j)
    double  w[kBvMaxK + 1]{};        // Sun et al. w[0..K], w[0] = 1.0
    double  log_w[kBvMaxK + 1]{};    // exact log_w[0..K], log_w[0] = 0.0
    double  u_acc[kBvMaxK + 1]{};    // exact causal acceptance uniforms BVU1 [0..K]
    int32_t k_slot             = 0;  // proposed draft count K in [0..kBvMaxK]
    int32_t token_accept_depth = 0;  // exact Leviathan token-mode accept depth in [0..K]
};

struct DeviceBlockVerifyResult {
    int32_t accepted_count          = 0;  // tau in [0..K]
    int32_t correction_or_bonus_tok = -1; // residual winner (tau < K) or bonus winner (tau == K)
    int32_t proposed_count          = 0;  // K in [0..kBvMaxK]
    int32_t needs_fallback          = 0;  // 1 iff correction_or_bonus_tok < 0 (degenerate zero residual)
    int32_t fork_sib_bonus_tok      = -1; // Pass 15J: exact target bonus token for fork sibling row (<0 if unused)
    int32_t pad0                    = 0;  // explicit 8-byte alignment for double arrays
    double  w[kBvMaxK + 1]{};             // exact w[0..K]
    double  log_w[kBvMaxK + 1]{};         // exact log_w[0..K]
    double  residual_mass[kBvMaxK + 1]{}; // exact S[0..K-1], residual_mass[K] = 0.0
};

// ============================================================================
// Pass 12C: Exact Block Acceptance Telemetry, Off-Policy Identities &
//   Strictly-Causal Online Proposal Calibration (100% Lossless!)
// ============================================================================

struct BlockAcceptanceTelemetry {
    double  w[9]{};             // w[0..K], w[0] = 1.0
    double  residual_mass[8]{}; // S[0..K-1]
    float   confidence[8]{};    // optional draft confidence per depth [0..K-1]
    int32_t proposed = 0;       // K in [0..8]
    int32_t accepted = 0;       // accepted draft count tau in [0..K]
};

inline BlockAcceptanceTelemetry telemetry_from_device_result(
    const DeviceBlockVerifyResult& r,
    const float* confidence = nullptr
) noexcept {
    BlockAcceptanceTelemetry tel{};
    const int K = (r.proposed_count < 0) ? 0 : ((r.proposed_count > kBvMaxK) ? kBvMaxK : r.proposed_count);
    tel.proposed = K;
    tel.accepted = (r.accepted_count < 0) ? 0 : ((r.accepted_count > K) ? K : r.accepted_count);
    tel.w[0] = 1.0;
    for (int j = 1; j <= K; ++j) {
        tel.w[j] = bv_clamp01(r.w[j]);
    }
    for (int j = 0; j < K; ++j) {
        tel.residual_mass[j] = (bv_isfinite(r.residual_mass[j]) && r.residual_mass[j] > 0.0)
            ? r.residual_mass[j]
            : 0.0;
        tel.confidence[j] = (confidence && std::isfinite(confidence[j]))
            ? std::max(0.0f, std::min(1.0f, confidence[j]))
            : 0.0f;
    }
    return tel;
}

// Exact Sun et al. (2024) Rao-Blackwellized expected emitted tokens per step:
//   E[N] = 1 + sum_{j=1..K} E[w_j]
// Strictly unbiased for E[1 + tau] with strictly lower variance than 1 + accepted!
DS41_BV_HD double expected_tokens_from_w(const double* w, int K) noexcept {
    if (!w || K <= 0) return 1.0;
    const int k_clamped = (K > kBvMaxK) ? kBvMaxK : K;
    double sum = 1.0;
    for (int j = 1; j <= k_clamped; ++j) {
        sum += bv_clamp01(w[j]);
    }
    return sum;
}

// Exact marginal expected token gain from verifying a strictly-causal sibling `s`
// at depth `j` (chosen solely from prefix X_{0..j-1}):
//   Delta N_j = P(tau = j AND Y_j = s | X_{0..j-1}) = r_j(s) = max(0.0, w_j * p_j(s) - q_j(s))
DS41_BV_HD double compute_causal_residual_sibling_gain(
    double w_j,
    double p_s,
    double q_s
) noexcept {
    if (!bv_isfinite(w_j) || !bv_isfinite(p_s) || !bv_isfinite(q_s)) return 0.0;
    const double w = bv_clamp01(w_j);
    const double p = bv_clamp01(p_s);
    const double q = bv_clamp01(q_s);
    const double r = w * p - q;
    return (r > 0.0) ? r : 0.0;
}

struct ProposalCalibratorConfig {
    float   init_base_scale = 1.0f;
    float   init_mk_scale   = 1.0f;
    float   base_min        = 0.65f;
    float   base_max        = 1.35f;
    float   mk_min          = 0.40f;
    float   mk_max          = 1.60f;
    float   probe_delta     = 0.05f; // symmetric finite-difference probe amplitude
    float   learning_rate   = 0.04f; // bounded ascent rate on dE[N]/d(scale)
    float   max_step        = 0.05f; // hard per-update scale delta clamp
    double  ema_alpha       = 0.05;  // EMA decay for tracked per-depth E[w_j]
    int32_t warmup_steps    = 4;     // steps at initial scales before first probe
    int32_t window_steps    = 4;     // steps per (+delta / -delta) causal probe arm
    bool    enable_online   = true;  // false => passive telemetry tracking only
};

// Strictly-causal online/offline proposal calibrator for DSpark `(base_scale, mk_scale)`.
//
// Causality contract (100% lossless target distribution!):
//   - `base_scale()` and `mk_scale()` are frozen for the ENTIRE draft+verify step `t`.
//   - `observe_step(tel)` is called strictly AFTER step `t` verification completes.
//   - Updates use only low-variance Rao-Blackwellized per-depth `E[w_j]` from completed
//     steps `0..t`, affecting ONLY step `t+1` onward (ZERO lookahead leakage!).
class CausalProposalCalibrator {
public:
    explicit CausalProposalCalibrator(const ProposalCalibratorConfig& cfg = ProposalCalibratorConfig{}) noexcept
        : cfg_(sanitize_config(cfg)) {
        reset();
    }

    void reset() noexcept {
        center_base_ = clamp_f(cfg_.init_base_scale, cfg_.base_min, cfg_.base_max);
        center_mk_   = clamp_f(cfg_.init_mk_scale, cfg_.mk_min, cfg_.mk_max);
        active_base_ = center_base_;
        active_mk_   = center_mk_;

        steps_observed_  = 0;
        updates_applied_ = 0;
        ema_exp_toks_    = 1.0;
        ema_acc_toks_    = 1.0;
        has_ema_toks_    = false;

        ema_w_[0] = 1.0;
        depth_counts_[0] = 0;
        for (int j = 1; j <= kBvMaxK; ++j) {
            ema_w_[j] = 0.0;
            depth_counts_[j] = 0;
        }
        for (int j = 0; j < kBvMaxK; ++j) {
            ema_res_mass_[j] = 0.0;
            res_counts_[j] = 0;
        }

        probe_axis_      = 0; // 0 = base_scale, 1 = mk_scale
        probe_phase_     = 0; // 0 = warmup, 1 = +delta arm, 2 = -delta arm
        arm_steps_       = 0;
        arm_plus_scale_  = center_base_;
        arm_minus_scale_ = center_base_;
        clear_arm_stats();
    }

    static double expected_tokens_from_w(const double* w, int K) noexcept {
        return ::ds41::bverify::expected_tokens_from_w(w, K);
    }

    // Exact off-policy average expected tokens `1 + sum_{j=1..K} E[w_j]` over a logged trace.
    static double evaluate_offline_expected_tokens(
        const BlockAcceptanceTelemetry* trace,
        size_t count
    ) noexcept {
        if (!trace || count == 0) return 1.0;
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            sum += expected_tokens_from_w(trace[i].w, trace[i].proposed);
        }
        return sum / static_cast<double>(count);
    }

    // Frozen scales for the current draft step (strictly const, zero side effects).
    float base_scale() const noexcept { return active_base_; }
    float mk_scale() const noexcept { return active_mk_; }
    float center_base_scale() const noexcept { return center_base_; }
    float center_mk_scale() const noexcept { return center_mk_; }

    uint64_t steps_observed() const noexcept { return steps_observed_; }
    uint64_t updates_applied() const noexcept { return updates_applied_; }

    double ema_w(int depth) const noexcept {
        if (depth == 0) return 1.0;
        if (depth < 0 || depth > kBvMaxK) return 0.0;
        return ema_w_[depth];
    }

    uint64_t depth_count(int depth) const noexcept {
        if (depth < 0 || depth > kBvMaxK) return 0;
        return depth_counts_[depth];
    }

    double ema_residual_mass(int depth) const noexcept {
        if (depth < 0 || depth >= kBvMaxK) return 0.0;
        return ema_res_mass_[depth];
    }

    double ema_expected_tokens() const noexcept { return ema_exp_toks_; }
    double ema_accepted_tokens() const noexcept { return ema_acc_toks_; }

    // Off-policy expected tokens reconstructed from tracked per-depth E[w_j].
    double estimated_expected_tokens(int K) const noexcept {
        const int kc = (K < 0) ? 0 : ((K > kBvMaxK) ? kBvMaxK : K);
        double sum = 1.0;
        for (int j = 1; j <= kc; ++j) {
            if (depth_counts_[j] > 0) sum += ema_w_[j];
        }
        return sum;
    }

    // Must be called strictly AFTER step completion. Updates tracked E[w_j] and,
    // at probe-window boundaries, computes bounded causal updates for the NEXT step.
    void observe_step(const BlockAcceptanceTelemetry& tel) noexcept {
        const int K = (tel.proposed < 0) ? 0 : ((tel.proposed > kBvMaxK) ? kBvMaxK : tel.proposed);
        const int acc = (tel.accepted < 0) ? 0 : ((tel.accepted > K) ? K : tel.accepted);

        double clean_w[kBvMaxK + 1];
        clean_w[0] = 1.0;
        for (int j = 1; j <= K; ++j) {
            clean_w[j] = bv_clamp01(tel.w[j]);
        }

        const double exp_toks = expected_tokens_from_w(clean_w, K);
        const double acc_toks = 1.0 + static_cast<double>(acc);

        ++steps_observed_;
        depth_counts_[0] = steps_observed_;
        if (!has_ema_toks_) {
            ema_exp_toks_ = exp_toks;
            ema_acc_toks_ = acc_toks;
            has_ema_toks_ = true;
        } else {
            ema_exp_toks_ = (1.0 - cfg_.ema_alpha) * ema_exp_toks_ + cfg_.ema_alpha * exp_toks;
            ema_acc_toks_ = (1.0 - cfg_.ema_alpha) * ema_acc_toks_ + cfg_.ema_alpha * acc_toks;
        }

        for (int j = 1; j <= K; ++j) {
            if (depth_counts_[j] == 0) {
                ema_w_[j] = clean_w[j];
            } else {
                ema_w_[j] = (1.0 - cfg_.ema_alpha) * ema_w_[j] + cfg_.ema_alpha * clean_w[j];
            }
            ++depth_counts_[j];
        }
        for (int j = 0; j < K; ++j) {
            const double sm = (bv_isfinite(tel.residual_mass[j]) && tel.residual_mass[j] > 0.0)
                ? tel.residual_mass[j]
                : 0.0;
            if (res_counts_[j] == 0) {
                ema_res_mass_[j] = sm;
            } else {
                ema_res_mass_[j] = (1.0 - cfg_.ema_alpha) * ema_res_mass_[j] + cfg_.ema_alpha * sm;
            }
            ++res_counts_[j];
        }

        if (!cfg_.enable_online || K <= 0) {
            return;
        }

        if (probe_phase_ == 0) {
            // Warmup phase at initial scales
            ++arm_steps_;
            if (arm_steps_ >= cfg_.warmup_steps) {
                arm_steps_ = 0;
                clear_arm_stats();
                start_plus_arm();
            }
            return;
        }

        if (probe_phase_ == 1) {
            // Accumulate +delta arm per-depth E[w_j]
            for (int j = 1; j <= K; ++j) {
                plus_w_sum_[j] += clean_w[j];
                ++plus_w_cnt_[j];
            }
            ++arm_steps_;
            if (arm_steps_ >= cfg_.window_steps) {
                arm_steps_ = 0;
                start_minus_arm();
            }
            return;
        }

        // probe_phase_ == 2: accumulate -delta arm per-depth E[w_j], then update center
        for (int j = 1; j <= K; ++j) {
            minus_w_sum_[j] += clean_w[j];
            ++minus_w_cnt_[j];
        }
        ++arm_steps_;
        if (arm_steps_ >= cfg_.window_steps) {
            apply_paired_update();
            arm_steps_ = 0;
            probe_axis_ = 1 - probe_axis_;
            clear_arm_stats();
            start_plus_arm();
        }
    }

private:
    static float clamp_f(float v, float lo, float hi) noexcept {
        if (!std::isfinite(v)) return lo;
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    static ProposalCalibratorConfig sanitize_config(ProposalCalibratorConfig c) noexcept {
        if (!std::isfinite(c.base_min) || c.base_min <= 0.05f) c.base_min = 0.65f;
        if (!std::isfinite(c.base_max) || c.base_max < c.base_min) c.base_max = std::max(c.base_min, 1.35f);
        if (!std::isfinite(c.mk_min) || c.mk_min < 0.0f) c.mk_min = 0.40f;
        if (!std::isfinite(c.mk_max) || c.mk_max < c.mk_min) c.mk_max = std::max(c.mk_min, 1.60f);
        c.init_base_scale = clamp_f(c.init_base_scale, c.base_min, c.base_max);
        c.init_mk_scale   = clamp_f(c.init_mk_scale, c.mk_min, c.mk_max);
        if (!std::isfinite(c.probe_delta) || c.probe_delta < 1e-4f) c.probe_delta = 0.05f;
        if (!std::isfinite(c.learning_rate) || c.learning_rate < 0.0f) c.learning_rate = 0.04f;
        if (!std::isfinite(c.max_step) || c.max_step < 0.0f) c.max_step = 0.05f;
        if (!std::isfinite(c.ema_alpha) || c.ema_alpha <= 0.0 || c.ema_alpha > 1.0) c.ema_alpha = 0.05;
        if (c.warmup_steps < 0) c.warmup_steps = 0;
        if (c.window_steps < 1) c.window_steps = 1;
        return c;
    }

    void clear_arm_stats() noexcept {
        for (int j = 0; j <= kBvMaxK; ++j) {
            plus_w_sum_[j]  = 0.0;
            minus_w_sum_[j] = 0.0;
            plus_w_cnt_[j]  = 0;
            minus_w_cnt_[j] = 0;
        }
    }

    void start_plus_arm() noexcept {
        probe_phase_ = 1;
        if (probe_axis_ == 0) {
            arm_plus_scale_ = clamp_f(center_base_ + cfg_.probe_delta, cfg_.base_min, cfg_.base_max);
            active_base_ = arm_plus_scale_;
            active_mk_   = center_mk_;
        } else {
            arm_plus_scale_ = clamp_f(center_mk_ + cfg_.probe_delta, cfg_.mk_min, cfg_.mk_max);
            active_base_ = center_base_;
            active_mk_   = arm_plus_scale_;
        }
    }

    void start_minus_arm() noexcept {
        probe_phase_ = 2;
        if (probe_axis_ == 0) {
            arm_minus_scale_ = clamp_f(center_base_ - cfg_.probe_delta, cfg_.base_min, cfg_.base_max);
            active_base_ = arm_minus_scale_;
            active_mk_   = center_mk_;
        } else {
            arm_minus_scale_ = clamp_f(center_mk_ - cfg_.probe_delta, cfg_.mk_min, cfg_.mk_max);
            active_base_ = center_base_;
            active_mk_   = arm_minus_scale_;
        }
    }

    void apply_paired_update() noexcept {
        const double span = static_cast<double>(arm_plus_scale_) - static_cast<double>(arm_minus_scale_);
        if (span <= 1e-6) return;

        // Compare matched depths j present in both +delta and -delta arms (immune to variable K!)
        double score_plus = 0.0;
        double score_minus = 0.0;
        int matched = 0;
        for (int j = 1; j <= kBvMaxK; ++j) {
            if (plus_w_cnt_[j] > 0 && minus_w_cnt_[j] > 0) {
                score_plus  += plus_w_sum_[j] / static_cast<double>(plus_w_cnt_[j]);
                score_minus += minus_w_sum_[j] / static_cast<double>(minus_w_cnt_[j]);
                ++matched;
            }
        }
        if (matched == 0) return;

        const double grad = (score_plus - score_minus) / span;
        const double raw_delta = static_cast<double>(cfg_.learning_rate) * grad;
        const double max_d = static_cast<double>(cfg_.max_step);
        const double bounded_delta = (raw_delta > max_d) ? max_d : ((raw_delta < -max_d) ? -max_d : raw_delta);

        if (probe_axis_ == 0) {
            center_base_ = clamp_f(
                static_cast<float>(static_cast<double>(center_base_) + bounded_delta),
                cfg_.base_min, cfg_.base_max);
        } else {
            center_mk_ = clamp_f(
                static_cast<float>(static_cast<double>(center_mk_) + bounded_delta),
                cfg_.mk_min, cfg_.mk_max);
        }
        ++updates_applied_;
    }

    ProposalCalibratorConfig cfg_{};
    float center_base_ = 1.0f;
    float center_mk_   = 1.0f;
    float active_base_ = 1.0f;
    float active_mk_   = 1.0f;

    uint64_t steps_observed_  = 0;
    uint64_t updates_applied_ = 0;
    double   ema_exp_toks_    = 1.0;
    double   ema_acc_toks_    = 1.0;
    bool     has_ema_toks_    = false;

    double   ema_w_[kBvMaxK + 1]{};
    uint64_t depth_counts_[kBvMaxK + 1]{};
    double   ema_res_mass_[kBvMaxK]{};
    uint64_t res_counts_[kBvMaxK]{};

    int32_t probe_axis_      = 0;
    int32_t probe_phase_     = 0;
    int32_t arm_steps_       = 0;
    float   arm_plus_scale_  = 1.0f;
    float   arm_minus_scale_ = 1.0f;
    double  plus_w_sum_[kBvMaxK + 1]{};
    double  minus_w_sum_[kBvMaxK + 1]{};
    uint32_t plus_w_cnt_[kBvMaxK + 1]{};
    uint32_t minus_w_cnt_[kBvMaxK + 1]{};
};

// ============================================================================
// Pass 19A: Exact Compensated Double-Double (106-bit) Empty-Residual Repair
//   Eliminates non-exact unconditional-target fallback when FP64 logZ/exp
//   rounding produces zero positive residual entries at depth a < K (`TVD = 0`).
// ============================================================================

struct DoubleDouble {
    double hi = 0.0;
    double lo = 0.0;
};

DS41_BV_HD DoubleDouble dd_two_sum(double a, double b) noexcept {
    const double s  = a + b;
    const double bb = s - a;
    const double e  = (a - (s - bb)) + (b - bb);
    return {s, e};
}

DS41_BV_HD DoubleDouble dd_quick_two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double e = b - (s - a);
    return {s, e};
}

DS41_BV_HD DoubleDouble dd_add(DoubleDouble x, DoubleDouble y) noexcept {
    const DoubleDouble s = dd_two_sum(x.hi, y.hi);
    const DoubleDouble t = dd_two_sum(x.lo, y.lo);
    const DoubleDouble c = dd_quick_two_sum(s.hi, s.lo + t.hi);
    return dd_quick_two_sum(c.hi, c.lo + t.lo);
}

DS41_BV_HD DoubleDouble dd_sub(DoubleDouble x, DoubleDouble y) noexcept {
    return dd_add(x, {-y.hi, -y.lo});
}

DS41_BV_HD DoubleDouble dd_two_prod(double a, double b) noexcept {
    const double p = a * b;
#if defined(__CUDA_ARCH__)
    const double e = fma(a, b, -p);
#else
    const double e = std::fma(a, b, -p);
#endif
    return {p, e};
}

DS41_BV_HD DoubleDouble dd_mul(DoubleDouble x, DoubleDouble y) noexcept {
    const DoubleDouble p = dd_two_prod(x.hi, y.hi);
    const double e = p.lo + (x.hi * y.lo + x.lo * y.hi);
    return dd_quick_two_sum(p.hi, e);
}

DS41_BV_HD DoubleDouble dd_div(DoubleDouble x, DoubleDouble y) noexcept {
    if (y.hi == 0.0) return {0.0, 0.0};
    const double q1 = x.hi / y.hi;
    const DoubleDouble r = dd_sub(x, dd_mul({q1, 0.0}, y));
    const double q2 = r.hi / y.hi;
    const DoubleDouble r2 = dd_sub(r, dd_mul({q2, 0.0}, y));
    const double q3 = r2.hi / y.hi;
    const DoubleDouble s = dd_quick_two_sum(q1, q2);
    return dd_add(s, {q3, 0.0});
}

// Trivially-copyable 32-byte shard sum_exp record in double-double precision (RoCE safe!)
struct ShardDdSumExp {
    double max_x  = -1e300;
    double sum_hi = 0.0;
    double sum_lo = 0.0;
    double pad0   = 0.0;
};
static_assert(sizeof(ShardDdSumExp) == 32, "ShardDdSumExp must be 32 bytes");

inline ShardDdSumExp compute_shard_dd_sum_exp_cpu(
    const float* logits_local,
    int32_t V_local,
    double inv_temp
) noexcept {
    ShardDdSumExp out{};
    if (!logits_local || V_local <= 0 || !bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        return out;
    }
    double mx = -bv_pos_inf();
    for (int32_t v = 0; v < V_local; ++v) {
        const float lf = logits_local[v];
        if (!bv_isfinite(lf)) continue;
        const double x = static_cast<double>(lf) * inv_temp;
        if (x > mx) mx = x;
    }
    if (!bv_isfinite(mx)) return out;
    DoubleDouble sum{0.0, 0.0};
    for (int32_t v = 0; v < V_local; ++v) {
        const float lf = logits_local[v];
        if (!bv_isfinite(lf)) continue;
        const double dx = static_cast<double>(lf) * inv_temp - mx;
        if (dx > -745.0) {
            sum = dd_add(sum, {bv_exp(dx), 0.0});
        }
    }
    out.max_x  = mx;
    out.sum_hi = sum.hi;
    out.sum_lo = sum.lo;
    return out;
}

inline void merge_dd_sum_exp_shards(
    const ShardDdSumExp* shards,
    int world_size,
    double& out_global_max,
    DoubleDouble& out_Z
) noexcept {
    out_global_max = -bv_pos_inf();
    out_Z = {0.0, 0.0};
    if (!shards || world_size <= 0) return;
    double gmax = -bv_pos_inf();
    for (int r = 0; r < world_size; ++r) {
        if (bv_isfinite(shards[r].max_x) && shards[r].max_x > gmax) {
            gmax = shards[r].max_x;
        }
    }
    if (!bv_isfinite(gmax)) return;
    DoubleDouble tot{0.0, 0.0};
    for (int r = 0; r < world_size; ++r) {
        if (!bv_isfinite(shards[r].max_x)) continue;
        const double dx = shards[r].max_x - gmax;
        if (dx > -745.0) {
            const DoubleDouble sc = {bv_exp(dx), 0.0};
            tot = dd_add(tot, dd_mul({shards[r].sum_hi, shards[r].sum_lo}, sc));
        }
    }
    out_global_max = gmax;
    out_Z = tot;
}

// Compute exact 106-bit double-double residual shard for PureNeural (sam_kind=0),
// Mixture (sam_kind=1), or PointMass (sam_kind=2). Returns `ShardResidualCand`
// ready for canonical `merge_residual_shards` across W = 1..4 ranks.
// Also records `out_max_abs_diff` (max_v |w*p(v) - q(v)|) to distinguish genuine
// tiny positive residuals from exact mathematical identity `p == q`!
inline ShardResidualCand compute_shard_dd_residual_cpu(
    const float* p_logits_local,
    const float* q_logits_local, // nullable when sam_kind == 2
    int32_t V_local,
    int32_t vocab_off,
    double inv_tp,
    double inv_tq,
    DoubleDouble w_dd,
    double global_max_p,
    DoubleDouble Z_p,
    double global_max_q,
    DoubleDouble Z_q,
    uint8_t sam_kind,
    int32_t sam_tok,
    double sam_alpha,
    uint64_t step_seed,
    uint64_t pos,
    double* out_max_abs_diff = nullptr
) noexcept {
    ShardResidualCand out{};
    out.res_mass  = 0.0;
    out.res_score = -1e300;
    out.res_id    = -1;
    if (out_max_abs_diff) *out_max_abs_diff = 0.0;
    if (!p_logits_local || V_local <= 0 || !(Z_p.hi > 0.0) || !bv_isfinite(global_max_p)) {
        return out;
    }
    const bool is_pm  = (sam_kind == 2u);
    const bool is_mix = (sam_kind == 1u) && (sam_tok >= 0) &&
                        bv_isfinite(sam_alpha) && (sam_alpha > 0.0) && (sam_alpha < 1.0);
    if (!is_pm && (!q_logits_local || !(Z_q.hi > 0.0) || !bv_isfinite(global_max_q))) {
        return out;
    }

    const DoubleDouble one_minus_a_dd = is_mix ? dd_sub({1.0, 0.0}, {sam_alpha, 0.0}) : DoubleDouble{1.0, 0.0};
    const DoubleDouble alpha_dd       = is_mix ? DoubleDouble{sam_alpha, 0.0} : DoubleDouble{0.0, 0.0};
    DoubleDouble mass_dd{0.0, 0.0};
    double max_adiff = 0.0;
    double best_s = -1e300;
    int32_t best_id = -1;

    for (int32_t v = 0; v < V_local; ++v) {
        const int32_t gid = vocab_off + v;
        const float lp_f = p_logits_local[v];
        DoubleDouble pv{0.0, 0.0};
        if (bv_isfinite(lp_f)) {
            const double dxp = static_cast<double>(lp_f) * inv_tp - global_max_p;
            if (dxp > -745.0) {
                pv = dd_div({bv_exp(dxp), 0.0}, Z_p);
            }
        }
        const DoubleDouble wp = dd_mul(w_dd, pv);

        DoubleDouble qv{0.0, 0.0};
        if (is_pm) {
            if (gid == sam_tok) {
                // Strictly zero residual at point-mass token
                const DoubleDouble ad = dd_sub(wp, {1.0, 0.0});
                const double aabs = std::fabs(ad.hi);
                if (aabs > max_adiff) max_adiff = aabs;
                continue;
            }
            qv = {0.0, 0.0};
        } else {
            const float lq_f = q_logits_local[v];
            DoubleDouble qd{0.0, 0.0};
            if (bv_isfinite(lq_f)) {
                const double dxq = static_cast<double>(lq_f) * inv_tq - global_max_q;
                if (dxq > -745.0) {
                    qd = dd_div({bv_exp(dxq), 0.0}, Z_q);
                }
            }
            if (is_mix) {
                qv = dd_mul(one_minus_a_dd, qd);
                if (gid == sam_tok) {
                    qv = dd_add(qv, alpha_dd);
                }
            } else {
                qv = qd;
            }
        }

        const DoubleDouble diff = dd_sub(wp, qv);
        const double aabs = std::fabs(diff.hi);
        if (aabs > max_adiff) max_adiff = aabs;
        if (diff.hi > 0.0 || (diff.hi == 0.0 && diff.lo > 0.0)) {
            const double r_val = (diff.hi > 0.0) ? diff.hi : diff.lo;
            mass_dd = dd_add(mass_dd, diff);
            const double g = philox_verify_gumbel_f64(
                step_seed, pos, static_cast<uint32_t>(gid), kDomainVerifyResidual);
            const double sc = bv_log(r_val) + g;
            if (best_id < 0 || sc > best_s || (sc == best_s && gid < best_id)) {
                best_s = sc;
                best_id = gid;
            }
        }
    }

    out.res_mass  = (mass_dd.hi > 0.0) ? mass_dd.hi : 0.0;
    out.res_score = (best_id >= 0) ? best_s : -1e300;
    out.res_id    = best_id;
    if (out_max_abs_diff) *out_max_abs_diff = max_adiff;
    return out;
}

} // namespace bverify
} // namespace ds41
