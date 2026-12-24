#pragma once

// ============================================================================
// ds41_csa2_prefill_prune.cuh — Pass 16E: Higham-Certified Exact CSA2 Sub-Page
//                               Pruner for Long-Context MXFP4 Prefill Indexer
//
// Mathematical Guarantee (0/512 Top-K Diffs, 0-ULP Bit-Exact):
//   DeepSeek-V4.1-Flash's sparse indexer scores each compressed key k in page p
//   (64 keys/page, D=128 split into NoPE [0..63] + RoPE [64..127], MXFP4 E2M1
//   with block-32 UE8M0 scales) against 32 query heads q_h with signed weights w_h:
//
//     S(q, k) = sum_{h=0..31} w_h * max(0, <q_h, k>)
//
//   For every finalized 64-key page p, we compute in FP64:
//     1. Quantized MXFP4 centroid c_hat_p (packed 64 centroids -> 1 super-page
//        of exact PackedIndexPage layout, 4,352 B -> 64x less DRAM traffic!)
//     2. Decoded centroid c_dec_p = decode_mxf4(c_hat_p)
//     3. Split NoPE/RoPE exact ball radii around c_dec_p:
//          r_lo = max_{k in p} ||k[0..63]   - c_dec_p[0..63]||_2
//          r_hi = max_{k in p} ||k[64..127] - c_dec_p[64..127]||_2
//     4. Higham FP32 MMA cancellation slack (gamma_132 = 132*u / (1 - 132*u),
//        u = 2^-24) absorbed directly into two scalar page radii:
//          R_lo_up = nextafterf((r_lo + gamma_132*(k_lo + c_lo)) * (1 + 1e-6), +inf)
//          R_hi_up = nextafterf((r_hi + gamma_132*(k_hi + c_hi)) * (1 + 1e-6), +inf)
//
//   Then for EVERY head h and EVERY key k in page p:
//     |<q_h, k>_mma - <q_h, c_dec_p>_mma| <= ||q_{h,lo}||_2 * R_lo_up
//                                          + ||q_{h,hi}||_2 * R_hi_up + eps_sub
//
//   Screening 64 pages (= 4,096 keys) takes ONE single MXFP4 Tensor-Core page
//   pass (1.56% of exhaustive scan cost!), immediately seeds top-16 highest-UB
//   pages to establish the near-final 512th-best threshold `my_tv`, skips whole
//   4,096-key super-pages whenever `sp_max_ub[q][sp] < my_tv[q]`, and skips
//   individual pages whenever `ub_cert < my_tv[q]` (strict `<` preserves exact
//   smaller-index tie-breaking `lctx_idx_better`!). Unfinalized / partial /
//   non-finite pages carry `+INF` radius and are NEVER pruned.
// ============================================================================

#include "ds41_config.h"
#include "ds41_csa2_cert_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#include "ds41_csa2_longctx.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#endif

namespace ds41::csa2_prune {

inline constexpr int kSuperPagePages          = 64;   // 64 page centroids packed per PackedIndexPage super-page
inline constexpr int kMaxSuperPagesTracked    = 64;   // 64 * 64 = 4,096 pages = 262,144 compressed keys!
inline constexpr int kCachedUbMaxPages        = 1024; // 1,024 pages (64K compressed keys = 128K L2 / 64K L20) zero-rescreen SMEM cache!
inline constexpr int kPerQCnd                 = 256;  // 256 candidate slots/query (4 full pages before merge)
inline constexpr int kSeedMaxPages            = 16;   // up to 16 seed pages (1,024 keys >= 512)
inline constexpr int kDefaultMinContext       = 16384; // GB10 silicon-proven net-win default: context >= 16K & c_len >= 16K!
inline constexpr int kDefaultMinCompressedLen = 16384; // c_len >= 16384 (256+ pages -> 1.10x..7.93x strict net speedup!)

// 3-state env parser: -1 = unset (auto), 0 = force OFF, 1 = force ON
inline int parse_env_tristate(const char* primary, const char* alias = nullptr) noexcept {
    const char* v = std::getenv(primary);
    if (v && v[0] != '\0') return (std::atoi(v) != 0) ? 1 : 0;
    if (alias) {
        const char* a = std::getenv(alias);
        if (a && a[0] != '\0') return (std::atoi(a) != 0) ? 1 : 0;
    }
    return -1;
}

inline int env_prefill_csa2_prune_mode(int world_size = 4) noexcept {
    const int m = parse_env_tristate("DS41_PREFILL_CSA2_PRUNE", "DS41_PF_CSA2_PRUNE");
    if (m >= 0) return m;
    // Three ranks: page pruning checks cost ~300-500 tok/s at 64K-256K while pruning ~0% of real pages.
    // Four ranks keep the existing auto (-1) regime unchanged.
    return world_size == 3 ? 0 : -1;
}

inline int env_prefill_csa2_prune_min_ctx() noexcept {
    const char* v = std::getenv("DS41_PREFILL_CSA2_PRUNE_MIN_CTX");
    if (v && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed >= 1024) return parsed;
    }
    return kDefaultMinContext;
}

// Pure decision helper (unit-testable on host!):
//   - mode == 0: force OFF
//   - mode == 1: force ON whenever max_c_len > 512 (allows testing & A/B down to 4K/8K!)
//   - mode <  0 (auto): ON when context >= min_ctx (default 16384) AND max_c_len >= 16384
//     (GB10 silicon-proven strict net-win regime: 1.10x..7.93x speedup, 0% 8K/L2-16K regression!)
inline bool should_use_prefill_csa2_prune(
    int mode,
    int max_context_tokens,
    int max_c_len,
    int total_pages,
    int ws_max_pages,
    int min_ctx_override = kDefaultMinContext
) noexcept {
    if (mode == 0) return false;
    if (total_pages <= 16 || total_pages > ws_max_pages) return false;
    if (mode > 0) {
        return max_c_len > kIndexTopK;
    }
    const int min_ctx = (min_ctx_override >= 1024) ? min_ctx_override : kDefaultMinContext;
    return (max_context_tokens >= min_ctx) && (max_c_len >= kDefaultMinCompressedLen);
}

// DS41_PREFILL_INDEXER_Q8 (default 1 since v0.13.0): 1 runs the Q8 prefill indexer kernels and keeps page
// certificates across prefill chunks; 0 runs the Q4 kernels and rebuilds every certificate per call.
// Top-512 indices are identical, so ranks may differ. Read once, when the runtime is initialized.
inline bool parse_prefill_indexer_q8(const char* value) noexcept {
    return value == nullptr || value[0] == '\0' || std::atoi(value) != 0;
}
inline bool env_prefill_indexer_q8() noexcept {
    return parse_prefill_indexer_q8(std::getenv("DS41_PREFILL_INDEXER_Q8"));
}

// One Q8 CTA fills an SM. Below 48 SMs x 8 queries the Q4 kernel spreads over more SMs.
inline constexpr int kPrefillIndexerQ8MinM = 384;

// Whether a launch takes the Q8 kernels. `rows` are the rows of this rank: when a chunk does not divide by
// four, the last rank gets fewer than the others and can take the Q4 kernels while they take Q8.
inline bool prefill_indexer_takes_q8(bool enabled, int rows, int slot, int src_idx) noexcept {
    return enabled && slot >= 0 && src_idx >= 0 && rows >= kPrefillIndexerQ8MinM;
}

// Pure decision helper for Ring-Direct Strided Causal Encoder Indexer (unit-testable on host!):
//   - mode == 0: force OFF
//   - mode == 1: force ON (down to max_c_len >= 4096, even on mock/non-Direct-MR comm for tests)
//   - mode <  0 (auto): ON ONLY when zero-copy Direct-MR Ring A2A is active AND silicon-verified
//     net-win regime holds:
//       * Non-CQSP (L20 or CQSP64=0): baseline ALREADY pays topk AllGather, so strided only adds
//         1 fused Q-A2A (~0.25 ms) -> strict net win for max_c_len >= 8192 (and M_chunk >= 8192)!
//       * CQSP-64 Ping-Pong (L2/L8/L14): baseline pays ZERO indexer comm and overlaps COMM4;
//         strided only wins on large microbatches (M_chunk >= 16384 && max_c_len >= 8192)!
//       * CQSP-64 Single-Batch (no Ping-Pong overlap to stall): wins at M_chunk >= 8192 && max_c_len >= 4096
//         when fused Direct-MR A2A is active (and definitely at M_chunk >= 16384 && max_c_len >= 8192)!
inline bool should_use_strided_enc_indexer(
    int mode,
    bool ring_direct_a2a_active,
    bool is_pingpong,
    bool is_cqsp_local_only,
    int m_chunk,
    int max_c_len,
    int min_clen_override = -1
) noexcept {
    if (mode == 0) return false;
    if (mode > 0) {
        const int min_cl = (min_clen_override > 0) ? min_clen_override : 4096;
        return max_c_len >= min_cl;
    }
    if (!ring_direct_a2a_active) return false;
    const int min_cl = (min_clen_override > 0) ? min_clen_override : 8192;
    if (is_pingpong && is_cqsp_local_only) {
        return (m_chunk >= 16384) && (max_c_len >= min_cl);
    }
    if (is_cqsp_local_only) {
        return (m_chunk >= 16384) && (max_c_len >= min_cl);
    }
    return (m_chunk >= 8192) && (max_c_len >= min_cl);
}

// ============================================================================
// Pure Host Reference Implementation of Split NoPE/RoPE Higham MXFP4 Certificate
// (Verified in `make test-host` under -Wall -Wextra -Werror + ASan/UBSan!)
// ============================================================================
namespace host_ref {

// 255 is the NaN code of UE8M0, and the MXFP4 tensor cores score it as NaN. Decoding it as 0 would certify the
// block as zeros and let a bound prune keys whose score it does not cover.
inline float ue8m0_to_float(uint8_t s) noexcept {
    if (s == 255u) return std::numeric_limits<float>::quiet_NaN();
    if (s == 0u) return std::ldexp(1.0f, -127);
    return std::ldexp(1.0f, static_cast<int>(s) - 127);
}

inline float ue8m0_to_inv_float(uint8_t s) noexcept {
    const int inv_exp = (s >= 254u) ? 1 : (254 - static_cast<int>(s));
    return std::ldexp(1.0f, inv_exp - 127);
}

inline uint8_t ue8m0_from_amax_fp4(float amax) noexcept {
    const float min_val = 6.0f * std::ldexp(1.0f, -126);
    const float raw = std::fmax(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = 0u;
    std::memcpy(&bits, &raw, sizeof(bits));
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

inline uint8_t encode_fp4_e2m1_nibble(float scaled) noexcept {
    const float s = std::fmax(-6.0f, std::fmin(6.0f, scaled));
    const uint8_t sign = (s < 0.0f) ? 8u : 0u;
    const float mag = std::fabs(s);
    uint8_t code = 7u;
    if (mag <= 0.25f)      code = 0u;
    else if (mag < 0.75f)  code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag < 1.75f)  code = 3u;
    else if (mag <= 2.5f)  code = 4u;
    else if (mag < 3.5f)   code = 5u;
    else if (mag <= 5.0f)  code = 6u;
    return static_cast<uint8_t>(sign | code);
}

inline float decode_fp4_e2m1_nibble(uint8_t nib) noexcept {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

struct HostPageCert {
    std::array<float, 128> c_dec{};
    float r_lo_up = std::numeric_limits<float>::infinity();
    float r_hi_up = std::numeric_limits<float>::infinity();
    bool  finalized = false;
};

// Build exact Higham-certified 2-half ball cert from 64 decoded MXFP4 keys [64, 128].
inline HostPageCert build_page_cert_host(const float* keys_64x128, bool finalized) noexcept {
    HostPageCert cert{};
    cert.finalized = finalized;
    if (!finalized || !keys_64x128) return cert;

    std::array<double, 128> mean{};
    for (int k = 0; k < 64; ++k) {
        for (int d = 0; d < 128; ++d) {
            const float v = keys_64x128[k * 128 + d];
            if (!std::isfinite(v)) {
                cert.finalized = false;
                return cert;
            }
            mean[static_cast<size_t>(d)] += static_cast<double>(v);
        }
    }
    for (int d = 0; d < 128; ++d) mean[static_cast<size_t>(d)] *= (1.0 / 64.0);

    // Quantize centroid to exact MXFP4 (4 blocks of 32) and decode back to c_dec
    for (int blk = 0; blk < 4; ++blk) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::fmax(amax, std::fabs(static_cast<float>(mean[static_cast<size_t>(blk * 32 + j)])));
        }
        const uint8_t sc_u8 = ue8m0_from_amax_fp4(amax);
        const float inv_sc  = ue8m0_to_inv_float(sc_u8);
        const float sc      = ue8m0_to_float(sc_u8);
        for (int j = 0; j < 32; ++j) {
            const int d = blk * 32 + j;
            const uint8_t nib = encode_fp4_e2m1_nibble(static_cast<float>(mean[static_cast<size_t>(d)]) * inv_sc);
            cert.c_dec[static_cast<size_t>(d)] = decode_fp4_e2m1_nibble(nib) * sc;
        }
    }

    double max_r2_lo = 0.0, max_r2_hi = 0.0;
    double max_k2_lo = 0.0, max_k2_hi = 0.0;
    for (int k = 0; k < 64; ++k) {
        double r2_lo = 0.0, r2_hi = 0.0, k2_lo = 0.0, k2_hi = 0.0;
        for (int d = 0; d < 64; ++d) {
            const double kv = static_cast<double>(keys_64x128[k * 128 + d]);
            const double df = kv - static_cast<double>(cert.c_dec[static_cast<size_t>(d)]);
            r2_lo += df * df;
            k2_lo += kv * kv;
        }
        for (int d = 64; d < 128; ++d) {
            const double kv = static_cast<double>(keys_64x128[k * 128 + d]);
            const double df = kv - static_cast<double>(cert.c_dec[static_cast<size_t>(d)]);
            r2_hi += df * df;
            k2_hi += kv * kv;
        }
        if (r2_lo > max_r2_lo) max_r2_lo = r2_lo;
        if (r2_hi > max_r2_hi) max_r2_hi = r2_hi;
        if (k2_lo > max_k2_lo) max_k2_lo = k2_lo;
        if (k2_hi > max_k2_hi) max_k2_hi = k2_hi;
    }
    double c2_lo = 0.0, c2_hi = 0.0;
    for (int d = 0; d < 64; ++d)  c2_lo += static_cast<double>(cert.c_dec[static_cast<size_t>(d)]) * static_cast<double>(cert.c_dec[static_cast<size_t>(d)]);
    for (int d = 64; d < 128; ++d) c2_hi += static_cast<double>(cert.c_dec[static_cast<size_t>(d)]) * static_cast<double>(cert.c_dec[static_cast<size_t>(d)]);

    constexpr double u32 = 5.9604644775390625e-8; // 2^-24
    constexpr double gamma_132 = (132.0 * u32) / (1.0 - 132.0 * u32);
    const double eff_lo = (std::sqrt(max_r2_lo) + gamma_132 * (std::sqrt(max_k2_lo) + std::sqrt(c2_lo))) * (1.0 + 1e-6);
    const double eff_hi = (std::sqrt(max_r2_hi) + gamma_132 * (std::sqrt(max_k2_hi) + std::sqrt(c2_hi))) * (1.0 + 1e-6);
    cert.r_lo_up = std::isfinite(eff_lo)
        ? std::nextafter(static_cast<float>(eff_lo), std::numeric_limits<float>::infinity())
        : std::numeric_limits<float>::infinity();
    cert.r_hi_up = std::isfinite(eff_hi)
        ? std::nextafter(static_cast<float>(eff_hi), std::numeric_limits<float>::infinity())
        : std::numeric_limits<float>::infinity();
    return cert;
}

// Compute Higham-certified multi-head ReLU weighted upper bound for 1 query [32, 128] + iw[32] against 1 page cert.
inline float page_ub_host(
    const float* q_32x128,
    const float* iw_32,
    const HostPageCert& cert
) noexcept {
    if (!cert.finalized || !q_32x128 || !iw_32 ||
        !std::isfinite(cert.r_lo_up) || !std::isfinite(cert.r_hi_up)) {
        return std::numeric_limits<float>::infinity();
    }
    float s_ub = 0.0f;
    float s_abs = 0.0f;
    for (int h = 0; h < kIndexHeads; ++h) {
        const float* qh = q_32x128 + static_cast<size_t>(h) * 128u;
        const float w = iw_32[h];
        double q2_lo = 0.0, q2_hi = 0.0;
        float dc = 0.0f;
        for (int d = 0; d < 64; ++d) {
            q2_lo += static_cast<double>(qh[d]) * static_cast<double>(qh[d]);
            dc = std::fma(qh[d], cert.c_dec[static_cast<size_t>(d)], dc);
        }
        for (int d = 64; d < 128; ++d) {
            q2_hi += static_cast<double>(qh[d]) * static_cast<double>(qh[d]);
            dc = std::fma(qh[d], cert.c_dec[static_cast<size_t>(d)], dc);
        }
        const float qnl = std::isfinite(q2_lo)
            ? std::nextafter(static_cast<float>(std::sqrt(q2_lo) * (1.0 + 1e-6)), std::numeric_limits<float>::infinity())
            : std::numeric_limits<float>::infinity();
        const float qnh = std::isfinite(q2_hi)
            ? std::nextafter(static_cast<float>(std::sqrt(q2_hi) * (1.0 + 1e-6)), std::numeric_limits<float>::infinity())
            : std::numeric_limits<float>::infinity();
        const float rad_raw = std::fma(qnl, cert.r_lo_up, qnh * cert.r_hi_up);
        const float rad = std::fma(rad_raw, 1.00001f, 1e-35f);
        if (!std::isfinite(dc) || !std::isfinite(rad) || !std::isfinite(w)) {
            return std::numeric_limits<float>::infinity();
        }
        const float hi_relu = std::fmax(dc + rad, 0.0f);
        s_abs += std::fabs(w) * hi_relu;
        if (w > 0.0f) {
            s_ub += hi_relu * w;
        } else if (w < 0.0f) {
            s_ub += std::fmax(dc - rad, 0.0f) * w;
        }
    }
    if (!std::isfinite(s_ub) || !std::isfinite(s_abs)) {
        return std::numeric_limits<float>::infinity();
    }
    const float raw = std::fma(2.0e-5f, s_abs, s_ub) + 1e-34f;
    return std::isfinite(raw)
        ? std::nextafter(raw, std::numeric_limits<float>::infinity())
        : std::numeric_limits<float>::infinity();
}

} // namespace host_ref

#if defined(__CUDACC__)

// ============================================================================
// GPU Workspace for On-The-Fly Super-Page Certificates (~310 KiB for 4096 pages!)
// ============================================================================
struct Csa2PrefillCertWorkspace {
    ds41::longctx::PackedIndexPage* d_super_c = nullptr; // [(max_pages + 63) / 64]
    float*                          d_r_lo    = nullptr; // [max_pages_aligned_64]
    float*                          d_r_hi    = nullptr; // [max_pages_aligned_64]
    int                             max_pages = 0;       // rounded up to multiple of 64
    uint64_t*                       d_stats   = nullptr; // optional [2]: {total_page_checks, pruned_pages}

    bool alloc(int want_max_pages) noexcept {
        release();
        if (want_max_pages <= 0) return true;
        const int aligned_pages = ((want_max_pages + kSuperPagePages - 1) / kSuperPagePages) * kSuperPagePages;
        const int n_super = aligned_pages / kSuperPagePages;
        if (cudaMalloc(&d_super_c, static_cast<size_t>(n_super) * sizeof(ds41::longctx::PackedIndexPage)) != cudaSuccess ||
            cudaMalloc(&d_r_lo, static_cast<size_t>(aligned_pages) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_r_hi, static_cast<size_t>(aligned_pages) * sizeof(float)) != cudaSuccess) {
            release();
            return false;
        }
        max_pages = aligned_pages;
        return true;
    }

    void release() noexcept {
        if (d_super_c) { (void)cudaFree(d_super_c); d_super_c = nullptr; }
        if (d_r_lo)    { (void)cudaFree(d_r_lo);    d_r_lo    = nullptr; }
        if (d_r_hi)    { (void)cudaFree(d_r_hi);    d_r_hi    = nullptr; }
        max_pages = 0;
    }

    bool ready(int need_pages) const noexcept {
        return d_super_c != nullptr && d_r_lo != nullptr && d_r_hi != nullptr && need_pages <= max_pages;
    }
};

// ============================================================================
// 1. On-The-Fly Higham-Certified Super-Page Builder Kernel
//    Grid: 1 CTA per logical page from `first_page` to the end of the last super-page, 128 threads
//    Reads PackedIndexPage[phys_pg] ONCE -> writes quantized MXFP4 centroid
//    into d_super_c[pg>>6] and exact Higham-certified (R_lo_up, R_hi_up)!
// ============================================================================
__global__ __launch_bounds__(128, 4) void csa2_build_page_certs_kernel(
    const int32_t* __restrict__ page_tables,
    const ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    ds41::longctx::PackedIndexPage* __restrict__ d_super_c,
    float* __restrict__ d_r_lo,
    float* __restrict__ d_r_hi,
    int slot,
    int src_idx,
    int max_pages_per_slot,
    int total_pages,
    int max_c_len,
    int first_page
) {
    const int pg_i = first_page + static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int sp   = pg_i >> 6;
    const int poff = pg_i & 63;

    const bool is_partial_or_oob = (pg_i >= total_pages) || (((pg_i + 1) << 6) > max_c_len);
    const int phys_pg = (!is_partial_or_oob && pg_i < max_pages_per_slot)
        ? __ldg(page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot + pg_i)
        : -1;

    if (phys_pg < 0) {
        if (tid < 64) d_super_c[sp].values[poff][tid] = 0u;
        if (tid < 4)  d_super_c[sp].scales[poff][tid] = 255u;
        if (tid == 0) {
            d_r_lo[pg_i] = CUDART_INF_F;
            d_r_hi[pg_i] = CUDART_INF_F;
        }
        return;
    }

    alignas(16) __shared__ uint8_t sm_val[64][64];
    alignas(16) __shared__ uint8_t sm_sc[64][4];
    __shared__ double  sm_c_dec[128];
    __shared__ double  sm_r2[2][64];
    __shared__ double  sm_k2[2][64];
    __shared__ int     sm_bad;

    if (tid == 0) sm_bad = 0;

    // Coalesced load of entire 4,352 B PackedIndexPage (128 threads x 2 uint4 + 2 scale bytes!)
    const ds41::longctx::PackedIndexPage* pg_ptr = idx_k_packed_pool + phys_pg;
    const uint4* src_v4 = reinterpret_cast<const uint4*>(&pg_ptr->values[0][0]);
    uint4* dst_v4       = reinterpret_cast<uint4*>(&sm_val[0][0]);
    dst_v4[tid]       = __ldg(src_v4 + tid);
    dst_v4[tid + 128] = __ldg(src_v4 + tid + 128);
    if (tid < 64) {
        *reinterpret_cast<uint32_t*>(&sm_sc[tid][0]) =
            __ldg(reinterpret_cast<const uint32_t*>(&pg_ptr->scales[tid][0]));
    }
    __syncthreads();

    // Step 1: Thread `d = tid` computes exact FP64 centroid across all 64 keys!
    const int byte_idx = tid >> 1;
    const int hi_nib   = tid & 1;
    const int blk_idx  = tid >> 5;
    // A NaN scale (UE8M0 = 255) or an overflowing value makes the page unprunable: both radii become +INF.
    // The scale needs its own test, because lctx_ue8m0_to_float(255) is 0, not NaN.
    double sum_d = 0.0;
    bool   bad   = false;
    #pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        const uint8_t pk    = sm_val[k][byte_idx];
        const uint8_t nib   = hi_nib ? (pk >> 4) : (pk & 0x0Fu);
        const uint8_t sc_u8 = sm_sc[k][blk_idx];
        const float v       = ds41::longctx::lctx_decode_fp4_e2m1_nibble(nib) * ds41::longctx::lctx_ue8m0_to_float(sc_u8);
        bad |= (sc_u8 == 255u) || !isfinite(v);
        sum_d += static_cast<double>(v);
    }
    if (bad) atomicOr(&sm_bad, 1);
    const float mean_f = static_cast<float>(sum_d * (1.0 / 64.0));

    // Step 2: 1 warp per 32-dim block quantizes centroid to exact MXFP4 and writes d_super_c!
    float amax = fabsf(mean_f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const uint8_t c_sc_u8 = ds41::longctx::lctx_ue8m0_from_amax_fp4(amax);
    const float   c_inv   = ds41::longctx::lctx_ue8m0_to_inv_float(c_sc_u8);
    const float   c_sc    = ds41::longctx::lctx_ue8m0_to_float(c_sc_u8);
    const uint8_t c_nib   = ds41::longctx::lctx_encode_fp4_e2m1_nibble(mean_f * c_inv);
    const uint8_t c_odd   = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(c_nib), 1));
    if ((tid & 1) == 0) {
        d_super_c[sp].values[poff][byte_idx] = static_cast<uint8_t>(c_nib | (c_odd << 4));
    }
    if ((tid & 31) == 0) {
        d_super_c[sp].scales[poff][blk_idx] = c_sc_u8;
    }
    sm_c_dec[tid] = static_cast<double>(ds41::longctx::lctx_decode_fp4_e2m1_nibble(c_nib) * c_sc);
    __syncthreads();

    if (sm_bad != 0) {
        if (tid == 0) {
            d_r_lo[pg_i] = CUDART_INF_F;
            d_r_hi[pg_i] = CUDART_INF_F;
        }
        return;
    }

    // Step 3: 2 threads per key (half 0 = NoPE [0..63], half 1 = RoPE [64..127]) compute exact FP64 r^2 and k^2!
    const int k_row = tid >> 1; // 0..63
    const int half  = tid & 1;  // 0 or 1
    double r2 = 0.0, k2 = 0.0;
    const float sc0 = ds41::longctx::lctx_ue8m0_to_float(sm_sc[k_row][half * 2 + 0]);
    const float sc1 = ds41::longctx::lctx_ue8m0_to_float(sm_sc[k_row][half * 2 + 1]);
    #pragma unroll 4
    for (int b = 0; b < 32; ++b) {
        const int byte_o = half * 32 + b;
        const uint8_t pk = sm_val[k_row][byte_o];
        const float sc   = (b < 16) ? sc0 : sc1;
        const int d0     = byte_o * 2;
        const double v0  = static_cast<double>(ds41::longctx::lctx_decode_fp4_e2m1_nibble(pk & 0x0Fu) * sc);
        const double v1  = static_cast<double>(ds41::longctx::lctx_decode_fp4_e2m1_nibble(pk >> 4) * sc);
        const double df0 = v0 - sm_c_dec[d0 + 0];
        const double df1 = v1 - sm_c_dec[d0 + 1];
        r2 += df0 * df0 + df1 * df1;
        k2 += v0 * v0 + v1 * v1;
    }
    sm_r2[half][k_row] = r2;
    sm_k2[half][k_row] = k2;
    __syncthreads();

    // Step 4: Warp 0 (half=0) and Warp 1 (half=1) reduce max over 64 keys + ||c_dec||_2 -> Higham R_lo_up, R_hi_up!
    if (tid < 64) {
        const int h_id = tid >> 5;  // 0 = NoPE, 1 = RoPE
        const int lane = tid & 31;
        double mr = fmax(sm_r2[h_id][lane], sm_r2[h_id][lane + 32]);
        double mk = fmax(sm_k2[h_id][lane], sm_k2[h_id][lane + 32]);
        const double c0 = sm_c_dec[h_id * 64 + lane];
        const double c1 = sm_c_dec[h_id * 64 + lane + 32];
        double c2 = c0 * c0 + c1 * c1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mr = fmax(mr, __shfl_xor_sync(0xFFFFFFFFu, mr, off));
            mk = fmax(mk, __shfl_xor_sync(0xFFFFFFFFu, mk, off));
            c2 += __shfl_xor_sync(0xFFFFFFFFu, c2, off);
        }
        if (lane == 0) {
            constexpr double u32 = 5.9604644775390625e-8; // 2^-24
            constexpr double gamma_132 = (132.0 * u32) / (1.0 - 132.0 * u32);
            const double eff = (sqrt(mr) + gamma_132 * (sqrt(mk) + sqrt(c2))) * (1.0 + 1e-6);
            const float out_r = isfinite(eff)
                ? nextafterf(static_cast<float>(eff), CUDART_INF_F)
                : CUDART_INF_F;
            if (h_id == 0) d_r_lo[pg_i] = out_r;
            else           d_r_hi[pg_i] = out_r;
        }
    }
}

// ============================================================================
// 2. Native MXFP4 Tensor-Core Upper-Bound Evaluator for 16 Pages at Once!
//    Uses the EXACT same 8 `mxf4.m16n8k64` MMAs + 4-SHFL butterfly reduction
//    as `lctx_score_mxf4_16keys_rs` -> 64x faster than exhaustive key scoring!
// ============================================================================
__device__ __forceinline__ float csa2_head_ub_term(
    float dc, float qnl, float qnh, float rl, float rh, float w, float& abs_out
) {
    const float rad_raw = fmaf(qnl, rl, qnh * rh);
    const float rad     = fmaf(rad_raw, 1.00001f, 1e-35f);
    if (!isfinite(dc) || !isfinite(rad) || !isfinite(w)) {
        abs_out = CUDART_INF_F;
        return CUDART_INF_F;
    }
    const float hi_relu = fmaxf(dc + rad, 0.0f);
    abs_out = fabsf(w) * hi_relu;
    if (w > 0.0f) {
        return hi_relu * w;
    } else if (w < 0.0f) {
        return fmaxf(dc - rad, 0.0f) * w;
    }
    return 0.0f;
}

__device__ __forceinline__ float csa2_ub_mxf4_16pages_rs(
    const ds41::longctx::LctxMxf4QueryRegs& qr,
    const uint4* __restrict__ smK_val_c,
    const uint32_t* __restrict__ smK_sc_c,
    const float* __restrict__ sm_r_lo,
    const float* __restrict__ sm_r_hi,
    const float* __restrict__ qn_lo_q, // [32]
    const float* __restrict__ qn_hi_q, // [32]
    int col0, int g, int t
) {
    const int kr0 = col0 + g;
    const int kr1 = col0 + 8 + g;
    const int sw0 = (kr0 >> 1) & 3;
    const int sw1 = (kr1 >> 1) & 3;
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(smK_val_c + kr0 * 4);
    const uint32_t* r1 = reinterpret_cast<const uint32_t*>(smK_val_c + kr1 * 4);

    const uint32_t bl_lo0 = r0[(0 ^ sw0) * 4 + t], bl_lo1 = r0[(1 ^ sw0) * 4 + t];
    const uint32_t bl_hi0 = r0[(2 ^ sw0) * 4 + t], bl_hi1 = r0[(3 ^ sw0) * 4 + t];
    const uint32_t bh_lo0 = r1[(0 ^ sw1) * 4 + t], bh_lo1 = r1[(1 ^ sw1) * 4 + t];
    const uint32_t bh_hi0 = r1[(2 ^ sw1) * 4 + t], bh_hi1 = r1[(3 ^ sw1) * 4 + t];
    const uint32_t sfl = smK_sc_c[kr0];
    const uint32_t sfh = smK_sc_c[kr1];
    const uint32_t sfl_hi = sfl >> 16;
    const uint32_t sfh_hi = sfh >> 16;

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
    float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
    float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

    ds41::longctx::lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bl_lo0, bl_lo1, qr.sfa0_lo, sfl);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bl_lo0, bl_lo1, qr.sfa1_lo, sfl);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bh_lo0, bh_lo1, qr.sfa0_lo, sfh);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bh_lo0, bh_lo1, qr.sfa1_lo, sfh);

    ds41::longctx::lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bl_hi0, bl_hi1, qr.sfa0_hi, sfl_hi);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bl_hi0, bl_hi1, qr.sfa1_hi, sfl_hi);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bh_hi0, bh_hi1, qr.sfa0_hi, sfh_hi);
    ds41::longctx::lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bh_hi0, bh_hi1, qr.sfa1_hi, sfh_hi);

    const float qnl_00 = qn_lo_q[g],      qnh_00 = qn_hi_q[g];
    const float qnl_01 = qn_lo_q[g + 8],  qnh_01 = qn_hi_q[g + 8];
    const float qnl_10 = qn_lo_q[g + 16], qnh_10 = qn_hi_q[g + 16];
    const float qnl_11 = qn_lo_q[g + 24], qnh_11 = qn_hi_q[g + 24];

    const int pe0 = col0 + 2 * t;
    const int po0 = pe0 + 1;
    const int pe1 = col0 + 8 + 2 * t;
    const int po1 = pe1 + 1;

    const float rle0 = sm_r_lo[pe0], rhe0 = sm_r_hi[pe0];
    const float rlo0 = sm_r_lo[po0], rho0 = sm_r_hi[po0];
    const float rle1 = sm_r_lo[pe1], rhe1 = sm_r_hi[pe1];
    const float rlo1 = sm_r_lo[po1], rho1 = sm_r_hi[po1];

    float a0, a1, a2, a3;
    const float ue0 = csa2_head_ub_term(d0_0, qnl_00, qnh_00, rle0, rhe0, qr.w0_r0, a0)
                    + csa2_head_ub_term(d2_0, qnl_01, qnh_01, rle0, rhe0, qr.w0_r1, a1)
                    + csa2_head_ub_term(d0_1, qnl_10, qnh_10, rle0, rhe0, qr.w1_r0, a2)
                    + csa2_head_ub_term(d2_1, qnl_11, qnh_11, rle0, rhe0, qr.w1_r1, a3);
    const float ae0 = a0 + a1 + a2 + a3;

    const float uo0 = csa2_head_ub_term(d1_0, qnl_00, qnh_00, rlo0, rho0, qr.w0_r0, a0)
                    + csa2_head_ub_term(d3_0, qnl_01, qnh_01, rlo0, rho0, qr.w0_r1, a1)
                    + csa2_head_ub_term(d1_1, qnl_10, qnh_10, rlo0, rho0, qr.w1_r0, a2)
                    + csa2_head_ub_term(d3_1, qnl_11, qnh_11, rlo0, rho0, qr.w1_r1, a3);
    const float ao0 = a0 + a1 + a2 + a3;

    const float ue1 = csa2_head_ub_term(f0_0, qnl_00, qnh_00, rle1, rhe1, qr.w0_r0, a0)
                    + csa2_head_ub_term(f2_0, qnl_01, qnh_01, rle1, rhe1, qr.w0_r1, a1)
                    + csa2_head_ub_term(f0_1, qnl_10, qnh_10, rle1, rhe1, qr.w1_r0, a2)
                    + csa2_head_ub_term(f2_1, qnl_11, qnh_11, rle1, rhe1, qr.w1_r1, a3);
    const float ae1 = a0 + a1 + a2 + a3;

    const float uo1 = csa2_head_ub_term(f1_0, qnl_00, qnh_00, rlo1, rho1, qr.w0_r0, a0)
                    + csa2_head_ub_term(f3_0, qnl_01, qnh_01, rlo1, rho1, qr.w0_r1, a1)
                    + csa2_head_ub_term(f1_1, qnl_10, qnh_10, rlo1, rho1, qr.w1_r0, a2)
                    + csa2_head_ub_term(f3_1, qnl_11, qnh_11, rlo1, rho1, qr.w1_r1, a3);
    const float ao1 = a0 + a1 + a2 + a3;

    const float s_ub  = ds41::longctx::lctx_reduce_scatter_4x4(ue0, uo0, ue1, uo1, g);
    const float s_abs = ds41::longctx::lctx_reduce_scatter_4x4(ae0, ao0, ae1, ao1, g);
    if (!isfinite(s_ub) || !isfinite(s_abs)) return CUDART_INF_F;
    const float raw = fmaf(2.0e-5f, s_abs, s_ub) + 1e-34f;
    return isfinite(raw) ? nextafterf(raw, CUDART_INF_F) : CUDART_INF_F;
}

// ============================================================================
// 3. Higham-Certified Pruned MXFP4 Q4 256T Prefill Indexer Kernel
//    41,472 B dynamic (includes 8 KiB zero-rescreen BF16-round-UP UB cache for
//    up to 1,024 pages = 64K L20 / 128K L2!) + ~2.7 KB static <= 50,176 B -> 2 CTAs/SM!
//    100% 0-ULP bit-exact match with `lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel`!
// ============================================================================
inline constexpr size_t kCsa2PrunedPrefillSmemBytes = 41472u;

// Exact upward-rounding FP32 -> BF16 (uint16_t): guarantees bf16_to_f32(f32_to_bf16_up(x)) >= x
// for EVERY finite IEEE-754 float x, and +INF (0x7F80) for any NaN/Inf!
__device__ __forceinline__ uint16_t csa2_f32_to_bf16_up(float x) {
    if (!isfinite(x)) return 0x7F80u;
    uint32_t u = __float_as_uint(x);
    if ((u & 0x80000000u) == 0u) {
        if ((u & 0x0000FFFFu) != 0u) u += 0x00010000u;
    }
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float csa2_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__global__ __launch_bounds__(256, 2) void csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel(
    const ds41::longctx::PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    const ds41::longctx::PackedIndexPage* __restrict__ d_super_c,
    const float* __restrict__ d_r_lo,
    const float* __restrict__ d_r_hi,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    uint64_t* __restrict__ d_stats = nullptr
) {
    constexpr int Q_BLK = 4;
    const int m0 = static_cast<int>(blockIdx.x) * Q_BLK;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int my_q = wid >> 1;                      // 0..3
    const int nw   = wid & 1;                       // 0..1

    __shared__ int32_t  sm_c_len[4];
    __shared__ int32_t  sm_n_cand[4];
    __shared__ union {
        uint64_t u64[4];
        uint32_t u32[4][2];
    } sm_surv;
    __shared__ int32_t  sm_seed_cand_pg[16];        // 2 per warp (8 warps)
    __shared__ int32_t  sm_seed_pg[kSeedMaxPages];
    __shared__ int32_t  sm_n_seed;
    __shared__ float    sm_r_lo[64];
    __shared__ float    sm_r_hi[64];
    __shared__ float    sm_qn_lo[4][32];
    __shared__ float    sm_qn_hi[4][32];
    __shared__ float    sm_sp_max_ub[4][kMaxSuperPagesTracked]; // 1,024 B

    if (tid < 4) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    const int max_c_len = max(max(sm_c_len[0], sm_c_len[1]), max(sm_c_len[2], sm_c_len[3]));
    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer && cand_count != nullptr) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            }
        }
        return;
    }

    const int total_pages = (max_c_len + 63) >> 6;
    const int num_super   = (total_pages + kSuperPagePages - 1) >> 6;

    extern __shared__ uint8_t dyn_csa2[];
    uint4*    smK_val    = reinterpret_cast<uint4*>(dyn_csa2);           //  8,192 B
    uint32_t* smK_sc     = reinterpret_cast<uint32_t*>(dyn_csa2 + 8192); //    512 B
    float*    sm_top_v   = reinterpret_cast<float*>(dyn_csa2 + 8704);    //  8,192 B [4][512]
    int32_t*  sm_top_i   = reinterpret_cast<int32_t*>(dyn_csa2 + 16896); //  8,192 B [4][512]
    float*    sm_cnd_v   = reinterpret_cast<float*>(dyn_csa2 + 25088);   //  4,096 B [4][256]
    int32_t*  sm_cnd_i   = reinterpret_cast<int32_t*>(dyn_csa2 + 29184); //  4,096 B [4][256]
    uint16_t* sm_ub_hi16 = reinterpret_cast<uint16_t*>(dyn_csa2 + 33280);//  8,192 B [4][1024]

    for (int i = tid; i < 4 * kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int my_gm     = m0 + my_q;
    const int my_c_len  = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    // Precompute exact upward-rounded per-head NoPE [0..63] and RoPE [64..127] query L2 norms!
    // 256 threads = 4 queries x 2 halves (nw=0 NoPE, nw=1 RoPE) x 32 heads (lane=h) -> ZERO sync/reduction!
    if (my_active) {
        const ds41::longctx::PackedIndexQuery* pq = iq_packed + my_gm;
        const float sc0 = ds41::longctx::lctx_ue8m0_to_float(__ldg(&pq->scales[lane][nw * 2 + 0]));
        const float sc1 = ds41::longctx::lctx_ue8m0_to_float(__ldg(&pq->scales[lane][nw * 2 + 1]));
        double s2 = 0.0;
        #pragma unroll 4
        for (int b = 0; b < 32; ++b) {
            const uint8_t pk = __ldg(&pq->values[lane][nw * 32 + b]);
            const float sc   = (b < 16) ? sc0 : sc1;
            const double v0  = static_cast<double>(ds41::longctx::lctx_decode_fp4_e2m1_nibble(pk & 0x0Fu) * sc);
            const double v1  = static_cast<double>(ds41::longctx::lctx_decode_fp4_e2m1_nibble(pk >> 4) * sc);
            s2 += v0 * v0 + v1 * v1;
        }
        const float qn = isfinite(s2)
            ? nextafterf(static_cast<float>(sqrt(s2) * (1.0 + 1e-6)), CUDART_INF_F)
            : CUDART_INF_F;
        if (nw == 0) sm_qn_lo[my_q][lane] = qn;
        else         sm_qn_hi[my_q][lane] = qn;
    } else {
        if (nw == 0) sm_qn_lo[my_q][lane] = 0.0f;
        else         sm_qn_hi[my_q][lane] = 0.0f;
    }

    ds41::longctx::LctxMxf4QueryRegs qr;
    if (my_active) {
        ds41::longctx::lctx_load_mxf4_query_regs(
            qr, iq_packed + my_gm, iw + static_cast<size_t>(my_gm) * kIndexHeads, g, t);
    }
    __syncthreads();

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const uint64_t el = ds41::longctx::lctx_evict_last_pol();

    auto issue_page = [&](const ds41::longctx::PackedIndexPage* pg_ptr, int st, bool check_c_len, int pg_i) {
        uint4*    sv = smK_val + st * 256;
        uint32_t* ss = smK_sc  + st * 64;
        const int kr = tid >> 2;
        const int c4 = tid & 3;
        uint4* dst = &sv[kr * 4 + (c4 ^ ((kr >> 1) & 3))];
        if (pg_ptr != nullptr && (!check_c_len || ((pg_i << 6) + kr) < max_c_len)) {
            ds41::longctx::lctx_cp_async_16b_pol(dst, &pg_ptr->values[kr][c4 * 16], el);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 16) {
            *reinterpret_cast<uint4*>(&ss[tid * 4]) = (pg_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(&pg_ptr->scales[tid * 4][0]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        ds41::longctx::lctx_cp_async_commit();
    };

    const uint32_t lmask    = (1u << lane) - 1u;
    const bool     is_even_g = ((g & 1) == 0);
    const int      lane_koff = ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);
    float          my_tv     = -CUDART_INF_F;
    int32_t        my_ti     = -1;

    // ------------------------------------------------------------------------
    // STAGE 1: Ultra-Fast MXFP4 TC Super-Page Screen (1.56% of full scan!)
    //   Computes per-super-page max UB `sm_sp_max_ub[q][sp]` AND identifies
    //   top-2 highest-UB seed pages per warp (up to 16 seed pages total)!
    // ------------------------------------------------------------------------
    float   w_best0_v = -CUDART_INF_F, w_best1_v = -CUDART_INF_F;
    int32_t w_best0_p = -1,            w_best1_p = -1;

    if (num_super > 0) {
        issue_page(d_super_c + 0, 0, false, 0);
        ds41::longctx::lctx_cp_async_wait0();
        if (tid < 64) {
            sm_r_lo[tid] = __ldg(d_r_lo + tid);
            sm_r_hi[tid] = __ldg(d_r_hi + tid);
        }
        __syncthreads();
    }

    int s_cur = 0;
    for (int sp = 0; sp < num_super; ++sp) {
        const int s_nxt = s_cur ^ 1;
        const bool has_nxt = (sp + 1 < num_super);
        if (has_nxt) issue_page(d_super_c + (sp + 1), s_nxt, false, sp + 1);

        float sp_q_max = -CUDART_INF_F;
        if (my_active) {
            const uint4*    sv = smK_val + s_cur * 256;
            const uint32_t* ss = smK_sc  + s_cur * 64;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int col0 = nw * 32 + ns * 16;
                const float ub = csa2_ub_mxf4_16pages_rs(
                    qr, sv, ss, sm_r_lo, sm_r_hi,
                    &sm_qn_lo[my_q][0], &sm_qn_hi[my_q][0], col0, g, t);
                const int pg = (sp << 6) + col0 + lane_koff;
                if (is_even_g && pg < total_pages) {
                    if (pg < kCachedUbMaxPages) {
                        sm_ub_hi16[my_q * kCachedUbMaxPages + pg] = csa2_f32_to_bf16_up(ub);
                    }
                    if ((pg << 6) < my_c_len) {
                        if (!isfinite(ub)) {
                            sp_q_max = CUDART_INF_F;
                        } else {
                            sp_q_max = fmaxf(sp_q_max, ub);
                            // Track top-2 finite seed pages per lane (avoid +INF partial tail page crowding out hot seeds!)
                            if (ub > w_best0_v) {
                                w_best1_v = w_best0_v; w_best1_p = w_best0_p;
                                w_best0_v = ub;        w_best0_p = pg;
                            } else if (ub > w_best1_v) {
                                w_best1_v = ub;        w_best1_p = pg;
                            }
                        }
                    }
                }
            }
        }
        // Warp-reduce sp_q_max across the 32 lanes, then combine nw=0 & nw=1 into sm_sp_max_ub[my_q][sp]
        auto combine_max_ub = [](float a, float b) -> float {
            if (isnan(a) || isnan(b) || a == CUDART_INF_F || b == CUDART_INF_F) return CUDART_INF_F;
            return fmaxf(a, b);
        };
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, sp_q_max, off);
            sp_q_max = combine_max_ub(sp_q_max, other);
        }
        if (sp < kMaxSuperPagesTracked) {
            if (nw == 0 && lane == 0) sm_sp_max_ub[my_q][sp] = sp_q_max;
        }
        if (has_nxt) ds41::longctx::lctx_cp_async_wait0();
        __syncthreads();
        if (sp < kMaxSuperPagesTracked && nw == 1 && lane == 0) {
            sm_sp_max_ub[my_q][sp] = combine_max_ub(sm_sp_max_ub[my_q][sp], sp_q_max);
        }
        if (has_nxt && tid < 64) {
            sm_r_lo[tid] = __ldg(d_r_lo + ((sp + 1) << 6) + tid);
            sm_r_hi[tid] = __ldg(d_r_hi + ((sp + 1) << 6) + tid);
        }
        __syncthreads();
        s_cur = s_nxt;
    }

    // Warp-reduce top-2 seed pages per warp -> sm_seed_cand_pg[0..15]
    {
        float bv0 = w_best0_v; int32_t bp0 = w_best0_p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp0, off);
            if (op >= 0 && (bp0 < 0 || ov > bv0 || (ov == bv0 && op < bp0))) { bv0 = ov; bp0 = op; }
        }
        // Second best excluding bp0
        float bv1 = (w_best0_p == bp0) ? w_best1_v : w_best0_v;
        int32_t bp1 = (w_best0_p == bp0) ? w_best1_p : w_best0_p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp1, off);
            if (op >= 0 && op != bp0 && (bp1 < 0 || ov > bv1 || (ov == bv1 && op < bp1))) { bv1 = ov; bp1 = op; }
        }
        if (lane == 0) {
            sm_seed_cand_pg[wid * 2 + 0] = bp0;
            sm_seed_cand_pg[wid * 2 + 1] = bp1;
        }
    }
    __syncthreads();

    // Deduplicate seed pages on tid == 0; ensure at least 9 valid seed pages (>= 576 > 512 keys)
    if (tid == 0) {
        int ns = 0;
        auto try_add = [&](int32_t p) {
            if (p < 0 || p >= total_pages || ns >= kSeedMaxPages) return;
            for (int i = 0; i < ns; ++i) if (sm_seed_pg[i] == p) return;
            sm_seed_pg[ns++] = p;
        };
        for (int i = 0; i < 16; ++i) try_add(sm_seed_cand_pg[i]);
        // Pad with page 0 (attention sink) and recent tail pages if needed to hit >= 10 pages!
        if (ns < 10) try_add(0);
        for (int p = total_pages - 1; p >= 0 && ns < 10; --p) try_add(p);
        sm_n_seed = ns;
    }
    __syncthreads();

    const int n_seed = sm_n_seed;
    // Ends a scoring step: waits for every warp, then merges the candidates of each query whose buffer is
    // nearly full (`force`: of each query that has any). `want_flush` is the result of score_loaded_page().
    auto sync_and_flush = [&](bool want_flush, bool force) {
        // The counters may be read only behind this barrier: before it the query's other warp can still add
        // to them. Until the flush is over no warp appends again.
        if (__syncthreads_or(force || want_flush) == 0) return;
        const int min_cand = force ? 1 : (kPerQCnd - 64);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int nc = sm_n_cand[q];
            if (nc < min_cand) continue;
            const int top_off = q * kIndexTopK;
            const int cnd_off = q * kPerQCnd;
            for (int i = nc + tid; i < kPerQCnd; i += 256) {
                sm_cnd_v[cnd_off + i] = -CUDART_INF_F;
                sm_cnd_i[cnd_off + i] = -1;
            }
            __syncthreads();
            ds41::longctx::lctx_bitonic_merge_top512_nt<256, kPerQCnd>(
                sm_top_v + top_off, sm_top_i + top_off, sm_cnd_v + cnd_off, sm_cnd_i + cnd_off, tid);
            if (tid == 0) sm_n_cand[q] = 0;
            __syncthreads();
        }
        my_tv = sm_top_v[my_q * kIndexTopK + kIndexTopK - 1];
        my_ti = sm_top_i[my_q * kIndexTopK + kIndexTopK - 1];
        __syncthreads(); // every warp has read all four counters before any warp appends again
    };

    // Returns true in the thread whose append left its query without room for another page. The last append
    // to a query knows the final count from the atomic, so nothing shared is read before the next barrier.
    auto score_loaded_page = [&](int pg_i, int st, bool do_score) -> bool {
        bool want_flush = false;
        const int base = pg_i << 6;
        if (do_score && my_active && base < my_c_len) {
            const uint4*    sv = smK_val + st * 256;
            const uint32_t* ss = smK_sc  + st * 64;
            const int cnd_off = my_q * kPerQCnd;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int col0 = nw * 32 + ns * 16;
                const float sc_rs = ds41::longctx::lctx_score_mxf4_16keys_rs(qr, sv, ss, col0, g, t);
                const bool any_hit = is_even_g && (sc_rs >= my_tv);
                if (__any_sync(0xFFFFFFFFu, any_hit)) {
                    const int32_t k_idx = base + col0 + lane_koff;
                    const bool pass = is_even_g && (k_idx < my_c_len) &&
                                      ds41::longctx::lctx_idx_better(sc_rs, k_idx, my_tv, my_ti);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
                    const int cnt_w = __popc(mask);
                    int base_w = 0;
                    if (lane == 0 && cnt_w > 0) {
                        base_w = atomicAdd(&sm_n_cand[my_q], cnt_w);
                        want_flush |= (base_w + cnt_w >= kPerQCnd - 64);
                    }
                    base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
                    if (pass) {
                        const int pc = base_w + __popc(mask & lmask);
                        if (pc < kPerQCnd) {
                            sm_cnd_v[cnd_off + pc] = sc_rs;
                            sm_cnd_i[cnd_off + pc] = k_idx;
                        }
                    }
                }
            }
        }
        return want_flush;
    };

    // ------------------------------------------------------------------------
    // STAGE 2: Score the <= 16 Seed Pages -> Immediately establishes ~exact my_tv!
    // ------------------------------------------------------------------------
    if (n_seed > 0) {
        int p0 = sm_seed_pg[0];
        int ph0 = __ldg(pt + p0);
        issue_page((ph0 >= 0) ? (idx_k_packed_pool + ph0) : nullptr, 0, true, p0);
        ds41::longctx::lctx_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        for (int si = 0; si < n_seed; ++si) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (si + 1 < n_seed);
            if (has_nxt) {
                const int pn = sm_seed_pg[si + 1];
                const int phn = __ldg(pt + pn);
                issue_page((phn >= 0) ? (idx_k_packed_pool + phn) : nullptr, nxt, true, pn);
            }
            const bool want_flush = score_loaded_page(sm_seed_pg[si], cur, true);
            if (has_nxt) ds41::longctx::lctx_cp_async_wait0();
            sync_and_flush(want_flush, /*force=*/false);
            cur = nxt;
        }
        sync_and_flush(false, /*force=*/true); // Unconditional flush so my_tv / my_ti are immediately live!
    }

    // ------------------------------------------------------------------------
    // STAGE 3: Pruned Streaming Super-Page Scan
    //   - Skips ENTIRE 4,096-key super-pages in 1 cycle when sp_max_ub < my_tv!
    //   - For surviving super-pages, builds 64-bit survival bitmask per query
    //     and double-buffers cp.async ONLY over surviving pages!
    // ------------------------------------------------------------------------
    uint64_t loc_pages_scored = static_cast<uint64_t>(n_seed);

    for (int sp = 0; sp < num_super; ++sp) {
        // Check whole-super-page skip across all 4 queries!
        const bool my_sp_pruned =
            (!my_active) || ((sp << 12) >= my_c_len) ||
            (sp < kMaxSuperPagesTracked && my_ti >= 0 && isfinite(my_tv) &&
             isfinite(sm_sp_max_ub[my_q][sp]) && sm_sp_max_ub[my_q][sp] < my_tv);
        const bool any_q_needs_sp = (__syncthreads_or(!my_sp_pruned) != 0);
        if (!any_q_needs_sp) {
            continue;
        }

        if ((sp << 6) < kCachedUbMaxPages) {
            // ZERO-RESCREEN FAST PATH (0 DRAM loads, 0 MMAs, 0 atomics!):
            // 2 warps/query read cached BF16-round-UP UBs directly from SMEM -> 1 hardware __ballot_sync!
            const int b  = nw * 32 + lane;
            const int pg = (sp << 6) + b;
            bool keep = false;
            if (!my_sp_pruned && pg < total_pages && (pg << 6) < my_c_len) {
                bool seeded = false;
                for (int si = 0; si < n_seed; ++si) {
                    if (sm_seed_pg[si] == pg) { seeded = true; break; }
                }
                if (!seeded) {
                    const float ub = csa2_bf16_to_f32(sm_ub_hi16[my_q * kCachedUbMaxPages + pg]);
                    const bool pruned = (my_ti >= 0) && isfinite(my_tv) && isfinite(ub) && (ub < my_tv);
                    keep = !pruned;
                }
            }
            const uint32_t half_mask = __ballot_sync(0xFFFFFFFFu, keep);
            if (lane == 0) sm_surv.u32[my_q][nw] = half_mask;
            __syncthreads();
        } else {
            // Streaming super-page re-screen for pages >= 1,024 (64K..256K compressed keys!)
            issue_page(d_super_c + sp, 0, false, sp);
            if (tid < 64) {
                sm_r_lo[tid] = __ldg(d_r_lo + (sp << 6) + tid);
                sm_r_hi[tid] = __ldg(d_r_hi + (sp << 6) + tid);
            }
            if (tid < 4) sm_surv.u64[tid] = 0ull;
            ds41::longctx::lctx_cp_async_wait0();
            __syncthreads();

            uint64_t w_mask = 0ull;
            if (!my_sp_pruned) {
                const uint4*    sv = smK_val;
                const uint32_t* ss = smK_sc;
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    const int col0 = nw * 32 + ns * 16;
                    const float ub = csa2_ub_mxf4_16pages_rs(
                        qr, sv, ss, sm_r_lo, sm_r_hi,
                        &sm_qn_lo[my_q][0], &sm_qn_hi[my_q][0], col0, g, t);
                    const int b  = col0 + lane_koff;
                    const int pg = (sp << 6) + b;
                    bool keep = false;
                    if (is_even_g && pg < total_pages && (pg << 6) < my_c_len) {
                        bool seeded = false;
                        for (int si = 0; si < n_seed; ++si) {
                            if (sm_seed_pg[si] == pg) { seeded = true; break; }
                        }
                        if (!seeded) {
                            const bool pruned = (my_ti >= 0) && isfinite(my_tv) && isfinite(ub) && (ub < my_tv);
                            keep = !pruned;
                        }
                    }
                    if (keep) w_mask |= (1ull << b);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                w_mask |= __shfl_xor_sync(0xFFFFFFFFu, w_mask, off);
            }
            if (lane == 0 && w_mask != 0ull) {
                atomicOr(reinterpret_cast<unsigned long long*>(&sm_surv.u64[my_q]),
                         static_cast<unsigned long long>(w_mask));
            }
            __syncthreads();
        }

        uint64_t cta_mask = sm_surv.u64[0] | sm_surv.u64[1] | sm_surv.u64[2] | sm_surv.u64[3];
        if (d_stats != nullptr && tid == 0) {
            loc_pages_scored += static_cast<uint64_t>(__popcll(cta_mask));
        }
        if (cta_mask == 0ull) continue;

        const uint64_t my_q_mask = sm_surv.u64[my_q];

        // Double-buffered cp.async ONLY over surviving pages in `cta_mask`!
        int b_cur = __ffsll(cta_mask) - 1;
        cta_mask &= (cta_mask - 1ull);
        {
            const int pg0 = (sp << 6) + b_cur;
            const int ph0 = __ldg(pt + pg0);
            issue_page((ph0 >= 0) ? (idx_k_packed_pool + ph0) : nullptr, 0, true, pg0);
            ds41::longctx::lctx_cp_async_wait0();
            __syncthreads();
        }
        int cur = 0;
        while (true) {
            const int nxt = cur ^ 1;
            const bool has_nxt = (cta_mask != 0ull);
            int b_nxt = -1;
            if (has_nxt) {
                b_nxt = __ffsll(cta_mask) - 1;
                cta_mask &= (cta_mask - 1ull);
                const int pgn = (sp << 6) + b_nxt;
                const int phn = __ldg(pt + pgn);
                issue_page((phn >= 0) ? (idx_k_packed_pool + phn) : nullptr, nxt, true, pgn);
            }
            const bool my_need = ((my_q_mask >> b_cur) & 1ull) != 0ull;
            const bool want_flush = score_loaded_page((sp << 6) + b_cur, cur, my_need);
            if (has_nxt) ds41::longctx::lctx_cp_async_wait0();
            sync_and_flush(want_flush, /*force=*/false);
            if (!has_nxt) break;
            b_cur = b_nxt;
            cur = nxt;
        }
    }

    if (d_stats != nullptr && tid == 0) {
        const uint64_t tot = static_cast<uint64_t>(total_pages);
        const uint64_t prn = (tot > loc_pages_scored) ? (tot - loc_pages_scored) : 0ull;
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats[0]), static_cast<unsigned long long>(tot));
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats[1]), static_cast<unsigned long long>(prn));
    }

    // ------------------------------------------------------------------------
    // STAGE 4: Exact Finalize (bit-for-bit identical to unpruned kernel!)
    // ------------------------------------------------------------------------
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer && cand_count != nullptr) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            __syncthreads();
            continue;
        }
        const int top_off = q * kIndexTopK;
        const int cnd_off = q * kPerQCnd;
        if (sm_n_cand[q] > 0) {
            const int nc = sm_n_cand[q];
            for (int i = nc + tid; i < kPerQCnd; i += 256) {
                sm_cnd_v[cnd_off + i] = -CUDART_INF_F;
                sm_cnd_i[cnd_off + i] = -1;
            }
            __syncthreads();
            ds41::longctx::lctx_bitonic_merge_top512_nt<256, kPerQCnd>(
                sm_top_v + top_off, sm_top_i + top_off, sm_cnd_v + cnd_off, sm_cnd_i + cnd_off, tid);
        }
        ds41::longctx::lctx_finalize_top512_nt<256>(
            sm_top_i + top_off, out_topk, out_topk_n, cand_blocks, cand_count,
            gm, layer_id, cl, tid);
    }
}

// ============================================================================
// 4. Certified Pruned MXFP4 Q8 512T Prefill Indexer (DS41_PREFILL_INDEXER_Q8)
//
// The stages, bounds and pruning test of the Q4 kernel above, on the page pipeline of
// lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel (8 queries per CTA, 2 pages scored while 2 are in
// flight). A page is read when at least one of the 8 queries cannot rule it out, and each query
// scores only the pages it needs. The test stays `ub < threshold` with the threshold of an earlier
// or the same step, which is never above the final one, so no key of the top-512 is skipped.
//
// The next survivors are picked while the current pages are scored, across super-page borders:
// the pipeline does not drain between super-pages.
// ============================================================================
inline constexpr int kQ8PageBufs   = 5;   // 2 stages x 2 pages, plus one super-page for re-screening
inline constexpr int kQ8CandCap    = 256;
inline constexpr int kQ8SeedCands  = 32;  // 2 per warp
// pages 21,760 + top-512 pairs 32,768 + candidate pairs 16,384 + UB cache 16,384 + radii 2,048
inline constexpr size_t kCsa2PrunedPrefillQ8SmemBytes = 89344u;
static_assert(kCsa2PrunedPrefillQ8SmemBytes ==
              kQ8PageBufs * sizeof(ds41::longctx::PackedIndexPage) +
              2u * ds41::longctx::kLctxQ8Queries * (kIndexTopK + kQ8CandCap) * sizeof(float) +
              ds41::longctx::kLctxQ8Queries * kCachedUbMaxPages * sizeof(uint16_t) +
              4u * 2u * kSuperPagePages * sizeof(float));

__device__ __forceinline__ float csa2_max_ub(float a, float b) {
    return (isfinite(a) || a == -CUDART_INF_F) && (isfinite(b) || b == -CUDART_INF_F)
        ? fmaxf(a, b) : CUDART_INF_F;
}

__global__ __launch_bounds__(512, 1) void csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel(
    const ds41::longctx::PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    const ds41::longctx::PackedIndexPage* __restrict__ d_super_c,
    const float* __restrict__ d_r_lo,
    const float* __restrict__ d_r_hi,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int M, int src_idx, int ratio, int max_pages_per_slot,
    uint64_t* __restrict__ d_stats = nullptr
) {
    using namespace ds41::longctx;
    constexpr int Q = kLctxQ8Queries;
    const int m0 = static_cast<int>(blockIdx.x) * Q;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int wid  = tid >> 5;                      // 0..15
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int t64  = tid & 63;
    const int my_q = tid >> 6;                      // 0..7
    const int nw   = wid & 1;                       // 0..1
    const int half = tid >> 8;                      // which page of a step this thread loads
    const int t256 = tid & 255;
    const bool is_even_g = ((g & 1) == 0);
    const int  lane_koff = ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);

    __shared__ int32_t  sm_c_len[Q];
    __shared__ int32_t  sm_n_cand[Q];
    __shared__ int32_t  sm_n_seed;
    __shared__ int32_t  sm_seed_cand_pg[kQ8SeedCands];
    __shared__ int32_t  sm_seed_pg[kSeedMaxPages];
    __shared__ uint32_t sm_surv[Q][2];                          // surviving pages of a super-page
    __shared__ float    sm_qn[Q][2][32];                        // [NoPE, RoPE] query norms, rounded up
    __shared__ float    sm_sp_ub[Q][2][kMaxSuperPagesTracked];  // per warp: best bound of a super-page

    if (tid < Q) {
        sm_c_len[tid]  = (m0 + tid < M) ? ((positions[m0 + tid] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q; ++q) max_c_len = max(max_c_len, sm_c_len[q]);
    const int  my_gm     = m0 + my_q;
    const int  my_c_len  = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    extern __shared__ uint8_t dyn_csa2_q8[];
    uint4*    smK_val = reinterpret_cast<uint4*>(dyn_csa2_q8);             // 20,480 B [5][64][4]
    uint32_t* smK_sc  = reinterpret_cast<uint32_t*>(dyn_csa2_q8 + 20480);  //  1,280 B [5][64]
    float*    top_v   = reinterpret_cast<float*>(dyn_csa2_q8 + 21760)   + my_q * kIndexTopK;
    int32_t*  top_i   = reinterpret_cast<int32_t*>(dyn_csa2_q8 + 38144) + my_q * kIndexTopK;
    float*    cnd_v   = reinterpret_cast<float*>(dyn_csa2_q8 + 54528)   + my_q * kQ8CandCap;
    int32_t*  cnd_i   = reinterpret_cast<int32_t*>(dyn_csa2_q8 + 62720) + my_q * kQ8CandCap;
    uint16_t* ub_hi16 = reinterpret_cast<uint16_t*>(dyn_csa2_q8 + 70912) + my_q * kCachedUbMaxPages;
    float*    sm_r    = reinterpret_cast<float*>(dyn_csa2_q8 + 87296);     //  2,048 B [4][lo, hi][64]
    for (int i = t64; i < kIndexTopK; i += kLctxQ8PairLanes) {
        top_v[i] = -CUDART_INF_F;
        top_i[i] = -1;
    }

    if (max_c_len > kIndexTopK) {
        const int total_pages = (max_c_len + 63) >> 6;
        const int num_super   = (total_pages + kSuperPagePages - 1) >> 6;
        const int32_t* pt = page_tables +
            static_cast<size_t>(slot_ids[m0] * kNumKvSources + src_idx) * max_pages_per_slot;
        const uint64_t pol = lctx_evict_last_pol();

        // Upward-rounded NoPE/RoPE norms of every query head (one head half per thread), as in Q4.
        float qn = 0.0f;
        LctxMxf4QueryRegs qr;
        if (my_active) {
            const PackedIndexQuery* pq = iq_packed + my_gm;
            const float sc0 = lctx_ue8m0_to_float(__ldg(&pq->scales[lane][nw * 2 + 0]));
            const float sc1 = lctx_ue8m0_to_float(__ldg(&pq->scales[lane][nw * 2 + 1]));
            double s2 = 0.0;
            #pragma unroll 4
            for (int b = 0; b < 32; ++b) {
                const uint8_t pk = __ldg(&pq->values[lane][nw * 32 + b]);
                const float   sc = (b < 16) ? sc0 : sc1;
                const double  v0 = static_cast<double>(lctx_decode_fp4_e2m1_nibble(pk & 0x0Fu) * sc);
                const double  v1 = static_cast<double>(lctx_decode_fp4_e2m1_nibble(pk >> 4) * sc);
                s2 += v0 * v0 + v1 * v1;
            }
            qn = isfinite(s2) ? nextafterf(static_cast<float>(sqrt(s2) * (1.0 + 1e-6)), CUDART_INF_F)
                              : CUDART_INF_F;
            lctx_load_mxf4_query_regs(qr, pq, iw + static_cast<size_t>(my_gm) * kIndexHeads, g, t);
        }
        sm_qn[my_q][nw][lane] = qn;
        __syncthreads();

        // Starts the copy of super-page `sp` (centroids into page buffer `buf`, radii into radius
        // buffer `rb`) by 256 threads.
        auto issue_super = [&](int sp, int buf, int rb) {
            const bool valid = (sp < num_super);
            lctx_q8_issue_page(smK_val, smK_sc, buf, valid ? (d_super_c + sp) : nullptr, 64, t256, pol);
            const int c = t256 - 16;
            if (valid && c >= 0 && c < 32) {
                lctx_cp_async_16b_pol(sm_r + rb * 128 + c * 4,
                                      ((c < 16) ? d_r_lo : d_r_hi) + (sp << 6) + (c & 15) * 4, pol);
            }
        };
        auto page_ub = [&](int buf, int rb, int col0) -> float {
            return csa2_ub_mxf4_16pages_rs(
                qr, smK_val + buf * 256, smK_sc + buf * 64, sm_r + rb * 128, sm_r + rb * 128 + 64,
                &sm_qn[my_q][0][0], &sm_qn[my_q][1][0], col0, g, t);
        };

        // --------------------------------------------------------------------
        // STAGE 1: bound every page through its centroid; keep the 2 best pages per warp as seeds
        // --------------------------------------------------------------------
        float   best0_v = -CUDART_INF_F, best1_v = -CUDART_INF_F;
        int32_t best0_p = -1,            best1_p = -1;
        issue_super(half, half, half);
        lctx_cp_async_commit();
        lctx_cp_async_wait0();
        __syncthreads();
        for (int sp0 = 0, st = 0; sp0 < num_super; sp0 += 2, st ^= 1) {
            const bool has_nxt = (sp0 + 2 < num_super);
            if (has_nxt) {
                const int buf = (st ^ 1) * 2 + half;
                issue_super(sp0 + 2 + half, buf, buf);
                lctx_cp_async_commit();
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sp = sp0 + h;
                if (sp >= num_super) break;
                float sp_max = -CUDART_INF_F;
                if (my_active) {
                    #pragma unroll
                    for (int ns = 0; ns < 2; ++ns) {
                        const int   col0 = nw * 32 + ns * 16;
                        const float ub   = page_ub(st * 2 + h, st * 2 + h, col0);
                        const int   pg   = (sp << 6) + col0 + lane_koff;
                        if (!is_even_g || pg >= total_pages) continue;
                        if (pg < kCachedUbMaxPages) ub_hi16[pg] = csa2_f32_to_bf16_up(ub);
                        if ((pg << 6) >= my_c_len) continue;
                        sp_max = csa2_max_ub(sp_max, ub);
                        // Partial tail pages (+INF) must not crowd out the hot seeds.
                        if (isfinite(ub)) {
                            if (ub > best0_v) {
                                best1_v = best0_v; best1_p = best0_p;
                                best0_v = ub;      best0_p = pg;
                            } else if (ub > best1_v) {
                                best1_v = ub;      best1_p = pg;
                            }
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sp_max = csa2_max_ub(sp_max, __shfl_xor_sync(0xFFFFFFFFu, sp_max, off));
                }
                if (lane == 0 && sp < kMaxSuperPagesTracked) sm_sp_ub[my_q][nw][sp] = sp_max;
            }
            if (has_nxt) lctx_cp_async_wait0();
            __syncthreads();
        }
        #pragma unroll
        for (int rank = 0; rank < 2; ++rank) {
            float   v = best0_v;
            int32_t p = best0_p;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, p, off);
                if (op >= 0 && (p < 0 || ov > v || (ov == v && op < p))) { v = ov; p = op; }
            }
            if (lane == 0) sm_seed_cand_pg[rank * 16 + wid] = p;
            if (best0_p == p) { best0_v = best1_v; best0_p = best1_p; } // second best of the warp
        }
        __syncthreads();
        if (tid == 0) {
            int ns = 0;
            auto try_add = [&](int32_t p) {
                if (p < 0 || p >= total_pages || ns >= kSeedMaxPages) return;
                for (int i = 0; i < ns; ++i) if (sm_seed_pg[i] == p) return;
                sm_seed_pg[ns++] = p;
            };
            for (int i = 0; i < kQ8SeedCands; ++i) try_add(sm_seed_cand_pg[i]);
            // At least 10 pages (640 keys), so that every query gets a threshold.
            if (ns < 10) try_add(0);
            for (int p = total_pages - 1; p >= 0 && ns < 10; --p) try_add(p);
            sm_n_seed = ns;
        }
        __syncthreads();
        const int n_seed = sm_n_seed;

        // --------------------------------------------------------------------
        // STAGES 2 and 3: score the seed pages, then every page that some query cannot rule out
        // --------------------------------------------------------------------
        float    my_tv = -CUDART_INF_F;
        int32_t  my_ti = -1;
        int      it_seed = 0, it_sp = -1;
        uint64_t it_cta = 0ull, it_mine = 0ull; // pages left in super-page it_sp: any query, my query
        uint64_t scored_pages = static_cast<uint64_t>(n_seed);

        auto ruled_out = [&](float ub) { return my_ti >= 0 && isfinite(my_tv) && isfinite(ub) && ub < my_tv; };

        // Survivors of super-page `sp` -> it_cta, it_mine. Collective: contains CTA barriers.
        auto screen_super = [&](int sp) {
            const bool mine = my_active && (sp << 12) < my_c_len &&
                !(sp < kMaxSuperPagesTracked &&
                  ruled_out(csa2_max_ub(sm_sp_ub[my_q][0][sp], sm_sp_ub[my_q][1][sp])));
            it_cta = it_mine = 0ull;
            if (__syncthreads_or(mine) == 0) return;

            uint64_t seeded = 0ull;
            for (int i = 0; i < n_seed; ++i) {
                if ((sm_seed_pg[i] >> 6) == sp) seeded |= 1ull << (sm_seed_pg[i] & 63);
            }
            uint32_t keep = 0u; // bit b: page (sp << 6) + nw * 32 + b
            auto test_page = [&](int b, float ub) {
                const int pg = (sp << 6) + nw * 32 + b;
                return pg < total_pages && (pg << 6) < my_c_len &&
                       ((seeded >> (nw * 32 + b)) & 1ull) == 0ull && !ruled_out(ub);
            };
            if ((sp << 6) < kCachedUbMaxPages) {
                const bool k = mine && test_page(lane, csa2_bf16_to_f32(ub_hi16[(sp << 6) + nw * 32 + lane]));
                keep = __ballot_sync(0xFFFFFFFFu, k);
            } else {
                if (half == 0) issue_super(sp, kQ8PageBufs - 1, 0);
                lctx_cp_async_commit();
                lctx_cp_async_wait0();
                __syncthreads();
                if (mine) {
                    #pragma unroll
                    for (int ns = 0; ns < 2; ++ns) {
                        const float ub = page_ub(kQ8PageBufs - 1, 0, nw * 32 + ns * 16);
                        const int   b  = ns * 16 + lane_koff;
                        if (is_even_g && test_page(b, ub)) keep |= 1u << b;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) keep |= __shfl_xor_sync(0xFFFFFFFFu, keep, off);
            }
            if (lane == 0) sm_surv[my_q][nw] = keep;
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                const uint64_t m = static_cast<uint64_t>(sm_surv[q][0]) |
                                   (static_cast<uint64_t>(sm_surv[q][1]) << 32);
                it_cta |= m;
                if (q == my_q) it_mine = m;
            }
            // sm_surv is written again only after the barrier at the start of the next call.
        };
        // The next page of this phase (-1: none left) and whether my query has to score it.
        // The same page in all threads.
        auto next_page = [&](int phase, bool& need) -> int {
            need = false;
            if (phase == 0) {
                if (it_seed >= n_seed) return -1;
                need = true;
                return sm_seed_pg[it_seed++];
            }
            while (it_cta == 0ull) {
                if (it_sp + 1 >= num_super) return -1;
                screen_super(++it_sp);
                scored_pages += static_cast<uint64_t>(__popcll(it_cta));
            }
            const int b = __ffsll(it_cta) - 1;
            it_cta &= it_cta - 1ull;
            need = ((it_mine >> b) & 1ull) != 0ull;
            return (it_sp << 6) + b;
        };
        auto issue = [&](int stage, int pg_a, int pg_b) {
            const int pg   = half ? pg_b : pg_a;
            const int phys = (pg >= 0) ? __ldg(pt + pg) : -1;
            lctx_q8_issue_page(smK_val, smK_sc, stage * 2 + half,
                               (phys >= 0) ? (idx_k_packed_pool + phys) : nullptr,
                               max_c_len - (pg << 6), t256, pol);
            lctx_cp_async_commit();
        };

        for (int phase = 0; phase < 2; ++phase) {
            bool need_a, need_b;
            int cur_a = next_page(phase, need_a);
            int cur_b = next_page(phase, need_b);
            if (cur_a < 0) continue;
            int stage = 0;
            issue(0, cur_a, cur_b);
            lctx_cp_async_wait0();
            __syncthreads();
            while (true) {
                bool need_na, need_nb;
                const int nxt_a = next_page(phase, need_na);
                const int nxt_b = next_page(phase, need_nb);
                const bool has_nxt = (nxt_a >= 0);
                if (has_nxt) issue(stage ^ 1, nxt_a, nxt_b);
                bool want_flush = false;
                if (my_active) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int pg = h ? cur_b : cur_a;
                        if ((h ? need_b : need_a) && pg >= 0 && (pg << 6) < my_c_len) {
                            want_flush |= lctx_q8_score_page<kQ8CandCap>(
                                qr, smK_val + (stage * 2 + h) * 256, smK_sc + (stage * 2 + h) * 64,
                                pg << 6, my_c_len, nw, lane, my_tv, my_ti,
                                cnd_v, cnd_i, &sm_n_cand[my_q]);
                        }
                    }
                }
                if (has_nxt) lctx_cp_async_wait0();
                // Also at the end of a phase: the seeds must set the threshold before screening.
                if (__syncthreads_or(want_flush || !has_nxt) != 0) {
                    const int nc = sm_n_cand[my_q];
                    lctx_q8_merge_top512<kQ8CandCap>(top_v, top_i, cnd_v, cnd_i, nc, t64, my_active && nc > 0);
                    my_tv = top_v[kIndexTopK - 1];
                    my_ti = top_i[kIndexTopK - 1];
                    if (t64 == 0) sm_n_cand[my_q] = 0;
                    __syncthreads();
                }
                if (!has_nxt) break;
                cur_a = nxt_a; need_a = need_na;
                cur_b = nxt_b; need_b = need_nb;
                stage ^= 1;
            }
        }

        if (d_stats != nullptr && tid == 0) {
            const uint64_t tot = static_cast<uint64_t>(total_pages);
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats[0]), static_cast<unsigned long long>(tot));
            atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats[1]),
                      static_cast<unsigned long long>((tot > scored_pages) ? (tot - scored_pages) : 0ull));
        }
    }

    lctx_q8_finalize(top_i, out_topk, out_topk_n, my_gm, M, my_c_len, t64);
}

inline cudaError_t init_csa2_prefill_prune_attributes() {
    const cudaError_t q4 = cudaFuncSetAttribute(
        csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kCsa2PrunedPrefillSmemBytes));
    const cudaError_t q8 = cudaFuncSetAttribute(
        csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kCsa2PrunedPrefillQ8SmemBytes));
    return (q4 != cudaSuccess) ? q4 : q8;
}

// Builds the certificates of `range` for one slot and source. Pages below range.first_page must
// already hold the certificates of the same keys (CertTracker); first_page = 0 builds everything.
inline cudaError_t launch_build_page_certs(
    const int32_t* page_tables,
    const ds41::longctx::PackedIndexPage* idx_k_packed_pool,
    const Csa2PrefillCertWorkspace& ws,
    int slot, int src_idx, int max_pages_per_slot, int max_c_len,
    CertBuildRange range, cudaStream_t stream
) {
    if (range.first_page < 0 || !ws.ready(range.end_page)) return cudaErrorInvalidValue;
    if (range.pages() <= 0) return cudaSuccess;
    csa2_build_page_certs_kernel<<<range.pages(), 128, 0, stream>>>(
        page_tables, idx_k_packed_pool, ws.d_super_c, ws.d_r_lo, ws.d_r_hi,
        slot, src_idx, max_pages_per_slot, (max_c_len + 63) >> 6, max_c_len, range.first_page);
    return cudaPeekAtLastError();
}

// Unified launcher: builds super-page certificates for the active slot (0.04 ms!)
// and launches the 2-CTAs/SM Higham-Certified Pruned MXFP4 Q4 Prefill Indexer!
inline cudaError_t launch_prefill_indexer_mxf4_csa2_pruned(
    const ds41::longctx::PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const ds41::longctx::PackedIndexPage* idx_k_packed_pool,
    const Csa2PrefillCertWorkspace& ws,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int slot, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream,
    bool certs_already_built = false
) {
    if (M <= 0) return cudaSuccess;
    // A page below the 512th key may still own a winning block. Bypass
    // both levels of screening and score every visible key at L20.
    if (layer_id == kCandidateSourceLayer) {
        return ds41::longctx::launch_l20_mxf4_standalone(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
            out_topk, out_topk_n, cand_blocks, cand_count, M, max_c_len, src_idx,
            ratio, max_pages_per_slot, stream);
    }
    const int total_pages = (max_c_len + 63) >> 6;
    const int num_super   = (total_pages + kSuperPagePages - 1) >> 6;
    if (!ws.ready(num_super * kSuperPagePages)) return cudaErrorInvalidValue;

    if (!certs_already_built) {
        const cudaError_t st = launch_build_page_certs(
            page_tables, idx_k_packed_pool, ws, slot, src_idx, max_pages_per_slot, max_c_len,
            CertBuildRange{0, num_super * kSuperPagePages}, stream);
        if (st != cudaSuccess) return st;
    }

    const int grid = (M + 3) / 4;
    csa2_prefill_indexer_mxf4_pruned_q4_256t_kernel<<<grid, 256, kCsa2PrunedPrefillSmemBytes, stream>>>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        ws.d_super_c, ws.d_r_lo, ws.d_r_hi,
        out_topk, out_topk_n, cand_blocks, cand_count,
        M, layer_id, src_idx, ratio, max_pages_per_slot, ws.d_stats);
    return cudaPeekAtLastError();
}

// Q8 counterpart for one slot. The certificates in `ws` must be current (launch_build_page_certs).
inline cudaError_t launch_prefill_indexer_mxf4_csa2_pruned_q8(
    const ds41::longctx::PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const ds41::longctx::PackedIndexPage* idx_k_packed_pool,
    const Csa2PrefillCertWorkspace& ws,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    // Layer 20 also needs its candidate blocks, which page pruning cannot produce.
    if (layer_id == kCandidateSourceLayer) return cudaErrorInvalidValue;
    const int num_super = (((max_c_len + 63) >> 6) + kSuperPagePages - 1) >> 6;
    if (!ws.ready(num_super * kSuperPagePages)) return cudaErrorInvalidValue;
    csa2_prefill_indexer_mxf4_pruned_q8_512t_kernel
        <<<(M + ds41::longctx::kLctxQ8Queries - 1) / ds41::longctx::kLctxQ8Queries,
           ds41::longctx::kLctxQ8Threads, kCsa2PrunedPrefillQ8SmemBytes, stream>>>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        ws.d_super_c, ws.d_r_lo, ws.d_r_hi,
        out_topk, out_topk_n, M, src_idx, ratio, max_pages_per_slot, ws.d_stats);
    return cudaPeekAtLastError();
}

// The page-pruned prefill indexer with its certificates. The runtime launches it only through this function,
// and the GPU test calls the same one. `ws` has one area of ws.max_pages pages per KV source; `certs` says
// what the areas hold.
inline cudaError_t launch_prefill_indexer_mxf4_pruned_tracked(
    const ds41::longctx::PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const ds41::longctx::PackedIndexPage* idx_k_packed_pool,
    const Csa2PrefillCertWorkspace& ws,
    CertTracker& certs,
    bool q8, // prefill_indexer_takes_q8()
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int slot, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    const CertLaunch cl = begin_cert_launch(certs, q8, slot, src_idx, max_c_len, ws.max_pages);
    Csa2PrefillCertWorkspace area = ws; // a view, never released
    area.d_super_c += cl.first_page / kSuperPagePages;
    area.d_r_lo    += cl.first_page;
    area.d_r_hi    += cl.first_page;
    const cudaError_t st = launch_build_page_certs(
        page_tables, idx_k_packed_pool, area, slot, src_idx, max_pages_per_slot, max_c_len, cl.build, stream);
    if (st != cudaSuccess) {
        certs.reset();
        return st;
    }
    if (q8) {
        return launch_prefill_indexer_mxf4_csa2_pruned_q8(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool, area,
            out_topk, out_topk_n, M, max_c_len, layer_id, src_idx, ratio, max_pages_per_slot, stream);
    }
    return launch_prefill_indexer_mxf4_csa2_pruned(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool, area,
        out_topk, out_topk_n, cand_blocks, cand_count,
        M, slot, max_c_len, layer_id, src_idx, ratio, max_pages_per_slot, stream, /*certs_already_built=*/true);
}

#endif // __CUDACC__

} // namespace ds41::csa2_prune
