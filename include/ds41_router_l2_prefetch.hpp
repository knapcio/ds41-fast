#pragma once

// ============================================================================
// include/ds41_router_l2_prefetch.hpp — Pass 20B + 20D Host Policy & Math
//
// Pure C++17 (no CUDA dependency) covering all three 0-ULP lossless wins:
//   1. Pass 20B — Attention-Window `wo_a + wo_b` Z2B L2 Prefetch
//      (`DS41_ATTN_WINDOW_L2PF`, default ON since v0.7.9: 2 MiB, 1 CTA, 128 ns pace;
//       `DS41_Z2B_BULK_L2_PREFETCH=1` adds the Z2B bulk form, default OFF)
//   2. Pass 20D-1 — Certified 0-ULP INT8 Router Screen + Exact BF16 Rescore
//      (`DS41_CERT_INT8_ROUTER=1`, default ON for M <= 32, BINV=1 exact)
//   3. Pass 20D-2 — Split-Nibble (`DS41_CERT_SPLIT_NIBBLE`) Decoupling from
//      `dspark_svd_head` and `dspark_int4_head` (0-ULP exact byte-pair decode)
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#define DS41_P20BD_HD __host__ __device__ __forceinline__
#else
#define DS41_P20BD_HD inline
#endif

namespace ds41::p20bd {

// ============================================================================
// Constants
// ============================================================================
inline constexpr int      kAttnL2pfDefaultMaxM      = 12;
inline constexpr int      kAttnL2pfHardMaxM         = 32;
inline constexpr double   kAttnL2pfDefaultMb        = 2.0;  // v0.7.9 (was 9.0)
inline constexpr double   kAttnL2pfHardMaxMb        = 20.0; // Below GB10's 24 MiB L2
inline constexpr int      kAttnL2pfDefaultCtas      = 1;    // v0.7.9 (was 2)
inline constexpr uint32_t kAttnL2pfDefaultPaceNs    = 128u; // v0.7.9 (was 0)
// Two nodes (TpFeaturePolicy::long_core_l2pf): wo_a is 16.8 MB per node, and the attention core leaves DRAM idle long enough
// for most of it. One CTA would take longer than the core for that, four do not.
inline constexpr double   kAttnL2pfLongMb           = 12.0;
inline constexpr int      kAttnL2pfLongCtas         = 4;

// Silicon-verified default M caps on GB10 (sm_121a):
//   - Standalone (Ranks 1..3): M <= 6 strictly beats BF16 (-0.328 ms/40L @ M=1, -0.074 ms/40L @ M=6).
//   - Co-scheduled inside Pass 17E (Rank 0): M <= 4 beats P17E-BF16 (-0.172 ms/40L @ M=1),
//     avoiding rescore tail when Role A is already hidden behind Role B at M >= 5.
//   - Hard cap M <= 32 (env-overridable via DS41_CERT_INT8_ROUTER_MAX_M=32, 100% 0-ULP verified).
inline constexpr int      kCertRouterDefaultMaxM        = 6;
inline constexpr int      kCertRouterCoschedDefaultMaxM = 4;
inline constexpr int      kCertRouterHardMaxM           = 32;
inline constexpr int      kCertRouterExperts        = ds41::kNumRoutedExperts; // 384
inline constexpr int      kCertRouterTopK           = ds41::kTopK;             // 6
inline constexpr int      kCertRouterMaskWords      = (kCertRouterExperts + 31) / 32; // 12
inline constexpr float    kCertRouterScaleFactor    = ds41::kRoutedScalingFactor;

// Safety margins for Certified INT8 Router Cauchy-Schwarz + Higham MMA rounding:
//   - Relative quantization residual inflation: 5e-4 (covers FP32 sqrt(sum x^2) & mul rounding)
//   - Weight L2 norm multiplier: 2.0e-4 (covers T=320 mma.m16n8k16 steps even when err_norm == 0!)
//   - Epilogue + bias safety margin: 1e-5 * (1 + |f_hi| + |bias|) (covers expf/log1pf/sqrtf/add ULPs)
inline constexpr double   kCertRouterErrRelMargin   = 5.0e-4;
inline constexpr double   kCertRouterMmaNormMargin  = 2.0e-4;
inline constexpr float    kCertRouterEpiMarginRel   = 1.0e-5f;

// ============================================================================
// Environment Gates
// ============================================================================
inline bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_flag_default_off(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

// P41F uses 8 columns/CTA for all three matrices. Keep the 80 KiB
// router tiles at the front of the grid, ahead of the 40 KiB FP8 tiles.
inline constexpr int kRouterBlocks = kNumRoutedExperts / 8;
inline constexpr int kSharedBlocks = kMoeInterPerRank / 8;
inline constexpr int kFusedBlocks = kRouterBlocks + 2 * kSharedBlocks;
static_assert(kRouterBlocks == 48 && kFusedBlocks == 4 * 48);

inline constexpr bool router_ldg256_shape(int m, int intermediate, int k,
                                         uintptr_t addresses) noexcept {
    return m >= 1 && m <= 8 && intermediate == kMoeInterPerRank &&
           k == kHiddenSize && (addresses & 31u) == 0;
}

inline bool router_ldg256_enabled() noexcept {
    static const bool enabled = env_flag_default_on("DS41_ROUTER_SHARED_LDG256");
    return enabled;
}

// Pass 20B: Attention-Window wo_a + wo_b L2 Prefetch. Default ON since v0.7.9 (`0` = off) with
// the paced 2 MiB / 1 CTA / 128 ns budget and the evict_normal hint (DS41_L2PF_WINDOWS bit 4):
// chosen by a four-node single-stream A/B against v0.7.8. (It was default OFF after task-10158, which measured the old
// unpaced 9 MiB / 2 CTA / evict_last form while the deferred mHC still filled the windows.)
inline bool env_attn_window_l2pf() noexcept {
    return env_flag_default_on("DS41_ATTN_WINDOW_L2PF");
}

inline bool env_z2b_bulk_l2_prefetch() noexcept {
    const char* v = std::getenv("DS41_Z2B_BULK_L2_PREFETCH");
    return v && std::strcmp(v, "1") == 0;
}

inline int env_attn_l2pf_max_m() noexcept {
    const char* v = std::getenv("DS41_ATTN_L2PF_MAX_M");
    if (!v || v[0] == '\0') return kAttnL2pfDefaultMaxM;
    const int m = std::atoi(v);
    if (m <= 0) return 0;
    return std::min(m, kAttnL2pfHardMaxM);
}

// `long_core` = TpFeaturePolicy::long_core_l2pf: two nodes have their own defaults.
inline size_t env_attn_l2pf_cap_bytes(bool long_core = false) noexcept {
    const char* v = std::getenv("DS41_ATTN_L2PF_MB");
    double mb = long_core ? kAttnL2pfLongMb : kAttnL2pfDefaultMb;
    if (v && v[0] != '\0') {
        char* endp = nullptr;
        const double parsed = std::strtod(v, &endp);
        if (endp && endp != v && std::isfinite(parsed)) {
            mb = parsed;
        }
    }
    if (mb <= 0.0) return 0u;
    if (mb > kAttnL2pfHardMaxMb) mb = kAttnL2pfHardMaxMb;
    const size_t raw = static_cast<size_t>(mb * (1024.0 * 1024.0));
    return raw & ~static_cast<size_t>(127u); // 128B cache-line aligned
}

// DS41_ATTN_L2PF_LATE_JOIN (`0` or `1`; default on with two nodes, off with one): wo_a may start while the attention-core
// prefetch still runs, as always with three and four. It only reads weights, so only the end of the segment waits for it.
inline bool env_attn_l2pf_late_join(bool long_core = false) noexcept {
    const char* v = std::getenv("DS41_ATTN_L2PF_LATE_JOIN");
    return v != nullptr && (v[0] == '0' || v[0] == '1') && v[1] == '\0' ? v[0] == '1' : long_core;
}

inline int env_attn_l2pf_ctas(bool long_core = false) noexcept {
    const char* v = std::getenv("DS41_ATTN_L2PF_CTAS");
    if (!v || v[0] == '\0') return long_core ? kAttnL2pfLongCtas : kAttnL2pfDefaultCtas;
    const int c = std::atoi(v);
    if (c < 1) return 1;
    if (c > 8) return 8;
    return c;
}

inline uint32_t env_attn_l2pf_pace_ns() noexcept {
    const char* v = std::getenv("DS41_ATTN_L2PF_PACE_NS");
    if (!v || v[0] == '\0') return kAttnL2pfDefaultPaceNs;
    const int ns = std::atoi(v);
    if (ns <= 0) return 0u;
    if (ns > 256) return 256u;
    return static_cast<uint32_t>(ns);
}

// Upper bound on how long the attention-core prefetch may keep `s_aux_` busy. The shared
// expert's W2 is queued on `s_aux_` later in the same layer (after wo_a/wo_b and the attention
// AllReduce, >= ~80 us at C1), so the prefetch must finish well before. Nominal duration:
//   paced:   ceil(lines / (CTAS * 128)) * PACE_NS      (lines = bytes / 128)
//   unpaced: bytes / 200 GB/s                          (DRAM-bound issue)
// The default 2 MiB / 1 CTA / 128 ns is 16.4 us; the cap trims only larger configurations.
inline constexpr uint64_t kAttnL2pfMaxNs       = 48000u;
inline constexpr double   kAttnL2pfUnpacedGbps = 200.0;

inline constexpr uint64_t attn_l2pf_nominal_ns(size_t bytes, int ctas, uint32_t pace_ns) noexcept {
    const uint64_t lines   = (static_cast<uint64_t>(bytes) + 127u) >> 7;
    const uint64_t threads = static_cast<uint64_t>(ctas < 1 ? 1 : ctas) * 128u;
    return pace_ns > 0u
        ? ((lines + threads - 1u) / threads) * static_cast<uint64_t>(pace_ns)
        : static_cast<uint64_t>(static_cast<double>(bytes) / kAttnL2pfUnpacedGbps);
}

// Largest 128 B-aligned cap <= `cap_bytes` whose nominal duration is <= kAttnL2pfMaxNs.
inline constexpr size_t clamp_attn_l2pf_cap_bytes(size_t cap_bytes, int ctas, uint32_t pace_ns) noexcept {
    if (attn_l2pf_nominal_ns(cap_bytes, ctas, pace_ns) <= kAttnL2pfMaxNs) return cap_bytes;
    const uint64_t threads = static_cast<uint64_t>(ctas < 1 ? 1 : ctas) * 128u;
    const uint64_t max_bytes = pace_ns > 0u
        ? (kAttnL2pfMaxNs / pace_ns) * threads * 128u
        : static_cast<uint64_t>(static_cast<double>(kAttnL2pfMaxNs) * kAttnL2pfUnpacedGbps);
    const uint64_t capped = max_bytes < cap_bytes ? max_bytes : cap_bytes;
    return static_cast<size_t>(capped) & ~static_cast<size_t>(127u);
}

// Pass 20D-1: Certified 0-ULP INT8 Router (opt-in via DS41_CERT_INT8_ROUTER=1;
// default OFF after live 4-Spark A/B task-10158 lifted C1_prose & C2)
inline bool env_cert_int8_router() noexcept {
    return env_flag_default_off("DS41_CERT_INT8_ROUTER");
}

inline int env_cert_int8_router_max_m() noexcept {
    const char* v = std::getenv("DS41_CERT_INT8_ROUTER_MAX_M");
    if (!v || v[0] == '\0') return kCertRouterDefaultMaxM;
    const int m = std::atoi(v);
    if (m <= 0) return 0;
    return std::min(m, kCertRouterHardMaxM);
}

inline int env_cert_int8_router_cosched_max_m() noexcept {
    const char* v = std::getenv("DS41_CERT_INT8_ROUTER_MAX_M");
    if (!v || v[0] == '\0') return kCertRouterCoschedDefaultMaxM;
    const int m = std::atoi(v);
    if (m <= 0) return 0;
    return std::min(m, 16); // Pass 17E co-scheduled grid supports M <= 16
}

// ============================================================================
// Pass 20B: Attention-Window L2 Prefetch Span Planner
// ============================================================================
inline constexpr size_t kZ2bBulkChunkBytes = 128u * 1024u;

struct Z2bBulkSpan {
    size_t offset;
    size_t bytes;

    DS41_P20BD_HD size_t chunk_count() const noexcept {
        return bytes / kZ2bBulkChunkBytes + (bytes % kZ2bBulkChunkBytes != 0);
    }
    DS41_P20BD_HD uint32_t chunk_bytes(size_t index) const noexcept {
        if (index >= chunk_count()) return 0u;
        const size_t remaining = bytes - index * kZ2bBulkChunkBytes;
        return static_cast<uint32_t>(remaining < kZ2bBulkChunkBytes ? remaining : kZ2bBulkChunkBytes);
    }
};

// Only hint whole aligned 16-byte units inside the capped allocation. Neither
// the allocation end nor the chunk index may wrap before the bounds check.
DS41_P20BD_HD Z2bBulkSpan plan_z2b_bulk_span(uintptr_t base, size_t bytes) noexcept {
    if (!base || bytes > UINTPTR_MAX - base) return {};
    const size_t prefix = (16u - (base & 15u)) & 15u;
    if (bytes <= prefix) return {};
    return {prefix, (bytes - prefix) & ~size_t{15}};
}

// cp.async.bulk.prefetch.L2 needs a 16-byte aligned address and a size that is a non-zero
// multiple of 16; PTX does not promise that a misaligned or out-of-bounds hint is a no-op.
// The planner above guarantees both for every chunk; the kernel re-checks with this.
DS41_P20BD_HD bool z2b_bulk_chunk_ok(uintptr_t addr, uint32_t bytes) noexcept {
    return bytes != 0u && ((addr | static_cast<uintptr_t>(bytes)) & 15u) == 0u;
}

struct AttnWindowL2pfPlan {
    const uint8_t* ptr0   = nullptr;
    size_t         bytes0 = 0u;
    const uint8_t* ptr1   = nullptr;
    size_t         bytes1 = 0u;
    bool           woa_is_z2b = false;
    bool           wob_is_z2b = false;

    size_t total_bytes() const noexcept { return bytes0 + bytes1; }
    bool   valid() const noexcept { return (ptr0 != nullptr && bytes0 > 0u) || (ptr1 != nullptr && bytes1 > 0u); }
};

inline AttnWindowL2pfPlan plan_attn_window_l2pf_spans(
    const void* woa_ptr, size_t woa_bytes, bool woa_is_z2b,
    const void* wob_ptr, size_t wob_bytes, bool wob_is_z2b,
    size_t cap_bytes
) noexcept {
    AttnWindowL2pfPlan plan{};
    if (cap_bytes == 0u) return plan;
    size_t rem = cap_bytes;

    if (woa_ptr != nullptr && woa_bytes > 0u && rem > 0u) {
        const size_t take0 = std::min(woa_bytes, rem);
        plan.ptr0       = static_cast<const uint8_t*>(woa_ptr);
        plan.bytes0     = take0;
        plan.woa_is_z2b = woa_is_z2b;
        rem -= take0;
    }
    if (wob_ptr != nullptr && wob_bytes > 0u && rem > 0u) {
        const size_t take1 = std::min(wob_bytes, rem);
        if (plan.ptr0 == nullptr) {
            plan.ptr0       = static_cast<const uint8_t*>(wob_ptr);
            plan.bytes0     = take1;
            plan.woa_is_z2b = wob_is_z2b;
        } else {
            plan.ptr1       = static_cast<const uint8_t*>(wob_ptr);
            plan.bytes1     = take1;
            plan.wob_is_z2b = wob_is_z2b;
        }
    }
    return plan;
}

inline bool should_launch_attn_window_l2pf(
    bool env_enabled,
    bool force_prefill_kernels,
    bool sp_active,
    bool use_enc_cqsp64,
    bool use_lctx_flash_decode,
    int  M_q,
    int  max_m,
    bool has_aux_stream,
    size_t cap_bytes
) noexcept {
    return env_enabled &&
           !force_prefill_kernels &&
           !sp_active &&
           !use_enc_cqsp64 &&
           use_lctx_flash_decode &&
           has_aux_stream &&
           (cap_bytes > 0u) &&
           (M_q >= 1 && M_q <= max_m);
}

// ============================================================================
// Pass 20D-1: Certified 0-ULP INT8 Router View & Exact Certification Math
// ============================================================================
struct CertInt8RouterView {
    const int8_t* w_int8    = nullptr; // [E, K] symmetric per-row INT8
    const float*  row_scale = nullptr; // [E]    amax / 127.0f
    const float*  row_bound = nullptr; // [E]    certified Cauchy-Schwarz + Higham MMA bound
    int           rows      = 0;       // E = 384
    int           cols      = 0;       // K = 5120

    bool valid() const noexcept {
        return w_int8 != nullptr && row_scale != nullptr && row_bound != nullptr &&
               rows == kCertRouterExperts && cols > 0 && ((cols & 31) == 0);
    }
};

DS41_P20BD_HD float f32_pos_inf() noexcept {
#if defined(__CUDA_ARCH__)
    return __int_as_float(0x7F800000);
#else
    uint32_t u = 0x7F800000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
#endif
}

DS41_P20BD_HD float f32_next_up(float x) noexcept {
    if (!std::isfinite(x)) return x;
    if (x == 0.0f) {
        uint32_t u = 1u;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    }
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if (x > 0.0f) ++u;
    else          --u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

DS41_P20BD_HD float router_epilogue_f32(float v) noexcept {
    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
    return sqrtf(sp);
}

DS41_P20BD_HD float compute_cert_router_row_bound(double err_norm_f64, double w_norm_f64) noexcept {
    if (!std::isfinite(err_norm_f64) || !std::isfinite(w_norm_f64) ||
        err_norm_f64 < 0.0 || w_norm_f64 < 0.0) {
        return f32_pos_inf();
    }
    const double raw = err_norm_f64 * (1.0 + kCertRouterErrRelMargin)
                     + w_norm_f64   * kCertRouterMmaNormMargin
                     + 1.0e-35;
    float f = static_cast<float>(raw);
    if (std::isfinite(f) && static_cast<double>(f) < raw) {
        f = f32_next_up(f);
    }
    return f32_next_up(f);
}

DS41_P20BD_HD void cert_router_score_bounds(
    float s_hat,
    float delta,
    float bias,
    float& lb_out,
    float& ub_out,
    bool&  finite_ok
) noexcept {
    if (!std::isfinite(s_hat) || !std::isfinite(delta) || !std::isfinite(bias) || delta < 0.0f) {
        lb_out    = -f32_pos_inf();
        ub_out    =  f32_pos_inf();
        finite_ok = false;
        return;
    }
    const float s_lo = s_hat - delta;
    const float s_hi = s_hat + delta;
    const float f_lo = router_epilogue_f32(s_lo);
    const float f_hi = router_epilogue_f32(s_hi);
    if (!std::isfinite(f_lo) || !std::isfinite(f_hi)) {
        lb_out    = -f32_pos_inf();
        ub_out    =  f32_pos_inf();
        finite_ok = false;
        return;
    }
    const float eps = kCertRouterEpiMarginRel * (1.0f + fabsf(f_hi) + fabsf(bias));
    const float lb  = (f_lo + bias) - eps;
    const float ub  = (f_hi + bias) + eps;
    if (!std::isfinite(lb) || !std::isfinite(ub)) {
        lb_out    = -f32_pos_inf();
        ub_out    =  f32_pos_inf();
        finite_ok = false;
        return;
    }
    lb_out    = lb;
    ub_out    = ub;
    finite_ok = true;
}

// Host reference quantizer: BF16-rounded floats -> symmetric per-row INT8 + exact FP64 residual bound
inline void quantize_router_row_sym_i8(
    const float* w_row_bf16_as_f32,
    int K,
    int8_t* q_out,
    float& scale_out,
    float& bound_out
) noexcept {
    double amax = 0.0;
    double w2   = 0.0;
    bool   non_finite = false;
    for (int k = 0; k < K; ++k) {
        const float v = w_row_bf16_as_f32[k];
        if (!std::isfinite(v)) {
            non_finite = true;
            break;
        }
        const double dv = static_cast<double>(v);
        amax = std::max(amax, std::fabs(dv));
        w2  += dv * dv;
    }
    if (non_finite) {
        for (int k = 0; k < K; ++k) q_out[k] = 0;
        scale_out = 0.0f;
        bound_out = std::numeric_limits<float>::infinity();
        return;
    }
    const float sc = (amax > 0.0) ? static_cast<float>(amax / 127.0) : 0.0f;
    scale_out = sc;
    const double inv_sc = (sc > 0.0f) ? (1.0 / static_cast<double>(sc)) : 0.0;
    double err2 = 0.0;
    for (int k = 0; k < K; ++k) {
        const double dv = static_cast<double>(w_row_bf16_as_f32[k]);
        int qi = 0;
        if (sc > 0.0f) {
            qi = static_cast<int>(std::nearbyint(dv * inv_sc));
            qi = std::max(-127, std::min(127, qi));
        }
        q_out[k] = static_cast<int8_t>(qi);
        const double recon = static_cast<double>(qi) * static_cast<double>(sc);
        const double diff  = dv - recon;
        err2 += diff * diff;
    }
    bound_out = compute_cert_router_row_bound(std::sqrt(err2), std::sqrt(w2));
}

struct CertRouterHostResult {
    int32_t top_ids[kCertRouterTopK]{};
    float   top_weights[kCertRouterTopK]{};
    int     num_survivors = 0;
    bool    failed_closed = false;
};

// Exact canonical Top-6 + FP64 normalization over `raw_r[0..E-1]` (matching GPU `topk6_csr` bit-for-bit)
inline void canonical_router_topk6_host(
    const float* raw_r,
    const float* bias,
    int E,
    const uint32_t* surv_mask, // optional 12-word bitmask; nullptr => all experts active
    int32_t out_ids[kCertRouterTopK],
    float   out_weights[kCertRouterTopK]
) noexcept {
    int32_t sel_ids[kCertRouterTopK]{};
    float   sel_r[kCertRouterTopK]{};
    uint8_t used[kCertRouterExperts]{};

    for (int k = 0; k < kCertRouterTopK; ++k) {
        float   best_b = -1.0e30f;
        float   best_r = 0.0f;
        int32_t best_e = (1 << 29);
        for (int e = 0; e < E; ++e) {
            if (used[e]) continue;
            if (surv_mask != nullptr && ((surv_mask[e >> 5] >> (e & 31)) & 1u) == 0u) continue;
            const float r  = raw_r[e];
            const float cb = r + bias[e];
            if (cb > best_b || (cb == best_b && e < best_e)) {
                best_b = cb;
                best_r = r;
                best_e = e;
            }
        }
        if (best_e >= 0 && best_e < E) used[best_e] = 1u;
        sel_ids[k] = best_e;
        sel_r[k]   = best_r;
    }

    double denom = 1.0e-20;
    for (int k = 0; k < kCertRouterTopK; ++k) {
        denom += static_cast<double>(sel_r[k]);
    }
    for (int k = 0; k < kCertRouterTopK; ++k) {
        int rank = 0;
        for (int j = 0; j < kCertRouterTopK; ++j) {
            if (sel_ids[j] < sel_ids[k] || (sel_ids[j] == sel_ids[k] && j < k)) ++rank;
        }
        const float w = static_cast<float>(
            (static_cast<double>(sel_r[k]) / denom) * static_cast<double>(kCertRouterScaleFactor));
        out_ids[rank]     = sel_ids[k];
        out_weights[rank] = w;
    }
}

// Host reference of Pass 20D-1 Certified INT8 Router Screen + Exact BF16 Rescore
// Accepts an optional custom exact dot function `exact_dot_fn(e)` so tests can inject
// simulated MMA rounding perturbation or exact FP32/BF16 ascending-K dot products!
template <class ExactDotFn, class ScreenDotFn>
inline CertRouterHostResult cert_router_screen_and_rescore_host(
    const float* x_row,
    int K,
    int E,
    const float* row_scale,
    const float* row_bound,
    const float* bias,
    ScreenDotFn&& screen_dot_fn,
    ExactDotFn&& exact_dot_fn
) noexcept {
    CertRouterHostResult res{};
    double x2 = 0.0;
    bool x_ok = true;
    for (int k = 0; k < K; ++k) {
        if (!std::isfinite(x_row[k])) { x_ok = false; break; }
        const double dv = static_cast<double>(x_row[k]);
        x2 += dv * dv;
    }
    const float x_norm = x_ok ? static_cast<float>(std::sqrt(x2)) : std::numeric_limits<float>::infinity();
    if (!std::isfinite(x_norm)) x_ok = false;

    float lb[kCertRouterExperts]{};
    float ub[kCertRouterExperts]{};
    bool all_ok = x_ok;

    if (all_ok) {
        for (int e = 0; e < E; ++e) {
            const float s_hat = screen_dot_fn(e) * row_scale[e];
            const float delta = x_norm * row_bound[e];
            bool ok_e = false;
            cert_router_score_bounds(s_hat, delta, bias[e], lb[e], ub[e], ok_e);
            if (!ok_e) {
                all_ok = false;
                break;
            }
        }
    }

    uint32_t surv_mask[kCertRouterMaskWords]{};
    if (!all_ok) {
        res.failed_closed = true;
        res.num_survivors = E;
        for (int e = 0; e < E; ++e) {
            surv_mask[e >> 5] |= (1u << (e & 31));
        }
    } else {
        // Find 6th-largest LB (exact O(E * 6), no sorting needed)
        float top6_lb[kCertRouterTopK];
        for (int k = 0; k < kCertRouterTopK; ++k) top6_lb[k] = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) {
            const float v = lb[e];
            if (v > top6_lb[kCertRouterTopK - 1]) {
                int pos = kCertRouterTopK - 1;
                while (pos > 0 && v > top6_lb[pos - 1]) {
                    top6_lb[pos] = top6_lb[pos - 1];
                    --pos;
                }
                top6_lb[pos] = v;
            }
        }
        const float L6 = top6_lb[kCertRouterTopK - 1];
        if (!std::isfinite(L6)) {
            res.failed_closed = true;
            res.num_survivors = E;
            for (int e = 0; e < E; ++e) surv_mask[e >> 5] |= (1u << (e & 31));
        } else {
            int n_surv = 0;
            for (int e = 0; e < E; ++e) {
                if (ub[e] >= L6) {
                    surv_mask[e >> 5] |= (1u << (e & 31));
                    ++n_surv;
                }
            }
            if (n_surv < kCertRouterTopK) {
                // Defensive fail-closed if degenerate bounds ever yielded < K survivors
                res.failed_closed = true;
                n_surv = E;
                for (int e = 0; e < E; ++e) surv_mask[e >> 5] |= (1u << (e & 31));
            }
            res.num_survivors = n_surv;
        }
    }

    float exact_r[kCertRouterExperts]{};
    for (int e = 0; e < E; ++e) {
        if ((surv_mask[e >> 5] >> (e & 31)) & 1u) {
            exact_r[e] = router_epilogue_f32(exact_dot_fn(e));
        }
    }
    canonical_router_topk6_host(exact_r, bias, E, surv_mask, res.top_ids, res.top_weights);
    return res;
}

// ============================================================================
// Pass 20D-2: Split-Nibble Exact Byte-Pair Reconstruction Helper
//   In 2-plane Split-Nibble layout:
//     hi_byte = (h0 & 0xF) | ((h1 & 0xF) << 4)
//     lo_byte = (l0 & 0xF) | ((l1 & 0xF) << 4)
//   Reconstructs original int8 pair (w0, w1) with 0-bit loss for all 256x256 inputs!
// ============================================================================
DS41_P20BD_HD void split_nibble_reconstruct_i8_pair(
    uint8_t hi_byte,
    uint8_t lo_byte,
    int8_t& w0_out,
    int8_t& w1_out
) noexcept {
    const uint8_t u0 = static_cast<uint8_t>((((hi_byte & 0x0Fu) << 4) | (lo_byte & 0x0Fu)) ^ 0x80u);
    const uint8_t u1 = static_cast<uint8_t>(((hi_byte & 0xF0u) | (lo_byte >> 4)) ^ 0x80u);
    w0_out = static_cast<int8_t>(u0);
    w1_out = static_cast<int8_t>(u1);
}

// Pack 4 int8 weights reconstructed from 2 hi4 bytes + 2 lo4 bytes into a little-endian uint32_t
DS41_P20BD_HD uint32_t split_nibble_reconstruct_i8x4_u32(
    uint32_t hi16, // low 16 bits = 2 hi4 bytes (4 elements)
    uint32_t lo16  // low 16 bits = 2 lo4 bytes (4 elements)
) noexcept {
    const uint32_t h0 = hi16 & 0xFFu;
    const uint32_t h1 = (hi16 >> 8) & 0xFFu;
    const uint32_t l0 = lo16 & 0xFFu;
    const uint32_t l1 = (lo16 >> 8) & 0xFFu;
    const uint32_t b0 = (((h0 & 0x0Fu) << 4) | (l0 & 0x0Fu)) ^ 0x80u;
    const uint32_t b1 = ((h0 & 0xF0u) | (l0 >> 4)) ^ 0x80u;
    const uint32_t b2 = (((h1 & 0x0Fu) << 4) | (l1 & 0x0Fu)) ^ 0x80u;
    const uint32_t b3 = ((h1 & 0xF0u) | (l1 >> 4)) ^ 0x80u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Decoupled DSpark head eligibility checks (Pass 20D-2):
// Both DSpark INT4 head build AND DSpark SVD Stage-3 rescore now work seamlessly
// regardless of whether `cert_int8_head.split_nibble` is true or false!
inline bool dspark_int4_head_compatible_with_cert_head(
    bool has_cert_head, bool /*split_nibble*/, int hidden_size
) noexcept {
    return has_cert_head && hidden_size > 0 && ((hidden_size & 31) == 0);
}

inline bool dspark_svd_int8_rescore_compatible_with_cert_head(
    bool has_cert_head, bool /*split_nibble*/, int hidden_size
) noexcept {
    return has_cert_head && hidden_size > 0 && ((hidden_size & 15) == 0);
}

} // namespace ds41::p20bd
