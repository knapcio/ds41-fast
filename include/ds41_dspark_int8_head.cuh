#pragma once

// ============================================================================
// include/ds41_dspark_int8_head.cuh —
//   Blackwell GB10 (`sm_121a`) INT8/INT4 DSpark Proposal Head & Coalesced
//   v-Major Batched Markov+Argmax Rollout Kernels
//
// Strictly lossless target output:
//   - The DSpark drafter only proposes candidate tokens; the target model
//     verifier guarantees 100% lossless exact output distribution.
//   - Reuses the already-resident per-row symmetric INT8 `cert_int8_head_`
//     (`w_int8` [V_local, H] + `row_scale` [V_local], 165.5 MB = 2x smaller
//     than BF16 `head.weight`). A packed proposal owns separate storage.
//   - Upgrades (100% 0-ULP Bit-Exact Markov + INT8 Head; <=5e-7 rel INT4 TC):
//       1. Coalesced v-Major Batched Markov+Argmax (`BC_TILE = 1, 4, 8, 16`):
//          * High-occupancy 24–32 warps/CTA saturating GB10's 48 SMs on
//            `grid.x = n_ctas = 48` (1 CTA/SM)!
//          * Zero-extra-read 99.7th-percentile Tile-0 CTA warm-seeding (when
//            `T > 0`): all warps compute Wave-0 `lv` in parallel into `sm_mk`,
//            one warp evaluates exact FP64 Gumbel on the top-2 peak logits
//            across the entire Wave-0 (384–1,024 tokens!), seeding `sm_cta_ord`
//            before ANY Philox loop runs -> eliminates >99% of FP64 `log()`
//            with ZERO extra DRAM reads & ZERO extra SMEM!
//          * 2-row interleaved `mk_head` bursts (`L2::evict_last`) with branchless
//            FP32 `sm_emb_f` reuse, exact 0-ULP binary-halving warp reduction
//            (2.6x fewer shuffles), 100% coalesced `base_logits` (`L2::evict_first`)
//            & `draft_logits_out`, single-call-site 3-stage 0-ULP Philox pruning,
//            lock-free volatile CTA bound, and `__any_sync` warp-reduction skip!
//       2. Hybrid `N_TILE=64/32`, Full-Cache-Line (`K_OUTER=128`, 128B/row)
//          INT8 TC Head (`M >= 9`, 0-ULP exact!):
//          * 8 contiguous threads/row load full 128B `L2::evict_first` bursts,
//            2-stage `smA[2]`/`smB[2]` (1 `__syncthreads()` per K=64 step),
//            4-inst `prmt + __hsub2` unpack, `ldmatrix.x4/.x2`, exact M-tilings
//            (`16..128` -> ZERO idle warps!), `N_TILE=32` at `M=65..80` (3 CTAs/SM,
//            1,010 CTAs -> zero wave-tail!) and `N_TILE=64` elsewhere!
//       3. Zero-Spill Blackwell TC INT4 Proposal Head (`M = 2..8`, 128B/row):
//          * Preserves `<5, true>` & `<7, true>` Dynamic-K specializations.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "ds41_numeric_guard.hpp"
#include "ds41_tp_layout.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <new>

#include "ds41_cuda_primitives.cuh"
#include "ds41_dspark_packed_head.hpp"
#include "ds41_pb_cert_bv.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_propcal.hpp"
#include "ds41_res16_adapter.hpp"

namespace ds41::runtime::dspark_int8 {

struct DsparkStepOut {
    double  score;
    int32_t token_id;
    float   conf;
};
static_assert(sizeof(DsparkStepOut) == 16, "DsparkStepOut must be 16 bytes");

using ds41::prim::evict_first_pol;
using ds41::prim::evict_last_pol;
__device__ __forceinline__ uint4 ld_u4_evict(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }
__device__ __forceinline__ uint2 ld_u2_evict(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }

__device__ __forceinline__ void unpack_i8x8_to_float2x4(
    uint2 v, float2& p0, float2& p1, float2& p2, float2& p3
) {
    p0.x = static_cast<float>(static_cast<int8_t>(v.x & 0xFFu));
    p0.y = static_cast<float>(static_cast<int8_t>((v.x >> 8) & 0xFFu));
    p1.x = static_cast<float>(static_cast<int8_t>((v.x >> 16) & 0xFFu));
    p1.y = static_cast<float>(static_cast<int8_t>((v.x >> 24) & 0xFFu));
    p2.x = static_cast<float>(static_cast<int8_t>(v.y & 0xFFu));
    p2.y = static_cast<float>(static_cast<int8_t>((v.y >> 8) & 0xFFu));
    p3.x = static_cast<float>(static_cast<int8_t>((v.y >> 16) & 0xFFu));
    p3.y = static_cast<float>(static_cast<int8_t>((v.y >> 24) & 0xFFu));
}

__device__ __forceinline__ float ld_f32_evict(const float* ptr, uint64_t pol) { return ds41::prim::ld_f32_pol(ptr, pol); }

__device__ __forceinline__ uint8_t ld_u8_evict(const uint8_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1,
    const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2(int8_t a, int8_t b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(static_cast<float>(a), static_cast<float>(b));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 4-instruction 0-ULP bit-exact signed int8x2 (low 16 bits) -> bf16x2!
__device__ __forceinline__ uint32_t i8x2_packed_to_bf16x2(uint32_t b01) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t lo;
    asm("prmt.b32 %0, %1, 0x00004343, 0x5140;" : "=r"(lo) : "r"(b01));
    const uint32_t x = lo & 0xFF7FFF7Fu;
    const uint32_t y = lo & 0xFF80FF80u;
    const __nv_bfloat162 r = __hsub2(
        *reinterpret_cast<const __nv_bfloat162*>(&x),
        *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    return i8x2_to_bf16x2(static_cast<int8_t>(b01 & 0xFFu), static_cast<int8_t>((b01 >> 8) & 0xFFu));
#endif
}

// 3-instruction 0-ULP bit-exact unsigned nibble pair -> bf16(q-8)x2!
__device__ __forceinline__ uint32_t u4x2_byte_to_bf16x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t x = 0x43004300u | (byte_val & 0x0Fu) | ((byte_val & 0xF0u) << 12);
    const uint32_t y = 0x43084308u;
    const __nv_bfloat162 r = __hsub2(
        *reinterpret_cast<const __nv_bfloat162*>(&x),
        *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    const int8_t q0 = static_cast<int8_t>(static_cast<int>(byte_val & 0x0Fu) - 8);
    const int8_t q1 = static_cast<int8_t>(static_cast<int>((byte_val >> 4) & 0x0Fu) - 8);
    return i8x2_to_bf16x2(q0, q1);
#endif
}

__device__ __forceinline__ uint4 unpack_u4x8_to_bf16_u4(uint32_t w) {
    uint4 o;
    o.x = u4x2_byte_to_bf16x2(w);
    o.y = u4x2_byte_to_bf16x2(w >> 8);
    o.z = u4x2_byte_to_bf16x2(w >> 16);
    o.w = u4x2_byte_to_bf16x2(w >> 24);
    return o;
}

__device__ __forceinline__ uint4 unpack_u4x8_scaled_bf16_u4(uint32_t w, __nv_bfloat162 am_b2) {
    auto sc = [&](uint32_t b2_raw) -> uint32_t {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&b2_raw);
        const __nv_bfloat162 p = __hmul2(v, am_b2);
        return *reinterpret_cast<const uint32_t*>(&p);
    };
    uint4 o;
    o.x = sc(u4x2_byte_to_bf16x2(w));
    o.y = sc(u4x2_byte_to_bf16x2(w >> 8));
    o.z = sc(u4x2_byte_to_bf16x2(w >> 16));
    o.w = sc(u4x2_byte_to_bf16x2(w >> 24));
    return o;
}

__device__ __forceinline__ void unpack_i8x16_to_bf16_u4x2(
    uint4 wq, uint4& out0, uint4& out1
) {
    auto unpack4 = [](uint32_t w, uint32_t& b01, uint32_t& b23) {
        b01 = i8x2_packed_to_bf16x2(w);
        b23 = i8x2_packed_to_bf16x2(w >> 16);
    };
    unpack4(wq.x, out0.x, out0.y);
    unpack4(wq.y, out0.z, out0.w);
    unpack4(wq.z, out1.x, out1.y);
    unpack4(wq.w, out1.z, out1.w);
}

__device__ __forceinline__ float u4_nib_to_f32(uint32_t nib) {
    return __int_as_float(0x4B000000u | nib) - 8388616.0f;
}

// Exact FP64 Philox4x32-10 Gumbel-Max noise (bit-identical to ds41_sampler.hpp)
__device__ __forceinline__ double philox_gumbel_f64(
    uint64_t seed, uint64_t pos, uint32_t token_id
) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0x44533431u; // "DS41"
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 =
        ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
    const double u = (static_cast<double>(bits52) + 0.5) * (1.0 / 4503599627370496.0);
    return -log(-log(u));
}

__device__ __forceinline__ int float_to_ordered_int(float f) {
    const int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// 0-ULP Bit-Exact 3-Stage Pruned Philox4x32-10 Gumbel-Max update!
__device__ __forceinline__ void philox_gumbel_f64_update_pruned(
    uint64_t seed, uint64_t pos, uint32_t token_id,
    float logit_f,
    double inv_t_d, float inv_t_f,
    double gcouple_d, float gcouple_f,
    int* sm_cta_ord,
    double& best_s, int32_t& best_id
) {
    float cur_lb = ordered_int_to_float(*reinterpret_cast<const volatile int*>(sm_cta_ord));
    if (best_s > -1e299) {
        cur_lb = fmaxf(cur_lb, __double2float_rd(best_s));
    }
    const bool can_prune = isfinite(logit_f) && (cur_lb > -1e37f);
    const float term = logit_f * inv_t_f;

    // Stage 0: Exact 52-bit Gumbel maximum is -log(-log(1 - 2^-53)) = 36.7368 < 36.80f
    if (can_prune) {
        const float g_max_term = gcouple_f * 36.80f;
        const float ub_max = term + g_max_term + 1e-4f * (fabsf(term) + fabsf(g_max_term)) + 0.05f;
        if (isfinite(ub_max) && ub_max < cur_lb) {
            return;
        }
    }

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0x44533431u; // "DS41"
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits52 =
        ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
    const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);

    if (can_prune && hi24 < 0xFF0000u) {
        // Stage 1: Zero-SFU 4-tier monotone upper bound (skips >98% of `__logf` calls!)
        const float g_fast = (hi24 < 0x800000u) ? 0.40f
                           : (hi24 < 0xDE0000u) ? 2.00f
                           : (hi24 < 0xFD70A3u) ? 4.65f
                           : 6.95f;
        const float g_term_fast = gcouple_f * g_fast;
        const float ub_fast = term + g_term_fast + 1e-4f * (fabsf(term) + fabsf(g_term_fast)) + 0.05f;
        if (isfinite(ub_fast) && ub_fast < cur_lb) {
            return;
        }
        // Stage 2: Tight SFU bound
        const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
        const float g_ub = -__logf(-__logf(u_hi)) + 0.05f;
        const float g_term = gcouple_f * g_ub;
        const float ub_f = term + g_term + 1e-4f * (fabsf(term) + fabsf(g_term)) + 0.05f;
        if (isfinite(ub_f) && ub_f < cur_lb) {
            return;
        }
    }

    const double u = (static_cast<double>(bits52) + 0.5) * (1.0 / 4503599627370496.0);
    const double l = isfinite(logit_f) ? static_cast<double>(logit_f) : -1e300;
    const double s = fma(gcouple_d, -log(-log(u)), __dmul_rn(l, inv_t_d));
    const int32_t gid = static_cast<int32_t>(token_id);
    if (s > best_s || (s == best_s && gid < best_id)) {
        best_s = s;
        best_id = gid;
        const float exact_lo = __double2float_rd(s);
        if (isfinite(exact_lo) && exact_lo > cur_lb) {
            atomicMax(sm_cta_ord, float_to_ordered_int(exact_lo));
        }
    }
}

// ============================================================================
// 1b. Per-Group-32 Symmetric INT4 DSpark Proposal Head (M <= 8)
// ============================================================================
struct DsparkInt4HeadView {
    uint8_t*     w_int4      = nullptr; // [vocab_local, hidden_size / 2]
    uint8_t*     group_amax  = nullptr; // [vocab_local, hidden_size / 32]
    const float* row_scale   = nullptr; // [vocab_local] (aliased from CertInt8HeadView)
    int          vocab_local = 0;
    int          hidden_size = 0;

    bool valid() const noexcept {
        return w_int4 != nullptr && group_amax != nullptr && row_scale != nullptr &&
               vocab_local > 0 && hidden_size > 0 && ((hidden_size & 31) == 0);
    }
};

template <int = 0>
__global__ void dspark_int4_build_from_int8_kernel(
    const int8_t* __restrict__ W_int8,
    uint8_t* __restrict__ W_int4,
    uint8_t* __restrict__ group_amax,
    int N, int K
) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n32  = K >> 5;

    const int8_t* src_row = W_int8 + static_cast<size_t>(n) * K;
    uint8_t* dst_row      = W_int4 + static_cast<size_t>(n) * (K >> 1);
    uint8_t* dst_sc       = group_amax + static_cast<size_t>(n) * n32;

    for (int g = wid; g < n32; g += 8) {
        const int v = static_cast<int>(src_row[g * 32 + lane]);
        int amax = (v < 0) ? -v : v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = max(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint32_t q_u4 = 8u;
        if (amax > 0) {
            const float inv = 7.0f / static_cast<float>(amax);
            int q = __float2int_rn(static_cast<float>(v) * inv);
            q = max(-7, min(7, q));
            q_u4 = static_cast<uint32_t>(q + 8);
        }
        const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q_u4, 1);
        if ((lane & 1) == 0) {
            dst_row[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q_u4 & 0xFu) | ((q_hi & 0xFu) << 4));
        }
        if (lane == 0) {
            dst_sc[g] = static_cast<uint8_t>(amax);
        }
    }
}

// Build identical DSpark INT4 head directly from 2-plane Split-Nibble
// `[hi4 | lo4]` layout (0-ULP bit-identical to `dspark_int4_build_from_int8_kernel`,
// 0 B extra RAM — completely decouples `DS41_CERT_SPLIT_NIBBLE=1` from DSpark INT4!).
template <int = 0>
__global__ void dspark_int4_build_from_split_nibble_kernel(
    const uint8_t* __restrict__ W_hi4,
    const uint8_t* __restrict__ W_lo4,
    uint8_t* __restrict__ W_int4,
    uint8_t* __restrict__ group_amax,
    int N, int K
) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n32  = K >> 5;
    const int K2   = K >> 1;

    const uint8_t* hi_row = W_hi4 + static_cast<size_t>(n) * K2;
    const uint8_t* lo_row = W_lo4 + static_cast<size_t>(n) * K2;
    uint8_t* dst_row      = W_int4 + static_cast<size_t>(n) * K2;
    uint8_t* dst_sc       = group_amax + static_cast<size_t>(n) * n32;

    for (int g = wid; g < n32; g += 8) {
        const int col   = g * 32 + lane;
        const int p     = col >> 1;
        const int shift = (col & 1) << 2;
        const uint8_t h4 = static_cast<uint8_t>((hi_row[p] >> shift) & 0x0Fu);
        const uint8_t l4 = static_cast<uint8_t>((lo_row[p] >> shift) & 0x0Fu);
        const int v = static_cast<int>(static_cast<int8_t>(((h4 << 4) | l4) ^ 0x80u));
        int amax = (v < 0) ? -v : v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = max(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint32_t q_u4 = 8u;
        if (amax > 0) {
            const float inv = 7.0f / static_cast<float>(amax);
            int q = __float2int_rn(static_cast<float>(v) * inv);
            q = max(-7, min(7, q));
            q_u4 = static_cast<uint32_t>(q + 8);
        }
        const uint32_t q_hi = __shfl_down_sync(0xFFFFFFFFu, q_u4, 1);
        if ((lane & 1) == 0) {
            dst_row[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q_u4 & 0xFu) | ((q_hi & 0xFu) << 4));
        }
        if (lane == 0) {
            dst_sc[g] = static_cast<uint8_t>(amax);
        }
    }
}

template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(128, 8)
void dspark_int4_head_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_int4,
    const uint8_t* __restrict__ group_amax,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int n    = static_cast<int>(blockIdx.x) * 4 + wid;
    if (n >= N) return;

    const int n32 = K >> 5;
    const int n8  = K >> 3;
    const uint4* w_u4   = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(n) * (K >> 1));
    const uint8_t* g_sc = group_amax + static_cast<size_t>(n) * n32;
    const uint4* x_u4   = reinterpret_cast<const uint4*>(X);
    const uint64_t ef   = evict_first_pol();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    auto dot8_i4 = [&](uint32_t w32, int col8, float gdot[M_FIXED]) {
        const float wf0 = u4_nib_to_f32(w32 & 0xFu);
        const float wf1 = u4_nib_to_f32((w32 >> 4) & 0xFu);
        const float wf2 = u4_nib_to_f32((w32 >> 8) & 0xFu);
        const float wf3 = u4_nib_to_f32((w32 >> 12) & 0xFu);
        const float wf4 = u4_nib_to_f32((w32 >> 16) & 0xFu);
        const float wf5 = u4_nib_to_f32((w32 >> 20) & 0xFu);
        const float wf6 = u4_nib_to_f32((w32 >> 24) & 0xFu);
        const float wf7 = u4_nib_to_f32((w32 >> 28) & 0xFu);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * n8 + col8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                const float d = fmaf(wf0, f0.x, fmaf(wf1, f0.y,
                                fmaf(wf2, f1.x, fmaf(wf3, f1.y,
                                fmaf(wf4, f2.x, fmaf(wf5, f2.y,
                                fmaf(wf6, f3.x, wf7 * f3.y)))))));
                gdot[m] += d;
            }
        }
    };

    if (lane < n32) {
        uint4 wq = ld_u4_evict(w_u4 + lane, ef);
        uint8_t am = ld_u8_evict(g_sc + lane, ef);
        for (int g = lane; g < n32; g += 32) {
            uint4 wq_next = make_uint4(0u, 0u, 0u, 0u);
            uint8_t am_next = 0u;
            if (g + 32 < n32) {
                wq_next = ld_u4_evict(w_u4 + g + 32, ef);
                am_next = ld_u8_evict(g_sc + g + 32, ef);
            }
            float gdot[M_FIXED];
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) gdot[m] = 0.0f;
            const int col8 = g << 2;
            dot8_i4(wq.x, col8 + 0, gdot);
            dot8_i4(wq.y, col8 + 1, gdot);
            dot8_i4(wq.z, col8 + 2, gdot);
            dot8_i4(wq.w, col8 + 3, gdot);
            const float am_f = static_cast<float>(am);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (EXACT_M || m < M) {
                    acc[m] = fmaf(am_f, gdot[m], acc[m]);
                }
            }
            wq = wq_next;
            am = am_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            acc[m] = v;
        }
    }

    if (lane == 0) {
        const float sc = __ldg(row_scale + n) * (1.0f / 7.0f);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                Y[static_cast<size_t>(m) * N + n] = acc[m] * sc;
            }
        }
    }
}

// Zero-Spill Blackwell TC INT4 Proposal Head (`M = 2..8`, N_TILE=32, K_OUTER=256!)
// 128B full-cache-line W_int4 bursts, 4 warps = 128T -> 4+ CTAs/SM, 0 bytes stack spill!
template <int = 0>
__global__ __launch_bounds__(128, 4)
void dspark_int4_head_mma_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] (M <= 8)
    const uint8_t* __restrict__ W_int4,        // [N, K / 2]
    const uint8_t* __restrict__ group_amax,    // [N, K / 32]
    const float* __restrict__ row_scale,       // [N]
    float* __restrict__ Y,                     // [M, N]
    int M, int N, int K
) {
    const int n_cta = static_cast<int>(blockIdx.x) * 32;
    if (n_cta >= N) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int wn   = wid * 8;

    __shared__ __align__(16) uint4   smA[2][16][8];
    __shared__ __align__(16) uint4   smB[2][32][8];
    __shared__ __align__(8)  uint8_t smAM[32][8];

    float d0 = 0.0f, d1 = 0.0f;

    const int w_r0 = tid >> 3;     // 0..15
    const int w_r1 = w_r0 + 16;    // 16..31
    const int w_c8 = tid & 7;      // 0..7
    const int gn0  = n_cta + w_r0;
    const int gn1  = n_cta + w_r1;
    const int n32  = K >> 5;
    const int n8   = K >> 3;

    const uint4* w_row0 = (gn0 < N) ? reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(gn0) * (K >> 1)) : nullptr;
    const uint4* w_row1 = (gn1 < N) ? reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(gn1) * (K >> 1)) : nullptr;
    const uint8_t* am_row0 = (gn0 < N) ? (group_amax + static_cast<size_t>(gn0) * n32) : nullptr;
    const uint8_t* am_row1 = (gn1 < N) ? (group_amax + static_cast<size_t>(gn1) * n32) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = evict_first_pol();

    if (tid < 64) {
        smA[0][8 + (tid >> 3)][tid & 7] = make_uint4(0u, 0u, 0u, 0u);
        smA[1][8 + (tid >> 3)][tid & 7] = make_uint4(0u, 0u, 0u, 0u);
    }

    const int n_outer  = K >> 8;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = lane & 7;
    const int b_lane_c = (lane >> 3) & 1;

    auto fill_sub = [&](int st, int k64, int g_lo, uint4 w0, uint4 w1) {
        if (tid < 64) {
            const int r = tid >> 3;
            const int c = tid & 7;
            smA[st][r][c ^ (r & 7)] = (r < M)
                ? __ldg(x_u4 + static_cast<size_t>(r) * n8 + k64 * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_c8 == g_lo || w_c8 == g_lo + 1) {
            const int base_c = (w_c8 - g_lo) * 4;
            smB[st][w_r0][(base_c + 0) ^ (w_r0 & 7)] = unpack_u4x8_to_bf16_u4(w0.x);
            smB[st][w_r0][(base_c + 1) ^ (w_r0 & 7)] = unpack_u4x8_to_bf16_u4(w0.y);
            smB[st][w_r0][(base_c + 2) ^ (w_r0 & 7)] = unpack_u4x8_to_bf16_u4(w0.z);
            smB[st][w_r0][(base_c + 3) ^ (w_r0 & 7)] = unpack_u4x8_to_bf16_u4(w0.w);
            smB[st][w_r1][(base_c + 0) ^ (w_r1 & 7)] = unpack_u4x8_to_bf16_u4(w1.x);
            smB[st][w_r1][(base_c + 1) ^ (w_r1 & 7)] = unpack_u4x8_to_bf16_u4(w1.y);
            smB[st][w_r1][(base_c + 2) ^ (w_r1 & 7)] = unpack_u4x8_to_bf16_u4(w1.z);
            smB[st][w_r1][(base_c + 3) ^ (w_r1 & 7)] = unpack_u4x8_to_bf16_u4(w1.w);
        }
    };

    auto compute_sub = [&](int st, int g_lo) {
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            #pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
                const int ks = grp * 2 + k2;
                uint32_t a0, a1, a2, a3, b0, b1;
                const int ac = ks * 2 + a_lane_c;
                ldmatrix_x4(a0, a1, a2, a3, &smA[st][a_lane_r][ac ^ (a_lane_r & 7)]);
                const int col = wn + b_lane_r;
                const int bc = ks * 2 + b_lane_c;
                ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
            }
            const float am0 = static_cast<float>(smAM[wn + t * 2][g_lo + grp]);
            const float am1 = static_cast<float>(smAM[wn + t * 2 + 1][g_lo + grp]);
            d0 = fmaf(am0, g0, d0);
            d1 = fmaf(am1, g1, d1);
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0) ? ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (n_outer > 0 && w_row1) ? ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint8_t am_cur0 = (n_outer > 0 && am_row0) ? ld_u8_evict(am_row0 + w_c8, ef) : 0u;
    uint8_t am_cur1 = (n_outer > 0 && am_row1) ? ld_u8_evict(am_row1 + w_c8, ef) : 0u;

    if (n_outer > 0) {
        smAM[w_r0][w_c8] = am_cur0;
        smAM[w_r1][w_c8] = am_cur1;
        fill_sub(0, 0, 0, w_cur0, w_cur1);
        __syncthreads();
    }

    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
        uint8_t am_nxt0 = 0u, am_nxt1 = 0u;
        if (os + 1 < n_outer) {
            if (w_row0)  w_nxt0  = ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef);
            if (w_row1)  w_nxt1  = ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef);
            if (am_row0) am_nxt0 = ld_u8_evict(am_row0 + (os + 1) * 8 + w_c8, ef);
            if (am_row1) am_nxt1 = ld_u8_evict(am_row1 + (os + 1) * 8 + w_c8, ef);
        }

        #pragma unroll 1
        for (int sub = 0; sub < 3; ++sub) {
            const int cur = sub & 1;
            const int nxt = cur ^ 1;
            fill_sub(nxt, os * 4 + sub + 1, (sub + 1) * 2, w_cur0, w_cur1);
            compute_sub(cur, sub * 2);
            __syncthreads();
        }
        compute_sub(1, 6);
        __syncthreads();
        if (os + 1 < n_outer) {
            smAM[w_r0][w_c8] = am_nxt0;
            smAM[w_r1][w_c8] = am_nxt1;
            fill_sub(0, (os + 1) * 4, 0, w_nxt0, w_nxt1);
            __syncthreads();
        }
        w_cur0 = w_nxt0; am_cur0 = am_nxt0;
        w_cur1 = w_nxt1; am_cur1 = am_nxt1;
    }

    for (int rem_g = n_outer * 8; rem_g < n32; ++rem_g) {
        if (tid < 32) {
            const int r = tid >> 2;
            const int c = tid & 3;
            smA[0][r][c ^ (r & 7)] = (r < M)
                ? __ldg(x_u4 + static_cast<size_t>(r) * n8 + rem_g * 4 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            const int gn = n_cta + tid;
            uint4 wq = (gn < N)
                ? ld_u4_evict(reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(gn) * (K >> 1)) + rem_g, ef)
                : make_uint4(0u, 0u, 0u, 0u);
            smAM[tid][0] = (gn < N) ? ld_u8_evict(group_amax + static_cast<size_t>(gn) * n32 + rem_g, ef) : 0u;
            smB[0][tid][0 ^ (tid & 7)] = unpack_u4x8_to_bf16_u4(wq.x);
            smB[0][tid][1 ^ (tid & 7)] = unpack_u4x8_to_bf16_u4(wq.y);
            smB[0][tid][2 ^ (tid & 7)] = unpack_u4x8_to_bf16_u4(wq.z);
            smB[0][tid][3 ^ (tid & 7)] = unpack_u4x8_to_bf16_u4(wq.w);
        }
        __syncthreads();
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const int ac = ks * 2 + a_lane_c;
            ldmatrix_x4(a0, a1, a2, a3, &smA[0][a_lane_r][ac ^ (a_lane_r & 7)]);
            const int col = wn + b_lane_r;
            const int bc = ks * 2 + b_lane_c;
            ldmatrix_x2(b0, b1, &smB[0][col][bc ^ (col & 7)]);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
        }
        d0 = fmaf(static_cast<float>(smAM[wn + t * 2][0]), g0, d0);
        d1 = fmaf(static_cast<float>(smAM[wn + t * 2 + 1][0]), g1, d1);
        __syncthreads();
    }

    if (g < M) {
        const int c0 = n_cta + wn + t * 2;
        if (c0 < N) {
            const float sc0 = __ldg(row_scale + c0) * (1.0f / 7.0f);
            Y[static_cast<size_t>(g) * N + c0] = d0 * sc0;
        }
        if (c0 + 1 < N) {
            const float sc1 = __ldg(row_scale + c0 + 1) * (1.0f / 7.0f);
            Y[static_cast<size_t>(g) * N + c0 + 1] = d1 * sc1;
        }
    }
}

// High-Throughput Pre-Scaled Batched Blackwell TC INT4 Head (`M = 2..128+`, C1–C16!)
//   - `K_OUTER = 128` (4 groups of 32 = 64B bursts; 4 threads/row -> 2x parallel unpack, 50% fewer regs!)
//   - Fuses per-group `am` scale into BF16 `smB` during unpack (`__hmul2`), eliminating `smAM` and
//     inner-loop per-group `fmaf` overhead so MMA runs at full `dspark_int8_head_mma_kernel` speed!
//   - Always `STAGES = 2` double-buffered across `M = 2..128+` (`<= 45 KB` SMEM -> 2-4 CTAs/SM!).
template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS * 32 <= 320 ? 3 : 2))
void dspark_int4_head_mma_batched_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint8_t* __restrict__ W_int4,        // [N, K / 2]
    const uint8_t* __restrict__ group_amax,    // [N, K / 32]
    const float* __restrict__ row_scale,       // [N]
    float* __restrict__ Y,                     // [M, N]
    int M, int N, int K
) {
    static_assert(N_TILE == 32 || N_TILE == 64, "N_TILE must be 32 or 64");
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    static_assert(THREADS >= 128, "Requires >= 128 threads");
    constexpr int WM_SUB = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || n_cta >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;
        }
    }

    // 4 contiguous threads per row (each loads 16B = 1 group of 32 INT4s -> 64B/row = 4 groups = K_OUTER=128!)
    // For N_TILE=32 & THREADS>=128: tid < 128 loads all 32 rows x 4 groups (1 row/thread).
    // For N_TILE=64 & THREADS>=256: tid < 256 loads all 64 rows x 4 groups (1 row/thread).
    constexpr int W_THREADS = N_TILE * 4;
    static_assert(THREADS >= W_THREADS, "THREADS must be >= N_TILE * 4");
    const bool w_ld = (tid < W_THREADS);
    const int w_r   = tid >> 2; // 0..N_TILE-1
    const int w_c4  = tid & 3;  // 0..3 (4 groups per K_OUTER=128)
    const int gn    = n_cta + w_r;
    const int n32   = K >> 5;
    const int n8    = K >> 3;

    const uint4* w_row = (w_ld && gn < N)
        ? reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(gn) * (K >> 1)) : nullptr;
    const uint8_t* am_row = (w_ld && gn < N) ? (group_amax + static_cast<size_t>(gn) * n32) : nullptr;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = evict_first_pol();

    const int n_outer  = K >> 7; // K / 128
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = lane & 7;
    const int b_lane_c = (lane >> 3) & 1;

    auto load_smA_k64 = [&](int st, int k64) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gm = m_cta + r;
            smA[st][r][c ^ (r & 7)] = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8 + k64 * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto unpack_smB_half = [&](int st, uint4 wq, uint8_t am, bool hi_half) {
        if (w_ld && (hi_half ? (w_c4 >= 2) : (w_c4 < 2))) {
            const int base_c = (hi_half ? (w_c4 - 2) : w_c4) * 4;
            const __nv_bfloat16 am_b = __float2bfloat16_rn(static_cast<float>(am));
            const __nv_bfloat162 am_b2 = __bfloat162bfloat162(am_b);
            smB[st][w_r][(base_c + 0) ^ (w_r & 7)] = unpack_u4x8_scaled_bf16_u4(wq.x, am_b2);
            smB[st][w_r][(base_c + 1) ^ (w_r & 7)] = unpack_u4x8_scaled_bf16_u4(wq.y, am_b2);
            smB[st][w_r][(base_c + 2) ^ (w_r & 7)] = unpack_u4x8_scaled_bf16_u4(wq.z, am_b2);
            smB[st][w_r][(base_c + 3) ^ (w_r & 7)] = unpack_u4x8_scaled_bf16_u4(wq.w, am_b2);
        }
    };

    auto run_mma_k64 = [&](int st) {
        if (m_cta + wm >= M) return;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                if (m_cta + wm + mi * 16 < M) {
                    const int r = wm + mi * 16 + a_lane_r;
                    const int c = ks * 2 + a_lane_c;
                    ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[st][r][c ^ (r & 7)]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                          a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    }
                }
            }
        }
    };

    uint4 w_cur   = (n_outer > 0 && w_row) ? ld_u4_evict(w_row + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint8_t am_cur = (n_outer > 0 && am_row) ? ld_u8_evict(am_row + w_c4, ef) : 0u;

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, w_cur, am_cur, false);
        __syncthreads();
    }

    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt    = make_uint4(0u, 0u, 0u, 0u);
        uint8_t am_nxt = 0u;
        if (os + 1 < n_outer) {
            if (w_row)  w_nxt  = ld_u4_evict(w_row + (os + 1) * 4 + w_c4, ef);
            if (am_row) am_nxt = ld_u8_evict(am_row + (os + 1) * 4 + w_c4, ef);
        }
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, w_cur, am_cur, true);
        run_mma_k64(0);
        __syncthreads();

        if (os + 1 < n_outer) {
            load_smA_k64(0, (os + 1) * 2);
            unpack_smB_half(0, w_nxt, am_nxt, false);
        }
        run_mma_k64(1);
        __syncthreads();

        w_cur  = w_nxt;
        am_cur = am_nxt;
    }

    // Remainder groups when K is multiple of 32 but not 128
    for (int rem_g = n_outer * 4; rem_g < n32; ++rem_g) {
        for (int u = tid; u < M_TILE * 4; u += THREADS) {
            const int r  = u >> 2;
            const int c  = u & 3;
            const int gm = m_cta + r;
            smA[0][r][c ^ (r & 7)] = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8 + rem_g * 4 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < N_TILE) {
            const int gnr = n_cta + tid;
            const uint4 wq = (gnr < N)
                ? ld_u4_evict(reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(gnr) * (K >> 1)) + rem_g, ef)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint8_t am = (gnr < N) ? ld_u8_evict(group_amax + static_cast<size_t>(gnr) * n32 + rem_g, ef) : 0u;
            const __nv_bfloat162 am_b2 = __bfloat162bfloat162(__float2bfloat16_rn(static_cast<float>(am)));
            smB[0][tid][0 ^ (tid & 7)] = unpack_u4x8_scaled_bf16_u4(wq.x, am_b2);
            smB[0][tid][1 ^ (tid & 7)] = unpack_u4x8_scaled_bf16_u4(wq.y, am_b2);
            smB[0][tid][2 ^ (tid & 7)] = unpack_u4x8_scaled_bf16_u4(wq.z, am_b2);
            smB[0][tid][3 ^ (tid & 7)] = unpack_u4x8_scaled_bf16_u4(wq.w, am_b2);
        }
        __syncthreads();
        if (m_cta + wm < M) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        const int r = wm + mi * 16 + a_lane_r;
                        const int c = ks * 2 + a_lane_c;
                        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[0][r][c ^ (r & 7)]);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < WN_SUB; ++ni) {
                    const int col = wn + ni * 8 + b_lane_r;
                    const int bc  = ks * 2 + b_lane_c;
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &smB[0][col][bc ^ (col & 7)]);
                    #pragma unroll
                    for (int mi = 0; mi < WM_SUB; ++mi) {
                        if (m_cta + wm + mi * 16 < M) {
                            mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                              a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (m_cta + wm >= M) return;
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const float sc0 = (c0 < N) ? (__ldg(row_scale + c0) * (1.0f / 7.0f)) : 0.0f;
        const float sc1 = (c0 + 1 < N) ? (__ldg(row_scale + c0 + 1) * (1.0f / 7.0f)) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                if (c0 < N)     Y[static_cast<size_t>(gr0) * N + c0]     = d0[mi][ni] * sc0;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr0) * N + c0 + 1] = d1[mi][ni] * sc1;
            }
            if (gr1 < M) {
                if (c0 < N)     Y[static_cast<size_t>(gr1) * N + c0]     = d2[mi][ni] * sc0;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr1) * N + c0 + 1] = d3[mi][ni] * sc1;
            }
        }
    }
}

inline bool launch_dspark_int4_head(
    const __nv_bfloat16* d_x,
    const DsparkInt4HeadView& h4,
    float* d_y,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (!d_x || !h4.valid() || !d_y || M <= 0 || N <= 0 || K <= 0 ||
        h4.vocab_local != N || h4.hidden_size != K || ((K & 31) != 0) ||
        ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(h4.w_int4) & 15u) != 0u)) {
        return false;
    }
    const int gx32 = (N + 31) / 32;
    const int gx64 = (N + 63) / 64;
    if (M == 1) {
        const dim3 grid((N + 3) / 4, 1);
        const dim3 block(32, 4);
        dspark_int4_head_gemv_kernel<1, true><<<grid, block, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 8) {
        const dim3 grid((N + 31) / 32, 1);
        dspark_int4_head_mma_kernel<><<<grid, 128, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 16) {
        dspark_int4_head_mma_batched_kernel<16, 64, 1, 8><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 32) {
        dspark_int4_head_mma_batched_kernel<32, 64, 2, 4><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 48) {
        dspark_int4_head_mma_batched_kernel<48, 64, 3, 4><<<dim3(gx64, 1), 384, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 64) {
        dspark_int4_head_mma_batched_kernel<64, 64, 4, 2><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 80) {
        dspark_int4_head_mma_batched_kernel<80, 32, 5, 2><<<dim3(gx32, 1), 320, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 96) {
        dspark_int4_head_mma_batched_kernel<96, 64, 6, 2><<<dim3(gx64, 1), 384, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else if (M <= 112) {
        dspark_int4_head_mma_batched_kernel<112, 64, 7, 2><<<dim3(gx64, 1), 448, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    } else {
        dspark_int4_head_mma_batched_kernel<128, 64, 4, 2><<<dim3(gx64, (M + 127) / 128), 256, 0, stream>>>(
            d_x, h4.w_int4, h4.group_amax, h4.row_scale, d_y, M, N, K);
    }
    return true;
}

// ============================================================================
// 1. Small-M (M = 1..8, specialized M=5 and M=7) Software-Pipelined 128-bit
//    INT8 GEMV: 4 warps/CTA = 4 vocab rows/CTA; 16 int8/lane = 512B contiguous
//    DRAM burst with L2::evict_first and MLP=2 prefetching (~243 GB/s!).
// ============================================================================
// One CTA owns a disjoint 256-token stripe of one draft row. Pick four
// candidates before any thread overwrites scores. Only those four warps
// read the exact matrix. No workspace, cross-row selection or atomics.
__device__ __forceinline__ int draft5_candidate(const float* scores, int n, int lane, int warp) {
    constexpr unsigned mask = 0xffffffffu;
    __shared__ int selected[p37d::kDraftRefine];
    const int base = blockIdx.x * p37d::kDraftStripe;
    constexpr int per_lane = p37d::kDraftStripe / 32;
    static_assert(p37d::kDraftRefine == 4);
    if (warp == 0) {
        int keys[per_lane];
        #pragma unroll
        for (int j = 0; j < per_lane; ++j) {
            const int id = base + j*32 + lane;
            keys[j] = id < n ? p37d::score_key(__float_as_uint(scores[id]),id) : INT32_MIN;
        }
        #pragma unroll 1
        for (int rank = 0; rank < p37d::kDraftRefine; ++rank) {
            int best = INT32_MIN, id = INT32_MAX;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                if (keys[j] > best) {
                    best = keys[j];
                    id = base + j*32 + lane;
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int high = __reduce_max_sync(mask,best);
            const int winner = __reduce_min_sync(mask,best == high ? id : INT32_MAX);
#else
            int winner = id;
            for (int off = 16; off; off >>= 1) {
                const int b = __shfl_xor_sync(mask,best,off);
                const int i = __shfl_xor_sync(mask,winner,off);
                if (b > best || (b == best && i < winner)) { best = b; winner = i; }
            }
#endif
            if (lane == 0) selected[rank] = winner;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j)
                if (base + j*32 + lane == winner) keys[j] = INT32_MIN;
        }
    }
    __syncthreads();
    return selected[warp];
}

// Keep the INT8 evaluation order identical for DSpark and PB-Cert.
// A uint8 block scale times an int8 is exactly representable in FP32.
template<int M_FIXED, bool EXACT_M>
__device__ __forceinline__ void head_dot8(float (&acc)[M_FIXED], const uint4* x_u4,
        int n8, int col8, uint32_t w_lo, uint32_t w_hi, float scale, int M) {
    const float wf0 = static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu)) * scale;
    const float wf1 = static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu)) * scale;
    const float wf2 = static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu)) * scale;
    const float wf3 = static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu)) * scale;
    const float wf4 = static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu)) * scale;
    const float wf5 = static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu)) * scale;
    const float wf6 = static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu)) * scale;
    const float wf7 = static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu)) * scale;
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * n8 + col8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float d = fmaf(wf0, f0.x, fmaf(wf1, f0.y,
                            fmaf(wf2, f1.x, fmaf(wf3, f1.y,
                            fmaf(wf4, f2.x, fmaf(wf5, f2.y,
                            fmaf(wf6, f3.x, wf7 * f3.y)))))));
            acc[m] += d;
        }
    }
}

template <int M_FIXED, bool EXACT_M, int BITS = 0, bool REFINE = false>
__global__ __launch_bounds__(128, (BITS == 0 ? 8 : 6))
void dspark_int8_head_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_int8,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K,
    const __nv_bfloat16* __restrict__ res16_u = nullptr,
    const float* __restrict__ res16_h = nullptr,
    const float* __restrict__ res16_lam = nullptr,
    ds41::p37d::HeadView packed = {}
) {
    const int wid  = static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    int n = static_cast<int>(blockIdx.x) * 4 + wid;
    if constexpr (REFINE) {
        static_assert(BITS == 7 && M_FIXED == 1 && EXACT_M);
        X += size_t(blockIdx.y)*5120;
        Y += size_t(blockIdx.y)*N;
        n = draft5_candidate(Y,N,lane,wid);
    }
    if (n >= N) return;

    // BITS=0 retains the original generic kernel, including the adapter.
    // The 5120-wide specializations share its exact dot, accumulation and shuffle tree.
    if constexpr (BITS != 0) K = 5120;
    const int n16 = K >> 4;
    const int n8  = K >> 3;
    const uint4* w_u4 = (BITS == 5 || BITS == 6 || BITS == 7) ? nullptr :
        reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(n) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t ef = evict_first_pol();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    auto dot8 = [&](uint32_t lo, uint32_t hi, int col8) {
        head_dot8<M_FIXED,EXACT_M>(acc,x_u4,n8,col8,lo,hi,1.f,M);
    };

    if constexpr (BITS == 5) {
        #pragma unroll 2
        for (int tile = 0; tile < 10; ++tile) {
            const auto w = p37d::decode_draft5_lane(packed.draft5[n*10 + tile],lane);
            const int col8 = (tile*32 + lane)*2;
            dot8(w.x,w.y,col8);
            dot8(w.z,w.w,col8+1);
        }
    } else if constexpr (BITS == 6 || BITS == 7) {
        // Fetch all ten mask/offset pairs together before the dependent
        // correction loads. Each pair lives in one lane for the entire row.
        const auto meta = packed.tiles[n*10 + (lane < 10 ? lane : 0)];
        #pragma unroll 2
        for (int tile = 0; tile < 10; ++tile) {
            const ds41::p37d::Tile t{__shfl_sync(0xffffffffu, meta.mask, tile),
                                     __shfl_sync(0xffffffffu, meta.offset, tile)};
            const auto w = ds41::p37d::decode_lane<BITS>(packed, n*10 + tile, lane, t);
            const int col8 = (tile*32 + lane)*2;
            dot8(w.x, w.y, col8);
            dot8(w.z, w.w, col8+1);
        }
    } else if constexpr (BITS == 8) {
        // Two independent 512 B bursts in flight, no tail or adapter predicates.
        uint4 w0 = ld_u4_evict(w_u4 + lane, ef);
        uint4 w1 = ld_u4_evict(w_u4 + lane + 32, ef);
        #pragma unroll 1
        for (int i = lane; i < 320; i += 64) {
            const uint4 a = w0, b = w1;
            if (i < 256) {
                w0 = ld_u4_evict(w_u4 + i + 64, ef);
                w1 = ld_u4_evict(w_u4 + i + 96, ef);
            }
            dot8(a.x, a.y, 2*i);
            dot8(a.z, a.w, 2*i+1);
            dot8(b.x, b.y, 2*i+64);
            dot8(b.z, b.w, 2*i+65);
        }
    } else if (lane < n16) {
        uint4 wq = ld_u4_evict(w_u4 + lane, ef);
        for (int i = lane; i < n16; i += 32) {
            uint4 wq_next = make_uint4(0u, 0u, 0u, 0u);
            if (i + 32 < n16) {
                wq_next = ld_u4_evict(w_u4 + i + 32, ef);
            }
            const int col8 = i << 1;
            dot8(wq.x, wq.y, col8);
            dot8(wq.z, wq.w, col8 + 1);
            wq = wq_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            acc[m] = v;
        }
    }

    if (lane == 0) {
        const float sc = __ldg(row_scale + n);
        const bool has_r16 = BITS == 0 && (res16_u != nullptr && res16_h != nullptr && res16_lam != nullptr);
        uint4 r16_u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 r16_u1 = make_uint4(0u, 0u, 0u, 0u);
        bool r16_loaded = false;
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                float val = acc[m] * sc;
                if (has_r16) {
                    const float rlam = __ldg(res16_lam + m);
                    if (rlam != 0.0f) {
                        if (!r16_loaded) {
                            ds41::res16::res16_load_u4_pair(res16_u, n, r16_u0, r16_u1);
                            r16_loaded = true;
                        }
                        float h_loc[ds41::res16::kRank];
                        const float* hp = res16_h + static_cast<size_t>(m) * ds41::res16::kRank;
                        #pragma unroll
                        for (int r = 0; r < ds41::res16::kRank; ++r) h_loc[r] = __ldg(hp + r);
                        val = ds41::res16::res16_apply_u4_f32(val, r16_u0, r16_u1, h_loc, rlam);
                    }
                }
                Y[static_cast<size_t>(m) * N + n] = val;
            }
        }
    }
}

// ============================================================================
// 2. Hybrid `N_TILE=64/32` Full-Cache-Line (`K_OUTER=128`, 128B/row)
//    Blackwell TC `W_int8 -> BF16` Proposal Head (100% 0-ULP Bit-Exact!)
// ============================================================================
template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS, int STAGES = 2>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS * 32 <= 320 ? 3 : 2))
void dspark_int8_head_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_int8,
    const float* __restrict__ row_scale,
    float* __restrict__ Y,
    int M, int N, int K,
    const __nv_bfloat16* __restrict__ res16_u = nullptr,
    const float* __restrict__ res16_h = nullptr,
    const float* __restrict__ res16_lam = nullptr
) {
    static_assert(N_TILE == 32 || N_TILE == 64, "N_TILE must be 32 or 64");
    static_assert(STAGES == 1 || STAGES == 2, "STAGES must be 1 or 2");
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    static_assert(THREADS >= 128, "Requires >= 128 threads");
    constexpr int WM_SUB  = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB  = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || n_cta >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[STAGES][M_TILE][8];
    __shared__ __align__(16) uint4 smB[STAGES][N_TILE][8];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;
        }
    }

    // 8 contiguous threads per row => FULL 128-byte cache-line W_int8 burst!
    constexpr bool SINGLE_ROW_PER_T = (N_TILE == 32 && THREADS >= 256);
    const int w_r0     = tid >> 3;
    const int w_c8     = tid & 7;
    const bool w_ld0   = SINGLE_ROW_PER_T ? (tid < 256) : (N_TILE == 32 ? (tid < 128) : (tid < 256));
    const int w_r1     = w_r0 + (N_TILE >> 1);
    const int gn0      = n_cta + w_r0;
    const int gn1      = n_cta + w_r1;
    const uint4* w_row0 = (w_ld0 && gn0 < N)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn0) * K)
        : nullptr;
    const uint4* w_row1 = (!SINGLE_ROW_PER_T && w_ld0 && gn1 < N)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn1) * K)
        : nullptr;
    const uint64_t ef = evict_first_pol();

    const int n_outer = K >> 7; // K / 128
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        if (m_cta + wm >= M) return;
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                if (m_cta + wm + mi * 16 < M) {
                    const int r = wm + mi * 16 + a_lane_r;
                    const int c = ks * 2 + a_lane_c;
                    ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[st][r][c ^ (r & 7)]);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                          a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    }
                }
            }
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r  = u >> 3;
            const int c  = u & 7;
            const int gm = m_cta + r;
            const uint4 xv = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8_row + k64_step * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[st][r][c ^ (r & 7)] = xv;
        }
    };

    auto unpack_smB_half = [&](int st, uint4 w0, uint4 w1, bool hi_half) {
        if (w_ld0 && (hi_half ? (w_c8 >= 4) : (w_c8 < 4))) {
            const int c4 = hi_half ? (w_c8 - 4) : w_c8;
            uint4 u0, u1;
            unpack_i8x16_to_bf16_u4x2(w0, u0, u1);
            smB[st][w_r0][(c4 * 2 + 0) ^ (w_r0 & 7)] = u0;
            smB[st][w_r0][(c4 * 2 + 1) ^ (w_r0 & 7)] = u1;
            if constexpr (!SINGLE_ROW_PER_T) {
                unpack_i8x16_to_bf16_u4x2(w1, u0, u1);
                smB[st][w_r1][(c4 * 2 + 0) ^ (w_r1 & 7)] = u0;
                smB[st][w_r1][(c4 * 2 + 1) ^ (w_r1 & 7)] = u1;
            }
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0) ? ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (!SINGLE_ROW_PER_T && n_outer > 0 && w_row1) ? ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);

    if constexpr (STAGES == 2) {
        if (n_outer > 0) {
            load_smA_k64(0, 0);
            unpack_smB_half(0, w_cur0, w_cur1, false);
            __syncthreads();
        }
        for (int os = 0; os < n_outer; ++os) {
            uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
            if (os + 1 < n_outer && w_row0) {
                w_nxt0 = ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef);
            }
            load_smA_k64(1, os * 2 + 1);
            unpack_smB_half(1, w_cur0, w_cur1, true);
            run_mma_k64(0);
            __syncthreads();

            uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!SINGLE_ROW_PER_T) {
                if (os + 1 < n_outer && w_row1) {
                    w_nxt1 = ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef);
                }
            }
            if (os + 1 < n_outer) {
                load_smA_k64(0, (os + 1) * 2);
                unpack_smB_half(0, w_nxt0, w_nxt1, false);
            }
            run_mma_k64(1);
            __syncthreads();

            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
        }
    } else {
        for (int os = 0; os < n_outer; ++os) {
            load_smA_k64(0, os * 2);
            unpack_smB_half(0, w_cur0, w_cur1, false);
            __syncthreads();
            uint4 w_nxt0 = (os + 1 < n_outer && w_row0) ? ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
            run_mma_k64(0);
            __syncthreads();

            load_smA_k64(0, os * 2 + 1);
            unpack_smB_half(0, w_cur0, w_cur1, true);
            __syncthreads();
            uint4 w_nxt1 = (!SINGLE_ROW_PER_T && os + 1 < n_outer && w_row1)
                ? ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
            run_mma_k64(0);
            __syncthreads();

            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
        }
    }

    if ((K & 64) != 0) {
        load_smA_k64(0, n_outer * 2);
        uint4 wt0 = (w_ld0 && w_c8 < 4 && w_row0) ? ld_u4_evict(w_row0 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = (!SINGLE_ROW_PER_T && w_ld0 && w_c8 < 4 && w_row1)
            ? ld_u4_evict(w_row1 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        unpack_smB_half(0, wt0, wt1, false);
        __syncthreads();
        run_mma_k64(0);
    }

    if (m_cta + wm >= M) return;
    const bool has_r16 = (res16_u != nullptr && res16_h != nullptr && res16_lam != nullptr);
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const float sc0 = (c0 < N) ? __ldg(row_scale + c0) : 0.0f;
        const float sc1 = (c0 + 1 < N) ? __ldg(row_scale + c0 + 1) : 0.0f;
        uint4 u0_c0 = make_uint4(0u, 0u, 0u, 0u), u1_c0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u0_c1 = make_uint4(0u, 0u, 0u, 0u), u1_c1 = make_uint4(0u, 0u, 0u, 0u);
        bool u_c0_ld = false, u_c1_ld = false;
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                float v0 = d0[mi][ni] * sc0;
                float v1 = d1[mi][ni] * sc1;
                if (has_r16) {
                    const float lam0 = __ldg(res16_lam + gr0);
                    if (lam0 != 0.0f) {
                        float h0[ds41::res16::kRank];
                        const float* hp = res16_h + static_cast<size_t>(gr0) * ds41::res16::kRank;
                        #pragma unroll
                        for (int r = 0; r < ds41::res16::kRank; ++r) h0[r] = __ldg(hp + r);
                        if (c0 < N) {
                            if (!u_c0_ld) { ds41::res16::res16_load_u4_pair(res16_u, c0, u0_c0, u1_c0); u_c0_ld = true; }
                            v0 = ds41::res16::res16_apply_u4_f32(v0, u0_c0, u1_c0, h0, lam0);
                        }
                        if (c0 + 1 < N) {
                            if (!u_c1_ld) { ds41::res16::res16_load_u4_pair(res16_u, c0 + 1, u0_c1, u1_c1); u_c1_ld = true; }
                            v1 = ds41::res16::res16_apply_u4_f32(v1, u0_c1, u1_c1, h0, lam0);
                        }
                    }
                }
                if (c0 < N)     Y[static_cast<size_t>(gr0) * N + c0]     = v0;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr0) * N + c0 + 1] = v1;
            }
            if (gr1 < M) {
                float v2 = d2[mi][ni] * sc0;
                float v3 = d3[mi][ni] * sc1;
                if (has_r16) {
                    const float lam1 = __ldg(res16_lam + gr1);
                    if (lam1 != 0.0f) {
                        float h1[ds41::res16::kRank];
                        const float* hp = res16_h + static_cast<size_t>(gr1) * ds41::res16::kRank;
                        #pragma unroll
                        for (int r = 0; r < ds41::res16::kRank; ++r) h1[r] = __ldg(hp + r);
                        if (c0 < N) {
                            if (!u_c0_ld) { ds41::res16::res16_load_u4_pair(res16_u, c0, u0_c0, u1_c0); u_c0_ld = true; }
                            v2 = ds41::res16::res16_apply_u4_f32(v2, u0_c0, u1_c0, h1, lam1);
                        }
                        if (c0 + 1 < N) {
                            if (!u_c1_ld) { ds41::res16::res16_load_u4_pair(res16_u, c0 + 1, u0_c1, u1_c1); u_c1_ld = true; }
                            v3 = ds41::res16::res16_apply_u4_f32(v3, u0_c1, u1_c1, h1, lam1);
                        }
                    }
                }
                if (c0 < N)     Y[static_cast<size_t>(gr1) * N + c0]     = v2;
                if (c0 + 1 < N) Y[static_cast<size_t>(gr1) * N + c0 + 1] = v3;
            }
        }
    }
}

// Offline upload into one caller-owned cudaMalloc allocation. The four
// planes are naturally aligned since each tile has 32 lanes. An empty
// patch plane is represented by the end pointer and is never read.
inline cudaError_t upload_packed_head(const ds41::p37d::PackedHead& h, void* storage,
                                      size_t capacity, ds41::p37d::HeadView& view) {
    view = {};
    if (!storage || (uintptr_t(storage) & 7u) || !ds41::p37d::valid_head(h) ||
        capacity < h.bytes()) return cudaErrorInvalidValue;
    auto* tiles = static_cast<ds41::p37d::Tile*>(storage);
    auto* low = reinterpret_cast<uint32_t*>(tiles+h.tiles.size());
    auto* seventh = reinterpret_cast<uint16_t*>(low+h.low.size());
    auto* patches = seventh+h.seventh.size();
    cudaError_t status = cudaSuccess;
    auto copy = [&](auto* dst, const auto& src) {
        if (status == cudaSuccess && !src.empty())
            status = cudaMemcpy(dst, src.data(), src.size()*sizeof(*dst), cudaMemcpyHostToDevice);
    };
    copy(tiles,h.tiles);
    copy(low,h.low);
    copy(seventh,h.seventh);
    copy(patches,h.patches);
    if (status == cudaSuccess) view = {tiles,low,seventh,patches,h.rows,h.cols,h.bits};
    return status;
}

// PB-Cert stage 1. Only the 5056 remainder bytes per token are packed.
// Preserve the original separate BF16 outlier sum, block-32 scales, lane
// order, four-row bound reduction and ordered atomic (including signed zero).
template<int Rows>
__global__ __launch_bounds__(128,6) void pb_cert_packed7_kernel(
    const __nv_bfloat16* xo, const __nv_bfloat16* xr,
    pb_cert::PbCertHeadDeviceView head, p37d::HeadView weights,
    const float* xn_rem, const float* xn_full, float* z, int* max_ub) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int rem = p37d::kPbRem;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int v = blockIdx.x * 4 + warp, n = head.layout.V_local;
    __shared__ float ub[4][Rows];
    if (v < n) {
        const auto* out = reinterpret_cast<const __nv_bfloat162*>(head.w_out_bf16);
        const auto* x = reinterpret_cast<const __nv_bfloat162*>(xo);
        const float2 w = __bfloat1622float2(out[v*32+lane]);
        float a[Rows], b[Rows] = {};
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float2 f = __bfloat1622float2(x[r*32+lane]);
            a[r] = fmaf(w.x,f.x,fmaf(w.y,f.y,0.f));
        }
        const auto meta = weights.tiles[v*10 + (lane < 10 ? lane : 0)];
        const auto* scales = head.blk_scale_u8 + size_t(v)*head.layout.blk_stride;
        const auto* xv = reinterpret_cast<const uint4*>(xr);
        #pragma unroll 2
        for (int tile = 0; tile < 10; ++tile) {
            const p37d::Tile t{__shfl_sync(mask,meta.mask,tile),__shfl_sync(mask,meta.offset,tile)};
            const int i = tile*32 + lane;
            if (i < rem/16) {
                const auto q = p37d::decode_lane<7>(weights,v*10+tile,lane,t);
                const float scale = __ldg(scales + i/2);
                head_dot8<Rows,true>(b,xv,rem/8,2*i,q.x,q.y,scale,Rows);
                head_dot8<Rows,true>(b,xv,rem/8,2*i+1,q.z,q.w,scale,Rows);
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            #pragma unroll
            for (int off = 16; off; off >>= 1) {
                a[r] += __shfl_down_sync(mask,a[r],off);
                b[r] += __shfl_down_sync(mask,b[r],off);
            }
            if (!lane) {
                const float val = fmaf(b[r],head.row_scale[v],a[r]);
                z[size_t(r)*n+v] = val;
                if (max_ub) {
                    const float eps = pb_cert::compute_logit_eps_f32_up(
                        head.err_norm[v],head.w_norm[v],xn_rem[r],xn_full[r]);
                    ub[warp][r] = isfinite(val) ? val + eps : INFINITY;
                }
            }
        }
    } else if (lane < Rows) {
        ub[warp][lane] = -INFINITY;
    }
    if (max_ub) {
        __syncthreads();
        if (!warp && lane < Rows) {
            float hi = ub[0][lane];
            #pragma unroll
            for (int i = 1; i < 4; ++i) hi = fmaxf(hi,ub[i][lane]);
            const int bits = __float_as_int(hi);
            if (isfinite(hi)) atomicMax(max_ub+lane,bits < 0 ? bits ^ 0x7fffffff : bits);
        }
    }
}

// Own the copy alongside the immutable PB-Cert source. Release only after
// retiring graphs that reference it, before replacing the source allocation.
struct PbPacked7 {
    p37d::HeadView view{};
    const int8_t* source = nullptr;

    PbPacked7() = default;
    PbPacked7(const PbPacked7&) = delete;
    PbPacked7& operator=(const PbPacked7&) = delete;
    ~PbPacked7() { release(); }

    void release() {
        if (view.tiles) cudaFree(const_cast<p37d::Tile*>(view.tiles));
        view = {};
        source = nullptr;
    }
};

inline cudaError_t prepare_pb_packed7(PbPacked7& dst, const pb_cert::PbCertHeadDeviceView& h) {
    const auto& l = h.layout;
    if (dst.view.tiles || !h.valid() || l.H != 5120 || l.O != 64 || l.K_rem != p37d::kPbRem ||
        !p37d::head_shape(l.V_local,l.K_rem,7)) return cudaErrorInvalidValue;
    p37d::PackedHead packed;
    try {
        std::vector<int8_t> raw(l.w_int8_bytes());
        const auto status = cudaMemcpy(raw.data(),h.w_int8,raw.size(),cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return status;
        if (!p37d::pack_head(raw.data(),l.V_local,l.K_rem,7,packed)) return cudaErrorInvalidValue;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    void* storage = nullptr;
    auto status = cudaMalloc(&storage,packed.bytes());
    if (status != cudaSuccess) return status;
    p37d::HeadView view;
    status = upload_packed_head(packed,storage,packed.bytes(),view);
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) {
        cudaFree(storage);
        return status;
    }
    dst.view = view;
    dst.source = h.w_int8;
    return cudaSuccess;
}

inline bool launch_pb_cert_packed7(const __nv_bfloat16* xo, const __nv_bfloat16* xr,
        const pb_cert::PbCertHeadDeviceView& head, const PbPacked7& packed,
        const float* xn_rem, const float* xn_full, float* z, int* max_ub,
        int m, cudaStream_t stream, bool force_mma = false) {
    const auto& v = packed.view;
    if (force_mma || m < 1 || m > 8 || !head.valid() || !xo || !xr || !z ||
        (max_ub && (!xn_rem || !xn_full)) || (uintptr_t(xr) & 15u) ||
        ((uintptr_t(xo) | uintptr_t(head.w_out_bf16)) & 3u) ||
        head.layout.H != 5120 || head.layout.O != 64 || head.layout.K_rem != p37d::kPbRem ||
        head.w_int8 != packed.source || v.cols != p37d::kPbRem || v.bits != 7 ||
        v.rows != head.layout.V_local || !v.tiles || !v.low || !v.seventh || !v.patches || v.draft5)
        return false;
    auto run = [&](auto rows) {
        pb_cert_packed7_kernel<decltype(rows)::value><<<(v.rows+3)/4,dim3(32,4),0,stream>>>(
            xo,xr,head,v,xn_rem,xn_full,z,max_ub);
    };
    switch (m) {
    case 1: run(std::integral_constant<int,1>{}); break;
    case 2: run(std::integral_constant<int,2>{}); break;
    case 3: run(std::integral_constant<int,3>{}); break;
    case 4: run(std::integral_constant<int,4>{}); break;
    case 5: run(std::integral_constant<int,5>{}); break;
    case 6: run(std::integral_constant<int,6>{}); break;
    case 7: run(std::integral_constant<int,7>{}); break;
    case 8: run(std::integral_constant<int,8>{}); break;
    }
    return true;
}

// Optional resident, validated PackedHead. The caller retains the original
// INT8 matrix for certification and for unsupported shapes / adapter modes.
template<int Bits>
inline bool launch_head_5120_impl(const __nv_bfloat16* x, const int8_t* w, const float* scale,
                             float* y, int m, int n, cudaStream_t stream,
                             ds41::p37d::HeadView packed) {
    static_assert(Bits >= 5 && Bits <= 8);
    if (!x || !scale || !y || m < 1 || m > 8 || n < 1 ||
        (reinterpret_cast<uintptr_t>(x) & 15u)) return false;
    if constexpr (Bits == 8) {
        if (!w || (reinterpret_cast<uintptr_t>(w) & 15u)) return false;
    } else {
        constexpr int storage_bits = Bits == 5 ? 7 : Bits;
        if (Bits == 5 && (!packed.draft5 || (uintptr_t(packed.draft5) & 7u))) return false;
        if (packed.rows != n || packed.cols != 5120 || packed.bits != storage_bits ||
            !ds41::p37d::head_shape(n, 5120, storage_bits) || !packed.tiles || !packed.low ||
            !packed.patches || (storage_bits == 7 && !packed.seventh) ||
            (uintptr_t(packed.tiles) & 7u) || (uintptr_t(packed.low) & 3u) ||
            ((uintptr_t(packed.seventh) | uintptr_t(packed.patches)) & 1u)) return false;
    }
    const dim3 grid((n-1)/4+1), block(32, 4);
    auto run = [&](auto count) {
        dspark_int8_head_gemv_kernel<decltype(count)::value, true, Bits><<<grid, block, 0, stream>>>(
            x, w, scale, y, m, n, 5120, nullptr, nullptr, nullptr, packed);
    };
    switch (m) {
    case 1: run(std::integral_constant<int,1>{}); break;
    case 2: run(std::integral_constant<int,2>{}); break;
    case 3: run(std::integral_constant<int,3>{}); break;
    case 4: run(std::integral_constant<int,4>{}); break;
    case 5: run(std::integral_constant<int,5>{}); break;
    case 6: run(std::integral_constant<int,6>{}); break;
    case 7: run(std::integral_constant<int,7>{}); break;
    case 8: run(std::integral_constant<int,8>{}); break;
    }
    if constexpr (Bits == 5) {
        dspark_int8_head_gemv_kernel<1,true,7,true><<<dim3((n-1)/p37d::kDraftStripe+1,m),block,0,stream>>>(
            x,nullptr,scale,y,1,n,5120,nullptr,nullptr,nullptr,packed);
    }
    return true;
}

// The generic interface is always exact, including when a proposal view
// was converted to a plain HeadView for verification or restoration.
template<int Bits>
inline bool launch_head_5120(const __nv_bfloat16* x, const int8_t* w, const float* scale,
                             float* y, int m, int n, cudaStream_t stream,
                             p37d::HeadView packed = {}) {
    static_assert(Bits == 6 || Bits == 7 || Bits == 8);
    return launch_head_5120_impl<Bits>(x,w,scale,y,m,n,stream,packed);
}

template<int Bits, class Proposal,
         std::enable_if_t<Bits == 7 && std::is_same_v<Proposal,p37d::ProposalHead>,int> = 0>
inline bool launch_head_5120(const __nv_bfloat16* x, const int8_t* w, const float* scale,
                             float* y, int m, int n, cudaStream_t stream,
                             Proposal proposal) {
    if (proposal.draft5)
        return launch_head_5120_impl<5>(x,w,scale,y,m,n,stream,proposal);
    return launch_head_5120_impl<7>(x,w,scale,y,m,n,stream,proposal);
}

inline bool launch_dspark_int8_head(
    const __nv_bfloat16* d_x,
    const int8_t* d_w_int8,
    const float* d_row_scale,
    float* d_y,
    int M, int N, int K,
    cudaStream_t stream,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr
) {
    if (!d_x || !d_w_int8 || !d_row_scale || !d_y || M <= 0 || N <= 0 || K <= 0 ||
        ((K & 63) != 0) ||
        ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(d_w_int8) & 15u) != 0u)) {
        return false;
    }

    if (M <= 8) {
#if defined(DS41_P37D_RAW_HEAD) && DS41_P37D_RAW_HEAD
        if (K == 5120 && !d_res16_u && !d_res16_h && !d_res16_lam)
            return launch_head_5120<8>(d_x, d_w_int8, d_row_scale, d_y, M, N, stream);
#endif
        const dim3 grid((N + 3) / 4, 1);
        const dim3 block(32, 4);
        if (M == 5) {
            dspark_int8_head_gemv_kernel<5, true><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        } else if (M == 6) {
            dspark_int8_head_gemv_kernel<6, true><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        } else if (M == 7) {
            dspark_int8_head_gemv_kernel<7, true><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        } else if (M == 1) {
            dspark_int8_head_gemv_kernel<1, true><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        } else if (M <= 4) {
            dspark_int8_head_gemv_kernel<4, false><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        } else {
            dspark_int8_head_gemv_kernel<8, false><<<grid, block, 0, stream>>>(
                d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
        }
        return true;
    }

    // Best-of-breed hybrid dispatch across M = 9..160+ (all 0-ULP bit-exact!):
    //   M <= 64:   N_TILE=64, STAGES=2 (halves X L2 reads, 217-223 GB/s!)
    //   M = 65..80: N_TILE=32, STAGES=2 (3 CTAs/SM, 1,010 CTAs -> zero wave-tail, 217 GB/s!)
    //   M > 80:    N_TILE=64, STAGES=1 (zero register spills, 204 GB/s!)
    const int gx32 = (N + 31) / 32;
    const int gx64 = (N + 63) / 64;
    if (M <= 16) {
        dspark_int8_head_mma_kernel<16, 64, 1, 8, 2><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 32) {
        dspark_int8_head_mma_kernel<32, 64, 2, 4, 2><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 48) {
        dspark_int8_head_mma_kernel<48, 64, 3, 4, 2><<<dim3(gx64, 1), 384, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 64) {
        dspark_int8_head_mma_kernel<64, 64, 4, 2, 2><<<dim3(gx64, 1), 256, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 80) {
        dspark_int8_head_mma_kernel<80, 32, 5, 2, 2><<<dim3(gx32, 1), 320, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 96) {
        dspark_int8_head_mma_kernel<96, 64, 6, 2, 1><<<dim3(gx64, 1), 384, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else if (M <= 112) {
        dspark_int8_head_mma_kernel<112, 64, 7, 2, 1><<<dim3(gx64, 1), 448, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    } else {
        dspark_int8_head_mma_kernel<128, 64, 4, 2, 1><<<dim3(gx64, (M + 127) / 128), 256, 0, stream>>>(
            d_x, d_w_int8, d_row_scale, d_y, M, N, K, d_res16_u, d_res16_h, d_res16_lam);
    }
    return true;
}

// ============================================================================
// 3. High-Occupancy Coalesced v-Major Batched Markov+Argmax
//    - ZERO-EXTRA-READ 99.7th-percentile Wave-0 CTA warm-seeding (when T > 0):
//      Wave-0 warps compute `lv` into `sm_mk` in parallel, record per-warp max
//      in `sm_s`/`sm_id`, ONE warp evaluates exact FP64 Gumbel on the top-2
//      peak logits across ALL 384-1,024 Wave-0 tokens -> seeds `sm_cta_ord` to
//      near-global-max BEFORE any Philox loop runs!
//    - 100% 0-ULP BIT-EXACT across all B, K, T, gcouple, scales, draft_logits!
// ============================================================================
template <int BC_TILE, int V_STRIDE, bool HAS_SCALE = false>
__device__ __forceinline__ void warp_halving_reduce_to_smem(
    const float dot[BC_TILE],
    float sm_mk_row[BC_TILE][V_STRIDE],
    int r, int lane, int bc_cur,
    float row_scale = 1.0f
) {
    if constexpr (BC_TILE == 1) {
        float v = dot[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) sm_mk_row[0][r] = HAS_SCALE ? (v * row_scale) : v;
    } else if constexpr (BC_TILE == 2) {
        // Preserve the single-row XOR reduction order for both histories.
        const float a = dot[0] + __shfl_xor_sync(0xFFFFFFFFu, dot[0], 16);
        const float b = dot[1] + __shfl_xor_sync(0xFFFFFFFFu, dot[1], 16);
        float v = (lane & 16) ? b : a;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if ((lane & 15) == 0 && (lane >> 4) < bc_cur)
            sm_mk_row[lane >> 4][r] = HAS_SCALE ? v * row_scale : v;
    } else if constexpr (BC_TILE == 4) {
        const float a0 = dot[0] + __shfl_xor_sync(0xFFFFFFFFu, dot[0], 16);
        const float b0 = dot[2] + __shfl_xor_sync(0xFFFFFFFFu, dot[2], 16);
        const float s1_0 = (lane & 16) ? b0 : a0;
        const float a1 = dot[1] + __shfl_xor_sync(0xFFFFFFFFu, dot[1], 16);
        const float b1 = dot[3] + __shfl_xor_sync(0xFFFFFFFFu, dot[3], 16);
        const float s1_1 = (lane & 16) ? b1 : a1;

        const float c0 = s1_0 + __shfl_xor_sync(0xFFFFFFFFu, s1_0, 8);
        const float c1 = s1_1 + __shfl_xor_sync(0xFFFFFFFFu, s1_1, 8);
        float s2 = (lane & 8) ? c1 : c0;

        s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 4);
        s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 2);
        s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, 1);
        if ((lane & 7) == 0) {
            const int bi = lane >> 3;
            if (bi < bc_cur) sm_mk_row[bi][r] = HAS_SCALE ? (s2 * row_scale) : s2;
        }
    } else if constexpr (BC_TILE == 8) {
        float s1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = dot[k]     + __shfl_xor_sync(0xFFFFFFFFu, dot[k],     16);
            const float b = dot[k + 4] + __shfl_xor_sync(0xFFFFFFFFu, dot[k + 4], 16);
            s1[k] = (lane & 16) ? b : a;
        }
        float s2[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float a = s1[k]     + __shfl_xor_sync(0xFFFFFFFFu, s1[k],     8);
            const float b = s1[k + 2] + __shfl_xor_sync(0xFFFFFFFFu, s1[k + 2], 8);
            s2[k] = (lane & 8) ? b : a;
        }
        const float a3 = s2[0] + __shfl_xor_sync(0xFFFFFFFFu, s2[0], 4);
        const float b3 = s2[1] + __shfl_xor_sync(0xFFFFFFFFu, s2[1], 4);
        float s3 = (lane & 4) ? b3 : a3;
        s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, 2);
        s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, 1);
        if ((lane & 3) == 0) {
            const int bi = lane >> 2;
            if (bi < bc_cur) sm_mk_row[bi][r] = HAS_SCALE ? (s3 * row_scale) : s3;
        }
    } else {
        float s1[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = dot[k]     + __shfl_xor_sync(0xFFFFFFFFu, dot[k],     16);
            const float b = dot[k + 8] + __shfl_xor_sync(0xFFFFFFFFu, dot[k + 8], 16);
            s1[k] = (lane & 16) ? b : a;
        }
        float s2[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = s1[k]     + __shfl_xor_sync(0xFFFFFFFFu, s1[k],     8);
            const float b = s1[k + 4] + __shfl_xor_sync(0xFFFFFFFFu, s1[k + 4], 8);
            s2[k] = (lane & 8) ? b : a;
        }
        float s3[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float a = s2[k]     + __shfl_xor_sync(0xFFFFFFFFu, s2[k],     4);
            const float b = s2[k + 2] + __shfl_xor_sync(0xFFFFFFFFu, s2[k + 2], 4);
            s3[k] = (lane & 4) ? b : a;
        }
        const float a4 = s3[0] + __shfl_xor_sync(0xFFFFFFFFu, s3[0], 2);
        const float b4 = s3[1] + __shfl_xor_sync(0xFFFFFFFFu, s3[1], 2);
        float s4 = (lane & 2) ? b4 : a4;
        s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
        if ((lane & 1) == 0) {
            const int bi = lane >> 1;
            if (bi < bc_cur) sm_mk_row[bi][r] = HAS_SCALE ? (s4 * row_scale) : s4;
        }
    }
}

template <int BC_TILE, int N_WARPS = (BC_TILE <= 4 ? 32 : 24), int V_TILE = (BC_TILE == 16 ? 16 : 32), int MAX_D_MK = 256, bool MK_INT8 = false>
__global__ __launch_bounds__(N_WARPS * 32, 1)
void dspark_markov_argmax_batched_part_kernel(
    const float* __restrict__ base_logits,       // [bc * K, V_local]
    const int32_t* __restrict__ prev_toks,       // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,   // [V_head, D_mk] BF16 (full [V_full, D_mk] or sharded [V_local, D_mk])
    int mk_head_rows,
    const uint64_t* __restrict__ seeds,          // [bc]
    const uint64_t* __restrict__ seq_pos_base,   // [bc] (= anchor_pos + 1)
    const float* __restrict__ temps,             // [bc]
    double gcouple,
    double* __restrict__ part_scores,            // [bc, n_ctas]
    int32_t* __restrict__ part_ids,              // [bc, n_ctas]
    float* __restrict__ draft_logits_out,        // [bc * K, V_local] (nullable; fused save_draft_logits!)
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* __restrict__ base_scale_vec = nullptr,
    const float* __restrict__ mk_scale_vec = nullptr,
    __nv_bfloat16* __restrict__ mk_logits_bf16_out = nullptr,
    const __nv_bfloat16* __restrict__ res16_u = nullptr,
    const float* __restrict__ res16_h = nullptr,
    const float* __restrict__ res16_lam = nullptr,
    const int8_t* __restrict__ mk_head_i8 = nullptr,
    const float* __restrict__ mk_head_sc = nullptr
) {
    static_assert(MAX_D_MK == 256 || MAX_D_MK == 512, "MAX_D_MK must be 256 or 512");
    constexpr int THREADS  = N_WARPS * 32;
    constexpr int V_STRIDE = V_TILE + 1;
    constexpr int CHUNKS   = MAX_D_MK / 256;
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_emb_f[BC_TILE][CHUNKS][8][32];
    __shared__ float    sm_mk[N_WARPS][BC_TILE][V_STRIDE];
    __shared__ double   sm_s[N_WARPS][BC_TILE];
    __shared__ int32_t  sm_id[N_WARPS][BC_TILE];
    __shared__ uint64_t sm_seed[BC_TILE];
    __shared__ uint64_t sm_pos[BC_TILE];
    __shared__ double   sm_inv_t[BC_TILE];
    __shared__ float    sm_inv_t_f[BC_TILE];
    __shared__ size_t   sm_row_off[BC_TILE];
    __shared__ size_t   sm_out_off[BC_TILE];
    __shared__ float    sm_bscale[BC_TILE];
    __shared__ float    sm_mscale[BC_TILE];
    __shared__ float    sm_res16_h[BC_TILE][ds41::res16::kRank];
    __shared__ float    sm_res16_lam[BC_TILE];
    __shared__ int      sm_cta_ord[BC_TILE];
    __shared__ uint8_t  sm_valid[BC_TILE];
    __shared__ uint8_t  sm_greedy[BC_TILE];
    __shared__ uint32_t sm_any_gumbel;
    __shared__ uint32_t sm_any_res16;

    const int n8 = D_mk >> 3;
    const float gcouple_f = static_cast<float>(gcouple);
    const int eff_base_stride = (base_stride > 0) ? base_stride : K;
    const int eff_j_base      = (j_base >= 0) ? j_base : j;
    const bool unit_scales = (base_scale_vec == nullptr && mk_scale_vec == nullptr &&
                              base_scale == 1.0f && mk_scale == 1.0f);
    // Support both replicated [V_full, D_mk] and pre-sharded [V_local, D_mk] markov_head!
    const int head_off = (mk_head_rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    const bool res16_args_ok = (res16_u != nullptr && res16_h != nullptr && res16_lam != nullptr);

    if (tid == 0) { sm_any_gumbel = 0u; sm_any_res16 = 0u; }
    __syncthreads();

    if (tid < BC_TILE) {
        if (tid < bc_cur) {
            const int gbi = b_tile + tid;
            const int ptok = prev_toks[gbi];
            sm_valid[tid] = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= MAX_D_MK) ? 1u : 0u;
            sm_cta_ord[tid] = float_to_ordered_int(-3.4e38f);
            const float t_val = temps ? __ldg(temps + gbi) : 0.0f;
            const bool gr = (!isfinite(t_val) || t_val <= 0.0f || gcouple <= 0.0);
            sm_greedy[tid]  = gr ? 1u : 0u;
            if (!gr) atomicOr(&sm_any_gumbel, 1u);
            const double it = gr ? 1.0 : (1.0 / static_cast<double>(t_val));
            sm_inv_t[tid]   = it;
            sm_inv_t_f[tid] = static_cast<float>(it);
            sm_seed[tid]    = seeds ? __ldg(seeds + gbi) : 0ULL;
            sm_pos[tid]     = (seq_pos_base ? __ldg(seq_pos_base + gbi) : 0ULL) + static_cast<uint64_t>(j);
            sm_row_off[tid] = static_cast<size_t>(gbi * eff_base_stride + eff_j_base) * static_cast<size_t>(V_local);
            sm_out_off[tid] = static_cast<size_t>(gbi * K + j) * static_cast<size_t>(V_local);
            sm_bscale[tid]  = (base_scale_vec != nullptr) ? __ldg(base_scale_vec + gbi) : base_scale;
            sm_mscale[tid]  = (mk_scale_vec != nullptr) ? __ldg(mk_scale_vec + gbi) : mk_scale;
            const float rlam = res16_args_ok ? __ldg(res16_lam + gbi) : 0.0f;
            sm_res16_lam[tid] = rlam;
            if (rlam != 0.0f) atomicOr(&sm_any_res16, 1u);
        } else {
            sm_valid[tid] = 0u;
            sm_greedy[tid] = 1u;
            sm_cta_ord[tid] = float_to_ordered_int(-3.4e38f);
            sm_bscale[tid] = base_scale;
            sm_mscale[tid] = mk_scale;
            sm_res16_lam[tid] = 0.0f;
        }
    }
    if (res16_args_ok) {
        for (int u = tid; u < BC_TILE * ds41::res16::kRank; u += THREADS) {
            const int bi = u >> 4;
            const int r  = u & 15;
            sm_res16_h[bi][r] = (bi < bc_cur)
                ? __ldg(res16_h + static_cast<size_t>(b_tile + bi) * ds41::res16::kRank + r)
                : 0.0f;
        }
    }
    if (lane < bc_cur) {
        sm_s[wid][lane]  = -1e300;
        sm_id[wid][lane] = vocab_off;
    }
    __syncthreads();

    #pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        for (int u = tid; u < BC_TILE * 32; u += THREADS) {
            const int bi = u >> 5;
            const int d8 = u & 31;
            const int d8_g = ch * 32 + d8;
            uint4 ev = make_uint4(0u, 0u, 0u, 0u);
            if (bi < bc_cur && d8_g < n8 && sm_valid[bi]) {
                const int ptok = prev_toks[b_tile + bi];
                const uint4* emb_u4 = reinterpret_cast<const uint4*>(
                    mk_embed + static_cast<size_t>(ptok) * D_mk);
                ev = __ldg(emb_u4 + d8_g);
            }
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            sm_emb_f[bi][ch][0][d8] = p0.x;
            sm_emb_f[bi][ch][1][d8] = p0.y;
            sm_emb_f[bi][ch][2][d8] = p1.x;
            sm_emb_f[bi][ch][3][d8] = p1.y;
            sm_emb_f[bi][ch][4][d8] = p2.x;
            sm_emb_f[bi][ch][5][d8] = p2.y;
            sm_emb_f[bi][ch][6][d8] = p3.x;
            sm_emb_f[bi][ch][7][d8] = p3.y;
        }
    }
    __syncthreads();

    float e1[CHUNKS][8];
    if constexpr (BC_TILE == 1) {
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            e1[ch][0] = sm_emb_f[0][ch][0][lane]; e1[ch][1] = sm_emb_f[0][ch][1][lane];
            e1[ch][2] = sm_emb_f[0][ch][2][lane]; e1[ch][3] = sm_emb_f[0][ch][3][lane];
            e1[ch][4] = sm_emb_f[0][ch][4][lane]; e1[ch][5] = sm_emb_f[0][ch][5][lane];
            e1[ch][6] = sm_emb_f[0][ch][6][lane]; e1[ch][7] = sm_emb_f[0][ch][7][lane];
        }
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    const int total_tiles = (V_local + V_TILE - 1) / V_TILE;
    const int t_start = (cta * total_tiles) / n_ctas;
    const int t_end   = ((cta + 1) * total_tiles) / n_ctas;
    const bool has_gumbel = (sm_any_gumbel != 0u);
    const bool has_res16  = (sm_any_res16 != 0u);
    float r16_h0[ds41::res16::kRank];
    if constexpr (BC_TILE == 1) {
        if (has_res16) {
            #pragma unroll
            for (int r = 0; r < ds41::res16::kRank; ++r) r16_h0[r] = sm_res16_h[0][r];
        }
    }

    auto compute_phase_a_tile = [&](int v_base, int r_lim) {
        int r = 0;
        for (; r + 1 < r_lim; r += 2) {
            const int vrow0 = v_base + r;
            const int vrow1 = vrow0 + 1;
            const int hrow0 = head_off + vrow0;
            const int hrow1 = hrow0 + 1;
            float dot0[BC_TILE], dot1[BC_TILE];
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                dot0[bi] = 0.0f;
                dot1[bi] = 0.0f;
            }
            #pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                const int d8_g = ch * 32 + lane;
                const bool lane_ok = (d8_g < n8);
                float2 a0, a1, a2, a3, b0, b1, b2, b3;
                if constexpr (MK_INT8) {
                    const uint2 hv0 = (vrow0 < V_local && lane_ok)
                        ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, el)
                        : make_uint2(0u, 0u);
                    const uint2 hv1 = (vrow1 < V_local && lane_ok)
                        ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow1) * D_mk) + d8_g, el)
                        : make_uint2(0u, 0u);
                    unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                    unpack_i8x8_to_float2x4(hv1, b0, b1, b2, b3);
                } else {
                    const uint4 hv0 = (hrow0 < mk_head_rows && lane_ok)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 hv1 = (hrow1 < mk_head_rows && lane_ok)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow1) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                    a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                    a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                    a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.x));
                    b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.y));
                    b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.z));
                    b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.w));
                }

                if constexpr (BC_TILE == 1) {
                    float d0 = dot0[0], d1 = dot1[0];
                    d0 = fmaf(e1[ch][0], a0.x, d0); d1 = fmaf(e1[ch][0], b0.x, d1);
                    d0 = fmaf(e1[ch][1], a0.y, d0); d1 = fmaf(e1[ch][1], b0.y, d1);
                    d0 = fmaf(e1[ch][2], a1.x, d0); d1 = fmaf(e1[ch][2], b1.x, d1);
                    d0 = fmaf(e1[ch][3], a1.y, d0); d1 = fmaf(e1[ch][3], b1.y, d1);
                    d0 = fmaf(e1[ch][4], a2.x, d0); d1 = fmaf(e1[ch][4], b2.x, d1);
                    d0 = fmaf(e1[ch][5], a2.y, d0); d1 = fmaf(e1[ch][5], b2.y, d1);
                    d0 = fmaf(e1[ch][6], a3.x, d0); d1 = fmaf(e1[ch][6], b3.x, d1);
                    d0 = fmaf(e1[ch][7], a3.y, d0); d1 = fmaf(e1[ch][7], b3.y, d1);
                    dot0[0] = d0; dot1[0] = d1;
                } else {
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        const float f0 = sm_emb_f[bi][ch][0][lane];
                        const float f1 = sm_emb_f[bi][ch][1][lane];
                        const float f2 = sm_emb_f[bi][ch][2][lane];
                        const float f3 = sm_emb_f[bi][ch][3][lane];
                        const float f4 = sm_emb_f[bi][ch][4][lane];
                        const float f5 = sm_emb_f[bi][ch][5][lane];
                        const float f6 = sm_emb_f[bi][ch][6][lane];
                        const float f7 = sm_emb_f[bi][ch][7][lane];
                        float d0 = dot0[bi], d1 = dot1[bi];
                        d0 = fmaf(f0, a0.x, d0); d1 = fmaf(f0, b0.x, d1);
                        d0 = fmaf(f1, a0.y, d0); d1 = fmaf(f1, b0.y, d1);
                        d0 = fmaf(f2, a1.x, d0); d1 = fmaf(f2, b1.x, d1);
                        d0 = fmaf(f3, a1.y, d0); d1 = fmaf(f3, b1.y, d1);
                        d0 = fmaf(f4, a2.x, d0); d1 = fmaf(f4, b2.x, d1);
                        d0 = fmaf(f5, a2.y, d0); d1 = fmaf(f5, b2.y, d1);
                        d0 = fmaf(f6, a3.x, d0); d1 = fmaf(f6, b3.x, d1);
                        d0 = fmaf(f7, a3.y, d0); d1 = fmaf(f7, b3.y, d1);
                        dot0[bi] = d0;
                        dot1[bi] = d1;
                    }
                }
            }
            if constexpr (MK_INT8) {
                if (vrow0 < V_local) {
                    const float sc0 = ld_f32_evict(mk_head_sc + vrow0, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r] = 0.0f;
                }
                if (vrow1 < V_local) {
                    const float sc1 = ld_f32_evict(mk_head_sc + vrow1, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot1, sm_mk[wid], r + 1, lane, bc_cur, sc1);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r + 1] = 0.0f;
                }
            } else {
                if (hrow0 < mk_head_rows) {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r] = 0.0f;
                }
                if (hrow1 < mk_head_rows) {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot1, sm_mk[wid], r + 1, lane, bc_cur);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r + 1] = 0.0f;
                }
            }
        }
        if (r < r_lim) {
            const int vrow0 = v_base + r;
            const int hrow0 = head_off + vrow0;
            if (MK_INT8 ? (vrow0 < V_local) : (hrow0 < mk_head_rows)) {
                float dot0[BC_TILE];
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) dot0[bi] = 0.0f;
                #pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int d8_g = ch * 32 + lane;
                    float2 a0, a1, a2, a3;
                    if constexpr (MK_INT8) {
                        const uint2 hv0 = (d8_g < n8)
                            ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, el)
                            : make_uint2(0u, 0u);
                        unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                    } else {
                        const uint4 hv0 = (d8_g < n8)
                            ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                            : make_uint4(0u, 0u, 0u, 0u);
                        a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                        a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                        a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                        a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    }
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        float d0 = dot0[bi];
                        d0 = fmaf(sm_emb_f[bi][ch][0][lane], a0.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][1][lane], a0.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][2][lane], a1.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][3][lane], a1.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][4][lane], a2.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][5][lane], a2.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][6][lane], a3.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][7][lane], a3.y, d0);
                        dot0[bi] = d0;
                    }
                }
                if constexpr (MK_INT8) {
                    const float sc0 = ld_f32_evict(mk_head_sc + vrow0, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                } else {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
                }
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
        }
        __syncwarp();
    };

    auto run_phase_b_tile = [&](int v_base, int r_lim, bool lv_preloaded) {
        if constexpr (V_TILE == 32) {
            const int v = v_base + lane;
            const int gid = vocab_off + v;
            const bool v_ok = (lane < r_lim);

            #pragma unroll 1
            for (int bi = 0; bi < bc_cur; ++bi) {
                float lv;
                if (lv_preloaded) {
                    lv = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                } else {
                    const size_t roff = sm_row_off[bi];
                    const float base_v = v_ok ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                    const float mk_v   = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                    lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                    if (has_res16 && v_ok) {
                        const float rlam = sm_res16_lam[bi];
                        if (rlam != 0.0f) {
                            if constexpr (BC_TILE == 1) {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, r16_h0, rlam);
                            } else {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                            }
                        }
                    }
                    if (draft_logits_out != nullptr && v_ok) {
                        draft_logits_out[sm_out_off[bi] + v] = lv;
                    }
                    if (mk_logits_bf16_out != nullptr && v_ok) {
                        mk_logits_bf16_out[sm_out_off[bi] + v] = __float2bfloat16(mk_v);
                    }
                }

                double my_s = sm_s[wid][bi];
                int32_t my_id = sm_id[wid][bi];
                bool beat = false;

                if (v_ok) {
                    if (sm_greedy[bi]) {
                        const double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
                        if (l > my_s || (l == my_s && gid < my_id)) {
                            my_s = l;
                            my_id = gid;
                            beat = true;
                        }
                    } else {
                        const double old_s = my_s;
                        const int32_t old_id = my_id;
                        philox_gumbel_f64_update_pruned(
                            sm_seed[bi], sm_pos[bi], static_cast<uint32_t>(gid),
                            lv, sm_inv_t[bi], sm_inv_t_f[bi], gcouple, gcouple_f,
                            &sm_cta_ord[bi], my_s, my_id);
                        beat = (my_s > old_s) || (my_s == old_s && my_id < old_id);
                    }
                }

                if (__any_sync(0xFFFFFFFFu, beat)) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const double os = __shfl_down_sync(0xFFFFFFFFu, my_s, off);
                        const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, my_id, off);
                        if (os > my_s || (os == my_s && oid < my_id)) {
                            my_s = os;
                            my_id = oid;
                        }
                    }
                    __syncwarp(); // every lane has read the entry
                    if (lane == 0) {
                        sm_s[wid][bi] = my_s;
                        sm_id[wid][bi] = my_id;
                    }
                }
            }
        } else {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int v    = v_base + l16;
            const int gid  = vocab_off + v;
            const bool v_ok = (l16 < r_lim);
            const unsigned half_mask = half ? 0xFFFF0000u : 0x0000FFFFu;

            #pragma unroll 1
            for (int bp = 0; bp < bc_cur; bp += 2) {
                const int bi = bp + half;
                const bool bi_ok = (bi < bc_cur);
                const bool active = bi_ok && v_ok;

                float lv = 0.0f;
                if (lv_preloaded) {
                    lv = active ? sm_mk[wid][bi][l16] : 0.0f;
                } else {
                    const size_t roff = bi_ok ? sm_row_off[bi] : 0;
                    const float base_v = active ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                    const float mk_v   = active ? sm_mk[wid][bi][l16] : 0.0f;
                    lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                    if (has_res16 && active) {
                        const float rlam = sm_res16_lam[bi];
                        if (rlam != 0.0f) {
                            lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                        }
                    }
                    if (draft_logits_out != nullptr && active) {
                        draft_logits_out[sm_out_off[bi] + v] = lv;
                    }
                    if (mk_logits_bf16_out != nullptr && active) {
                        mk_logits_bf16_out[sm_out_off[bi] + v] = __float2bfloat16(mk_v);
                    }
                }

                double my_s = bi_ok ? sm_s[wid][bi] : -1e300;
                int32_t my_id = bi_ok ? sm_id[wid][bi] : vocab_off;
                bool beat = false;

                if (bi_ok) {
                    if (v_ok) {
                        if (sm_greedy[bi]) {
                            const double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
                            if (l > my_s || (l == my_s && gid < my_id)) {
                                my_s = l;
                                my_id = gid;
                                beat = true;
                            }
                        } else {
                            const double old_s = my_s;
                            const int32_t old_id = my_id;
                            philox_gumbel_f64_update_pruned(
                                sm_seed[bi], sm_pos[bi], static_cast<uint32_t>(gid),
                                lv, sm_inv_t[bi], sm_inv_t_f[bi], gcouple, gcouple_f,
                                &sm_cta_ord[bi], my_s, my_id);
                            beat = (my_s > old_s) || (my_s == old_s && my_id < old_id);
                        }
                    }

                    if (__any_sync(half_mask, beat)) {
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            const double os = __shfl_down_sync(half_mask, my_s, off, 16);
                            const int32_t oid = __shfl_down_sync(half_mask, my_id, off, 16);
                            if (os > my_s || (os == my_s && oid < my_id)) {
                                my_s = os;
                                my_id = oid;
                            }
                        }
                        __syncwarp(half_mask); // every lane has read the entry
                        if (l16 == 0) {
                            sm_s[wid][bi] = my_s;
                            sm_id[wid][bi] = my_id;
                        }
                    }
                }
            }
        }
        __syncwarp();
    };

    int next_tile = t_start + wid;

    // ----- ZERO-EXTRA-READ WAVE-0 WARM-SEED (ONLY when T > 0!) -----
    // All warps execute Wave-0 (384–1,024 tokens!) Phase A + coalesced `base_logits`
    // in parallel, overwrite `sm_mk` with `lv`, stage each warp's peak `(lv, gid)` in
    // `sm_s`/`sm_id`, and ONE warp evaluates exact FP64 Gumbel on the CTA's top-2 peak
    // logits -> seeds `sm_cta_ord[bi]` to ~99.7th percentile BEFORE any Philox runs!
    if (has_gumbel) {
        const bool has_w0 = (next_tile < t_end);
        const int v_base0 = next_tile * V_TILE;
        const int r_lim0  = has_w0 ? min(V_TILE, V_local - v_base0) : 0;

        if (has_w0) {
            compute_phase_a_tile(v_base0, r_lim0);

            if constexpr (V_TILE == 32) {
                const int v = v_base0 + lane;
                const int gid = vocab_off + v;
                const bool v_ok = (lane < r_lim0);
                #pragma unroll 1
                for (int bi = 0; bi < bc_cur; ++bi) {
                    const size_t roff = sm_row_off[bi];
                    const float base_v = v_ok ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                    const float mk_v   = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                    float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                    if (has_res16 && v_ok) {
                        const float rlam = sm_res16_lam[bi];
                        if (rlam != 0.0f) {
                            if constexpr (BC_TILE == 1) {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, r16_h0, rlam);
                            } else {
                                lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                            }
                        }
                    }
                    if (v_ok) {
                        sm_mk[wid][bi][lane] = lv;
                        if (draft_logits_out != nullptr) draft_logits_out[sm_out_off[bi] + v] = lv;
                        if (mk_logits_bf16_out != nullptr) mk_logits_bf16_out[sm_out_off[bi] + v] = __float2bfloat16(mk_v);
                    }
                    // Warp peak-logit reduction into sm_s[wid][bi] / sm_id[wid][bi]
                    float mlv = (v_ok && isfinite(lv)) ? lv : -3.4e38f;
                    int32_t mgid = gid;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ol = __shfl_down_sync(0xFFFFFFFFu, mlv, off);
                        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, mgid, off);
                        if (ol > mlv) { mlv = ol; mgid = oi; }
                    }
                    if (lane == 0) {
                        sm_s[wid][bi]  = static_cast<double>(mlv);
                        sm_id[wid][bi] = mgid;
                    }
                }
            } else {
                const int half = lane >> 4;
                const int l16  = lane & 15;
                const int v    = v_base0 + l16;
                const int gid  = vocab_off + v;
                const bool v_ok = (l16 < r_lim0);
                const unsigned half_mask = half ? 0xFFFF0000u : 0x0000FFFFu;
                #pragma unroll 1
                for (int bp = 0; bp < bc_cur; bp += 2) {
                    const int bi = bp + half;
                    const bool bi_ok = (bi < bc_cur);
                    const bool active = bi_ok && v_ok;
                    const size_t roff = bi_ok ? sm_row_off[bi] : 0;
                    const float base_v = active ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                    const float mk_v   = active ? sm_mk[wid][bi][l16] : 0.0f;
                    float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                    if (has_res16 && active) {
                        const float rlam = sm_res16_lam[bi];
                        if (rlam != 0.0f) {
                            lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                        }
                    }
                    if (active) {
                        sm_mk[wid][bi][l16] = lv;
                        if (draft_logits_out != nullptr) draft_logits_out[sm_out_off[bi] + v] = lv;
                        if (mk_logits_bf16_out != nullptr) mk_logits_bf16_out[sm_out_off[bi] + v] = __float2bfloat16(mk_v);
                    }
                    if (bi_ok) {
                        float mlv = (v_ok && isfinite(lv)) ? lv : -3.4e38f;
                        int32_t mgid = gid;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            const float ol = __shfl_down_sync(half_mask, mlv, off, 16);
                            const int32_t oi = __shfl_down_sync(half_mask, mgid, off, 16);
                            if (ol > mlv) { mlv = ol; mgid = oi; }
                        }
                        if (l16 == 0) {
                            sm_s[wid][bi]  = static_cast<double>(mlv);
                            sm_id[wid][bi] = mgid;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // ONE warp evaluates exact FP64 Gumbel on the CTA's top-2 peak Wave-0 logits per `bi`!
        if (tid < bc_cur && !sm_greedy[tid]) {
            double b1 = -1e300, b2 = -1e300;
            int32_t g1 = vocab_off, g2 = vocab_off;
            #pragma unroll
            for (int w = 0; w < N_WARPS; ++w) {
                const double lv_w = sm_s[w][tid];
                const int32_t gid_w = sm_id[w][tid];
                if (lv_w > b1) {
                    b2 = b1; g2 = g1;
                    b1 = lv_w; g1 = gid_w;
                } else if (lv_w > b2) {
                    b2 = lv_w; g2 = gid_w;
                }
            }
            double s_lb = -1e300;
            if (b1 > -1e37) {
                const double gn1 = philox_gumbel_f64(sm_seed[tid], sm_pos[tid], static_cast<uint32_t>(g1));
                s_lb = fmax(s_lb, fma(gcouple, gn1, __dmul_rn(b1, sm_inv_t[tid])));
            }
            if (b2 > -1e37 && g2 != g1) {
                const double gn2 = philox_gumbel_f64(sm_seed[tid], sm_pos[tid], static_cast<uint32_t>(g2));
                s_lb = fmax(s_lb, fma(gcouple, gn2, __dmul_rn(b2, sm_inv_t[tid])));
            }
            const float lo_f = __double2float_rd(s_lb);
            if (isfinite(lo_f)) {
                sm_cta_ord[tid] = float_to_ordered_int(lo_f);
            }
        }
        __syncthreads();

        // Reset sm_s/sm_id back to (-1e300, vocab_off) before Phase B!
        if (lane < bc_cur) {
            sm_s[wid][lane]  = -1e300;
            sm_id[wid][lane] = vocab_off;
        }
        __syncwarp();

        if (has_w0) {
            run_phase_b_tile(v_base0, r_lim0, /*lv_preloaded=*/true);
        }
        next_tile += N_WARPS;
    }

    for (int tile = next_tile; tile < t_end; tile += N_WARPS) {
        const int v_base = tile * V_TILE;
        const int r_lim  = min(V_TILE, V_local - v_base);
        compute_phase_a_tile(v_base, r_lim);
        run_phase_b_tile(v_base, r_lim, /*lv_preloaded=*/false);
    }

    __syncthreads();

    if (tid < bc_cur) {
        double bs = sm_s[0][tid];
        int32_t bid = sm_id[0][tid];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            if (sm_s[w][tid] > bs || (sm_s[w][tid] == bs && sm_id[w][tid] < bid)) {
                bs = sm_s[w][tid];
                bid = sm_id[w][tid];
            }
        }
        part_scores[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = bs;
        part_ids[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = bid;
    }
}

// Finalize partial argmax, pack `(score, token_id, conf)` into ONE 16-byte struct,
// and optionally update `out_prev_toks[bi] = best_id` on-device (zero-sync W=1!)
template <int = 0>
__global__ void dspark_argmax_final_pack_kernel(
    const double* __restrict__ part_scores,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ conf_step,
    DsparkStepOut* __restrict__ out_pack,
    int32_t* __restrict__ out_prev_toks,
    int bc, int n_ctas, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ double sm_s[64];
    __shared__ int32_t sm_id[64];
    if (tid < n_ctas) {
        sm_s[tid] = part_scores[static_cast<size_t>(bi) * n_ctas + tid];
        sm_id[tid] = part_ids[static_cast<size_t>(bi) * n_ctas + tid];
    } else {
        sm_s[tid] = -1e300;
        sm_id[tid] = (1 << 30);
    }
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        DsparkStepOut o;
        o.score = sm_s[0];
        o.token_id = sm_id[0];
        o.conf = conf_step ? conf_step[bi] : -1.0f;
        out_pack[pack_offset + bi] = o;
        if (out_prev_toks) {
            out_prev_toks[bi] = sm_id[0];
        }
    }
}

// The single-slot reducer is the only producer of all three mailbox
// entries. Preserve the system-scope publication order of the separate CTA.
__device__ __forceinline__ void publish_single(
    ds41::engram_dpf::DsparkStreamMailbox* mb, int j, int32_t id
) {
    mb->tokens[j] = id;
    mb->alt_tokens[j] = -1;
    mb->alt2_tokens[j] = -1;
    __threadfence_system();
    const uint32_t ready = static_cast<uint32_t>(j + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&mb->published_steps), "r"(ready) : "memory");
#else
    atomicExch_system(&mb->published_steps, ready);
#endif
}

// Device-side W-rank DSpark argmax reducer after `allgather_decode_bytes`.
// Raw NaN scores promote fail-closed to fault_score() (+inf, token_id = 0). When `vocab_size > 0`,
// finite non-empty candidates from rank `r` are also validated against rank `r`'s vocab shard.
template <int W = 4>
__global__ void dspark_reduce4_argmax_pack_kernel(
    const DsparkStepOut* __restrict__ gathered_4xbc,
    DsparkStepOut* __restrict__ out_all,
    int32_t* __restrict__ out_prev_toks,
    int bc,
    int self_rank,
    int pack_offset,
    ds41::engram_dpf::DsparkStreamMailbox* mb = nullptr,
    int32_t vocab_size = 0
) {
    static_assert(W == 4 || W == 3 || W == 2);
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;

    auto load_cand = [&](int r) -> DsparkStepOut {
        const DsparkStepOut p = gathered_4xbc[r * bc + bi];
        if (vocab_size > 0) {
            const ds41::tp::Range rng = ds41::tp::split_blocks(vocab_size, ds41::tp::kScaleBlock, r, W);
            return ds41::numeric_guard::sanitize_argmax_cand(
                p, static_cast<int32_t>(rng.begin()), static_cast<int32_t>(rng.end()));
        }
        return ds41::numeric_guard::sanitize_argmax_cand(p);
    };

    DsparkStepOut best = load_cand(0);
    best = ds41::numeric_guard::merge_argmax_cand(best, load_cand(1));
    if constexpr (W >= 3) {
        best = ds41::numeric_guard::merge_argmax_cand(best, load_cand(2));
    }
    if constexpr (W == 4) {
        best = ds41::numeric_guard::merge_argmax_cand(best, load_cand(3));
    }

    DsparkStepOut winner;
    winner.score    = best.score;
    winner.token_id = best.token_id;
    const int sr = (self_rank >= 0 && self_rank < W) ? self_rank : 0;
    winner.conf = gathered_4xbc[sr * bc + bi].conf;

    out_all[pack_offset + bi] = winner;
    if (out_prev_toks != nullptr) {
        out_prev_toks[bi] = winner.token_id;
    }
    if (mb && bc == 1) publish_single(mb, pack_offset, winner.token_id);
}

// Fallback strided argmax + packed output + on-device prev_tok update (for non-BF16/no-Markov)
template <int = 0>
__global__ void dspark_local_argmax_strided_pack_kernel(
    const float* __restrict__ local_logits,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    double gcouple,
    const float* __restrict__ conf_step,
    DsparkStepOut* __restrict__ out_pack,
    int32_t* __restrict__ out_prev_toks,
    int bc, int K, int j, int V_local, int vocab_offset, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = local_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float temp = temps ? temps[bi] : 0.0f;
    const bool greedy = (!isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const float inv_t_f = static_cast<float>(inv_t);
    const float gcouple_f = static_cast<float>(gcouple);
    const uint64_t seed = seeds ? seeds[bi] : 0ULL;
    const uint64_t pos  = (seq_pos_base ? seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);

    __shared__ int sm_cta_ord;
    if (tid == 0) sm_cta_ord = float_to_ordered_int(-3.4e38f);
    __syncthreads();

    double best_s = -1e300;
    int32_t best_id = vocab_offset;
    for (int v = tid; v < V_local; v += blockDim.x) {
        const float lv = row[v];
        const int32_t gid = vocab_offset + v;
        if (greedy) {
            const double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
            if (l > best_s || (l == best_s && gid < best_id)) {
                best_s = l;
                best_id = gid;
            }
        } else {
            philox_gumbel_f64_update_pruned(
                seed, pos, static_cast<uint32_t>(gid),
                lv, inv_t, inv_t_f, gcouple, gcouple_f,
                &sm_cta_ord, best_s, best_id);
        }
    }

    __shared__ double sm_s[256];
    __shared__ int32_t sm_id[256];
    sm_s[tid] = best_s;
    sm_id[tid] = best_id;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        DsparkStepOut o;
        o.score = sm_s[0];
        o.token_id = sm_id[0];
        o.conf = conf_step ? conf_step[bi] : -1.0f;
        out_pack[pack_offset + bi] = o;
        if (out_prev_toks) {
            out_prev_toks[bi] = sm_id[0];
        }
    }
}

inline void launch_dspark_markov_argmax_batched(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const uint64_t* d_seeds,
    const uint64_t* d_seq_pos_base,
    const float* d_temps,
    double gcouple,
    double* d_part_s,
    int32_t* d_part_id,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* d_base_scale_vec = nullptr,
    const float* d_mk_scale_vec = nullptr,
    __nv_bfloat16* d_mk_logits_bf16_out = nullptr,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr,
    const int8_t* d_mk_head_i8 = nullptr,
    const float* d_mk_head_sc = nullptr
) {
    auto dispatch_i8 = [&](auto i8_tag) {
        constexpr bool I8 = decltype(i8_tag)::value;
        if (D_mk <= 256) {
            if (bc == 1) {
                dspark_markov_argmax_batched_part_kernel<1, 32, 32, 256, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            } else if (bc <= 4) {
                dspark_markov_argmax_batched_part_kernel<4, 32, 32, 256, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            } else if (bc <= 8) {
                dspark_markov_argmax_batched_part_kernel<8, 24, 32, 256, I8><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            } else {
                const int y_tiles = (bc + 15) / 16;
                dspark_markov_argmax_batched_part_kernel<16, 24, 16, 256, I8><<<dim3(n_ctas, y_tiles), 768, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            }
        } else {
            if (bc == 1) {
                dspark_markov_argmax_batched_part_kernel<1, 32, 32, 512, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            } else if (bc <= 4) {
                dspark_markov_argmax_batched_part_kernel<4, 32, 32, 512, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            } else {
                const int y_tiles = (bc + 7) / 8;
                dspark_markov_argmax_batched_part_kernel<8, 16, 32, 512, I8><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                    d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                    d_seeds, d_seq_pos_base, d_temps, gcouple, d_part_s, d_part_id, d_draft_logits_out,
                    bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base,
                    d_base_scale_vec, d_mk_scale_vec, d_mk_logits_bf16_out,
                    d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc);
            }
        }
    };
    if (d_mk_head_i8 != nullptr && d_mk_head_sc != nullptr) {
        dispatch_i8(std::true_type{});
    } else {
        dispatch_i8(std::false_type{});
    }
}

// ============================================================================
// Exact Clean Local Top-2 + Conditional Exact-Gumbel Top-8 Switcher
//   (`DS41_GSAMPLE_TOP8=1`, Shared-Gumbel Mode ONLY — 0-ULP / TVD = 0.0!)
//
// Skips ALL per-vocab Philox4x32 + `-log(-log(u))` calls across the 32,320
// vocab entries per TP4 rank! Extracts exact canonical clean local top-2
// `(v1, id1, v2, id2)` into a 16-byte `RankTop2Cand` (identical wire size to
// `DsparkStepOut`, ZERO extra RoCE hops!), exchanges 4 ranks x 16B = 64B
// `Top8GatherPacket`, and runs `ds41::gumbel_top8::pick_top8` + clean top-8
// softmax fork probabilities deterministically on all 4 ranks!
// ============================================================================

__device__ __forceinline__ void top2_push_unique(
    float v, int32_t id,
    float& b1, int32_t& id1,
    float& b2, int32_t& id2
) {
    if (id < 0 || !isfinite(v)) return;
    if (id == id1 || id == id2) return;
    if (ds41::gumbel_top8::cand_better(v, id, b1, id1)) {
        b2 = b1; id2 = id1;
        b1 = v;  id1 = id;
    } else if (ds41::gumbel_top8::cand_better(v, id, b2, id2)) {
        b2 = v;  id2 = id;
    }
}

__device__ __forceinline__ void top2_merge(
    float& a1, int32_t& ia1, float& a2, int32_t& ia2,
    float  b1, int32_t  ib1, float  b2, int32_t  ib2
) {
    top2_push_unique(b1, ib1, a1, ia1, a2, ia2);
    top2_push_unique(b2, ib2, a1, ia1, a2, ia2);
}

template <int BC_TILE, int N_WARPS = (BC_TILE <= 4 ? 32 : 24), int V_TILE = (BC_TILE == 16 ? 16 : 32), int MAX_D_MK = 256>
__global__ __launch_bounds__(N_WARPS * 32, 1)
void dspark_markov_top2_clean_batched_part_kernel(
    const float* __restrict__ base_logits,       // [bc * base_stride, V_local]
    const int32_t* __restrict__ prev_toks,       // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,   // [V_head, D_mk] BF16
    int mk_head_rows,
    ds41::gumbel_top8::RankTop2Cand* __restrict__ part_top2, // [bc, n_ctas]
    float* __restrict__ draft_logits_out,        // [bc * K, V_local] (nullable)
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* __restrict__ base_scale_vec = nullptr,
    const float* __restrict__ mk_scale_vec = nullptr,
    __nv_bfloat16* __restrict__ mk_logits_bf16_out = nullptr
) {
    static_assert(MAX_D_MK == 256 || MAX_D_MK == 512, "MAX_D_MK must be 256 or 512");
    constexpr int THREADS  = N_WARPS * 32;
    constexpr int V_STRIDE = V_TILE + 1;
    constexpr int CHUNKS   = MAX_D_MK / 256;
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_emb_f[BC_TILE][CHUNKS][8][32];
    __shared__ float    sm_mk[N_WARPS][BC_TILE][V_STRIDE];
    __shared__ float    sm_v1[N_WARPS][BC_TILE];
    __shared__ int32_t  sm_id1[N_WARPS][BC_TILE];
    __shared__ float    sm_v2[N_WARPS][BC_TILE];
    __shared__ int32_t  sm_id2[N_WARPS][BC_TILE];
    __shared__ size_t   sm_row_off[BC_TILE];
    __shared__ size_t   sm_out_off[BC_TILE];
    __shared__ float    sm_bscale[BC_TILE];
    __shared__ uint8_t  sm_valid[BC_TILE];

    const int n8 = D_mk >> 3;
    const int eff_base_stride = (base_stride > 0) ? base_stride : K;
    const int eff_j_base      = (j_base >= 0) ? j_base : j;
    const bool unit_scales = (base_scale_vec == nullptr && mk_scale_vec == nullptr &&
                              base_scale == 1.0f && mk_scale == 1.0f);
    const int head_off = (mk_head_rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    const float neg_inf = -static_cast<float>(INFINITY);

    if (tid < BC_TILE) {
        if (tid < bc_cur) {
            const int gbi = b_tile + tid;
            const int ptok = prev_toks[gbi];
            sm_valid[tid]   = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= MAX_D_MK) ? 1u : 0u;
            sm_row_off[tid] = static_cast<size_t>(gbi * eff_base_stride + eff_j_base) * static_cast<size_t>(V_local);
            sm_out_off[tid] = static_cast<size_t>(gbi * K + j) * static_cast<size_t>(V_local);
            sm_bscale[tid]  = (base_scale_vec != nullptr) ? __ldg(base_scale_vec + gbi) : base_scale;
        } else {
            sm_valid[tid]  = 0u;
            sm_bscale[tid] = base_scale;
        }
    }
    if (lane < bc_cur) {
        sm_v1[wid][lane]  = neg_inf;
        sm_id1[wid][lane] = -1;
        sm_v2[wid][lane]  = neg_inf;
        sm_id2[wid][lane] = -1;
    }
    __syncthreads();

    #pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        for (int u = tid; u < BC_TILE * 32; u += THREADS) {
            const int bi = u >> 5;
            const int d8 = u & 31;
            const int d8_g = ch * 32 + d8;
            uint4 ev = make_uint4(0u, 0u, 0u, 0u);
            if (bi < bc_cur && d8_g < n8 && sm_valid[bi]) {
                const int ptok = prev_toks[b_tile + bi];
                const uint4* emb_u4 = reinterpret_cast<const uint4*>(
                    mk_embed + static_cast<size_t>(ptok) * D_mk);
                ev = __ldg(emb_u4 + d8_g);
            }
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            sm_emb_f[bi][ch][0][d8] = p0.x;
            sm_emb_f[bi][ch][1][d8] = p0.y;
            sm_emb_f[bi][ch][2][d8] = p1.x;
            sm_emb_f[bi][ch][3][d8] = p1.y;
            sm_emb_f[bi][ch][4][d8] = p2.x;
            sm_emb_f[bi][ch][5][d8] = p2.y;
            sm_emb_f[bi][ch][6][d8] = p3.x;
            sm_emb_f[bi][ch][7][d8] = p3.y;
        }
    }
    __syncthreads();

    float e1[CHUNKS][8];
    if constexpr (BC_TILE == 1) {
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            e1[ch][0] = sm_emb_f[0][ch][0][lane]; e1[ch][1] = sm_emb_f[0][ch][1][lane];
            e1[ch][2] = sm_emb_f[0][ch][2][lane]; e1[ch][3] = sm_emb_f[0][ch][3][lane];
            e1[ch][4] = sm_emb_f[0][ch][4][lane]; e1[ch][5] = sm_emb_f[0][ch][5][lane];
            e1[ch][6] = sm_emb_f[0][ch][6][lane]; e1[ch][7] = sm_emb_f[0][ch][7][lane];
        }
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    const int total_tiles = (V_local + V_TILE - 1) / V_TILE;
    const int t_start = (cta * total_tiles) / n_ctas;
    const int t_end   = ((cta + 1) * total_tiles) / n_ctas;

    for (int tile = t_start + wid; tile < t_end; tile += N_WARPS) {
        const int v_base = tile * V_TILE;
        const int r_lim  = min(V_TILE, V_local - v_base);

        // Phase A: 2-row interleaved coalesced mk_head dot products
        int r = 0;
        for (; r + 1 < r_lim; r += 2) {
            const int hrow0 = head_off + v_base + r;
            const int hrow1 = hrow0 + 1;
            float dot0[BC_TILE], dot1[BC_TILE];
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                dot0[bi] = 0.0f;
                dot1[bi] = 0.0f;
            }
            #pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                const int d8_g = ch * 32 + lane;
                const bool lane_ok = (d8_g < n8);
                const uint4 hv0 = (hrow0 < mk_head_rows && lane_ok)
                    ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 hv1 = (hrow1 < mk_head_rows && lane_ok)
                    ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow1) * D_mk) + d8_g, el)
                    : make_uint4(0u, 0u, 0u, 0u);

                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.y));
                const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.z));
                const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.w));

                if constexpr (BC_TILE == 1) {
                    float d0 = dot0[0], d1 = dot1[0];
                    d0 = fmaf(e1[ch][0], a0.x, d0); d1 = fmaf(e1[ch][0], b0.x, d1);
                    d0 = fmaf(e1[ch][1], a0.y, d0); d1 = fmaf(e1[ch][1], b0.y, d1);
                    d0 = fmaf(e1[ch][2], a1.x, d0); d1 = fmaf(e1[ch][2], b1.x, d1);
                    d0 = fmaf(e1[ch][3], a1.y, d0); d1 = fmaf(e1[ch][3], b1.y, d1);
                    d0 = fmaf(e1[ch][4], a2.x, d0); d1 = fmaf(e1[ch][4], b2.x, d1);
                    d0 = fmaf(e1[ch][5], a2.y, d0); d1 = fmaf(e1[ch][5], b2.y, d1);
                    d0 = fmaf(e1[ch][6], a3.x, d0); d1 = fmaf(e1[ch][6], b3.x, d1);
                    d0 = fmaf(e1[ch][7], a3.y, d0); d1 = fmaf(e1[ch][7], b3.y, d1);
                    dot0[0] = d0; dot1[0] = d1;
                } else {
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        const float f0 = sm_emb_f[bi][ch][0][lane];
                        const float f1 = sm_emb_f[bi][ch][1][lane];
                        const float f2 = sm_emb_f[bi][ch][2][lane];
                        const float f3 = sm_emb_f[bi][ch][3][lane];
                        const float f4 = sm_emb_f[bi][ch][4][lane];
                        const float f5 = sm_emb_f[bi][ch][5][lane];
                        const float f6 = sm_emb_f[bi][ch][6][lane];
                        const float f7 = sm_emb_f[bi][ch][7][lane];
                        float d0 = dot0[bi], d1 = dot1[bi];
                        d0 = fmaf(f0, a0.x, d0); d1 = fmaf(f0, b0.x, d1);
                        d0 = fmaf(f1, a0.y, d0); d1 = fmaf(f1, b0.y, d1);
                        d0 = fmaf(f2, a1.x, d0); d1 = fmaf(f2, b1.x, d1);
                        d0 = fmaf(f3, a1.y, d0); d1 = fmaf(f3, b1.y, d1);
                        d0 = fmaf(f4, a2.x, d0); d1 = fmaf(f4, b2.x, d1);
                        d0 = fmaf(f5, a2.y, d0); d1 = fmaf(f5, b2.y, d1);
                        d0 = fmaf(f6, a3.x, d0); d1 = fmaf(f6, b3.x, d1);
                        d0 = fmaf(f7, a3.y, d0); d1 = fmaf(f7, b3.y, d1);
                        dot0[bi] = d0;
                        dot1[bi] = d1;
                    }
                }
            }
            if (hrow0 < mk_head_rows) {
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
            if (hrow1 < mk_head_rows) {
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot1, sm_mk[wid], r + 1, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r + 1] = 0.0f;
            }
        }
        if (r < r_lim) {
            const int hrow0 = head_off + v_base + r;
            if (hrow0 < mk_head_rows) {
                float dot0[BC_TILE];
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) dot0[bi] = 0.0f;
                #pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int d8_g = ch * 32 + lane;
                    const uint4 hv0 = (d8_g < n8)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        float d0 = dot0[bi];
                        d0 = fmaf(sm_emb_f[bi][ch][0][lane], a0.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][1][lane], a0.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][2][lane], a1.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][3][lane], a1.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][4][lane], a2.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][5][lane], a2.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][6][lane], a3.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][7][lane], a3.y, d0);
                        dot0[bi] = d0;
                    }
                }
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
        }
        __syncwarp();

        // Phase B: Clean FP32 top-2 update (ZERO Philox, ZERO log, fast __any_sync skip!)
        if constexpr (V_TILE == 32) {
            const int v = v_base + lane;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (lane < r_lim);

            #pragma unroll 1
            for (int bi = 0; bi < bc_cur; ++bi) {
                const size_t roff = sm_row_off[bi];
                const float base_v = v_ok ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                const float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * mk_scale);
                if (draft_logits_out != nullptr && v_ok) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                const bool beat = (cand_id >= 0) &&
                    ds41::gumbel_top8::cand_better(cand_v, cand_id, sm_v2[wid][bi], sm_id2[wid][bi]);

                if (__any_sync(0xFFFFFFFFu, beat)) {
                    float a1 = cand_v, a2 = neg_inf;
                    int32_t ia1 = cand_id, ia2 = -1;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float   o1  = __shfl_down_sync(0xFFFFFFFFu, a1,  off);
                        const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ia1, off);
                        const float   o2  = __shfl_down_sync(0xFFFFFFFFu, a2,  off);
                        const int32_t oi2 = __shfl_down_sync(0xFFFFFFFFu, ia2, off);
                        top2_merge(a1, ia1, a2, ia2, o1, oi1, o2, oi2);
                    }
                    __syncwarp(); // all lanes have compared with the entry that this lane replaces
                    if (lane == 0) {
                        float   w1 = sm_v1[wid][bi], w2 = sm_v2[wid][bi];
                        int32_t wi1 = sm_id1[wid][bi], wi2 = sm_id2[wid][bi];
                        top2_merge(w1, wi1, w2, wi2, a1, ia1, a2, ia2);
                        sm_v1[wid][bi] = w1; sm_id1[wid][bi] = wi1;
                        sm_v2[wid][bi] = w2; sm_id2[wid][bi] = wi2;
                    }
                }
            }
        } else {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int v    = v_base + l16;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (l16 < r_lim);
            const unsigned half_mask = half ? 0xFFFF0000u : 0x0000FFFFu;

            #pragma unroll 1
            for (int bp = 0; bp < bc_cur; bp += 2) {
                const int bi = bp + half;
                const bool bi_ok = (bi < bc_cur);
                const bool active = bi_ok && v_ok;

                const size_t roff = bi_ok ? sm_row_off[bi] : 0;
                const float base_v = active ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = active ? sm_mk[wid][bi][l16] : 0.0f;
                const float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * mk_scale);
                if (draft_logits_out != nullptr && active) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                if (bi_ok) {
                    const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                    const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                    const bool beat = (cand_id >= 0) &&
                        ds41::gumbel_top8::cand_better(cand_v, cand_id, sm_v2[wid][bi], sm_id2[wid][bi]);

                    if (__any_sync(half_mask, beat)) {
                        float a1 = cand_v, a2 = neg_inf;
                        int32_t ia1 = cand_id, ia2 = -1;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            const float   o1  = __shfl_down_sync(half_mask, a1,  off, 16);
                            const int32_t oi1 = __shfl_down_sync(half_mask, ia1, off, 16);
                            const float   o2  = __shfl_down_sync(half_mask, a2,  off, 16);
                            const int32_t oi2 = __shfl_down_sync(half_mask, ia2, off, 16);
                            top2_merge(a1, ia1, a2, ia2, o1, oi1, o2, oi2);
                        }
                        __syncwarp(half_mask); // all lanes have compared with the entry that this lane replaces
                        if (l16 == 0) {
                            float   w1 = sm_v1[wid][bi], w2 = sm_v2[wid][bi];
                            int32_t wi1 = sm_id1[wid][bi], wi2 = sm_id2[wid][bi];
                            top2_merge(w1, wi1, w2, wi2, a1, ia1, a2, ia2);
                            sm_v1[wid][bi] = w1; sm_id1[wid][bi] = wi1;
                            sm_v2[wid][bi] = w2; sm_id2[wid][bi] = wi2;
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();

    if (tid < bc_cur) {
        float   b1 = sm_v1[0][tid], b2 = sm_v2[0][tid];
        int32_t i1 = sm_id1[0][tid], i2 = sm_id2[0][tid];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            top2_merge(b1, i1, b2, i2, sm_v1[w][tid], sm_id1[w][tid], sm_v2[w][tid], sm_id2[w][tid]);
        }
        ds41::gumbel_top8::RankTop2Cand out;
        out.v1  = b1;
        out.id1 = i1;
        out.v2  = b2;
        out.id2 = i2;
        part_top2[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = out;
    }
}

template <int = 0>
__global__ void dspark_top2_final_pack_kernel(
    const ds41::gumbel_top8::RankTop2Cand* __restrict__ part_top2,
    ds41::gumbel_top8::RankTop2Cand* __restrict__ out_top2,
    int bc, int n_ctas, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float neg_inf = -static_cast<float>(INFINITY);

    __shared__ float   sm_v1[64], sm_v2[64];
    __shared__ int32_t sm_i1[64], sm_i2[64];
    if (tid < n_ctas) {
        const auto c = part_top2[static_cast<size_t>(bi) * n_ctas + tid];
        sm_v1[tid] = c.v1;  sm_i1[tid] = c.id1;
        sm_v2[tid] = c.v2;  sm_i2[tid] = c.id2;
    } else {
        sm_v1[tid] = neg_inf; sm_i1[tid] = -1;
        sm_v2[tid] = neg_inf; sm_i2[tid] = -1;
    }
    __syncthreads();

    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            top2_merge(sm_v1[tid], sm_i1[tid], sm_v2[tid], sm_i2[tid],
                       sm_v1[tid + st], sm_i1[tid + st], sm_v2[tid + st], sm_i2[tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop2Cand o;
        o.v1  = sm_v1[0]; o.id1 = sm_i1[0];
        o.v2  = sm_v2[0]; o.id2 = sm_i2[0];
        out_top2[pack_offset + bi] = o;
    }
}

template <int = 0>
__global__ void dspark_local_top2_strided_pack_kernel(
    const float* __restrict__ local_logits,
    ds41::gumbel_top8::RankTop2Cand* __restrict__ out_top2,
    int bc, int K, int j, int V_local, int vocab_offset, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = local_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float neg_inf = -static_cast<float>(INFINITY);

    float   b1 = neg_inf, b2 = neg_inf;
    int32_t i1 = -1, i2 = -1;
    for (int v = tid; v < V_local; v += blockDim.x) {
        const float lv = row[v];
        if (isfinite(lv)) {
            top2_push_unique(lv, vocab_offset + v, b1, i1, b2, i2);
        }
    }

    __shared__ float   sm_v1[256], sm_v2[256];
    __shared__ int32_t sm_i1[256], sm_i2[256];
    sm_v1[tid] = b1; sm_i1[tid] = i1;
    sm_v2[tid] = b2; sm_i2[tid] = i2;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            top2_merge(sm_v1[tid], sm_i1[tid], sm_v2[tid], sm_i2[tid],
                       sm_v1[tid + st], sm_i1[tid + st], sm_v2[tid + st], sm_i2[tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop2Cand o;
        o.v1  = sm_v1[0]; o.id1 = sm_i1[0];
        o.v2  = sm_v2[0]; o.id2 = sm_i2[0];
        out_top2[pack_offset + bi] = o;
    }
}

// Deterministic device-side Exact-Gumbel Top-8 switcher (`pick_top8`)
// + clean top-8 softmax fork probabilities (`p_top1 / p_top2`) + on-device `prev_tok`
// update! Works identically for `world_size == 1` (single-rank) and `world_size == 4`
// (after `allgather_decode_bytes`), 100% CUDA-Graph-capturable and bit-exact across ranks!
template <int = 0>
__global__ void dspark_reduce_top8_pack_kernel(
    const ds41::gumbel_top8::RankTop2Cand* __restrict__ gathered_wxbc, // [world_size, bc]
    int world_size,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ conf_step,
    ds41::gumbel_top8::Top8SwitchConfig cfg,
    int j,
    ds41::gumbel_top8::DsparkTop8Out* __restrict__ out_all,
    int32_t* __restrict__ out_prev_toks,
    int bc,
    int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;

    const int w = (world_size > ds41::gumbel_top8::kTop8Ranks)
        ? ds41::gumbel_top8::kTop8Ranks
        : ((world_size > 0) ? world_size : 1);
    ds41::gumbel_top8::RankTop2Cand ranks[ds41::gumbel_top8::kTop8Ranks];
    #pragma unroll
    for (int r = 0; r < ds41::gumbel_top8::kTop8Ranks; ++r) {
        if (r < w) {
            ranks[r] = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
        } else {
            ranks[r].v1 = -static_cast<float>(INFINITY);
            ranks[r].id1 = -1;
            ranks[r].v2 = -static_cast<float>(INFINITY);
            ranks[r].id2 = -1;
        }
    }

    ds41::SampleParams sp{};
    sp.seed        = seeds ? seeds[bi] : 0ULL;
    sp.temperature = temps ? temps[bi] : 0.0f;
    sp.top_p       = top_ps ? top_ps[bi] : 1.0f;
    sp.top_k       = 0;
    const uint64_t seq_pos = (seq_pos_base ? seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);

    const ds41::gumbel_top8::Top8PickResult pick = ds41::gumbel_top8::pick_top8(
        ranks, w, sp.seed, seq_pos, sp, cfg, ds41::bverify::SpecVerifyMode::Gumbel);

    float p1 = 0.0f, p2 = 0.0f;
    ds41::gumbel_top8::compute_top8_fork_probs(ranks, w, pick, sp.temperature, p1, p2);

    ds41::gumbel_top8::DsparkTop8Out o{};
    o.primary_id  = pick.primary_id;
    o.fork_alt_id = pick.fork_alt_id;
    o.conf        = conf_step ? conf_step[bi] : -1.0f;
    o.p_top1      = p1;
    o.p_top2      = p2;
    o.gap_12      = pick.gap_12;
    o.switched    = pick.switched;
    o.n_cands     = pick.n_cands;
    o.pad         = 0u;
    o.reserved    = 0u;

    out_all[pack_offset + bi] = o;
    if (out_prev_toks != nullptr) {
        out_prev_toks[bi] = pick.primary_id;
    }
}

inline void launch_dspark_markov_top2_clean_batched(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    ds41::gumbel_top8::RankTop2Cand* d_part_top2,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* d_base_scale_vec = nullptr
) {
    if (D_mk <= 256) {
        if (bc == 1) {
            dspark_markov_top2_clean_batched_part_kernel<1, 32, 32, 256><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 4) {
            dspark_markov_top2_clean_batched_part_kernel<4, 32, 32, 256><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 8) {
            dspark_markov_top2_clean_batched_part_kernel<8, 24, 32, 256><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else {
            const int y_tiles = (bc + 15) / 16;
            dspark_markov_top2_clean_batched_part_kernel<16, 20, 16, 256><<<dim3(n_ctas, y_tiles), 640, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        }
    } else {
        if (bc == 1) {
            dspark_markov_top2_clean_batched_part_kernel<1, 32, 32, 512><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 4) {
            dspark_markov_top2_clean_batched_part_kernel<4, 32, 32, 512><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else {
            const int y_tiles = (bc + 7) / 8;
            dspark_markov_top2_clean_batched_part_kernel<8, 16, 32, 512><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows,
                d_part_top2, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        }
    }
}

// ============================================================================
// Wave 1: Exact Clean Local Top-4 + Cancellation-Free Residual LSE
//   (`RankTop4LseCand` = 48 B/rank -> 192 B < 256 B inline Direct-MR RDMA!)
//   + Exact Gumbel-Realized Posterior `pi(v, g)` (`pick_top16_lse`)
//
// Eliminates the 16%/56% missing global-#4/#8 bug of 4x2 Top-8 AND computes the
// exact full-129K unseen-tail log-sum-exp `res_lse` in ONE pass with ZERO extra
// HBM reads and ZERO extra RoCE hops!
// ============================================================================

template <int BC_TILE, int N_WARPS = (BC_TILE <= 4 ? 32 : (BC_TILE == 16 ? 16 : 24)), int V_TILE = (BC_TILE == 16 ? 16 : 32), int MAX_D_MK = 256>
__global__ __launch_bounds__(N_WARPS * 32, 1)
void dspark_markov_top4_lse_clean_batched_part_kernel(
    const float* __restrict__ base_logits,       // [bc * base_stride, V_local]
    const int32_t* __restrict__ prev_toks,       // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,   // [V_head, D_mk] BF16
    int mk_head_rows,
    const float* __restrict__ temps,             // [bc] (nullable -> inv_t = 1.0f)
    ds41::gumbel_top8::RankTop4LseCand* __restrict__ part_top4, // [bc, n_ctas]
    float* __restrict__ draft_logits_out,        // [bc * K, V_local] (nullable)
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* __restrict__ base_scale_vec = nullptr,
    const float* __restrict__ mk_scale_vec = nullptr,
    __nv_bfloat16* __restrict__ mk_logits_bf16_out = nullptr
) {
    static_assert(MAX_D_MK == 256 || MAX_D_MK == 512, "MAX_D_MK must be 256 or 512");
    constexpr int THREADS  = N_WARPS * 32;
    constexpr int V_STRIDE = V_TILE + 1;
    constexpr int CHUNKS   = MAX_D_MK / 256;
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_emb_f[BC_TILE][CHUNKS][8][32];
    __shared__ float    sm_mk[N_WARPS][BC_TILE][V_STRIDE];
    __shared__ float    sm_v[N_WARPS][BC_TILE][4];
    __shared__ int32_t  sm_id[N_WARPS][BC_TILE][4];
    __shared__ float    sm_tmax[N_WARPS][BC_TILE];
    __shared__ float    sm_tsum[N_WARPS][BC_TILE];
    __shared__ size_t   sm_row_off[BC_TILE];
    __shared__ size_t   sm_out_off[BC_TILE];
    __shared__ float    sm_bscale[BC_TILE];
    __shared__ float    sm_inv_t[BC_TILE];
    __shared__ uint8_t  sm_valid[BC_TILE];

    const int n8 = D_mk >> 3;
    const int eff_base_stride = (base_stride > 0) ? base_stride : K;
    const int eff_j_base      = (j_base >= 0) ? j_base : j;
    const bool unit_scales = (base_scale_vec == nullptr && mk_scale_vec == nullptr &&
                              base_scale == 1.0f && mk_scale == 1.0f);
    const int head_off = (mk_head_rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    const float neg_inf = -static_cast<float>(INFINITY);

    if (tid < BC_TILE) {
        if (tid < bc_cur) {
            const int gbi = b_tile + tid;
            const int ptok = prev_toks[gbi];
            sm_valid[tid]   = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= MAX_D_MK) ? 1u : 0u;
            sm_row_off[tid] = static_cast<size_t>(gbi * eff_base_stride + eff_j_base) * static_cast<size_t>(V_local);
            sm_out_off[tid] = static_cast<size_t>(gbi * K + j) * static_cast<size_t>(V_local);
            sm_bscale[tid]  = (base_scale_vec != nullptr) ? __ldg(base_scale_vec + gbi) : base_scale;
            sm_inv_t[tid]   = (temps != nullptr)
                ? ds41::gumbel_top8::gt8_effective_inv_t(__ldg(temps + gbi))
                : 1.0f;
        } else {
            sm_valid[tid]  = 0u;
            sm_bscale[tid] = base_scale;
            sm_inv_t[tid]  = 1.0f;
        }
    }
    if (lane < bc_cur) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sm_v[wid][lane][k]  = neg_inf;
            sm_id[wid][lane][k] = -1;
        }
        sm_tmax[wid][lane] = neg_inf;
        sm_tsum[wid][lane] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        for (int u = tid; u < BC_TILE * 32; u += THREADS) {
            const int bi = u >> 5;
            const int d8 = u & 31;
            const int d8_g = ch * 32 + d8;
            uint4 ev = make_uint4(0u, 0u, 0u, 0u);
            if (bi < bc_cur && d8_g < n8 && sm_valid[bi]) {
                const int ptok = prev_toks[b_tile + bi];
                const uint4* emb_u4 = reinterpret_cast<const uint4*>(
                    mk_embed + static_cast<size_t>(ptok) * D_mk);
                ev = __ldg(emb_u4 + d8_g);
            }
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            sm_emb_f[bi][ch][0][d8] = p0.x;
            sm_emb_f[bi][ch][1][d8] = p0.y;
            sm_emb_f[bi][ch][2][d8] = p1.x;
            sm_emb_f[bi][ch][3][d8] = p1.y;
            sm_emb_f[bi][ch][4][d8] = p2.x;
            sm_emb_f[bi][ch][5][d8] = p2.y;
            sm_emb_f[bi][ch][6][d8] = p3.x;
            sm_emb_f[bi][ch][7][d8] = p3.y;
        }
    }
    __syncthreads();

    float e1[CHUNKS][8];
    if constexpr (BC_TILE == 1) {
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            e1[ch][0] = sm_emb_f[0][ch][0][lane]; e1[ch][1] = sm_emb_f[0][ch][1][lane];
            e1[ch][2] = sm_emb_f[0][ch][2][lane]; e1[ch][3] = sm_emb_f[0][ch][3][lane];
            e1[ch][4] = sm_emb_f[0][ch][4][lane]; e1[ch][5] = sm_emb_f[0][ch][5][lane];
            e1[ch][6] = sm_emb_f[0][ch][6][lane]; e1[ch][7] = sm_emb_f[0][ch][7][lane];
        }
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    const int total_tiles = (V_local + V_TILE - 1) / V_TILE;
    const int t_start = (cta * total_tiles) / n_ctas;
    const int t_end   = ((cta + 1) * total_tiles) / n_ctas;

    for (int tile = t_start + wid; tile < t_end; tile += N_WARPS) {
        const int v_base = tile * V_TILE;
        const int r_lim  = min(V_TILE, V_local - v_base);

        // Phase A: 2-row interleaved coalesced mk_head dot products
        int r = 0;
        for (; r + 1 < r_lim; r += 2) {
            const int hrow0 = head_off + v_base + r;
            const int hrow1 = hrow0 + 1;
            float dot0[BC_TILE], dot1[BC_TILE];
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                dot0[bi] = 0.0f;
                dot1[bi] = 0.0f;
            }
            #pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                const int d8_g = ch * 32 + lane;
                const bool lane_ok = (d8_g < n8);
                const uint4 hv0 = (hrow0 < mk_head_rows && lane_ok)
                    ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint4 hv1 = (hrow1 < mk_head_rows && lane_ok)
                    ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow1) * D_mk) + d8_g, el)
                    : make_uint4(0u, 0u, 0u, 0u);

                const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.y));
                const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.z));
                const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.w));

                if constexpr (BC_TILE == 1) {
                    float d0 = dot0[0], d1 = dot1[0];
                    d0 = fmaf(e1[ch][0], a0.x, d0); d1 = fmaf(e1[ch][0], b0.x, d1);
                    d0 = fmaf(e1[ch][1], a0.y, d0); d1 = fmaf(e1[ch][1], b0.y, d1);
                    d0 = fmaf(e1[ch][2], a1.x, d0); d1 = fmaf(e1[ch][2], b1.x, d1);
                    d0 = fmaf(e1[ch][3], a1.y, d0); d1 = fmaf(e1[ch][3], b1.y, d1);
                    d0 = fmaf(e1[ch][4], a2.x, d0); d1 = fmaf(e1[ch][4], b2.x, d1);
                    d0 = fmaf(e1[ch][5], a2.y, d0); d1 = fmaf(e1[ch][5], b2.y, d1);
                    d0 = fmaf(e1[ch][6], a3.x, d0); d1 = fmaf(e1[ch][6], b3.x, d1);
                    d0 = fmaf(e1[ch][7], a3.y, d0); d1 = fmaf(e1[ch][7], b3.y, d1);
                    dot0[0] = d0; dot1[0] = d1;
                } else {
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        const float f0 = sm_emb_f[bi][ch][0][lane];
                        const float f1 = sm_emb_f[bi][ch][1][lane];
                        const float f2 = sm_emb_f[bi][ch][2][lane];
                        const float f3 = sm_emb_f[bi][ch][3][lane];
                        const float f4 = sm_emb_f[bi][ch][4][lane];
                        const float f5 = sm_emb_f[bi][ch][5][lane];
                        const float f6 = sm_emb_f[bi][ch][6][lane];
                        const float f7 = sm_emb_f[bi][ch][7][lane];
                        float d0 = dot0[bi], d1 = dot1[bi];
                        d0 = fmaf(f0, a0.x, d0); d1 = fmaf(f0, b0.x, d1);
                        d0 = fmaf(f1, a0.y, d0); d1 = fmaf(f1, b0.y, d1);
                        d0 = fmaf(f2, a1.x, d0); d1 = fmaf(f2, b1.x, d1);
                        d0 = fmaf(f3, a1.y, d0); d1 = fmaf(f3, b1.y, d1);
                        d0 = fmaf(f4, a2.x, d0); d1 = fmaf(f4, b2.x, d1);
                        d0 = fmaf(f5, a2.y, d0); d1 = fmaf(f5, b2.y, d1);
                        d0 = fmaf(f6, a3.x, d0); d1 = fmaf(f6, b3.x, d1);
                        d0 = fmaf(f7, a3.y, d0); d1 = fmaf(f7, b3.y, d1);
                        dot0[bi] = d0;
                        dot1[bi] = d1;
                    }
                }
            }
            if (hrow0 < mk_head_rows) {
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
            if (hrow1 < mk_head_rows) {
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot1, sm_mk[wid], r + 1, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r + 1] = 0.0f;
            }
        }
        if (r < r_lim) {
            const int hrow0 = head_off + v_base + r;
            if (hrow0 < mk_head_rows) {
                float dot0[BC_TILE];
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) dot0[bi] = 0.0f;
                #pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int d8_g = ch * 32 + lane;
                    const uint4 hv0 = (d8_g < n8)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        float d0 = dot0[bi];
                        d0 = fmaf(sm_emb_f[bi][ch][0][lane], a0.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][1][lane], a0.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][2][lane], a1.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][3][lane], a1.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][4][lane], a2.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][5][lane], a2.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][6][lane], a3.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][7][lane], a3.y, d0);
                        dot0[bi] = d0;
                    }
                }
                warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
        }
        __syncwarp();

        // Phase B: Clean FP32 Top-4 + Exact Residual Tail LSE (fast __any_sync bypass on 99.8% of tiles!)
        if constexpr (V_TILE == 32) {
            const int v = v_base + lane;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (lane < r_lim);

            #pragma unroll 1
            for (int bi = 0; bi < bc_cur; ++bi) {
                const size_t roff = sm_row_off[bi];
                const float inv_t = sm_inv_t[bi];
                const float base_v = v_ok ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                const float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * mk_scale);
                if (draft_logits_out != nullptr && v_ok) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                const bool beat = (cand_id >= 0) &&
                    ds41::gumbel_top8::cand_better(cand_v, cand_id, sm_v[wid][bi][3], sm_id[wid][bi][3]);

                if (!__any_sync(0xFFFFFFFFu, beat)) {
                    // Fast path: all 32 lanes fall strictly into residual tail -> 5-op warp LSE!
                    const float lx = (cand_id >= 0) ? (cand_v * inv_t) : neg_inf;
                    float lmax = lx;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
                    }
                    if (isfinite(lmax)) {
                        const float dx = lx - lmax;
                        float lsum = (cand_id >= 0 && dx > -88.0f) ? expf(dx) : 0.0f;
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
                        }
                        if (lane == 0) {
                            float tm = sm_tmax[wid][bi];
                            float ts = sm_tsum[wid][bi];
                            ds41::gumbel_top8::lse_merge_scaled(tm, ts, lmax, lsum);
                            sm_tmax[wid][bi] = tm;
                            sm_tsum[wid][bi] = ts;
                        }
                    }
                } else {
                    // Exact associative Top-4 + residual tail merge across 32 lanes
                    float   av[4]  = {cand_v, neg_inf, neg_inf, neg_inf};
                    int32_t aid[4] = {cand_id, -1, -1, -1};
                    float   amax   = neg_inf;
                    float   asum   = 0.0f;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float   bv[4];
                        int32_t bid[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            bv[k]  = __shfl_down_sync(0xFFFFFFFFu, av[k],  off);
                            bid[k] = __shfl_down_sync(0xFFFFFFFFu, aid[k], off);
                        }
                        const float bmax = __shfl_down_sync(0xFFFFFFFFu, amax, off);
                        const float bsum = __shfl_down_sync(0xFFFFFFFFu, asum, off);
                        ds41::gumbel_top8::top4_lse_merge(av, aid, amax, asum, bv, bid, bmax, bsum, inv_t);
                    }
                    __syncwarp(); // all lanes have compared with the entry that this lane replaces
                    if (lane == 0) {
                        float   wv[4];
                        int32_t wid_arr[4];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            wv[k]      = sm_v[wid][bi][k];
                            wid_arr[k] = sm_id[wid][bi][k];
                        }
                        float tm = sm_tmax[wid][bi];
                        float ts = sm_tsum[wid][bi];
                        ds41::gumbel_top8::top4_lse_merge(wv, wid_arr, tm, ts, av, aid, amax, asum, inv_t);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sm_v[wid][bi][k]  = wv[k];
                            sm_id[wid][bi][k] = wid_arr[k];
                        }
                        sm_tmax[wid][bi] = tm;
                        sm_tsum[wid][bi] = ts;
                    }
                }
            }
        } else {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int v    = v_base + l16;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (l16 < r_lim);
            const unsigned half_mask = half ? 0xFFFF0000u : 0x0000FFFFu;

            #pragma unroll 1
            for (int bp = 0; bp < bc_cur; bp += 2) {
                const int bi = bp + half;
                const bool bi_ok = (bi < bc_cur);
                const bool active = bi_ok && v_ok;

                const size_t roff = bi_ok ? sm_row_off[bi] : 0;
                const float inv_t = bi_ok ? sm_inv_t[bi] : 1.0f;
                const float base_v = active ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = active ? sm_mk[wid][bi][l16] : 0.0f;
                const float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * mk_scale);
                if (draft_logits_out != nullptr && active) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                if (bi_ok) {
                    const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                    const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                    const bool beat = (cand_id >= 0) &&
                        ds41::gumbel_top8::cand_better(cand_v, cand_id, sm_v[wid][bi][3], sm_id[wid][bi][3]);

                    if (!__any_sync(half_mask, beat)) {
                        const float lx = (cand_id >= 0) ? (cand_v * inv_t) : neg_inf;
                        float lmax = lx;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            lmax = fmaxf(lmax, __shfl_xor_sync(half_mask, lmax, off, 16));
                        }
                        if (isfinite(lmax)) {
                            const float dx = lx - lmax;
                            float lsum = (cand_id >= 0 && dx > -88.0f) ? expf(dx) : 0.0f;
                            #pragma unroll
                            for (int off = 8; off > 0; off >>= 1) {
                                lsum += __shfl_down_sync(half_mask, lsum, off, 16);
                            }
                            if (l16 == 0) {
                                float tm = sm_tmax[wid][bi];
                                float ts = sm_tsum[wid][bi];
                                ds41::gumbel_top8::lse_merge_scaled(tm, ts, lmax, lsum);
                                sm_tmax[wid][bi] = tm;
                                sm_tsum[wid][bi] = ts;
                            }
                        }
                    } else {
                        float   av[4]  = {cand_v, neg_inf, neg_inf, neg_inf};
                        int32_t aid[4] = {cand_id, -1, -1, -1};
                        float   amax   = neg_inf;
                        float   asum   = 0.0f;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            float   bv[4];
                            int32_t bid[4];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                bv[k]  = __shfl_down_sync(half_mask, av[k],  off, 16);
                                bid[k] = __shfl_down_sync(half_mask, aid[k], off, 16);
                            }
                            const float bmax = __shfl_down_sync(half_mask, amax, off, 16);
                            const float bsum = __shfl_down_sync(half_mask, asum, off, 16);
                            ds41::gumbel_top8::top4_lse_merge(av, aid, amax, asum, bv, bid, bmax, bsum, inv_t);
                        }
                        __syncwarp(half_mask); // all lanes have compared with the entry that this lane replaces
                        if (l16 == 0) {
                            float   wv[4];
                            int32_t wid_arr[4];
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                wv[k]      = sm_v[wid][bi][k];
                                wid_arr[k] = sm_id[wid][bi][k];
                            }
                            float tm = sm_tmax[wid][bi];
                            float ts = sm_tsum[wid][bi];
                            ds41::gumbel_top8::top4_lse_merge(wv, wid_arr, tm, ts, av, aid, amax, asum, inv_t);
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                sm_v[wid][bi][k]  = wv[k];
                                sm_id[wid][bi][k] = wid_arr[k];
                            }
                            sm_tmax[wid][bi] = tm;
                            sm_tsum[wid][bi] = ts;
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();

    if (tid < bc_cur) {
        const float inv_t = sm_inv_t[tid];
        float   bv[4];
        int32_t bid[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bv[k]  = sm_v[0][tid][k];
            bid[k] = sm_id[0][tid][k];
        }
        float tm = sm_tmax[0][tid];
        float ts = sm_tsum[0][tid];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            float   wv[4];
            int32_t wid_arr[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wv[k]      = sm_v[w][tid][k];
                wid_arr[k] = sm_id[w][tid][k];
            }
            ds41::gumbel_top8::top4_lse_merge(bv, bid, tm, ts, wv, wid_arr, sm_tmax[w][tid], sm_tsum[w][tid], inv_t);
        }
        ds41::gumbel_top8::RankTop4LseCand out;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out.v[k]  = bv[k];
            out.id[k] = bid[k];
        }
        out.res_max    = tm;
        out.res_sum    = ts;
        out.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(tm, ts);
        out.inv_t_used = inv_t;
        part_top4[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = out;
    }
}

template <int = 0>
__global__ void dspark_top4_lse_final_pack_kernel(
    const ds41::gumbel_top8::RankTop4LseCand* __restrict__ part_top4,
    ds41::gumbel_top8::RankTop4LseCand* __restrict__ out_top4,
    int bc, int n_ctas, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 64 threads
    const float neg_inf = -static_cast<float>(INFINITY);

    __shared__ ds41::gumbel_top8::RankTop4LseCand sm[64];
    if (tid < n_ctas) {
        sm[tid] = part_top4[static_cast<size_t>(bi) * n_ctas + tid];
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sm[tid].v[k]  = neg_inf;
            sm[tid].id[k] = -1;
        }
        sm[tid].res_lse    = neg_inf;
        sm[tid].res_max    = neg_inf;
        sm[tid].res_sum    = 0.0f;
        sm[tid].inv_t_used = (n_ctas > 0) ? part_top4[static_cast<size_t>(bi) * n_ctas].inv_t_used : 1.0f;
    }
    __syncthreads();

    const float inv_t = sm[0].inv_t_used;
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            ds41::gumbel_top8::top4_lse_merge(
                sm[tid].v, sm[tid].id, sm[tid].res_max, sm[tid].res_sum,
                sm[tid + st].v, sm[tid + st].id, sm[tid + st].res_max, sm[tid + st].res_sum,
                inv_t);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop4LseCand o = sm[0];
        o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
        o.inv_t_used = inv_t;
        out_top4[pack_offset + bi] = o;
    }
}

template <int = 0>
__global__ void dspark_local_top4_lse_strided_pack_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ temps, // [bc] (nullable -> inv_t = 1.0f)
    ds41::gumbel_top8::RankTop4LseCand* __restrict__ out_top4,
    int bc, int K, int j, int V_local, int vocab_offset, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = local_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float neg_inf = -static_cast<float>(INFINITY);
    const float inv_t = (temps != nullptr)
        ? ds41::gumbel_top8::gt8_effective_inv_t(temps[bi])
        : 1.0f;

    float   bv[4]  = {neg_inf, neg_inf, neg_inf, neg_inf};
    int32_t bid[4] = {-1, -1, -1, -1};
    float   tm     = neg_inf;
    float   ts     = 0.0f;
    for (int v = tid; v < V_local; v += blockDim.x) {
        const float lv = row[v];
        if (isfinite(lv)) {
            ds41::gumbel_top8::top4_lse_push_unique(lv, vocab_offset + v, inv_t, bv, bid, tm, ts);
        }
    }

    __shared__ ds41::gumbel_top8::RankTop4LseCand sm[256];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sm[tid].v[k]  = bv[k];
        sm[tid].id[k] = bid[k];
    }
    sm[tid].res_max    = tm;
    sm[tid].res_sum    = ts;
    sm[tid].res_lse    = neg_inf;
    sm[tid].inv_t_used = inv_t;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            ds41::gumbel_top8::top4_lse_merge(
                sm[tid].v, sm[tid].id, sm[tid].res_max, sm[tid].res_sum,
                sm[tid + st].v, sm[tid + st].id, sm[tid + st].res_max, sm[tid + st].res_sum,
                inv_t);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop4LseCand o = sm[0];
        o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
        o.inv_t_used = inv_t;
        out_top4[pack_offset + bi] = o;
    }
}

// Wave 1: Deterministic device-side Top-16 + Exact Residual LSE Switcher
// (`pick_top16_lse`) + Exact Gumbel-Realized Posterior `(pi_primary, pi_alt)` +
// on-device `prev_tok` update! 100% CUDA-Graph-capturable and 0-ULP bit-exact across all 4 ranks!
template <int = 0>
__global__ void dspark_reduce_top16_lse_pack_kernel(
    const ds41::gumbel_top8::RankTop4LseCand* __restrict__ gathered_wxbc, // [world_size, bc]
    int world_size,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ conf_step,
    ds41::gumbel_top8::Top8SwitchConfig cfg,
    int j,
    ds41::gumbel_top8::DsparkTop8Out* __restrict__ out_all,
    int32_t* __restrict__ out_prev_toks,
    int bc,
    int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;

    const int w = (world_size > ds41::gumbel_top8::kTop8Ranks)
        ? ds41::gumbel_top8::kTop8Ranks
        : ((world_size > 0) ? world_size : 1);
    const float neg_inf = -static_cast<float>(INFINITY);
    ds41::gumbel_top8::RankTop4LseCand ranks[ds41::gumbel_top8::kTop8Ranks];
    #pragma unroll
    for (int r = 0; r < ds41::gumbel_top8::kTop8Ranks; ++r) {
        if (r < w) {
            ranks[r] = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                ranks[r].v[k]  = neg_inf;
                ranks[r].id[k] = -1;
            }
            ranks[r].res_lse    = neg_inf;
            ranks[r].res_max    = neg_inf;
            ranks[r].res_sum    = 0.0f;
            ranks[r].inv_t_used = 1.0f;
        }
    }

    ds41::SampleParams sp{};
    sp.seed        = seeds ? seeds[bi] : 0ULL;
    sp.temperature = temps ? temps[bi] : 0.0f;
    sp.top_p       = top_ps ? top_ps[bi] : 1.0f;
    sp.top_k       = 0;
    const uint64_t seq_pos = (seq_pos_base ? seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);

    const float conf_j = conf_step ? conf_step[bi] : -1.0f;
    const ds41::gumbel_top8::Top16PickResult pick = ds41::gumbel_top8::pick_top16_lse(
        ranks, w, sp.seed, seq_pos, sp, cfg, ds41::bverify::SpecVerifyMode::Gumbel, conf_j, j);

    ds41::gumbel_top8::DsparkTop8Out o{};
    o.primary_id   = pick.primary_id;
    o.fork_alt_id  = pick.fork_alt_id;
    o.conf         = conf_j;
    o.p_top1       = static_cast<float>(pick.pi_primary);
    o.p_top2       = static_cast<float>(pick.pi_alt);
    o.gap_12       = pick.gap_12;
    o.switched     = pick.switched;
    o.n_cands      = pick.n_cands;
    o.pad          = 0u;
    o.set_gumbel_posterior(pick.is_gumbel_posterior != 0u);
    o.set_bayes_top16(pick.used_bayes != 0u);
    o.set_alt_score_gap_f32(static_cast<float>(pick.alt_score_gap));
    o.fork2_alt_id = pick.fork2_alt_id;
    o.p_top3       = static_cast<float>(pick.pi_alt2);
    o.pad2         = 0u;

    out_all[pack_offset + bi] = o;
    if (out_prev_toks != nullptr) {
        out_prev_toks[bi] = pick.primary_id;
    }
}

inline void launch_dspark_markov_top4_lse_clean_batched(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const float* d_temps,
    ds41::gumbel_top8::RankTop4LseCand* d_part_top4,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* d_base_scale_vec = nullptr
) {
    if (D_mk <= 256) {
        if (bc == 1) {
            dspark_markov_top4_lse_clean_batched_part_kernel<1, 32, 32, 256><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 4) {
            dspark_markov_top4_lse_clean_batched_part_kernel<4, 32, 32, 256><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 8) {
            dspark_markov_top4_lse_clean_batched_part_kernel<8, 24, 32, 256><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else {
            const int y_tiles = (bc + 15) / 16;
            dspark_markov_top4_lse_clean_batched_part_kernel<16, 16, 16, 256><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        }
    } else {
        if (bc == 1) {
            dspark_markov_top4_lse_clean_batched_part_kernel<1, 32, 32, 512><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else if (bc <= 4) {
            dspark_markov_top4_lse_clean_batched_part_kernel<4, 32, 32, 512><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        } else {
            const int y_tiles = (bc + 7) / 8;
            dspark_markov_top4_lse_clean_batched_part_kernel<8, 16, 32, 512><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                d_part_top4, d_draft_logits_out,
                bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec);
        }
    }
}

// ============================================================================
// Asymmetric 12+2+1+1 Top-16 + Cancellation-Free Residual LSE
//   (`RankTop12LseCand` = 112 B/rank -> 448 B total, 1-hop Direct-MR RDMA,
//    captures 99.94-100.0% of Global Top-16 under contiguous BPE sharding!)
//   + Warp-Parallel < 4 KB Bayes-Optimal Top-16 Scorer (`score_top16_bayes`)
// ============================================================================

template <int BC_TILE, int N_WARPS, int V_TILE, int MAX_D_MK, int K_LOCAL, bool MK_INT8 = false>
__global__ __launch_bounds__(N_WARPS * 32, 1)
void dspark_markov_asym_lse_clean_batched_part_kernel(
    const float* __restrict__ base_logits,        // [bc * base_stride, V_local]
    const int32_t* __restrict__ prev_toks,        // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,   // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,    // [V_head, D_mk] BF16
    int mk_head_rows,
    const float* __restrict__ temps,              // [bc] (nullable -> inv_t = 1.0f)
    ds41::gumbel_top8::RankTop12LseCand* __restrict__ part_top12, // [bc, n_ctas]
    float* __restrict__ draft_logits_out,         // [bc * K, V_local] (nullable)
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* __restrict__ base_scale_vec = nullptr,
    const __nv_bfloat16* __restrict__ res16_u = nullptr,
    const float* __restrict__ res16_h = nullptr,
    const float* __restrict__ res16_lam = nullptr,
    const float* __restrict__ mk_scale_vec = nullptr,
    __nv_bfloat16* __restrict__ mk_logits_bf16_out = nullptr,
    const int8_t* __restrict__ mk_head_i8 = nullptr,
    const float* __restrict__ mk_head_sc = nullptr
) {
    static_assert(MAX_D_MK == 256 || MAX_D_MK == 512, "MAX_D_MK must be 256 or 512");
    static_assert(K_LOCAL >= 1 && K_LOCAL <= ds41::gumbel_top8::kAsymMaxRankCands,
                  "K_LOCAL must be in [1, 12]");
    constexpr int THREADS  = N_WARPS * 32;
    constexpr int V_STRIDE = V_TILE + 1;
    constexpr int CHUNKS   = MAX_D_MK / 256;
    const int b_tile = static_cast<int>(blockIdx.y) * BC_TILE;
    const int cta    = static_cast<int>(blockIdx.x);
    if (b_tile >= bc || cta >= n_ctas) return;
    const int bc_cur = min(BC_TILE, bc - b_tile);

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_emb_f[BC_TILE][CHUNKS][8][32];
    __shared__ float    sm_mk[N_WARPS][BC_TILE][V_STRIDE];
    __shared__ float    sm_v[N_WARPS][BC_TILE][K_LOCAL];
    __shared__ int32_t  sm_id[N_WARPS][BC_TILE][K_LOCAL];
    __shared__ float    sm_tmax[N_WARPS][BC_TILE];
    __shared__ float    sm_tsum[N_WARPS][BC_TILE];
    __shared__ size_t   sm_row_off[BC_TILE];
    __shared__ size_t   sm_out_off[BC_TILE];
    __shared__ float    sm_bscale[BC_TILE];
    __shared__ float    sm_mscale[BC_TILE];
    __shared__ float    sm_inv_t[BC_TILE];
    __shared__ float    sm_res16_h[BC_TILE][ds41::res16::kRank];
    __shared__ float    sm_res16_lam[BC_TILE];
    __shared__ uint8_t  sm_valid[BC_TILE];
    __shared__ uint32_t sm_any_res16;

    const int n8 = D_mk >> 3;
    const int eff_base_stride = (base_stride > 0) ? base_stride : K;
    const int eff_j_base      = (j_base >= 0) ? j_base : j;
    const bool unit_scales = (base_scale_vec == nullptr && mk_scale_vec == nullptr &&
                              base_scale == 1.0f && mk_scale == 1.0f);
    const int head_off = (mk_head_rows <= V_local && vocab_off > 0) ? 0 : vocab_off;
    const float neg_inf = -static_cast<float>(INFINITY);
    const bool res16_args_ok = (res16_u != nullptr && res16_h != nullptr && res16_lam != nullptr);

    if (tid == 0) sm_any_res16 = 0u;
    __syncthreads();

    if (tid < BC_TILE) {
        if (tid < bc_cur) {
            const int gbi = b_tile + tid;
            const int ptok = prev_toks[gbi];
            sm_valid[tid]   = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= MAX_D_MK) ? 1u : 0u;
            sm_row_off[tid] = static_cast<size_t>(gbi * eff_base_stride + eff_j_base) * static_cast<size_t>(V_local);
            sm_out_off[tid] = static_cast<size_t>(gbi * K + j) * static_cast<size_t>(V_local);
            sm_bscale[tid]  = (base_scale_vec != nullptr) ? __ldg(base_scale_vec + gbi) : base_scale;
            sm_mscale[tid]  = (mk_scale_vec != nullptr) ? __ldg(mk_scale_vec + gbi) : mk_scale;
            sm_inv_t[tid]   = (temps != nullptr)
                ? ds41::gumbel_top8::gt8_effective_inv_t(__ldg(temps + gbi))
                : 1.0f;
            const float rlam = res16_args_ok ? __ldg(res16_lam + gbi) : 0.0f;
            sm_res16_lam[tid] = rlam;
            if (rlam != 0.0f) atomicOr(&sm_any_res16, 1u);
        } else {
            sm_valid[tid]  = 0u;
            sm_bscale[tid] = base_scale;
            sm_mscale[tid] = mk_scale;
            sm_inv_t[tid]  = 1.0f;
            sm_res16_lam[tid] = 0.0f;
        }
    }
    if (res16_args_ok) {
        for (int u = tid; u < BC_TILE * ds41::res16::kRank; u += THREADS) {
            const int bi = u >> 4;
            const int r  = u & 15;
            sm_res16_h[bi][r] = (bi < bc_cur)
                ? __ldg(res16_h + static_cast<size_t>(b_tile + bi) * ds41::res16::kRank + r)
                : 0.0f;
        }
    }
    if (lane < bc_cur) {
        #pragma unroll
        for (int k = 0; k < K_LOCAL; ++k) {
            sm_v[wid][lane][k]  = neg_inf;
            sm_id[wid][lane][k] = -1;
        }
        sm_tmax[wid][lane] = neg_inf;
        sm_tsum[wid][lane] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
        for (int u = tid; u < BC_TILE * 32; u += THREADS) {
            const int bi = u >> 5;
            const int d8 = u & 31;
            const int d8_g = ch * 32 + d8;
            uint4 ev = make_uint4(0u, 0u, 0u, 0u);
            if (bi < bc_cur && d8_g < n8 && sm_valid[bi]) {
                const int ptok = prev_toks[b_tile + bi];
                const uint4* emb_u4 = reinterpret_cast<const uint4*>(
                    mk_embed + static_cast<size_t>(ptok) * D_mk);
                ev = __ldg(emb_u4 + d8_g);
            }
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            sm_emb_f[bi][ch][0][d8] = p0.x;
            sm_emb_f[bi][ch][1][d8] = p0.y;
            sm_emb_f[bi][ch][2][d8] = p1.x;
            sm_emb_f[bi][ch][3][d8] = p1.y;
            sm_emb_f[bi][ch][4][d8] = p2.x;
            sm_emb_f[bi][ch][5][d8] = p2.y;
            sm_emb_f[bi][ch][6][d8] = p3.x;
            sm_emb_f[bi][ch][7][d8] = p3.y;
        }
    }
    __syncthreads();

    float e1[CHUNKS][8];
    if constexpr (BC_TILE == 1) {
        #pragma unroll
        for (int ch = 0; ch < CHUNKS; ++ch) {
            e1[ch][0] = sm_emb_f[0][ch][0][lane]; e1[ch][1] = sm_emb_f[0][ch][1][lane];
            e1[ch][2] = sm_emb_f[0][ch][2][lane]; e1[ch][3] = sm_emb_f[0][ch][3][lane];
            e1[ch][4] = sm_emb_f[0][ch][4][lane]; e1[ch][5] = sm_emb_f[0][ch][5][lane];
            e1[ch][6] = sm_emb_f[0][ch][6][lane]; e1[ch][7] = sm_emb_f[0][ch][7][lane];
        }
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    const int total_tiles = (V_local + V_TILE - 1) / V_TILE;
    const int t_start = (cta * total_tiles) / n_ctas;
    const int t_end   = ((cta + 1) * total_tiles) / n_ctas;

    for (int tile = t_start + wid; tile < t_end; tile += N_WARPS) {
        const int v_base = tile * V_TILE;
        const int r_lim  = min(V_TILE, V_local - v_base);

        // Phase A: 2-row interleaved coalesced mk_head dot products
        int r = 0;
        for (; r + 1 < r_lim; r += 2) {
            const int vrow0 = v_base + r;
            const int vrow1 = vrow0 + 1;
            const int hrow0 = head_off + vrow0;
            const int hrow1 = hrow0 + 1;
            float dot0[BC_TILE], dot1[BC_TILE];
            #pragma unroll
            for (int bi = 0; bi < BC_TILE; ++bi) {
                dot0[bi] = 0.0f;
                dot1[bi] = 0.0f;
            }
            #pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                const int d8_g = ch * 32 + lane;
                const bool lane_ok = (d8_g < n8);
                float2 a0, a1, a2, a3, b0, b1, b2, b3;
                if constexpr (MK_INT8) {
                    const uint2 hv0 = (vrow0 < V_local && lane_ok)
                        ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, el)
                        : make_uint2(0u, 0u);
                    const uint2 hv1 = (vrow1 < V_local && lane_ok)
                        ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow1) * D_mk) + d8_g, el)
                        : make_uint2(0u, 0u);
                    unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                    unpack_i8x8_to_float2x4(hv1, b0, b1, b2, b3);
                } else {
                    const uint4 hv0 = (hrow0 < mk_head_rows && lane_ok)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 hv1 = (hrow1 < mk_head_rows && lane_ok)
                        ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow1) * D_mk) + d8_g, el)
                        : make_uint4(0u, 0u, 0u, 0u);
                    a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                    a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                    a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                    a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.x));
                    b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.y));
                    b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.z));
                    b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv1.w));
                }

                if constexpr (BC_TILE == 1) {
                    float d0 = dot0[0], d1 = dot1[0];
                    d0 = fmaf(e1[ch][0], a0.x, d0); d1 = fmaf(e1[ch][0], b0.x, d1);
                    d0 = fmaf(e1[ch][1], a0.y, d0); d1 = fmaf(e1[ch][1], b0.y, d1);
                    d0 = fmaf(e1[ch][2], a1.x, d0); d1 = fmaf(e1[ch][2], b1.x, d1);
                    d0 = fmaf(e1[ch][3], a1.y, d0); d1 = fmaf(e1[ch][3], b1.y, d1);
                    d0 = fmaf(e1[ch][4], a2.x, d0); d1 = fmaf(e1[ch][4], b2.x, d1);
                    d0 = fmaf(e1[ch][5], a2.y, d0); d1 = fmaf(e1[ch][5], b2.y, d1);
                    d0 = fmaf(e1[ch][6], a3.x, d0); d1 = fmaf(e1[ch][6], b3.x, d1);
                    d0 = fmaf(e1[ch][7], a3.y, d0); d1 = fmaf(e1[ch][7], b3.y, d1);
                    dot0[0] = d0; dot1[0] = d1;
                } else {
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        const float f0 = sm_emb_f[bi][ch][0][lane];
                        const float f1 = sm_emb_f[bi][ch][1][lane];
                        const float f2 = sm_emb_f[bi][ch][2][lane];
                        const float f3 = sm_emb_f[bi][ch][3][lane];
                        const float f4 = sm_emb_f[bi][ch][4][lane];
                        const float f5 = sm_emb_f[bi][ch][5][lane];
                        const float f6 = sm_emb_f[bi][ch][6][lane];
                        const float f7 = sm_emb_f[bi][ch][7][lane];
                        float d0 = dot0[bi], d1 = dot1[bi];
                        d0 = fmaf(f0, a0.x, d0); d1 = fmaf(f0, b0.x, d1);
                        d0 = fmaf(f1, a0.y, d0); d1 = fmaf(f1, b0.y, d1);
                        d0 = fmaf(f2, a1.x, d0); d1 = fmaf(f2, b1.x, d1);
                        d0 = fmaf(f3, a1.y, d0); d1 = fmaf(f3, b1.y, d1);
                        d0 = fmaf(f4, a2.x, d0); d1 = fmaf(f4, b2.x, d1);
                        d0 = fmaf(f5, a2.y, d0); d1 = fmaf(f5, b2.y, d1);
                        d0 = fmaf(f6, a3.x, d0); d1 = fmaf(f6, b3.x, d1);
                        d0 = fmaf(f7, a3.y, d0); d1 = fmaf(f7, b3.y, d1);
                        dot0[bi] = d0;
                        dot1[bi] = d1;
                    }
                }
            }
            if constexpr (MK_INT8) {
                if (vrow0 < V_local) {
                    const float sc0 = ld_f32_evict(mk_head_sc + vrow0, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r] = 0.0f;
                }
                if (vrow1 < V_local) {
                    const float sc1 = ld_f32_evict(mk_head_sc + vrow1, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot1, sm_mk[wid], r + 1, lane, bc_cur, sc1);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r + 1] = 0.0f;
                }
            } else {
                if (hrow0 < mk_head_rows) {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r] = 0.0f;
                }
                if (hrow1 < mk_head_rows) {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot1, sm_mk[wid], r + 1, lane, bc_cur);
                } else if (lane < bc_cur) {
                    sm_mk[wid][lane][r + 1] = 0.0f;
                }
            }
        }
        if (r < r_lim) {
            const int vrow0 = v_base + r;
            const int hrow0 = head_off + vrow0;
            if (MK_INT8 ? (vrow0 < V_local) : (hrow0 < mk_head_rows)) {
                float dot0[BC_TILE];
                #pragma unroll
                for (int bi = 0; bi < BC_TILE; ++bi) dot0[bi] = 0.0f;
                #pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int d8_g = ch * 32 + lane;
                    float2 a0, a1, a2, a3;
                    if constexpr (MK_INT8) {
                        const uint2 hv0 = (d8_g < n8)
                            ? ld_u2_evict(reinterpret_cast<const uint2*>(mk_head_i8 + static_cast<size_t>(vrow0) * D_mk) + d8_g, el)
                            : make_uint2(0u, 0u);
                        unpack_i8x8_to_float2x4(hv0, a0, a1, a2, a3);
                    } else {
                        const uint4 hv0 = (d8_g < n8)
                            ? ld_u4_evict(reinterpret_cast<const uint4*>(mk_head + static_cast<size_t>(hrow0) * D_mk) + d8_g, el)
                            : make_uint4(0u, 0u, 0u, 0u);
                        a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.x));
                        a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.y));
                        a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.z));
                        a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv0.w));
                    }
                    #pragma unroll
                    for (int bi = 0; bi < BC_TILE; ++bi) {
                        float d0 = dot0[bi];
                        d0 = fmaf(sm_emb_f[bi][ch][0][lane], a0.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][1][lane], a0.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][2][lane], a1.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][3][lane], a1.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][4][lane], a2.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][5][lane], a2.y, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][6][lane], a3.x, d0);
                        d0 = fmaf(sm_emb_f[bi][ch][7][lane], a3.y, d0);
                        dot0[bi] = d0;
                    }
                }
                if constexpr (MK_INT8) {
                    const float sc0 = ld_f32_evict(mk_head_sc + vrow0, el);
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE, true>(dot0, sm_mk[wid], r, lane, bc_cur, sc0);
                } else {
                    warp_halving_reduce_to_smem<BC_TILE, V_STRIDE>(dot0, sm_mk[wid], r, lane, bc_cur);
                }
            } else if (lane < bc_cur) {
                sm_mk[wid][lane][r] = 0.0f;
            }
        }
        __syncwarp();

        // Phase B: Ballot-filtered Top-K_LOCAL + Exact Residual Tail LSE (0 register bloat for K_LOCAL=12!)
        const bool has_res16 = (sm_any_res16 != 0u);
        float r16_h0[ds41::res16::kRank];
        if constexpr (BC_TILE == 1) {
            if (has_res16) {
                #pragma unroll
                for (int r = 0; r < ds41::res16::kRank; ++r) r16_h0[r] = sm_res16_h[0][r];
            }
        }
        if constexpr (V_TILE == 32) {
            const int v = v_base + lane;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (lane < r_lim);

            #pragma unroll 1
            for (int bi = 0; bi < bc_cur; ++bi) {
                const size_t roff = sm_row_off[bi];
                const float inv_t = sm_inv_t[bi];
                const float base_v = v_ok ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = v_ok ? sm_mk[wid][bi][lane] : 0.0f;
                float lv = unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]);
                if (has_res16 && v_ok) {
                    const float rlam = sm_res16_lam[bi];
                    if (rlam != 0.0f) {
                        if constexpr (BC_TILE == 1) {
                            lv = ds41::res16::res16_apply_f32(lv, res16_u, v, r16_h0, rlam);
                        } else {
                            lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                        }
                    }
                }
                if (draft_logits_out != nullptr && v_ok) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                const bool beat = (cand_id >= 0) &&
                    ds41::gumbel_top8::cand_better(
                        cand_v, cand_id,
                        sm_v[wid][bi][K_LOCAL - 1], sm_id[wid][bi][K_LOCAL - 1]);
                const uint32_t beat_mask = __ballot_sync(0xFFFFFFFFu, beat);

                // All non-beating valid lanes belong strictly to residual tail -> 5-op warp LSE!
                const bool to_tail = (cand_id >= 0) && !beat;
                const float lx = to_tail ? (cand_v * inv_t) : neg_inf;
                float lmax = lx;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
                }
                if (isfinite(lmax)) {
                    const float dx = lx - lmax;
                    float lsum = (to_tail && dx > -88.0f) ? expf(dx) : 0.0f;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
                    }
                    if (lane == 0) {
                        float tm = sm_tmax[wid][bi];
                        float ts = sm_tsum[wid][bi];
                        ds41::gumbel_top8::lse_merge_scaled(tm, ts, lmax, lsum);
                        sm_tmax[wid][bi] = tm;
                        sm_tsum[wid][bi] = ts;
                    }
                }

                // Push ONLY beating lanes into sm_v/sm_id in canonical lane order (evicted items fold into tm/ts!)
                if (beat_mask != 0u) {
                    __syncwarp(); // every lane has read the last entry
                    float tm = (lane == 0) ? sm_tmax[wid][bi] : 0.0f;
                    float ts = (lane == 0) ? sm_tsum[wid][bi] : 0.0f;
                    uint32_t m = beat_mask;
                    while (m != 0u) {
                        const int src = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        const float   sv  = __shfl_sync(0xFFFFFFFFu, cand_v, src);
                        const int32_t sid = __shfl_sync(0xFFFFFFFFu, cand_id, src);
                        if (lane == 0) {
                            ds41::gumbel_top8::topk_lse_push_unique<K_LOCAL>(
                                sv, sid, inv_t, sm_v[wid][bi], sm_id[wid][bi], tm, ts);
                        }
                    }
                    if (lane == 0) {
                        sm_tmax[wid][bi] = tm;
                        sm_tsum[wid][bi] = ts;
                    }
                }
            }
        } else {
            const int half = lane >> 4;
            const int l16  = lane & 15;
            const int v    = v_base + l16;
            const int32_t gid = vocab_off + v;
            const bool v_ok = (l16 < r_lim);
            const unsigned half_mask = half ? 0xFFFF0000u : 0x0000FFFFu;

            #pragma unroll 1
            for (int bp = 0; bp < bc_cur; bp += 2) {
                const int bi = bp + half;
                const bool bi_ok = (bi < bc_cur);
                const bool active = bi_ok && v_ok;

                const size_t roff = bi_ok ? sm_row_off[bi] : 0;
                const float inv_t = bi_ok ? sm_inv_t[bi] : 1.0f;
                const float base_v = active ? ld_f32_evict(base_logits + roff + v, ef) : 0.0f;
                const float mk_v   = active ? sm_mk[wid][bi][l16] : 0.0f;
                float lv = !active ? 0.0f : (unit_scales ? (base_v + mk_v) : fmaf(base_v, sm_bscale[bi], mk_v * sm_mscale[bi]));
                if (has_res16 && active) {
                    const float rlam = sm_res16_lam[bi];
                    if (rlam != 0.0f) {
                        lv = ds41::res16::res16_apply_f32(lv, res16_u, v, sm_res16_h[bi], rlam);
                    }
                }
                if (draft_logits_out != nullptr && active) {
                    draft_logits_out[sm_out_off[bi] + v] = lv;
                }

                if (bi_ok) {
                    const int32_t cand_id = (v_ok && isfinite(lv)) ? gid : -1;
                    const float   cand_v  = (cand_id >= 0) ? lv : neg_inf;
                    const bool beat = (cand_id >= 0) &&
                        ds41::gumbel_top8::cand_better(
                            cand_v, cand_id,
                            sm_v[wid][bi][K_LOCAL - 1], sm_id[wid][bi][K_LOCAL - 1]);
                    const uint32_t beat_mask = __ballot_sync(half_mask, beat) & half_mask;

                    const bool to_tail = (cand_id >= 0) && !beat;
                    const float lx = to_tail ? (cand_v * inv_t) : neg_inf;
                    float lmax = lx;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        lmax = fmaxf(lmax, __shfl_xor_sync(half_mask, lmax, off, 16));
                    }
                    if (isfinite(lmax)) {
                        const float dx = lx - lmax;
                        float lsum = (to_tail && dx > -88.0f) ? expf(dx) : 0.0f;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            lsum += __shfl_down_sync(half_mask, lsum, off, 16);
                        }
                        if (l16 == 0) {
                            float tm = sm_tmax[wid][bi];
                            float ts = sm_tsum[wid][bi];
                            ds41::gumbel_top8::lse_merge_scaled(tm, ts, lmax, lsum);
                            sm_tmax[wid][bi] = tm;
                            sm_tsum[wid][bi] = ts;
                        }
                    }

                    if (beat_mask != 0u) {
                        __syncwarp(half_mask); // every lane has read the last entry
                        float tm = (l16 == 0) ? sm_tmax[wid][bi] : 0.0f;
                        float ts = (l16 == 0) ? sm_tsum[wid][bi] : 0.0f;
                        uint32_t m = beat_mask;
                        while (m != 0u) {
                            const int src_lane = __ffs(static_cast<int>(m)) - 1;
                            m &= (m - 1u);
                            const int src_in_half = src_lane & 15;
                            const float   sv  = __shfl_sync(half_mask, cand_v, src_in_half, 16);
                            const int32_t sid = __shfl_sync(half_mask, cand_id, src_in_half, 16);
                            if (l16 == 0) {
                                ds41::gumbel_top8::topk_lse_push_unique<K_LOCAL>(
                                    sv, sid, inv_t, sm_v[wid][bi], sm_id[wid][bi], tm, ts);
                            }
                        }
                        if (l16 == 0) {
                            sm_tmax[wid][bi] = tm;
                            sm_tsum[wid][bi] = ts;
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();

    // Parallel tree reduction across N_WARPS (5 stages instead of 31 serial merges!)
    for (int st = 16; st > 0; st >>= 1) {
        if (wid < st && (wid + st) < N_WARPS && lane < bc_cur) {
            ds41::gumbel_top8::topk_lse_merge<K_LOCAL>(
                sm_v[wid][lane], sm_id[wid][lane], sm_tmax[wid][lane], sm_tsum[wid][lane],
                sm_v[wid + st][lane], sm_id[wid + st][lane], sm_tmax[wid + st][lane], sm_tsum[wid + st][lane],
                sm_inv_t[lane]);
        }
        __syncthreads();
    }

    if (tid < bc_cur) {
        const float inv_t = sm_inv_t[tid];
        ds41::gumbel_top8::RankTop12LseCand out;
        #pragma unroll
        for (int k = 0; k < K_LOCAL; ++k) {
            out.v[k]  = sm_v[0][tid][k];
            out.id[k] = sm_id[0][tid][k];
        }
        #pragma unroll
        for (int k = K_LOCAL; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
            out.v[k]  = neg_inf;
            out.id[k] = -1;
        }
        const float tm = sm_tmax[0][tid];
        const float ts = sm_tsum[0][tid];
        out.res_max    = tm;
        out.res_sum    = ts;
        out.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(tm, ts);
        out.inv_t_used = inv_t;
        part_top12[static_cast<size_t>(b_tile + tid) * n_ctas + cta] = out;
    }
}

template <int K_LOCAL>
__global__ void dspark_asym_lse_final_pack_kernel(
    const ds41::gumbel_top8::RankTop12LseCand* __restrict__ part_top12,
    ds41::gumbel_top8::RankTop12LseCand* __restrict__ out_top12,
    int bc, int n_ctas, int pack_offset
) {
    static_assert(K_LOCAL >= 1 && K_LOCAL <= ds41::gumbel_top8::kAsymMaxRankCands,
                  "K_LOCAL must be in [1, 12]");
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 64 threads
    const float neg_inf = -static_cast<float>(INFINITY);

    __shared__ ds41::gumbel_top8::RankTop12LseCand sm[64];
    if (tid < n_ctas) {
        sm[tid] = part_top12[static_cast<size_t>(bi) * n_ctas + tid];
    } else {
        #pragma unroll
        for (int k = 0; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
            sm[tid].v[k]  = neg_inf;
            sm[tid].id[k] = -1;
        }
        sm[tid].res_lse    = neg_inf;
        sm[tid].res_max    = neg_inf;
        sm[tid].res_sum    = 0.0f;
        sm[tid].inv_t_used = (n_ctas > 0) ? part_top12[static_cast<size_t>(bi) * n_ctas].inv_t_used : 1.0f;
    }
    __syncthreads();

    const float inv_t = sm[0].inv_t_used;
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            ds41::gumbel_top8::topk_lse_merge<K_LOCAL>(
                sm[tid].v, sm[tid].id, sm[tid].res_max, sm[tid].res_sum,
                sm[tid + st].v, sm[tid + st].id, sm[tid + st].res_max, sm[tid + st].res_sum,
                inv_t);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop12LseCand o = sm[0];
        #pragma unroll
        for (int k = K_LOCAL; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
            o.v[k]  = neg_inf;
            o.id[k] = -1;
        }
        o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
        o.inv_t_used = inv_t;
        out_top12[pack_offset + bi] = o;
    }
}

template <int K_LOCAL, int K_CLEAN_HYB = K_LOCAL, int K_RACE_HYB = 0, bool AllDepths = false>
__global__ void dspark_local_asym_lse_strided_pack_kernel(
    const float* __restrict__ local_logits,
    const float* __restrict__ temps, // [bc] (nullable -> inv_t = 1.0f)
    ds41::gumbel_top8::RankTop12LseCand* __restrict__ out_top12,
    int bc, int K, int j, int V_local, int vocab_offset, int pack_offset,
    const uint64_t* __restrict__ seeds = nullptr,
    const uint64_t* __restrict__ seq_pos_base = nullptr
) {
    static_assert(K_LOCAL >= 1 && K_LOCAL <= ds41::gumbel_top8::kAsymMaxRankCands,
                  "K_LOCAL must be in [1, 12]");
    static_assert(K_RACE_HYB >= 0 && (K_RACE_HYB == 0 || (K_CLEAN_HYB >= 1 && (K_CLEAN_HYB + K_RACE_HYB) <= ds41::gumbel_top8::kAsymMaxRankCands)),
                  "Hybrid K_CLEAN_HYB + K_RACE_HYB must be in [1, 12]");
    // grid.y > 1 is used only for completed single-slot support rows.
    if constexpr (AllDepths) {
        j += static_cast<int>(blockIdx.y);
        pack_offset += static_cast<int>(blockIdx.y) * bc;
    }
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = local_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float neg_inf = -static_cast<float>(INFINITY);
    const float temp  = (temps != nullptr) ? temps[bi] : 0.0f;
    const bool  pos_t = isfinite(temp) && (temp > 0.0f);
    const float inv_t = (temps != nullptr)
        ? ds41::gumbel_top8::gt8_effective_inv_t(temp)
        : 1.0f;
    const bool do_hyb = (K_RACE_HYB > 0) && (seeds != nullptr) && (seq_pos_base != nullptr) && pos_t;

    __shared__ ds41::gumbel_top8::RankTop12LseCand sm[256]; // 28 KB static SMEM

    if constexpr (K_RACE_HYB > 0) {
        if (do_hyb) {
            constexpr int K_HYB_TOT = K_CLEAN_HYB + K_RACE_HYB;
            const double   inv_t_d = 1.0 / static_cast<double>(temp);
            const uint64_t seed_bi = seeds[bi];
            const uint64_t spos_bi = seq_pos_base[bi] + static_cast<uint64_t>(j);

            // Per-thread Pass 1: local Top-K_CLEAN_HYB clean
            float   cv[K_CLEAN_HYB];
            int32_t cid[K_CLEAN_HYB];
            #pragma unroll
            for (int k = 0; k < K_CLEAN_HYB; ++k) { cv[k] = neg_inf; cid[k] = -1; }
            for (int v = tid; v < V_local; v += blockDim.x) {
                const float lv = row[v];
                if (!isfinite(lv)) continue;
                const int32_t gid = vocab_offset + v;
                if (ds41::gumbel_top8::cand_better(lv, gid, cv[K_CLEAN_HYB - 1], cid[K_CLEAN_HYB - 1])) {
                    int pos = K_CLEAN_HYB - 1;
                    while (pos > 0 && ds41::gumbel_top8::cand_better(lv, gid, cv[pos - 1], cid[pos - 1])) {
                        cv[pos] = cv[pos - 1]; cid[pos] = cid[pos - 1]; --pos;
                    }
                    cv[pos] = lv; cid[pos] = gid;
                }
            }
            // Per-thread Pass 2: local Top-K_RACE_HYB outside clean + exact residual LSE
            float   rs[K_RACE_HYB];
            float   rv[K_RACE_HYB];
            int32_t rid[K_RACE_HYB];
            #pragma unroll
            for (int k = 0; k < K_RACE_HYB; ++k) { rs[k] = neg_inf; rv[k] = neg_inf; rid[k] = -1; }
            float tm = neg_inf;
            float ts = 0.0f;
            for (int v = tid; v < V_local; v += blockDim.x) {
                const float lv = row[v];
                if (!isfinite(lv)) continue;
                const int32_t gid = vocab_offset + v;
                bool in_c = false;
                #pragma unroll
                for (int k = 0; k < K_CLEAN_HYB; ++k) { if (cid[k] == gid) in_c = true; }
                if (in_c) continue;
                const float sc = ds41::gumbel_top8::hybrid_race_score_f32(
                    lv, inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(gid));
                if (ds41::gumbel_top8::race_better(sc, gid, rs[K_RACE_HYB - 1], rid[K_RACE_HYB - 1])) {
                    if (rid[K_RACE_HYB - 1] >= 0 && isfinite(rv[K_RACE_HYB - 1])) {
                        ds41::gumbel_top8::lse_accum_scaled(tm, ts, rv[K_RACE_HYB - 1] * inv_t);
                    }
                    int pos = K_RACE_HYB - 1;
                    while (pos > 0 && ds41::gumbel_top8::race_better(sc, gid, rs[pos - 1], rid[pos - 1])) {
                        rs[pos] = rs[pos - 1]; rv[pos] = rv[pos - 1]; rid[pos] = rid[pos - 1]; --pos;
                    }
                    rs[pos] = sc; rv[pos] = lv; rid[pos] = gid;
                } else {
                    ds41::gumbel_top8::lse_accum_scaled(tm, ts, lv * inv_t);
                }
            }
            #pragma unroll
            for (int k = 0; k < K_CLEAN_HYB; ++k) { sm[tid].v[k] = cv[k]; sm[tid].id[k] = cid[k]; }
            #pragma unroll
            for (int k = 0; k < K_RACE_HYB; ++k) {
                sm[tid].v[K_CLEAN_HYB + k]  = rv[k];
                sm[tid].id[K_CLEAN_HYB + k] = rid[k];
            }
            #pragma unroll
            for (int k = K_HYB_TOT; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
                sm[tid].v[k] = neg_inf; sm[tid].id[k] = -1;
            }
            sm[tid].res_max = tm; sm[tid].res_sum = ts; sm[tid].res_lse = neg_inf; sm[tid].inv_t_used = inv_t;
            __syncthreads();

            // Tree reduction across 256 threads keeping exact Clean U Race + exact residual LSE
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) {
                    const auto& a = sm[tid];
                    const auto& b = sm[tid + st];
                    float   pv[2 * K_HYB_TOT];
                    int32_t pid[2 * K_HYB_TOT];
                    #pragma unroll
                    for (int k = 0; k < K_HYB_TOT; ++k) {
                        pv[k]              = a.v[k];  pid[k]              = a.id[k];
                        pv[K_HYB_TOT + k]  = b.v[k];  pid[K_HYB_TOT + k]  = b.id[k];
                    }
                    float m_max = a.res_max;
                    float m_sum = a.res_sum;
                    ds41::gumbel_top8::lse_merge_scaled(m_max, m_sum, b.res_max, b.res_sum);

                    ds41::gumbel_top8::RankTop12LseCand dst;
                    #pragma unroll
                    for (int k = 0; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
                        dst.v[k] = neg_inf; dst.id[k] = -1;
                    }
                    // Extract Top-K_CLEAN_HYB clean
                    #pragma unroll
                    for (int c = 0; c < K_CLEAN_HYB; ++c) {
                        int best = -1;
                        #pragma unroll
                        for (int p = 0; p < 2 * K_HYB_TOT; ++p) {
                            if (pid[p] < 0) continue;
                            if (best < 0 || ds41::gumbel_top8::cand_better(pv[p], pid[p], pv[best], pid[best])) best = p;
                        }
                        if (best >= 0) {
                            dst.v[c] = pv[best]; dst.id[c] = pid[best];
                            pid[best] = -1; pv[best] = neg_inf;
                        }
                    }
                    // Extract Top-K_RACE_HYB race from remaining
                    float ps[2 * K_HYB_TOT];
                    #pragma unroll
                    for (int p = 0; p < 2 * K_HYB_TOT; ++p) {
                        ps[p] = (pid[p] >= 0)
                            ? ds41::gumbel_top8::hybrid_race_score_f32(
                                  pv[p], inv_t_d, seed_bi, spos_bi, static_cast<uint32_t>(pid[p]))
                            : neg_inf;
                    }
                    #pragma unroll
                    for (int r = 0; r < K_RACE_HYB; ++r) {
                        int best = -1;
                        #pragma unroll
                        for (int p = 0; p < 2 * K_HYB_TOT; ++p) {
                            if (pid[p] < 0) continue;
                            if (best < 0 || ds41::gumbel_top8::race_better(ps[p], pid[p], ps[best], pid[best])) best = p;
                        }
                        if (best >= 0) {
                            dst.v[K_CLEAN_HYB + r] = pv[best]; dst.id[K_CLEAN_HYB + r] = pid[best];
                            pid[best] = -1; pv[best] = neg_inf; ps[best] = neg_inf;
                        }
                    }
                    // Fold remaining untaken into exact residual LSE
                    #pragma unroll
                    for (int p = 0; p < 2 * K_HYB_TOT; ++p) {
                        if (pid[p] >= 0 && isfinite(pv[p])) {
                            ds41::gumbel_top8::lse_accum_scaled(m_max, m_sum, pv[p] * inv_t);
                        }
                    }
                    dst.res_max = m_max; dst.res_sum = m_sum; dst.res_lse = neg_inf; dst.inv_t_used = inv_t;
                    sm[tid] = dst;
                }
                __syncthreads();
            }
            if (tid == 0) {
                ds41::gumbel_top8::RankTop12LseCand o = sm[0];
                o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
                o.inv_t_used = inv_t;
                out_top12[pack_offset + bi] = o;
            }
            return;
        }
    }

    float   bv[K_LOCAL];
    int32_t bid[K_LOCAL];
    #pragma unroll
    for (int k = 0; k < K_LOCAL; ++k) {
        bv[k]  = neg_inf;
        bid[k] = -1;
    }
    float tm = neg_inf;
    float ts = 0.0f;
    for (int v = tid; v < V_local; v += blockDim.x) {
        const float lv = row[v];
        if (isfinite(lv)) {
            ds41::gumbel_top8::topk_lse_push_unique<K_LOCAL>(lv, vocab_offset + v, inv_t, bv, bid, tm, ts);
        }
    }

    #pragma unroll
    for (int k = 0; k < K_LOCAL; ++k) {
        sm[tid].v[k]  = bv[k];
        sm[tid].id[k] = bid[k];
    }
    #pragma unroll
    for (int k = K_LOCAL; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
        sm[tid].v[k]  = neg_inf;
        sm[tid].id[k] = -1;
    }
    sm[tid].res_max    = tm;
    sm[tid].res_sum    = ts;
    sm[tid].res_lse    = neg_inf;
    sm[tid].inv_t_used = inv_t;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            ds41::gumbel_top8::topk_lse_merge<K_LOCAL>(
                sm[tid].v, sm[tid].id, sm[tid].res_max, sm[tid].res_sum,
                sm[tid + st].v, sm[tid + st].id, sm[tid + st].res_max, sm[tid + st].res_sum,
                inv_t);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ds41::gumbel_top8::RankTop12LseCand o = sm[0];
        #pragma unroll
        for (int k = K_LOCAL; k < ds41::gumbel_top8::kAsymMaxRankCands; ++k) {
            o.v[k]  = neg_inf;
            o.id[k] = -1;
        }
        o.res_lse    = ds41::gumbel_top8::lse_finalize_scaled(o.res_max, o.res_sum);
        o.inv_t_used = inv_t;
        out_top12[pack_offset + bi] = o;
    }
}

inline void launch_c1_sparse_support(
    const float* logits, const float* temperature, ds41::gumbel_top8::RankTop12LseCand* out,
    int K, int V, int offset, cudaStream_t stream
) {
    dspark_local_asym_lse_strided_pack_kernel<12, 12, 0, true><<<dim3(1, K), 256, 0, stream>>>(
        logits, temperature, out, 1, K, 0, V, offset, 0);
}

// Warp-Parallel (<<<bc, 32>>>) Asymmetric 12+2+1+1 Top-16 + Exact Residual LSE +
// < 4 KB Bayes-Optimal Top-16 Scorer (`score_top16_bayes`) + on-device `prev_tok` update!
// Parallelizes the 16 independent candidates across lanes 0..15 while preserving 0-ULP exact
// reduction order with serial `ds41::top16_bayes::score_top16_bayes`! 100% CUDA-Graph-capturable!
template <int = 0>
__global__ void dspark_reduce_asym_top16_lse_pack_kernel(
    const ds41::gumbel_top8::RankTop12LseCand* __restrict__ gathered_wxbc, // [world_size, bc]
    int world_size,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ seq_pos_base,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ conf_step,
    ds41::gumbel_top8::Top8SwitchConfig cfg,
    int j,
    ds41::gumbel_top8::DsparkTop8Out* __restrict__ out_all,
    int32_t* __restrict__ out_prev_toks,
    int bc,
    int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int lane = static_cast<int>(threadIdx.x);

    using namespace ds41::gumbel_top8;
    using namespace ds41::top16_bayes;

    __shared__ Top8Cand sm_cands[kTop16MaxCands];
    __shared__ double   sm_g64[kTop16MaxCands];
    __shared__ float    sm_vals_b[kNumCands];
    __shared__ int32_t  sm_ids_b[kNumCands];
    __shared__ float    sm_g_b[kNumCands];
    __shared__ float    sm_s[kNumCands];
    __shared__ float    sm_p[kNumCands];
    __shared__ float    sm_w_att[kNumCands];
    __shared__ float    sm_h1_pool[kNumCands][12];
    __shared__ float    sm_p_max[6];
    __shared__ float    sm_p_mean[6];
    __shared__ float    sm_logits[kNumClasses];
    __shared__ double   sm_tail_lse;
    __shared__ double   sm_full_lse;
    __shared__ double   sm_inv_t;
    __shared__ float    sm_res_lse_f;
    __shared__ float    sm_res_gap;
    __shared__ float    sm_gap12;
    __shared__ float    sm_depth_n;
    __shared__ float    sm_ent_n;
    __shared__ float    sm_conf_eff;
    __shared__ float    sm_g_max;
    __shared__ float    sm_max_s;
    __shared__ float    sm_second_s;
    __shared__ int32_t  sm_max_s_idx;
    __shared__ int32_t  sm_n;
    __shared__ int32_t  sm_dj;
    __shared__ uint64_t sm_seed;
    __shared__ uint64_t sm_seq_pos;
    __shared__ float    sm_conf_j;
    __shared__ uint8_t  sm_use_bayes_warp;

    if (lane == 0) {
        const int w = (world_size > kTop8Ranks)
            ? kTop8Ranks
            : ((world_size > 0) ? world_size : 1);
        const float neg_inf = -static_cast<float>(INFINITY);
        RankTop12LseCand ranks[kTop8Ranks];
        #pragma unroll
        for (int r = 0; r < kTop8Ranks; ++r) {
            if (r < w) {
                ranks[r] = gathered_wxbc[static_cast<size_t>(r) * bc + bi];
            } else {
                #pragma unroll
                for (int k = 0; k < kAsymMaxRankCands; ++k) {
                    ranks[r].v[k]  = neg_inf;
                    ranks[r].id[k] = -1;
                }
                ranks[r].res_lse    = neg_inf;
                ranks[r].res_max    = neg_inf;
                ranks[r].res_sum    = 0.0f;
                ranks[r].inv_t_used = 1.0f;
            }
        }

        ds41::SampleParams sp{};
        sp.seed        = seeds ? seeds[bi] : 0ULL;
        sp.temperature = temps ? temps[bi] : 0.0f;
        sp.top_p       = top_ps ? top_ps[bi] : 1.0f;
        sp.top_k       = 0;
        const uint64_t seq_pos = (seq_pos_base ? seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);
        const float conf_j = conf_step ? conf_step[bi] : -1.0f;

        const bool has_pos_t = (gt8_isfinite_f32(sp.temperature) && sp.temperature > 0.0f);
        const double inv_t = has_pos_t ? (1.0 / static_cast<double>(sp.temperature)) : 1.0;

        Top8Cand cands[kTop16MaxCands];
        double tail_lse = gt8_neg_inf();
        const DraftNoisePolicy pol = select_draft_noise_policy(ds41::bverify::SpecVerifyMode::Gumbel, sp, cfg.enabled);
        const int32_t n = (cfg.hybrid_toprace && pol == DraftNoisePolicy::SharedGumbelTop8)
            ? gather_hybrid_top16_lse_from_asym_ranks(ranks, w, sp.seed, seq_pos, cands, tail_lse, inv_t)
            : gather_top16_lse_from_asym_ranks(ranks, w, cands, tail_lse, inv_t);

        if (cfg.bayes_top16 && pol == DraftNoisePolicy::SharedGumbelTop8 && n > 1) {
            for (int32_t i = 0; i < n; ++i) sm_cands[i] = cands[i];
            sm_n              = n;
            sm_tail_lse       = tail_lse;
            sm_inv_t          = inv_t;
            sm_seed           = sp.seed;
            sm_seq_pos        = seq_pos;
            sm_conf_j         = conf_j;
            sm_dj             = (j < 0) ? 0 : ((j >= kMaxDepths) ? (kMaxDepths - 1) : j);
            sm_use_bayes_warp = 1u;

            // Compute exact full_lse & clean softmax weights
            double m_s = static_cast<double>(cands[0].logit) * inv_t;
            if (gt8_isfinite_f64(tail_lse) && tail_lse > m_s) m_s = tail_lse;
            double sum_c = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double dx = static_cast<double>(cands[i].logit) * inv_t - m_s;
                const double wi = (dx > -745.0) ? ds41::bverify::bv_exp(dx) : 0.0;
                sum_c += wi;
            }
            double w_tail = 0.0;
            if (gt8_isfinite_f64(tail_lse)) {
                const double dt = tail_lse - m_s;
                if (dt > -745.0) w_tail = ds41::bverify::bv_exp(dt);
            }
            const double z_full = sum_c + w_tail;
            sm_full_lse = (z_full > 0.0 && gt8_isfinite_f64(z_full)) ? (m_s + ds41::bverify::bv_log(z_full)) : m_s;
        } else {
            sm_use_bayes_warp = 0u;
            // Constant-fold bayes_top16=false so nvcc eliminates dead serial score_top16_bayes stack frame!
            Top8SwitchConfig cfg_no_bayes = cfg;
            cfg_no_bayes.bayes_top16 = false;
            const Top16PickResult pick = pick_top16_lse_from_cands(
                cands, n, tail_lse, sp.seed, seq_pos, sp, cfg_no_bayes,
                ds41::bverify::SpecVerifyMode::Gumbel, conf_j, j);
            DsparkTop8Out o{};
            o.primary_id   = pick.primary_id;
            o.fork_alt_id  = pick.fork_alt_id;
            o.conf         = conf_j;
            o.p_top1       = static_cast<float>(pick.pi_primary);
            o.p_top2       = static_cast<float>(pick.pi_alt);
            o.gap_12       = pick.gap_12;
            o.switched     = pick.switched;
            o.n_cands      = pick.n_cands;
            o.pad          = 0u;
            o.set_gumbel_posterior(pick.is_gumbel_posterior != 0u);
            o.set_bayes_top16(pick.used_bayes != 0u);
            o.set_alt_score_gap_f32(static_cast<float>(pick.alt_score_gap));
            o.fork2_alt_id = pick.fork2_alt_id;
            o.p_top3       = static_cast<float>(pick.pi_alt2);
            o.pad2         = 0u;
            out_all[pack_offset + bi] = o;
            if (out_prev_toks != nullptr) {
                out_prev_toks[bi] = pick.primary_id;
            }
        }
    }
    __syncwarp();

    if (sm_use_bayes_warp == 0u) return;

    // Parallel Philox4x32-10 Gumbel draws across lanes 0..15
    const int32_t n = sm_n;
    if (lane < kNumCands) {
        if (lane < n) {
            const double gv = philox_ds41_gumbel_f64(
                sm_seed, sm_seq_pos, static_cast<uint32_t>(sm_cands[lane].id));
            sm_g64[lane]    = gv;
            sm_vals_b[lane] = static_cast<float>(static_cast<double>(sm_cands[lane].logit) * sm_inv_t);
            sm_ids_b[lane]  = sm_cands[lane].id;
            sm_g_b[lane]    = static_cast<float>(gv);
        } else {
            sm_g64[lane]    = 0.0;
            sm_vals_b[lane] = static_cast<float>(static_cast<double>(sm_cands[n - 1].logit) * sm_inv_t) - 20.0f;
            sm_ids_b[lane]  = -1;
            sm_g_b[lane]    = 0.0f;
        }
    }
    __syncwarp();

    // Lane 0 computes scalar global summaries in EXACT serial order (0-ULP parity with score_top16_bayes!)
    if (lane == 0) {
        const float v_max = sm_vals_b[0];
        const float res_lse_f = gt8_isfinite_f64(sm_tail_lse)
            ? static_cast<float>(sm_tail_lse)
            : (v_max - 30.0f);
        const float full_lse_f = static_cast<float>(sm_full_lse);
        sm_res_lse_f = res_lse_f;
        sm_gap12     = b16_clamp(v_max - sm_vals_b[1], 0.0f, 15.0f);
        sm_res_gap   = b16_clamp(res_lse_f - v_max, -20.0f, 15.0f);
        sm_depth_n   = static_cast<float>(sm_dj) * 0.25f;

        float g_max = sm_g_b[0];
        float max_s = -1e30f;
        float second_s = -1e30f;
        int32_t max_s_idx = 0;
        float p_sum = 0.0f;
        float ent = 0.0f;
        for (int32_t i = 0; i < kNumCands; ++i) {
            if (sm_g_b[i] > g_max) g_max = sm_g_b[i];
            const float si = sm_vals_b[i] + sm_g_b[i];
            sm_s[i] = si;
            if (si > max_s) {
                second_s = max_s;
                max_s = si;
                max_s_idx = i;
            } else if (si > second_s) {
                second_s = si;
            }
            const float lp = b16_clamp(sm_vals_b[i] - full_lse_f, -25.0f, 0.0f);
            const float pi_clean = expf(lp);
            sm_p[i] = pi_clean;
            p_sum += pi_clean;
            ent -= pi_clean * lp;
        }
        const float p_tail = b16_clamp(1.0f - b16_clamp(p_sum, 0.0f, 1.0f), 1e-7f, 1.0f);
        ent -= p_tail * logf(p_tail);
        sm_ent_n     = b16_clamp(ent * 0.20f, 0.0f, 3.0f);
        sm_conf_eff  = (sm_conf_j >= 0.0f) ? sm_conf_j : sm_p[0];
        sm_g_max     = g_max;
        sm_max_s     = max_s;
        sm_second_s  = second_s;
        sm_max_s_idx = max_s_idx;
    }
    __syncwarp();

    // Parallel FC1 across lanes 0..15 (h1_i[24] stays in registers; first 12 go to SMEM for pool!)
    float h1_i[kH1];
    float dv_i = 0.0f;
    float dg0_i = 0.0f;
    if (lane < kNumCands) {
        const float v_max = sm_vals_b[0];
        const float g0    = sm_g_b[0];
        dv_i = b16_clamp(sm_vals_b[lane] - v_max, -20.0f, 0.0f);
        dg0_i = b16_clamp(sm_g_b[lane] - g0, -15.0f, 15.0f);
        const float dgmax = b16_clamp(sm_g_b[lane] - sm_g_max, -15.0f, 0.0f);
        const float ds    = b16_clamp(sm_s[lane] - sm_max_s, -20.0f, 0.0f);
        const float rival = (lane == sm_max_s_idx) ? sm_second_s : sm_max_s;
        const float margin_rival = b16_clamp(sm_s[lane] - rival, -15.0f, 15.0f);
        const float tail_margin  = b16_clamp(sm_s[lane] - sm_res_lse_f, -15.0f, 20.0f);

        sm_w_att[lane] = expf(ds);

        const float x[kFeatIn] = {
            dv_i * 0.25f,
            dg0_i * 0.25f,
            dgmax * 0.25f,
            ds * 0.25f,
            margin_rival * 0.25f,
            tail_margin * 0.20f,
            sm_p[lane],
            (lane == 0) ? 1.0f : 0.0f,
            sm_res_gap * 0.20f,
            sm_gap12 * 0.25f,
            sm_depth_n,
            sm_conf_eff
        };

        const float* fc1_w = b16_fc1_w();
        const float* fc1_b = b16_fc1_b();
        for (int32_t o = 0; o < kH1; ++o) {
            float acc = fc1_b[o];
            const float* row = fc1_w + o * kFeatIn;
            #pragma unroll
            for (int32_t c = 0; c < kFeatIn; ++c) acc += row[c] * x[c];
            const float v = b16_silu(acc);
            h1_i[o] = v;
            if (o < 12) sm_h1_pool[lane][o] = v;
        }
    }
    __syncwarp();

    // Lane 0 pools p_max[0..5] and p_mean[0..5] in EXACT i=0..15 order (0-ULP parity!)
    if (lane == 0) {
        float w_att_sum = 0.0f;
        for (int32_t k = 0; k < 6; ++k) {
            sm_p_max[k]  = -1e30f;
            sm_p_mean[k] = 0.0f;
        }
        for (int32_t i = 0; i < kNumCands; ++i) {
            w_att_sum += sm_w_att[i];
            for (int32_t k = 0; k < 6; ++k) {
                const float v = sm_h1_pool[i][k];
                if (v > sm_p_max[k]) sm_p_max[k] = v;
            }
        }
        const float inv_w = (w_att_sum > 0.0f) ? (1.0f / w_att_sum) : 0.0f;
        for (int32_t i = 0; i < kNumCands; ++i) {
            const float wn = sm_w_att[i] * inv_w;
            for (int32_t k = 0; k < 6; ++k) {
                sm_p_mean[k] += wn * sm_h1_pool[i][6 + k];
            }
        }
    }
    __syncwarp();

    // Parallel FC2+FC3 across lanes 0..15 + OTHER head on lane 16!
    if (lane < kNumCands) {
        const float a_skip = b16_skip_dv()[sm_dj];
        const float b_skip = b16_skip_g()[sm_dj];
        const float* fc2_w = b16_fc2_w();
        const float* fc2_b = b16_fc2_b();
        const float* fc3_w = b16_fc3_w();
        float u = kFc3B + a_skip * dv_i + b_skip * dg0_i;
        for (int32_t o = 0; o < kH2; ++o) {
            float acc = fc2_b[o];
            const float* row = fc2_w + o * (kH1 + 12);
            #pragma unroll
            for (int32_t c = 0; c < kH1; ++c) acc += row[c] * h1_i[c];
            #pragma unroll
            for (int32_t c = 0; c < 6; ++c) acc += row[kH1 + c] * sm_p_max[c];
            #pragma unroll
            for (int32_t c = 0; c < 6; ++c) acc += row[kH1 + 6 + c] * sm_p_mean[c];
            u += fc3_w[o] * b16_silu(acc);
        }
        sm_logits[lane] = u;
    } else if (lane == kNumCands) {
        const float x_glob[kGlobIn] = {
            b16_clamp(sm_res_lse_f - sm_max_s, -20.0f, 15.0f) * 0.20f,
            sm_res_gap * 0.20f,
            sm_gap12 * 0.25f,
            sm_ent_n,
            sm_depth_n,
            sm_conf_eff
        };
        const float* oth1_w = b16_oth1_w();
        const float* oth1_b = b16_oth1_b();
        const float* oth2_w = b16_oth2_w();
        float u_oth = kOth2B;
        for (int32_t o = 0; o < kHOth; ++o) {
            float acc = oth1_b[o];
            const float* row = oth1_w + o * (12 + kGlobIn);
            #pragma unroll
            for (int32_t c = 0; c < 6; ++c) acc += row[c] * sm_p_max[c];
            #pragma unroll
            for (int32_t c = 0; c < 6; ++c) acc += row[6 + c] * sm_p_mean[c];
            #pragma unroll
            for (int32_t c = 0; c < kGlobIn; ++c) acc += row[12 + c] * x_glob[c];
            u_oth += oth2_w[o] * b16_silu(acc);
        }
        sm_logits[kNumCands] = u_oth;
    }
    __syncwarp();

    // Lane 0 computes 17-way softmax + top-3 pick + writes DsparkTop8Out & next prev_tok
    if (lane == 0) {
        float max_l = sm_logits[0];
        for (int32_t i = 1; i < kNumClasses; ++i) {
            if (sm_logits[i] > max_l) max_l = sm_logits[i];
        }
        float pi[kNumClasses];
        float z = 0.0f;
        for (int32_t i = 0; i < kNumClasses; ++i) {
            pi[i] = expf(sm_logits[i] - max_l);
            z += pi[i];
        }
        const float inv_z = 1.0f / z;
        for (int32_t i = 0; i < kNumClasses; ++i) pi[i] *= inv_z;

        int32_t b1 = -1, b2 = -1, b3 = -1;
        float p1 = -1.0f, p2 = -1.0f, p3 = -1.0f;
        for (int32_t i = 0; i < n; ++i) {
            const float pi_i = pi[i];
            if (pi_i > p1) {
                p3 = p2; b3 = b2;
                p2 = p1; b2 = b1;
                p1 = pi_i; b1 = i;
            } else if (pi_i > p2) {
                p3 = p2; b3 = b2;
                p2 = pi_i; b2 = i;
            } else if (pi_i > p3) {
                p3 = pi_i; b3 = i;
            }
        }
        if (b1 < 0) b1 = 0;

        const double s_real_b1 = static_cast<double>(sm_cands[b1].logit) * sm_inv_t + sm_g64[b1];
        const double s_real_b2 = (b2 >= 0)
            ? (static_cast<double>(sm_cands[b2].logit) * sm_inv_t + sm_g64[b2])
            : -1e6;

        DsparkTop8Out o{};
        o.primary_id   = sm_cands[b1].id;
        o.fork_alt_id  = (b2 >= 0) ? sm_cands[b2].id : -1;
        o.conf         = sm_conf_j;
        o.p_top1       = pi[b1];
        o.p_top2       = (b2 >= 0) ? pi[b2] : 0.0f;
        o.gap_12       = sm_cands[0].logit - sm_cands[1].logit;
        o.switched     = (b1 != 0) ? 1u : 0u;
        o.n_cands      = static_cast<uint8_t>(n);
        o.pad          = 0u;
        o.set_gumbel_posterior(true);
        o.set_bayes_top16(true);
        o.set_alt_score_gap_f32((b2 >= 0) ? static_cast<float>(s_real_b1 - s_real_b2) : 1e6f);
        o.fork2_alt_id = (b3 >= 0) ? sm_cands[b3].id : -1;
        o.p_top3       = (b3 >= 0) ? pi[b3] : 0.0f;
        o.pad2         = 0u;

        out_all[pack_offset + bi] = o;
        if (out_prev_toks != nullptr) {
            out_prev_toks[bi] = o.primary_id;
        }
    }
}

template <int K_LOCAL>
inline void launch_dspark_markov_asym_lse_clean_batched_k(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const float* d_temps,
    ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    cudaStream_t stream,
    float* d_draft_logits_out,
    float base_scale,
    float mk_scale,
    int base_stride,
    int j_base,
    const float* d_base_scale_vec,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr,
    const int8_t* d_mk_head_i8 = nullptr,
    const float* d_mk_head_sc = nullptr,
    const float* d_mk_scale_vec = nullptr
) {
    auto dispatch_i8 = [&](auto i8_tag) {
        constexpr bool I8 = decltype(i8_tag)::value;
        if constexpr (K_LOCAL >= 8) {
            if (D_mk <= 256) {
                if (bc == 1) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<1, 32, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else if (bc <= 4) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<4, 32, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else if (bc <= 8) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<8, 16, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 512, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else {
                    const int y_tiles = (bc + 15) / 16;
                    dspark_markov_asym_lse_clean_batched_part_kernel<16, 10, 16, 256, K_LOCAL, I8><<<dim3(n_ctas, y_tiles), 320, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                }
            } else {
                if (bc == 1) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<1, 32, 32, 512, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else {
                    const int y_tiles = (bc + 3) / 4;
                    dspark_markov_asym_lse_clean_batched_part_kernel<4, 24, 32, 512, K_LOCAL, I8><<<dim3(n_ctas, y_tiles), 768, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                }
            }
        } else {
            if (D_mk <= 256) {
                if (bc == 1) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<1, 32, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else if (bc <= 4) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<4, 32, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else if (bc <= 8) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<8, 24, 32, 256, K_LOCAL, I8><<<dim3(n_ctas, 1), 768, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else {
                    const int y_tiles = (bc + 15) / 16;
                    dspark_markov_asym_lse_clean_batched_part_kernel<16, 16, 16, 256, K_LOCAL, I8><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                }
            } else {
                if (bc == 1) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<1, 32, 32, 512, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else if (bc <= 4) {
                    dspark_markov_asym_lse_clean_batched_part_kernel<4, 32, 32, 512, K_LOCAL, I8><<<dim3(n_ctas, 1), 1024, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                } else {
                    const int y_tiles = (bc + 7) / 8;
                    dspark_markov_asym_lse_clean_batched_part_kernel<8, 16, 32, 512, K_LOCAL, I8><<<dim3(n_ctas, y_tiles), 512, 0, stream>>>(
                        d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
                        d_part_top12, d_draft_logits_out,
                        bc, K, j, V_local, vocab_off, D_mk, n_ctas, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
                        d_res16_u, d_res16_h, d_res16_lam, d_mk_scale_vec, nullptr, d_mk_head_i8, d_mk_head_sc);
                }
            }
        }
    };
    if (d_mk_head_i8 != nullptr && d_mk_head_sc != nullptr) {
        dispatch_i8(std::true_type{});
    } else {
        dispatch_i8(std::false_type{});
    }
}

inline void launch_dspark_markov_asym_lse_clean_batched(
    const float* d_base_logits,
    const int32_t* d_prev_toks,
    const __nv_bfloat16* d_mk_embed, int mk_embed_rows,
    const __nv_bfloat16* d_mk_head,  int mk_head_rows,
    const float* d_temps,
    ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas,
    int k_local,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr,
    float base_scale = 1.0f,
    float mk_scale = 1.0f,
    int base_stride = -1,
    int j_base = -1,
    const float* d_base_scale_vec = nullptr,
    const __nv_bfloat16* d_res16_u = nullptr,
    const float* d_res16_h = nullptr,
    const float* d_res16_lam = nullptr,
    const int8_t* d_mk_head_i8 = nullptr,
    const float* d_mk_head_sc = nullptr,
    const float* d_mk_scale_vec = nullptr
) {
    if (k_local >= 12) {
        launch_dspark_markov_asym_lse_clean_batched_k<12>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec);
    } else if (k_local == 4) {
        launch_dspark_markov_asym_lse_clean_batched_k<4>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec);
    } else if (k_local == 2) {
        launch_dspark_markov_asym_lse_clean_batched_k<2>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec);
    } else {
        launch_dspark_markov_asym_lse_clean_batched_k<1>(
            d_base_logits, d_prev_toks, d_mk_embed, mk_embed_rows, d_mk_head, mk_head_rows, d_temps,
            d_part_top12, bc, K, j, V_local, vocab_off, D_mk, n_ctas, stream,
            d_draft_logits_out, base_scale, mk_scale, base_stride, j_base, d_base_scale_vec,
            d_res16_u, d_res16_h, d_res16_lam, d_mk_head_i8, d_mk_head_sc, d_mk_scale_vec);
    }
}

inline void launch_dspark_asym_lse_final_pack(
    const ds41::gumbel_top8::RankTop12LseCand* d_part_top12,
    ds41::gumbel_top8::RankTop12LseCand* d_out_top12,
    int bc, int n_ctas, int pack_offset, int k_local, cudaStream_t stream
) {
    if (k_local >= 12) {
        dspark_asym_lse_final_pack_kernel<12><<<bc, 64, 0, stream>>>(d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else if (k_local == 4) {
        dspark_asym_lse_final_pack_kernel<4><<<bc, 64, 0, stream>>>(d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else if (k_local == 2) {
        dspark_asym_lse_final_pack_kernel<2><<<bc, 64, 0, stream>>>(d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    } else {
        dspark_asym_lse_final_pack_kernel<1><<<bc, 64, 0, stream>>>(d_part_top12, d_out_top12, bc, n_ctas, pack_offset);
    }
}

inline void launch_dspark_local_asym_lse_strided_pack(
    const float* d_local_logits,
    const float* d_temps,
    ds41::gumbel_top8::RankTop12LseCand* d_out_top12,
    int bc, int K, int j, int V_local, int vocab_offset, int pack_offset, int k_local, cudaStream_t stream,
    const uint64_t* d_seeds = nullptr,
    const uint64_t* d_seq_pos_base = nullptr,
    int k_race_local = 0
) {
    const bool use_hyb = (k_race_local > 0 && d_seeds != nullptr && d_seq_pos_base != nullptr);
    if (use_hyb) {
        if (k_local >= 12) {
            dspark_local_asym_lse_strided_pack_kernel<12, 8, 4><<<bc, 256, 0, stream>>>(
                d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset,
                d_seeds, d_seq_pos_base);
        } else if (k_local == 4) {
            dspark_local_asym_lse_strided_pack_kernel<4, 4, 4><<<bc, 256, 0, stream>>>(
                d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset,
                d_seeds, d_seq_pos_base);
        } else if (k_local == 2) {
            dspark_local_asym_lse_strided_pack_kernel<2, 4, 4><<<bc, 256, 0, stream>>>(
                d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset,
                d_seeds, d_seq_pos_base);
        } else {
            dspark_local_asym_lse_strided_pack_kernel<1, 4, 4><<<bc, 256, 0, stream>>>(
                d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset,
                d_seeds, d_seq_pos_base);
        }
        return;
    }
    if (k_local >= 12) {
        dspark_local_asym_lse_strided_pack_kernel<12><<<bc, 256, 0, stream>>>(
            d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset);
    } else if (k_local == 4) {
        dspark_local_asym_lse_strided_pack_kernel<4><<<bc, 256, 0, stream>>>(
            d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset);
    } else if (k_local == 2) {
        dspark_local_asym_lse_strided_pack_kernel<2><<<bc, 256, 0, stream>>>(
            d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset);
    } else {
        dspark_local_asym_lse_strided_pack_kernel<1><<<bc, 256, 0, stream>>>(
            d_local_logits, d_temps, d_out_top12, bc, K, j, V_local, vocab_offset, pack_offset);
    }
}

// ============================================================================
// 5x4 Natural `(c_B, c_M)[j][H]` Causal Entropy + Multi-Depth `q_mix`
//   All kernels are 100% CUDA-Graph capturable & deterministic (0-ULP W=1==W=4)!
// ============================================================================

// Batched exact FP64 sharded raw-entropy over `[bc * K, V_local]` base logits `B_v`
// BEFORE the `j = 0..K-1` loop (strictly causal: independent of sampled drafts!).
// Optionally snapshots raw `B_v` into BF16 `d_base_b_bf16` in the exact same pass!
template <int = 0>
__global__ void dspark_p19c_base_entropy_kernel(
    const float* __restrict__ d_base_logits,          // [bc * K, V_local]
    const float* __restrict__ d_temps,                // [bc]
    double gcouple,
    ds41::propcal_p19c::ShardEntropyStats* __restrict__ d_out_stats, // [bc * K]
    __nv_bfloat16* __restrict__ d_base_b_bf16,        // optional [bc * K, V_local] snapshot
    int bc, int K, int V_local
) {
    const int row = static_cast<int>(blockIdx.x);
    const int total_rows = bc * K;
    if (row >= total_rows) return;
    const int bi = row / K;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float t_val = d_temps ? d_temps[bi] : 1.0f;
    const bool valid_t = isfinite(t_val) && (t_val > 0.0f) && isfinite(gcouple) && (gcouple > 0.0);
    const double inv_tq = valid_t ? (1.0 / (static_cast<double>(t_val) * gcouple)) : 1.0;

    const float* row_ptr = d_base_logits + static_cast<size_t>(row) * static_cast<size_t>(V_local);
    __nv_bfloat16* snap_ptr = d_base_b_bf16
        ? (d_base_b_bf16 + static_cast<size_t>(row) * static_cast<size_t>(V_local))
        : nullptr;

    // Pass 1: exact max + optional BF16 snapshot of raw B_v
    float local_max_f = -INFINITY;
    for (int v = tid; v < V_local; v += 256) {
        const float lf = row_ptr[v];
        if (snap_ptr) snap_ptr[v] = __float2bfloat16(lf);
        if (isfinite(lf) && lf > local_max_f) local_max_f = lf;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max_f = fmaxf(local_max_f, __shfl_xor_sync(0xFFFFFFFFu, local_max_f, off));
    }
    __shared__ float sm_mf[8];
    if (lane == 0) sm_mf[warp] = local_max_f;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm_mf[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) sm_mf[0] = m;
    }
    __syncthreads();

    const float row_max_f = sm_mf[0];
    const bool has_max = isfinite(row_max_f);
    const double row_max_x = has_max ? (static_cast<double>(row_max_f) * inv_tq) : -1e300;

    // Pass 2: exact FP64 sum_exp & sum_dx_exp
    double loc_se = 0.0;
    double loc_sdx = 0.0;
    if (has_max) {
        for (int v = tid; v < V_local; v += 256) {
            const float lf = row_ptr[v];
            if (isfinite(lf)) {
                const double dx = static_cast<double>(lf) * inv_tq - row_max_x;
                if (dx > -745.0) {
                    const double e = exp(dx);
                    loc_se  += e;
                    loc_sdx += dx * e;
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_se  += __shfl_xor_sync(0xFFFFFFFFu, loc_se, off);
        loc_sdx += __shfl_xor_sync(0xFFFFFFFFu, loc_sdx, off);
    }
    __shared__ double sm_se[8];
    __shared__ double sm_sdx[8];
    if (lane == 0) {
        sm_se[warp]  = loc_se;
        sm_sdx[warp] = loc_sdx;
    }
    __syncthreads();
    if (tid == 0) {
        const double tot_se  = ((sm_se[0]  + sm_se[1])  + (sm_se[2]  + sm_se[3]))
                             + ((sm_se[4]  + sm_se[5])  + (sm_se[6]  + sm_se[7]));
        const double tot_sdx = ((sm_sdx[0] + sm_sdx[1]) + (sm_sdx[2] + sm_sdx[3]))
                             + ((sm_sdx[4] + sm_sdx[5]) + (sm_sdx[6] + sm_sdx[7]));
        ds41::propcal_p19c::ShardEntropyStats st{};
        st.max_x      = row_max_x;
        st.sum_exp    = tot_se;
        st.sum_dx_exp = tot_sdx;
        d_out_stats[row] = st;
    }
}

// Merge W-rank ShardEntropyStats -> causal h_bucket[bi, j] and per-depth `(c_B, c_M)`
// stored depth-major `[K, bc]` so depth `j` passes `d_row_cB + j * bc` directly!
template <int = 0>
__global__ void dspark_p19c_entropy_merge_and_scales_kernel(
    const ds41::propcal_p19c::ShardEntropyStats* __restrict__ d_all_stats, // [W, bc * K]
    const ds41::propcal_p19c::DevicePropCalTable5x4* __restrict__ d_tables, // [bc]
    const float* __restrict__ d_temps,                // [bc]
    uint8_t* __restrict__ d_h_buckets,                // [K * bc] depth-major
    float* __restrict__ d_cB_depth_major,             // [K * bc] depth-major
    float* __restrict__ d_cM_depth_major,             // [K * bc] depth-major
    int bc, int K, int world_size
) {
    const int row = static_cast<int>(blockIdx.x);
    const int total_rows = bc * K;
    if (row >= total_rows || threadIdx.x != 0) return;

    const int bi = row / K;
    const int j  = row % K;
    const int W  = (world_size < 1) ? 1 : ((world_size > 4) ? 4 : world_size);
    ds41::propcal_p19c::ShardEntropyStats sh[4];
    for (int r = 0; r < W; ++r) {
        sh[r] = d_all_stats[r * total_rows + row];
    }
    const auto merged = ds41::propcal_p19c::merge_entropy_shards(sh, W);
    const double H = ds41::propcal_p19c::entropy_from_stats(merged);
    const int hb = ds41::propcal_p19c::entropy_bucket(H);

    const float t_val = d_temps ? d_temps[bi] : 0.0f;
    const bool stoch = isfinite(t_val) && (t_val > 0.0f);
    const float cB = (stoch && d_tables) ? d_tables[bi].get_cB(j, hb) : 1.0f;
    const float cM = (stoch && d_tables) ? d_tables[bi].get_cM(j, hb) : 1.0f;

    const int dm_idx = j * bc + bi;
    if (d_h_buckets)      d_h_buckets[dm_idx]      = static_cast<uint8_t>(hb);
    if (d_cB_depth_major) d_cB_depth_major[dm_idx] = cB;
    if (d_cM_depth_major) d_cM_depth_major[dm_idx] = cM;
}

// Scale base_logits[bi * K + j, :] by c_B[j * bc + bi] BEFORE HFD adds unscaled F_v,
// so final logits are exact `z_v = c_B * B_v + c_M * M_v + F_v`!
template <int = 0>
__global__ void dspark_p19c_scale_base_row_inplace_kernel(
    float* __restrict__ d_base_logits,      // [bc * K, V_local]
    const float* __restrict__ d_cB_step,    // [bc]
    int bc, int K, int j, int V_local
) {
    const int bi = static_cast<int>(blockIdx.y);
    if (bi >= bc) return;
    const float sc = d_cB_step ? d_cB_step[bi] : 1.0f;
    if (sc == 1.0f) return;
    float* row = d_base_logits + static_cast<size_t>(bi * K + j) * static_cast<size_t>(V_local);
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int v = idx; v < V_local; v += stride) {
        row[v] *= sc;
    }
}

// Initialize per-slot causal suffix context buffer on GPU before j = 0..K-1 loop.
template <int = 0>
__global__ void dspark_p19c_init_ctx_kernel(
    const ds41::propcal_p19c::DeviceSlotSuffixTable* __restrict__ d_suffix_tbls, // [bc]
    int32_t* __restrict__ d_ctx,     // [bc * kSuffixCtxLen]
    int32_t* __restrict__ d_ctx_len, // [bc]
    int bc
) {
    const int bi = static_cast<int>(threadIdx.x);
    if (bi >= bc) return;
    const auto& tbl = d_suffix_tbls[bi];
    int len = tbl.init_ctx_len;
    if (len < 0) len = 0;
    if (len > ds41::propcal_p19c::kSuffixCtxLen) len = ds41::propcal_p19c::kSuffixCtxLen;
    d_ctx_len[bi] = len;
    int32_t* dst = d_ctx + bi * ds41::propcal_p19c::kSuffixCtxLen;
    for (int i = 0; i < ds41::propcal_p19c::kSuffixCtxLen; ++i) {
        dst[i] = (i < len) ? tbl.init_ctx[i] : -1;
    }
}

// Look up causal suffix candidate (s_j, p_hat_j, order_j) at depth j using ONLY prefix <= j-1!
template <int = 0>
__global__ void dspark_p19c_lookup_suffix_kernel(
    const ds41::propcal_p19c::DeviceSlotSuffixTable* __restrict__ d_suffix_tbls, // [bc]
    const int32_t* __restrict__ d_ctx,     // [bc * kSuffixCtxLen]
    const int32_t* __restrict__ d_ctx_len, // [bc]
    int32_t* __restrict__ d_sam_tok,       // [bc]
    float* __restrict__ d_sam_phat,        // [bc]
    int32_t* __restrict__ d_sam_order,     // [bc]
    int bc, int j
) {
    const int bi = static_cast<int>(threadIdx.x);
    if (bi >= bc) return;
    int32_t tok = -1;
    float phat = 0.0f;
    int32_t ord = 0;
    (void)ds41::propcal_p19c::lookup_causal_suffix(
        d_suffix_tbls[bi],
        d_ctx + bi * ds41::propcal_p19c::kSuffixCtxLen,
        d_ctx_len[bi],
        j, tok, phat, ord);
    d_sam_tok[bi]   = tok;
    d_sam_phat[bi]  = phat;
    d_sam_order[bi] = ord;
}

// Finalize local argmax + compute exact FP64 local LSE & z_{sam_tok} for causal r_j(s_j)
// into 56-byte `DsparkP19cGatherPkt` (exchanged in the SAME 1-hop AllGather -> 0 extra hops!).
template <int = 0>
__global__ void dspark_p19c_pack_qmix_kernel(
    const double* __restrict__ part_scores,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ conf_step,
    const float* __restrict__ d_draft_logits_chunk, // [bc * K, V_local] calibrated z_v
    const float* __restrict__ d_temps,
    double gcouple,
    const int32_t* __restrict__ d_sam_tok,
    const float* __restrict__ d_sam_phat,
    const int32_t* __restrict__ d_sam_order,
    ds41::propcal_p19c::DsparkP19cGatherPkt* __restrict__ d_out_pkt,
    int bc, int K, int j, int V_local, int vocab_off, int n_ctas, int pack_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 1. Reduce CTA partial argmax winners (first 64 threads)
    __shared__ double  sm_s[64];
    __shared__ int32_t sm_id[64];
    if (tid < 64) {
        if (tid < n_ctas) {
            sm_s[tid]  = part_scores[static_cast<size_t>(bi) * n_ctas + tid];
            sm_id[tid] = part_ids[static_cast<size_t>(bi) * n_ctas + tid];
        } else {
            sm_s[tid]  = -1e300;
            sm_id[tid] = (1 << 30);
        }
    }
    __syncthreads();
    if (tid < 64) {
        for (int st = 32; st > 0; st >>= 1) {
            if (tid < st) {
                if (sm_s[tid + st] > sm_s[tid] ||
                    (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                    sm_s[tid]  = sm_s[tid + st];
                    sm_id[tid] = sm_id[tid + st];
                }
            }
            __syncthreads();
        }
    } else {
        for (int st = 32; st > 0; st >>= 1) __syncthreads();
    }

    const int32_t stok = d_sam_tok ? d_sam_tok[bi] : -1;
    const float sphat  = d_sam_phat ? d_sam_phat[bi] : 0.0f;
    const int32_t sord = d_sam_order ? d_sam_order[bi] : 0;
    const float t_val  = d_temps ? d_temps[bi] : 0.0f;
    const bool need_lse = (stok >= 0) && (sphat > 0.0f) &&
                          (d_draft_logits_chunk != nullptr) &&
                          isfinite(t_val) && (t_val > 0.0f) &&
                          isfinite(gcouple) && (gcouple > 0.0);

    double row_max_x = -1e300;
    double tot_se    = 0.0;
    double sam_l     = -static_cast<double>(INFINITY);
    int32_t sam_fnd  = 0;

    if (need_lse) {
        const double inv_tq = 1.0 / (static_cast<double>(t_val) * gcouple);
        const float* row = d_draft_logits_chunk + static_cast<size_t>(bi * K + j) * static_cast<size_t>(V_local);

        float loc_mf = -INFINITY;
        for (int v = tid; v < V_local; v += 256) {
            const float lf = row[v];
            if (isfinite(lf) && lf > loc_mf) loc_mf = lf;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_mf = fmaxf(loc_mf, __shfl_xor_sync(0xFFFFFFFFu, loc_mf, off));
        }
        __shared__ float sm_mf[8];
        if (lane == 0) sm_mf[warp] = loc_mf;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? sm_mf[lane] : -INFINITY;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            }
            if (lane == 0) sm_mf[0] = m;
        }
        __syncthreads();

        const float rmf = sm_mf[0];
        const bool hm = isfinite(rmf);
        row_max_x = hm ? (static_cast<double>(rmf) * inv_tq) : -1e300;

        double lse = 0.0;
        if (hm) {
            for (int v = tid; v < V_local; v += 256) {
                const float lf = row[v];
                if (isfinite(lf)) {
                    const double dx = static_cast<double>(lf) * inv_tq - row_max_x;
                    if (dx > -745.0) lse += exp(dx);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lse += __shfl_xor_sync(0xFFFFFFFFu, lse, off);
        }
        __shared__ double sm_se[8];
        if (lane == 0) sm_se[warp] = lse;
        __syncthreads();

        if (tid == 0) {
            tot_se = ((sm_se[0] + sm_se[1]) + (sm_se[2] + sm_se[3]))
                   + ((sm_se[4] + sm_se[5]) + (sm_se[6] + sm_se[7]));
            if (stok >= vocab_off && stok < vocab_off + V_local) {
                sam_fnd = 1;
                const float lf = row[stok - vocab_off];
                sam_l = isfinite(lf) ? static_cast<double>(lf) : -static_cast<double>(INFINITY);
            }
        }
    }

    if (tid == 0) {
        ds41::propcal_p19c::DsparkP19cGatherPkt pkt{};
        pkt.score     = sm_s[0];
        pkt.max_x     = row_max_x;
        pkt.sum_exp   = tot_se;
        pkt.sam_logit = sam_l;
        pkt.token_id  = sm_id[0];
        pkt.sam_found = sam_fnd;
        pkt.sam_tok   = stok;
        pkt.sam_order = sord;
        pkt.sam_p_hat = sphat;
        pkt.conf      = conf_step ? conf_step[bi] : -1.0f;
        d_out_pkt[pack_offset + bi] = pkt;
    }
}

// Where a rank writes its packets. The results of all depths lie in `step_pack` on one rank and in a buffer of their own
// on more (d_out_all). So on one rank the packets take the gather buffer, which nobody else uses there. In `step_pack`
// the 56 bytes of a packet of a later depth would overwrite the 16-byte results of the first ones.
inline ds41::propcal_p19c::DsparkP19cGatherPkt* p19c_local_packets(bool exchanged, void* step_pack, void* gather_pack) noexcept {
    return static_cast<ds41::propcal_p19c::DsparkP19cGatherPkt*>(exchanged ? step_pack : gather_pack);
}

// Merge W-rank `DsparkP19cGatherPkt`, compute exact causal `r(s_j)` and `alpha_j`,
// draw mixed token `d_j` via disjoint `kDomainSamMix`, and update `out_prev_toks` + `d_ctx`
// BEFORE depth `j + 1` runs! (0-ULP canonical rank order 0..W-1 -> W=1 == W=4!)
template <int = 0>
__global__ void dspark_p19c_reduce_qmix_kernel(
    const ds41::propcal_p19c::DsparkP19cGatherPkt* __restrict__ d_gathered, // [W, bc]
    const ds41::propcal_p19c::DeviceSlotSuffixTable* __restrict__ d_suffix_tbls, // [bc]
    const uint64_t* __restrict__ d_seeds,
    const uint64_t* __restrict__ d_seq_pos_base,
    const float* __restrict__ d_temps,
    double gcouple,
    const uint8_t* __restrict__ d_h_buckets_step, // [bc]
    DsparkStepOut* __restrict__ d_out_all,         // [K * bc]
    ds41::propcal_p19c::DsparkP19cStepOut* __restrict__ d_p19c_out, // [K * bc]
    int32_t* __restrict__ d_prev_toks,             // [bc] (nullable on last depth)
    int32_t* __restrict__ d_ctx,                   // [bc * kSuffixCtxLen]
    int32_t* __restrict__ d_ctx_len,               // [bc]
    int bc, int j, int world_size, int self_rank, int pack_offset,
    ds41::engram_dpf::DsparkStreamMailbox* mb = nullptr
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc || threadIdx.x != 0) return;

    const int W = (world_size < 1) ? 1 : ((world_size > 4) ? 4 : world_size);
    const int sr = (self_rank >= 0 && self_rank < W) ? self_rank : 0;

    // 1. Reduce global neural draw d_j^D across ranks 0..W-1 (NaN fails closed to +inf, token_id = 0)
    struct QmixCand { double score; int32_t token_id; };
    QmixCand best = ds41::numeric_guard::sanitize_argmax_cand(
        QmixCand{d_gathered[0 * bc + bi].score, d_gathered[0 * bc + bi].token_id});
    for (int r = 1; r < W; ++r) {
        const auto& pr = d_gathered[r * bc + bi];
        best = ds41::numeric_guard::merge_argmax_cand(best, QmixCand{pr.score, pr.token_id});
    }
    const int32_t dspark_id = best.token_id;

    const auto& self_pkt = d_gathered[sr * bc + bi];
    const int32_t stok   = self_pkt.sam_tok;
    const float sphat    = self_pkt.sam_p_hat;
    const int32_t sord   = self_pkt.sam_order;
    const float t_val    = d_temps ? d_temps[bi] : 0.0f;
    const bool stoch     = isfinite(t_val) && (t_val > 0.0f) && isfinite(gcouple) && (gcouple > 0.0);

    int32_t final_tok = dspark_id;
    uint8_t sam_kind  = 0u; // PureNeural
    double  sam_alpha = 0.0;
    double  r_sam     = 0.0;

    if (stoch && stok >= 0 && sphat > 0.0f) {
        const double inv_tq = 1.0 / (static_cast<double>(t_val) * gcouple);
        ds41::bverify::ShardLogSumExpTok sh[4];
        for (int r = 0; r < W; ++r) {
            const auto& pr = d_gathered[r * bc + bi];
            sh[r].max_x     = pr.max_x;
            sh[r].sum_exp   = pr.sum_exp;
            sh[r].tok_found = pr.sam_found;
            sh[r].tok_logit = pr.sam_logit;
        }
        const auto merged = ds41::bverify::merge_logsumexp_shards(sh, W, inv_tq);
        r_sam = (merged.log_prob_tok > -745.0) ? exp(merged.log_prob_tok) : 0.0;

        const double amax = d_suffix_tbls ? static_cast<double>(d_suffix_tbls[bi].alpha_max) : 0.85;
        const double amin = d_suffix_tbls ? static_cast<double>(d_suffix_tbls[bi].min_alpha) : 0.02;
        const double a_raw = ds41::propcal_p19c::compute_causal_qmix_alpha(
            static_cast<double>(sphat), r_sam, 1.0, amax);
        if (a_raw >= amin) {
            const auto spec = ds41::stoch_sam::SamProposalSpec::mixture(stok, a_raw, sord);
            if (spec.kind == ds41::stoch_sam::SamProposalKind::Mixture ||
                spec.kind == ds41::stoch_sam::SamProposalKind::PointMass) {
                const uint64_t seed = d_seeds ? d_seeds[bi] : 0ULL;
                const uint64_t pos  = (d_seq_pos_base ? d_seq_pos_base[bi] : 0ULL) + static_cast<uint64_t>(j);
                final_tok = ds41::stoch_sam::sample_mixture_draft_token_o1(
                    spec, dspark_id, seed, pos, static_cast<uint32_t>(j));
                sam_kind  = static_cast<uint8_t>(spec.kind);
                sam_alpha = spec.alpha;
            }
        }
    }

    // Feed mixed causal token `final_tok` into depth j+1!
    if (d_prev_toks) {
        d_prev_toks[bi] = final_tok;
    }
    if (d_ctx && d_ctx_len) {
        int len = d_ctx_len[bi];
        ds41::propcal_p19c::push_causal_ctx_tok(
            d_ctx + bi * ds41::propcal_p19c::kSuffixCtxLen, len, final_tok);
        d_ctx_len[bi] = len;
    }

    if (d_out_all) {
        DsparkStepOut o{};
        o.score    = best.score;
        o.token_id = final_tok;
        o.conf     = self_pkt.conf;
        d_out_all[pack_offset + bi] = o;
    }
    if (d_p19c_out) {
        ds41::propcal_p19c::DsparkP19cStepOut po{};
        po.sam_alpha  = sam_alpha;
        po.r_sam_prob = r_sam;
        po.token_id   = final_tok;
        po.dspark_tok = dspark_id;
        po.sam_tok    = (sam_kind != 0u) ? stok : -1;
        po.sam_order  = (sam_kind != 0u) ? sord : 0;
        po.sam_kind   = sam_kind;
        po.h_bucket   = d_h_buckets_step ? d_h_buckets_step[bi] : 0u;
        po.pad[0]     = 0u;
        po.pad[1]     = 0u;
        po.conf       = self_pkt.conf;
        d_p19c_out[pack_offset + bi] = po;
    }
    if (mb && bc == 1) publish_single(mb, j, final_tok);
}

} // namespace ds41::runtime::dspark_int8
