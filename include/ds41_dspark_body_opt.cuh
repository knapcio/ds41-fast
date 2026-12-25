#pragma once

// ============================================================================
// include/ds41_dspark_body_opt.cuh — Pass 15D Modernized 3-Layer DSpark Body,
//   Noise-Row Deduplication, Fused mHC/Shared/MoE (`E=128, topk=3`), &
//   Compact 2064 B Top-256 Sorted Shortlist Merge (Blackwell GB10 sm_121a)
//
// Guarantees:
//   - 100% lossless / 0-ULP bit-exact parity across B = 1, 4, 8, 16, K = 5, 7:
//       * Layer-0 Noise-Row Deduplication (`B + 1` rows instead of `B * K`
//         before Layer-0 RoPE -> 2.5x–4.71x less Layer-0 pre-RoPE work, 0 diffs!)
//       * Fused DSpark mHC + RMSNorm + MXFP8 Quant (36 unfused mHC launches ->
//         6 fused post-update+norm+quant + 6 fused 192-CTA Split-8 proj+Sinkhorn
//         + 1 dedup entry launch; fixes 1-3 CTA C4/C8/C16 mHC stall!)
//       * Fused DSpark Shared Expert (`w1+w3+SwiGLU+quant -> w2`, 5 -> 2 launches,
//         full M = 1..128 support) + Fast DSpark Routed MoE (`E=128, topk=3`,
//         reusing `ds41_decode_moe_opt.cuh` + TOPK=3 self-resetting ticketed
//         in-place W2 combine -> 255+ GB/s, ZERO `pair_out_f32` DRAM spill!)
//       * Compact 2064 B Top-256 Sorted Shortlist Merge (`DsparkShortlistRow256`,
//         `launch_dspark_shortlist_merge4` — 0-byte exact to winner-search!)
//   - 100% CUDA-Graph capture safe (self-resetting arrival/ticket counters,
//     dynamic `*d_num_active` work-stealing, zero host syncs).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_dspark_packed_head.hpp"
#include "ds41_pack.h"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_dspark_diet_cuda.cuh"
#include "ds41_dspark_expert_wait.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ds41::dspark_body_opt {

namespace detail {

using ds41::decode_fused::detail::cp_async_16b_pol;
using ds41::decode_fused::detail::cp_async_commit;
using ds41::decode_fused::detail::cp_async_wait0;
using ds41::decode_fused::detail::cp_async_wait_n;
using ds41::decode_fused::detail::evict_first_pol;
using ds41::decode_fused::detail::evict_last_pol;
using ds41::decode_fused::detail::float_to_fp8_e4m3;
using ds41::decode_fused::detail::ld_cg_f32;
using ds41::decode_fused::detail::ld_u4_pol;
using ds41::decode_fused::detail::ldmatrix_x4;
using ds41::decode_fused::detail::load_dense_elem;
using ds41::decode_fused::detail::mma_m16n8k16_bf16;
using ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3;
using ds41::decode_fused::detail::ue8m0_from_amax_fp8;
using ds41::decode_fused::detail::ue8m0_to_float;
using ds41::decode_fused::detail::ue8m0_to_inv_float;

using ds41::decode_moe_opt::detail::decode_row_scales_k;
using ds41::decode_moe_opt::detail::expand_8fp4_to_mxf8f6f4_b;
using ds41::decode_moe_opt::detail::ld_acquire_gpu_u32;
using ds41::decode_moe_opt::detail::ld_f4_cg_pol;
using ds41::decode_moe_opt::detail::load_u32_unaligned;
using ds41::decode_moe_opt::detail::mma_m16n8k32_e4m3_e2m1_bid;
using ds41::decode_moe_opt::detail::st_f4_cg_pol;
using ds41::decode_moe_opt::detail::st_f4_pol;
using ds41::decode_moe_opt::detail::st_release_gpu_u32;

using ds41::prim::fp8_e4m3_to_float;

__device__ __forceinline__ float4 ld_cg_f32x4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int dedup_src_row(int m, int B, int blk) {
    const int b = m / blk;
    const int j = m - b * blk;
    return (j == 0) ? b : B;
}

__device__ __forceinline__ void twosum_f32(float& hi, float& lo, float x) {
    const float s = __fadd_rn(hi, x);
    const float v = __fsub_rn(s, hi);
    const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x, v));
    hi = s;
    lo = __fadd_rn(lo, e);
}

// Returns non-zero if either BF16 in `w` has exponent < 2^-62 or >= 2^64 (square could underflow/overflow FP32).
__device__ __forceinline__ uint32_t bf16_pair_sq_unsafe(uint32_t w) {
    const uint32_t a0 = w & 0x7FFFu;
    const uint32_t a1 = (w >> 16) & 0x7FFFu;
    const uint32_t b0 = (a0 != 0u) & ((a0 - 0x2080u) >= 0x3F00u);
    const uint32_t b1 = (a1 != 0u) & ((a1 - 0x2080u) >= 0x3F00u);
    return b0 | b1;
}

// 0-ULP half-warp (16 lanes) Sinkhorn-20 reading Split-8 partials `[M, 24, 8]` + `rsqrt[M]`
__device__ __forceinline__ void mhc_split8_sinkhorn_halfwarp16(
    int m, int hw_lane, int lbase, unsigned hmask,
    const float* __restrict__ split_scratch, // [M, 24, 8]
    const float* __restrict__ rsqrt_vals,    // [M]
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    const float sc0 = load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = load_dense_elem(hc_scale, scale_dtype, 2);
    const float rsq = rsqrt_vals[m];
    auto load_mx = [&](int j) -> float {
        const float4* sp4 = reinterpret_cast<const float4*>(
            split_scratch + (static_cast<size_t>(m) * 24 + j) * 8);
        const float4 p0 = ld_cg_f32x4(sp4 + 0);
        const float4 p1 = ld_cg_f32x4(sp4 + 1);
        return (((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w))) * rsq;
    };

    if (hw_lane < 4) {
        const float b_pre  = load_dense_elem(hc_base, base_dtype, hw_lane);
        const float b_post = load_dense_elem(hc_base, base_dtype, 4 + hw_lane);
        const float z_pre  = load_mx(hw_lane) * sc0 + b_pre;
        const float z_post = load_mx(4 + hw_lane) * sc1 + b_post;
        out_pre[m * 4 + hw_lane]  = (1.0f / (1.0f + expf(-z_pre))) + kHcEps;
        out_post[m * 4 + hw_lane] = 2.0f / (1.0f + expf(-z_post));
    }

    const int r = hw_lane >> 2;
    const int c = hw_lane & 3;
    const int r_base = lbase + (r << 2);
    float v = load_mx(8 + hw_lane) * sc2 + load_dense_elem(hc_base, base_dtype, 8 + hw_lane);

    {
        const float r0 = __shfl_sync(hmask, v, r_base + 0);
        const float r1 = __shfl_sync(hmask, v, r_base + 1);
        const float r2 = __shfl_sync(hmask, v, r_base + 2);
        const float r3 = __shfl_sync(hmask, v, r_base + 3);
        const float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        const float e0 = __shfl_sync(hmask, ev, r_base + 0);
        const float e1 = __shfl_sync(hmask, ev, r_base + 1);
        const float e2 = __shfl_sync(hmask, ev, r_base + 2);
        const float e3 = __shfl_sync(hmask, ev, r_base + 3);
        v = ev / (e0 + e1 + e2 + e3) + kHcEps;
    }
    {
        const float c0 = __shfl_sync(hmask, v, lbase + 0 + c);
        const float c1 = __shfl_sync(hmask, v, lbase + 4 + c);
        const float c2 = __shfl_sync(hmask, v, lbase + 8 + c);
        const float c3 = __shfl_sync(hmask, v, lbase + 12 + c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(hmask, v, r_base + 0);
        const float r1 = __shfl_sync(hmask, v, r_base + 1);
        const float r2 = __shfl_sync(hmask, v, r_base + 2);
        const float r3 = __shfl_sync(hmask, v, r_base + 3);
        v /= (r0 + r1 + r2 + r3 + kHcEps);

        const float c0 = __shfl_sync(hmask, v, lbase + 0 + c);
        const float c1 = __shfl_sync(hmask, v, lbase + 4 + c);
        const float c2 = __shfl_sync(hmask, v, lbase + 8 + c);
        const float c3 = __shfl_sync(hmask, v, lbase + 12 + c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + hw_lane] = v;
}

} // namespace detail

// ============================================================================
// SECTION 1: Noise-Row Deduplication Scatter & Fused RoPE Helpers (0-ULP Exact)
//   DSpark block rows are `[anchor_b, noise, noise, ..., noise]` for each
//   slot `b in [0..B-1]`. Layer-0 pre-RoPE ops compute on ONLY `B + 1` rows:
//     - `dedup[0..B-1]` = anchor tokens for slots `0..B-1`
//     - `dedup[B]`      = shared noise token for ALL `B * (blk - 1)` noise slots!
// ============================================================================

// Zero-extra-pass fused Dedup Scatter + Tail-64 RoPE for Layer-0 `Q_local [B+1, H_local, D] -> [B*blk, H_local, D]`.
// 0-ULP bit-exact to a plain BF16 row scatter + `rt_rope_tail64_bf16_kernel`!
__global__ void dspark_dedup_scatter_rope_tail64_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_dedup, // [B + 1, H_local, D] (D = 512)
    const int32_t* __restrict__ positions,     // [B * blk]
    const float* __restrict__ freqs32,         // [32]
    __nv_bfloat16* __restrict__ q_full,        // [B * blk, H_local, D]
    int B, int blk, int H_local, int D
) {
    const int m = static_cast<int>(blockIdx.y);
    const int hd = static_cast<int>(blockIdx.x);
    const int M_d = B * blk;
    if (m >= M_d || hd >= H_local) return;

    const int tid = static_cast<int>(threadIdx.x); // 64 threads = 1 uint4/thread for D=512!
    const int src_m = detail::dedup_src_row(m, B, blk);
    const __nv_bfloat16* src = q_dedup + (static_cast<size_t>(src_m) * H_local + hd) * D;
    __nv_bfloat16* dst       = q_full  + (static_cast<size_t>(m)     * H_local + hd) * D;

    const int n8 = D >> 3;           // 64 for D=512
    const int rope_u4 = (D - 64) >> 3; // 56 for D=512
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4       = reinterpret_cast<uint4*>(dst);
    const float pos_f = static_cast<float>(__ldg(positions + m));

    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 v = __ldg(s4 + i);
        if (i >= rope_u4) {
            const int pbase = (i - rope_u4) * 4;
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float sn, cs;
                sincosf(pos_f * __ldg(freqs32 + pbase + k), &sn, &cs);
                const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
                const __nv_bfloat162 rot = __floats2bfloat162_rn(
                    __fmaf_rn(cs, fv.x, -__fmul_rn(sn, fv.y)),
                    __fmaf_rn(cs, fv.y,  __fmul_rn(sn, fv.x)));
                words[k] = *reinterpret_cast<const uint32_t*>(&rot);
            }
            v = make_uint4(words[0], words[1], words[2], words[3]);
        }
        d4[i] = v;
    }
}

// Zero-extra-pass fused Dedup Scatter + KV RMSNorm + Tail-64 RoPE + FP8 QDQ for Layer-0 `draft_kv`.
// Reads `[B+1, 512]`, writes `[B*blk, 512]`. 0-ULP bit-exact to scatter + `rt_dspark_kv_norm_rope_qdq_scatter_kernel`!
__global__ void dspark_dedup_kv_norm_rope_qdq_kernel(
    const __nv_bfloat16* __restrict__ kv_dedup, // [B + 1, 512]
    const void* __restrict__ kv_norm_w,         // [512]
    uint32_t kv_norm_dtype,
    const int32_t* __restrict__ positions,      // [B * blk]
    const float* __restrict__ freqs32,          // [32]
    __nv_bfloat16* __restrict__ kv_full,        // [B * blk, 512]
    int B, int blk, float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int M_d = B * blk;
    if (row >= M_d) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int src_m = detail::dedup_src_row(row, B, blk);

    const __nv_bfloat16* xm = kv_dedup + static_cast<size_t>(src_m) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ double sm_sq[256];

    const __nv_bfloat16 b0 = __ldg(xm + tid);
    const __nv_bfloat16 b1 = __ldg(xm + tid + 256);
    sm_x[tid]       = b0;
    sm_x[tid + 256] = b1;
    const double v0 = static_cast<double>(__bfloat162float(b0));
    const double v1 = static_cast<double>(__bfloat162float(b1));
    sm_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_sq[tid] += sm_sq[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_sq[0] / static_cast<double>(kHeadDim) + static_cast<double>(eps)));

    {
        const float w0 = detail::load_dense_elem(kv_norm_w, kv_norm_dtype, tid);
        const float w1 = detail::load_dense_elem(kv_norm_w, kv_norm_dtype, tid + 256);
        sm_x[tid]       = __float2bfloat16(w0 * (__bfloat162float(b0) * inv_rms));
        sm_x[tid + 256] = __float2bfloat16(w1 * (__bfloat162float(b1) * inv_rms));
    }
    __syncthreads();

    const int pos = __ldg(positions + row);
    if (tid < 32) {
        const float angle = static_cast<float>(pos) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();

    __nv_bfloat16* dst = kv_full + static_cast<size_t>(row) * kHeadDim;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = wid + pass * 8;
        const int d = kb * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
        const float sc = detail::ue8m0_to_float(s);
        const float inv_s = detail::ue8m0_to_inv_float(s);
        const uint8_t q = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
        dst[d] = __float2bfloat16(detail::fp8_e4m3_to_float(q) * sc);
    }
}

// Fused Layer-0 Dedup `wq_b + Scatter + Tail-64 RoPE` (`[B+1, qr] x [H_local*512, qr]^T -> [B*blk, H_local, 512]`):
// Computes MXFP8 MMA on ONLY `M_ded = B + 1` rows, then directly emits RoPE-rotated `q_full[B*blk]` from registers!
// Eliminates `q_ded` DRAM round-trip AND eliminates the separate scatter+RoPE launch (0-ULP bit-exact!).
template <int M_SUB, int N_WARPS = 4, int K_BLKS_STEP = 8, int STAGES = 2>
__global__ __launch_bounds__(M_SUB * N_WARPS * 32, (M_SUB == 1 ? 4 : 2))
void dspark_dedup_wq_b_rope_kernel(
    const uint8_t* __restrict__ A_fp8,   // [B + 1, K]
    const uint8_t* __restrict__ A_scale, // [B + 1, K / 32]
    const uint8_t* __restrict__ W_fp8,   // [N, K] (N = H_local * 512)
    const uint8_t* __restrict__ W_scale, // [N / 32, K / 32]
    const int32_t* __restrict__ positions, // [B * blk]
    const float* __restrict__ freqs32,     // [32]
    __nv_bfloat16* __restrict__ Q_full,    // [B * blk, N]
    int B, int blk, int N, int K, int w_row_off
) {
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILE = N_WARPS * 8; // 32
    constexpr int K_U4   = K_BLKS_STEP * 2;
    constexpr int THREADS = M_SUB * N_WARPS * 32;
    constexpr int SWZ_MASK = (K_U4 >= 16) ? 7 : 3;

    const int M_ded = B + 1;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (n_cta >= N) return;
    const int m_valid = min(M_TILE, M_ded);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = warp_id / N_WARPS, nw = warp_id - mw * N_WARPS;
    const int k_blocks = K >> 5;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][N_TILE][K_U4];
    __shared__               uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * K_U4; u += THREADS) {
            const int r = m_valid + (u / K_U4), c = u - (r - m_valid) * K_U4;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_TILE - m_valid) * K_BLKS_STEP; u += THREADS) {
            const int r = m_valid + (u / K_BLKS_STEP), s = u - (r - m_valid) * K_BLKS_STEP;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    const int ws_row = (w_row_off + n_cta) >> 5;
    const int tot_b_full = N_TILE * K_U4;
    auto issue_stage = [&](int kb0, int st) {
        const int rem = min(K_BLKS_STEP, k_blocks - kb0), rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int u = tid; u < tot_b_full; u += THREADS) {
                const int lr  = (K_U4 == 16) ? (u >> 4) : (u / K_U4);
                const int c16 = (K_U4 == 16) ? (u & 15) : (u - lr * K_U4);
                detail::cp_async_16b_pol(&smB[st][lr][c16 ^ (lr & SWZ_MASK)],
                                         W_fp8 + static_cast<size_t>(w_row_off + n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
            }
            for (int u = tid; u < m_valid * K_U4; u += THREADS) {
                const int r   = (K_U4 == 16) ? (u >> 4) : (u / K_U4);
                const int c16 = (K_U4 == 16) ? (u & 15) : (u - r * K_U4);
                detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & SWZ_MASK)],
                                         A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16, el);
            }
        } else {
            for (int u = tid; u < N_TILE * rem_u4; u += THREADS) {
                const int lr = u / rem_u4, c16 = u - lr * rem_u4;
                detail::cp_async_16b_pol(&smB[st][lr][c16 ^ (lr & SWZ_MASK)],
                                         W_fp8 + static_cast<size_t>(w_row_off + n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
            }
            for (int u = tid; u < m_valid * rem_u4; u += THREADS) {
                const int r = u / rem_u4, c16 = u - r * rem_u4;
                detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & SWZ_MASK)],
                                         A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16, el);
            }
        }
        detail::cp_async_commit();
        for (int u = tid; u < m_valid * rem; u += THREADS) {
            const int r = u / rem, s = u - r * rem;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(r) * k_blocks + kb0 + s);
        }
        if (tid < rem) smSFB[st][tid] = __ldg(W_scale + static_cast<size_t>(ws_row) * k_blocks + kb0 + tid);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ar = mw * 16 + (lane & 15), a_lc = lane >> 4;
    const int r0_sc = mw * 16 + g, sfa_row = (t & 1) ? (r0_sc + 8) : r0_sc, col_w = nw * 8 + g;
    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step % STAGES, nxt_step = step + (STAGES - 1), kb0 = step * K_BLKS_STEP;
        const int rem = min(K_BLKS_STEP, k_blocks - kb0);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            detail::cp_async_wait_n<1>();
        } else detail::cp_async_wait0();
        __syncthreads();
        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & SWZ_MASK)]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & SWZ_MASK)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & SWZ_MASK)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & SWZ_MASK)]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & SWZ_MASK)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & SWZ_MASK)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    const int gr0 = mw * 16 + g, gr1 = gr0 + 8;
    const int c0 = n_cta + nw * 8 + t * 2;
    const int dim_in_head = c0 & (kHeadDim - 1);
    const bool do_rope = (dim_in_head >= kHeadDim - 64);
    const float fr = do_rope ? __ldg(freqs32 + ((dim_in_head - (kHeadDim - 64)) >> 1)) : 0.0f;

    auto emit_dedup_row = [&](int r_ded, float v0, float v1) {
        const __nv_bfloat162 raw = __floats2bfloat162_rn(v0, v1);
        const float2 fv = __bfloat1622float2(raw);
        if (r_ded < B) {
            const int dst_m = r_ded * blk;
            __nv_bfloat162 out = raw;
            if (do_rope) {
                float sn, cs;
                sincosf(static_cast<float>(__ldg(positions + dst_m)) * fr, &sn, &cs);
                out = __floats2bfloat162_rn(__fmaf_rn(cs, fv.x, -__fmul_rn(sn, fv.y)),
                                            __fmaf_rn(cs, fv.y,  __fmul_rn(sn, fv.x)));
            }
            *reinterpret_cast<__nv_bfloat162*>(Q_full + static_cast<size_t>(dst_m) * N + c0) = out;
        } else if (r_ded == B) {
            // Broadcast noise row to ALL `B * (blk - 1)` noise slots directly from registers!
            for (int b = 0; b < B; ++b) {
                for (int j = 1; j < blk; ++j) {
                    const int dst_m = b * blk + j;
                    __nv_bfloat162 out = raw;
                    if (do_rope) {
                        float sn, cs;
                        sincosf(static_cast<float>(__ldg(positions + dst_m)) * fr, &sn, &cs);
                        out = __floats2bfloat162_rn(__fmaf_rn(cs, fv.x, -__fmul_rn(sn, fv.y)),
                                                    __fmaf_rn(cs, fv.y,  __fmul_rn(sn, fv.x)));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(Q_full + static_cast<size_t>(dst_m) * N + c0) = out;
                }
            }
        }
    };
    if (gr0 < M_ded) emit_dedup_row(gr0, d0, d1);
    if (gr1 < M_ded) emit_dedup_row(gr1, d2, d3);
}

// Fused Inverse Tail-64 RoPE + MXFP8 Quant on `o_local [M, H_local, 512]` -> `(act_fp8, act_sc)`.
// Eliminates separate `rt_rope_tail64_bf16_kernel(inv=true)` + `launch_act_quant_mxfp8` (1 DRAM read, 0-ULP!).
__global__ void dspark_inv_rope_tail64_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ o_local, // [M, H_local, 512]
    const int32_t* __restrict__ positions,     // [M]
    const float* __restrict__ freqs32,         // [32]
    uint8_t* __restrict__ out_fp8,             // [M, H_local * 512]
    uint8_t* __restrict__ out_sc,              // [M, H_local * 16]
    int M, int H_local
) {
    // Grid: dim3(H_local, M), Block: 128 threads = 16 groups of 8 threads (4 elems/thread = 512 dims!)
    const int hd = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int grp = tid >> 3;                      // 0..15 (16 MXFP8 blocks of 32 per head!)
    const int sub = tid & 7;                       // 0..7 (4 BF16s per thread = 2 pairs!)
    const int d4  = grp * 32 + sub * 4;            // 0..508

    const size_t row_off = (static_cast<size_t>(m) * H_local + hd) * kHeadDim;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(o_local + row_off + d4));
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);

    if (grp >= 14) { // dims 448..511 = tail-64 inverse RoPE!
        const int p0 = (d4 - (kHeadDim - 64)) >> 1;
        const float pos_f = static_cast<float>(__ldg(positions + m));
        {
            float sn, cs;
            sincosf(pos_f * __ldg(freqs32 + p0), &sn, &cs);
            sn = -sn;
            const float2 v = __bfloat1622float2(b0);
            b0 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                       __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
        }
        {
            float sn, cs;
            sincosf(pos_f * __ldg(freqs32 + p0 + 1), &sn, &cs);
            sn = -sn;
            const float2 v = __bfloat1622float2(b1);
            b1 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                       __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
        }
    }

    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const unsigned qmask = 0xFFu << (tid & 24);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));

    const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
    const float inv_s = detail::ue8m0_to_inv_float(s);
    const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
    const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
    const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
    const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(out_fp8 + row_off + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) {
        out_sc[(static_cast<size_t>(m) * H_local + hd) * 16 + grp] = s;
    }
}

// ============================================================================
// SECTION 2: Fused DSpark mHC + RMSNorm + MXFP8 Quant Kernels (0-ULP Exact!)
//   Replaces 36 unfused mHC launches across 3 DSpark layers with:
//     - 1 Layer-0 dedup entry launch (`embed + h4 + rsqrt + attn_norm + fp8`)
//     - 6 High-BW 192-CTA Split-8 `mhc_proj + last-CTA Sinkhorn-20` launches
//       (fixes baseline's 1-3 CTA stall at C4/C8/C16, reads `hc_fn` ONCE!)
//     - 6 Fused `post_update + rsqrt + pre_mix + RMSNorm + MXFP8 quant` launches
//       (Layer-0 Attn uses `DEDUP_IN=true` -> zero `h4_a` scatter; Layer-2 FFN
//        fuses `final_norm` + optional `x_pre_out` for confidence head!)
// ============================================================================

// Layer-0 Entry: 1-launch fused `embed + 4-stream h4 + exact rsqrt + attn_norm + MXFP8 quant` on `M_in = B + 1` rows!
__global__ __launch_bounds__(256, 2) void dspark_dedup_embed_mhc_init_norm_quant_kernel(
    const int32_t* __restrict__ token_ids, // [M_in] (`[anchor_0..B-1, noise_tok]`)
    const void* __restrict__ embed_w,      // [vocab_size, H]
    uint32_t embed_dtype,
    const void* __restrict__ norm_w,       // [H]
    uint32_t norm_dtype,
    __nv_bfloat16* __restrict__ h4_out,    // [M_in, 4, H]
    float* __restrict__ out_rsqrt,         // [M_in]
    __nv_bfloat16* __restrict__ x_norm_out,// [M_in, H]
    uint8_t* __restrict__ act_fp8_out,     // [M_in, H]
    uint8_t* __restrict__ act_sc_out,      // [M_in, H / 32]
    int M_in, int H, int vocab_size, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_in) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n8 = H >> 3; // 640

    int tok = __ldg(token_ids + m);
    if (tok < 0 || tok >= vocab_size) tok = 0;

    __shared__ __align__(16) __nv_bfloat16 sm_emb[kHiddenSize];
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float sm_inv_rms;

    uint4* sm_e4 = reinterpret_cast<uint4*>(sm_emb);
    uint4* sm_x4 = reinterpret_cast<uint4*>(sm_x);
    const size_t h4_base = static_cast<size_t>(m) * 4 * H;
    uint4* h4_0 = reinterpret_cast<uint4*>(h4_out + h4_base + 0 * H);
    uint4* h4_1 = reinterpret_cast<uint4*>(h4_out + h4_base + 1 * H);
    uint4* h4_2 = reinterpret_cast<uint4*>(h4_out + h4_base + 2 * H);
    uint4* h4_3 = reinterpret_cast<uint4*>(h4_out + h4_base + 3 * H);

    double d_sq_x = 0.0;
    if (embed_dtype == ds41::pack::DTYPE_BF16) {
        const uint4* emb4 = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(embed_w) + static_cast<size_t>(tok) * H);
        for (int i = tid; i < n8; i += 256) {
            const uint4 v = __ldg(emb4 + i);
            sm_e4[i] = v;
            h4_0[i] = v; h4_1[i] = v; h4_2[i] = v; h4_3[i] = v;
            // Exact match to `rt_mhc_pre_mix_rmsnorm_kernel` with `pre_mix = [1, 0, 0, 0]`:
            const uint32_t a[4] = {v.x, v.y, v.z, v.w};
            uint32_t ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[k]));
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    1.0f * f.x + 0.0f * f.x + 0.0f * f.x + 0.0f * f.x,
                    1.0f * f.y + 0.0f * f.y + 0.0f * f.y + 0.0f * f.y);
                ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                d_sq_x += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                        + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            sm_x4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        const float* embf = static_cast<const float*>(embed_w) + static_cast<size_t>(tok) * H;
        for (int i = tid; i < n8; i += 256) {
            uint32_t ew[4], ow[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int d = i * 8 + k * 2;
                const __nv_bfloat162 e2 = __halves2bfloat162(
                    __float2bfloat16(__ldg(embf + d)), __float2bfloat16(__ldg(embf + d + 1)));
                ew[k] = *reinterpret_cast<const uint32_t*>(&e2);
                const float2 f = __bfloat1622float2(e2);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    1.0f * f.x + 0.0f * f.x + 0.0f * f.x + 0.0f * f.x,
                    1.0f * f.y + 0.0f * f.y + 0.0f * f.y + 0.0f * f.y);
                ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                d_sq_x += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                        + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            const uint4 ev = make_uint4(ew[0], ew[1], ew[2], ew[3]);
            sm_e4[i] = ev;
            h4_0[i] = ev; h4_1[i] = ev; h4_2[i] = ev; h4_3[i] = ev;
            sm_x4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    }
    __syncthreads();

    // Exact `rt_mhc_rsqrt_kernel` order over `4 * H` (`n8_h4 = 2560`) from SMEM -> 0-ULP FP64 match!
    const int n8_h4 = (4 * H) >> 3;
    double d_sq_h4 = 0.0;
    for (int i = tid; i < n8_h4; i += 256) {
        int r = i;
        if (r >= 3 * n8) r -= 3 * n8;
        else if (r >= 2 * n8) r -= 2 * n8;
        else if (r >= n8) r -= n8;
        const uint4 v = sm_e4[r];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        d_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        d_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        d_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        d_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) { sm_w_h4[wid] = d_sq_h4; sm_w_x[wid] = d_sq_x; }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0]+sm_w_h4[1]+sm_w_h4[2]+sm_w_h4[3]+sm_w_h4[4]+sm_w_h4[5]+sm_w_h4[6]+sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0]+sm_w_x[1]+sm_w_x[2]+sm_w_x[3]+sm_w_x[4]+sm_w_x[5]+sm_w_x[6]+sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_norm_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    const int grp_id = tid >> 3;
    const int grp_ln = tid & 7;
    const unsigned qmask = 0xFFu << (tid & 24);
    for (int b = grp_id; b < n_blks; b += 32) {
        const int d4 = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float2 fw0, fw1;
        if (norm_dtype == ds41::pack::DTYPE_BF16) {
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(norm_w) + d4));
            fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        } else {
            const float* nw = static_cast<const float*>(norm_w) + d4;
            fw0 = make_float2(__ldg(nw + 0), __ldg(nw + 1));
            fw1 = make_float2(__ldg(nw + 2), __ldg(nw + 3));
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        *reinterpret_cast<uint2*>(dst + d4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
        const float inv_s = detail::ue8m0_to_inv_float(s);
        const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

// Pass 31A: for multiple row tiles, stream ordering publishes the partials
// to one group of eight half-warps per tile. Preserve the split reduction,
// lane assignments and Sinkhorn iterations of the small-M last CTA.
__global__ void dspark_sinkhorn_tiles_kernel(
    const float* split_scratch, const float* rsqrt_vals,
    const void* hc_scale, uint32_t scale_dtype, const void* hc_base, uint32_t base_dtype,
    float* out_pre, float* out_post, float* out_comb, int M
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.x) * 8 + (tid >> 4);
    if (m >= M) return;
    const int base = tid & 16;
    detail::mhc_split8_sinkhorn_halfwarp16(
        m, tid & 15, base, base ? 0xFFFF0000u : 0x0000FFFFu, split_scratch, rsqrt_vals,
        hc_scale, scale_dtype, hc_base, base_dtype, out_pre, out_post, out_comb);
}

// High-BW 192-CTA (`24 x 8` = 4 CTAs/SM exact!) Split-8 mHC Projection + Last-CTA Sinkhorn-20.
// Supports BOTH `F32` and `BF16` `hc_fn [24, 20480]`, ALL `M = 1..96`, reads `hc_fn` ONCE from DRAM!
// 100% strictly batch-invariant across ALL `M` (identical 5-iter FMA + 4-warp + 8-split tree -> 0-ULP!).
template <bool FN_IS_BF16, int M_BLK = 8>
__global__ __launch_bounds__(128, 4) void dspark_mhc_project_sinkhorn_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, H4] (H4 = 20480)
    const void* __restrict__ hc_fn_ptr,        // [24, H4] FP32 or BF16
    const float* __restrict__ rsqrt_vals,      // [M]
    float* __restrict__ split_scratch,         // [M, 24, 8]
    uint32_t* __restrict__ arrive_ctr,         // [1] zero-init, self-resetting
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,               // [M, 4]
    float* __restrict__ out_post,              // [M, 4]
    float* __restrict__ out_comb,              // [M, 16]
    int M, int H4
) {
    constexpr int SPLIT_K = 8;
    constexpr int THREADS = 128;
    constexpr int N_WARPS = 4;
    const int j  = static_cast<int>(blockIdx.x); // 0..23
    const int sk = static_cast<int>(blockIdx.z); // 0..7
    if (j >= 24 || sk >= SPLIT_K) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n4      = H4 >> 2;             // 5120
    const int chunk   = n4 / SPLIT_K;        // 640 float4s (= 10 KB F32 or 5 KB BF16)
    const int i_beg   = sk * chunk;
    const uint2* h_base2 = reinterpret_cast<const uint2*>(h4);
    const uint64_t ef = detail::evict_first_pol();

    __shared__ float sm_w_red[M_BLK][N_WARPS];

    if (M <= M_BLK) {
        // Fast register-only path for small M (`M <= 8`: C1 K=5/7, C4 dedup M=5): ZERO SMEM staging!
        float acc[M_BLK];
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) acc[mi] = 0.0f;

        if constexpr (!FN_IS_BF16) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                static_cast<const float*>(hc_fn_ptr) + static_cast<size_t>(j) * H4);
            uint4 wu_cur = detail::ld_u4_pol(w_u4 + i_beg + tid, ef);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                uint4 wu_nxt;
                if (it + 1 < 5) wu_nxt = detail::ld_u4_pol(w_u4 + i_beg + tid + (it + 1) * THREADS, ef);
                const float4 wv = *reinterpret_cast<const float4*>(&wu_cur);
                const int c = i_beg + tid + it * THREADS;
                #pragma unroll
                for (int mi = 0; mi < M_BLK; ++mi) {
                    if (mi < M) {
                        const uint2 hv = __ldg(h_base2 + static_cast<size_t>(mi) * n4 + c);
                        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                        acc[mi] = fmaf(h0.x, wv.x, fmaf(h0.y, wv.y, acc[mi]));
                        acc[mi] = fmaf(h1.x, wv.z, fmaf(h1.y, wv.w, acc[mi]));
                    }
                }
                if (it + 1 < 5) wu_cur = wu_nxt;
            }
        } else {
            const uint2* w_u2 = reinterpret_cast<const uint2*>(
                static_cast<const __nv_bfloat16*>(hc_fn_ptr) + static_cast<size_t>(j) * H4);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int c = i_beg + tid + it * THREADS;
                const uint2 wu = __ldg(w_u2 + c);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                #pragma unroll
                for (int mi = 0; mi < M_BLK; ++mi) {
                    if (mi < M) {
                        const uint2 hv = __ldg(h_base2 + static_cast<size_t>(mi) * n4 + c);
                        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                        acc[mi] = fmaf(h0.x, w0.x, fmaf(h0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(h1.x, w1.x, fmaf(h1.y, w1.y, acc[mi]));
                    }
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) sm_w_red[mi][warp_id] = v;
            }
        }
        __syncthreads();
        if (tid < M) {
            split_scratch[(static_cast<size_t>(tid) * 24 + j) * SPLIT_K + sk] =
                (sm_w_red[tid][0] + sm_w_red[tid][1]) + (sm_w_red[tid][2] + sm_w_red[tid][3]);
        }
    } else {
        // Multi-tile path for `M = 9..96` (C4/C8/C16): stage the 10 KB (F32) or 5 KB (BF16) `hc_fn` slice
        // ONCE in SMEM at full 4-CTA/SM occupancy, reusing across ALL `M` tokens (0-ULP & 1x DRAM read!).
        __shared__ __align__(16) uint4 smW_f32[640];
        if constexpr (!FN_IS_BF16) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                static_cast<const float*>(hc_fn_ptr) + static_cast<size_t>(j) * H4) + i_beg;
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int idx = it * THREADS + tid;
                smW_f32[idx] = detail::ld_u4_pol(w_u4 + idx, ef);
            }
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(hc_fn_ptr) + static_cast<size_t>(j) * H4) + (i_beg >> 1);
            for (int idx = tid; idx < 320; idx += THREADS) {
                smW_f32[idx] = detail::ld_u4_pol(w_u4 + idx, ef);
            }
        }
        __syncthreads();

        const uint2* smW_bf2 = reinterpret_cast<const uint2*>(smW_f32);
        for (int m_base = 0; m_base < M; m_base += M_BLK) {
            const int m_cnt = min(M_BLK, M - m_base);
            float acc[M_BLK];
            #pragma unroll
            for (int mi = 0; mi < M_BLK; ++mi) acc[mi] = 0.0f;

            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int lc = it * THREADS + tid;
                const int c  = i_beg + lc;
                float2 w0, w1;
                if constexpr (!FN_IS_BF16) {
                    const uint4 wu = smW_f32[lc];
                    const float4 wf = *reinterpret_cast<const float4*>(&wu);
                    w0 = make_float2(wf.x, wf.y);
                    w1 = make_float2(wf.z, wf.w);
                } else {
                    const uint2 wu = smW_bf2[lc];
                    w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
                    w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
                }
                #pragma unroll
                for (int mi = 0; mi < M_BLK; ++mi) {
                    if (mi < m_cnt) {
                        const uint2 hv = __ldg(h_base2 + static_cast<size_t>(m_base + mi) * n4 + c);
                        const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                        const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                        acc[mi] = fmaf(h0.x, w0.x, fmaf(h0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(h1.x, w1.x, fmaf(h1.y, w1.y, acc[mi]));
                    }
                }
            }

            #pragma unroll
            for (int mi = 0; mi < M_BLK; ++mi) {
                if (mi < m_cnt) {
                    float v = acc[mi];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                    if (lane == 0) sm_w_red[mi][warp_id] = v;
                }
            }
            __syncthreads();
            if (tid < m_cnt) {
                split_scratch[(static_cast<size_t>(m_base + tid) * 24 + j) * SPLIT_K + sk] =
                    (sm_w_red[tid][0] + sm_w_red[tid][1]) + (sm_w_red[tid][2] + sm_w_red[tid][3]);
            }
            if (m_base + M_BLK < M) __syncthreads();
        }
        // The large-M launcher supplies the separate tiled finalizer.
        if (!arrive_ctr) return;
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
        sm_is_last = ds41::prim::last_arrival_gpu(arrive_ctr, total_ctas) ? 1 : 0;
    }
    __syncthreads();
    if (!sm_is_last) return;

    // Single-tile fast path or explicitly fused caller.
    const int hw_idx  = tid >> 4;
    const int hw_lane = tid & 15;
    const int lbase   = lane & 16;
    const unsigned hmask = lbase ? 0xFFFF0000u : 0x0000FFFFu;
    for (int m = hw_idx; m < M; m += 8) {
        detail::mhc_split8_sinkhorn_halfwarp16(
            m, hw_lane, lbase, hmask, split_scratch, rsqrt_vals,
            hc_scale, scale_dtype, hc_base, base_dtype,
            out_pre, out_post, out_comb);
    }
}

// Fused Post-Update + Next rsqrt + Pre-Mix + RMSNorm + MXFP8 Quant (256T, 1 CTA/token, 0-ULP exact!)
// Supports:
//   - `DEDUP_IN = true`: reads `h4_in, hc_post, hc_comb, next_pre_mix` from dedup row `(m%blk==0)?(m/blk):B`
//     (eliminates Layer-0 `h4_a` scatter completely!)
//   - `WRITE_FP8 = false` & `WRITE_X_PRE = true`: Layer-2 final collapse + `final_norm` + `x_pre_out`!
template <bool SubOutIsBf16 = false, bool DEDUP_IN = false, bool WRITE_FP8 = true, bool WRITE_X_PRE = false>
__global__ __launch_bounds__(256, 2) void dspark_mhc_post_update_norm_quant_256t_kernel(
    const __nv_bfloat16* __restrict__ h4_in,       // [M or B+1, 4, H]
    const void* __restrict__ sub_out_ptr,          // [M, H] FP32 or BF16
    const float* __restrict__ hc_post,             // [M or B+1, 4]
    const float* __restrict__ hc_comb,             // [M or B+1, 16]
    const float* __restrict__ next_pre_mix,        // [M or B+1, 4]
    const void* __restrict__ next_norm_w,          // [H]
    uint32_t next_norm_dtype,
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, H] (nullable if final collapse doesn't need h4_out)
    float* __restrict__ out_rsqrt,                 // [M] (nullable on final layer)
    __nv_bfloat16* __restrict__ x_out,             // [M, H]
    uint8_t* __restrict__ act_fp8_out,             // [M, H] (used when WRITE_FP8)
    uint8_t* __restrict__ act_sc_out,              // [M, H/32] (used when WRITE_FP8)
    __nv_bfloat16* __restrict__ x_pre_out,         // [M, H] (used when WRITE_X_PRE)
    int M, int B, int blk, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int src_m = DEDUP_IN ? detail::dedup_src_row(m, B, blk) : m;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const size_t in_base  = static_cast<size_t>(src_m) * 4 * H;
    const size_t out_base = static_cast<size_t>(m) * 4 * H;
    const int n8 = H >> 3; // 640

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ float  sm_hc[24];
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float  sm_inv_rms;

    if (tid < 16)      sm_hc[tid] = hc_comb[static_cast<size_t>(src_m) * 16 + tid];
    else if (tid < 20) sm_hc[tid] = hc_post[static_cast<size_t>(src_m) * 4 + (tid - 16)];
    else if (tid < 24) sm_hc[tid] = next_pre_mix[static_cast<size_t>(src_m) * 4 + (tid - 20)];
    __syncthreads();

    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + in_base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + in_base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + in_base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + in_base + 3 * H);
    uint4* out0 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 0 * H) : nullptr;
    uint4* out1 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 1 * H) : nullptr;
    uint4* out2 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 2 * H) : nullptr;
    uint4* out3 = h4_out ? reinterpret_cast<uint4*>(h4_out + out_base + 3 * H) : nullptr;
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);
    uint4* pre4 = (WRITE_X_PRE && x_pre_out != nullptr)
        ? reinterpret_cast<uint4*>(x_pre_out + static_cast<size_t>(m) * H)
        : nullptr;

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    float h4_hi = 0.0f, h4_lo = 0.0f;
    float x_hi  = 0.0f, x_lo  = 0.0f;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            c00*s0.x + c10*s1.x + c20*s2.x + c30*s3.x + p0*sub_p.x,
            c00*s0.y + c10*s1.y + c20*s2.y + c30*s3.y + p0*sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            c01*s0.x + c11*s1.x + c21*s2.x + c31*s3.x + p1*sub_p.x,
            c01*s0.y + c11*s1.y + c21*s2.y + c31*s3.y + p1*sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            c02*s0.x + c12*s1.x + c22*s2.x + c32*s3.x + p2*sub_p.x,
            c02*s0.y + c12*s1.y + c22*s2.y + c32*s3.y + p2*sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            c03*s0.x + c13*s1.x + c23*s2.x + c33*s3.x + p3*sub_p.x,
            c03*s0.y + c13*s1.y + c23*s2.y + c33*s3.y + p3*sub_p.y);
        r0 = *reinterpret_cast<const uint32_t*>(&b0); r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2); r3 = *reinterpret_cast<const uint32_t*>(&b3);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1),
                     f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        if (out_rsqrt != nullptr) {
            const uint32_t bad = detail::bf16_pair_sq_unsafe(r0) | detail::bf16_pair_sq_unsafe(r1) |
                                 detail::bf16_pair_sq_unsafe(r2) | detail::bf16_pair_sq_unsafe(r3);
            if (__builtin_expect(bad == 0u, 1)) {
                detail::twosum_f32(h4_hi, h4_lo, f0.x * f0.x); detail::twosum_f32(h4_hi, h4_lo, f0.y * f0.y);
                detail::twosum_f32(h4_hi, h4_lo, f1.x * f1.x); detail::twosum_f32(h4_hi, h4_lo, f1.y * f1.y);
                detail::twosum_f32(h4_hi, h4_lo, f2.x * f2.x); detail::twosum_f32(h4_hi, h4_lo, f2.y * f2.y);
                detail::twosum_f32(h4_hi, h4_lo, f3.x * f3.x); detail::twosum_f32(h4_hi, h4_lo, f3.y * f3.y);
            } else {
                d_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
                d_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
                d_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
                d_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
            }
        }
        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            pm0*f0.x + pm1*f1.x + pm2*f2.x + pm3*f3.x,
            pm0*f0.y + pm1*f1.y + pm2*f2.y + pm3*f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        if (__builtin_expect(detail::bf16_pair_sq_unsafe(rx_out) == 0u, 1)) {
            detail::twosum_f32(x_hi, x_lo, bxf.x * bxf.x);
            detail::twosum_f32(x_hi, x_lo, bxf.y * bxf.y);
        } else {
            d_sq_x += static_cast<double>(bxf.x) * static_cast<double>(bxf.x) + static_cast<double>(bxf.y) * static_cast<double>(bxf.y);
        }
    };

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i), v1 = __ldg(in1 + i), v2 = __ldg(in2 + i), v3 = __ldg(in3 + i);
            float2 sub0, sub1, sub2, sub3;
            if constexpr (SubOutIsBf16) {
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
                sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
                const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
                const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
                sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }
            uint4 o0, o1, o2, o3, ox;
            process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
            process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
            process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
            process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);
            if (out0 != nullptr) { out0[i] = o0; out1[i] = o1; out2[i] = o2; out3[i] = o3; }
            sm4[i] = ox;
            if (pre4 != nullptr) pre4[i] = ox;
        }
    }

    d_sq_h4 += static_cast<double>(h4_hi) + static_cast<double>(h4_lo);
    d_sq_x  += static_cast<double>(x_hi)  + static_cast<double>(x_lo);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) { sm_w_h4[wid] = d_sq_h4; sm_w_x[wid] = d_sq_x; }
    __syncthreads();

    if (tid == 0 && out_rsqrt != nullptr) {
        const double tot_h4 = sm_w_h4[0]+sm_w_h4[1]+sm_w_h4[2]+sm_w_h4[3]+sm_w_h4[4]+sm_w_h4[5]+sm_w_h4[6]+sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0]+sm_w_x[1]+sm_w_x[2]+sm_w_x[3]+sm_w_x[4]+sm_w_x[5]+sm_w_x[6]+sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    if constexpr (WRITE_FP8) {
        uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
        uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
        const int grp_id = tid >> 3, grp_ln = tid & 7;
        const unsigned qmask = 0xFFu << (tid & 24);
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int b = grp_id + it * 32;
            if (b < n_blks) {
                const int d4 = b * 32 + grp_ln * 4;
                const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
                const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 fw0, fw1;
                if (next_norm_dtype == ds41::pack::DTYPE_BF16) {
                    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(next_norm_w) + d4));
                    fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                    fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                } else {
                    const float* nw = static_cast<const float*>(next_norm_w) + d4;
                    fw0 = make_float2(__ldg(nw + 0), __ldg(nw + 1));
                    fw1 = make_float2(__ldg(nw + 2), __ldg(nw + 3));
                }
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
                *reinterpret_cast<uint2*>(dst + d4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                const float2 fv0 = __bfloat1622float2(b0), fv1 = __bfloat1622float2(b1);
                float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
                const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
                const float inv_s = detail::ue8m0_to_inv_float(s);
                const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
                const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
                const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
                const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
                *reinterpret_cast<uint32_t*>(fp8_row + d4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (grp_ln == 0) sc_row[b] = s;
            }
        }
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        if (next_norm_dtype == ds41::pack::DTYPE_BF16) {
            const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
            for (int i = tid; i < n8; i += 256) {
                const uint4 xv = sm4[i];
                const uint4 wv = __ldg(nw4 + i);
                const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t oa[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                    const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                    oa[k] = *reinterpret_cast<const uint32_t*>(&b2);
                }
                dst4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            }
        } else {
            const float* nw = static_cast<const float*>(next_norm_w);
            for (int d = tid; d < H; d += 256) {
                dst[d] = __float2bfloat16(__ldg(nw + d) * (__bfloat162float(sm_x[d]) * inv_rms));
            }
        }
    }
}

// ============================================================================
// SECTION 3: Fused DSpark Shared Expert (`w1+w3+SwiGLU+quant -> w2`, M=1..128)
//   & Fast DSpark MoE (`E = 128, topk = 3`, 255+ GB/s, ZERO `pair_out` spill!)
// ============================================================================

// 3a. Multi-M (`M > 16`: C4 M=20, C8 M=40, C16 M=80) 144-CTA-per-M32-tile Fused Shared W1+W3+SwiGLU+FP8!
//     - Grid: `dim3((N / 8) * 2, (M + 31) / 32)` -> 144 CTAs at M=20 (reads W ONCE!), 288 at M=40, 432 at M=80!
//     - Self-resetting per-`(m_tile, nb)` arrival counter -> 100% CUDA-Graph safe!
//     - 0-ULP bit-exact to `shared_w1` + `shared_w3` + `rt_shared_swiglu_clamp_bf16` + `act_quant_mxfp8`!
template <int K_BLKS_STEP = 16, int STAGES = 2>
__global__ __launch_bounds__(128, 2)
void dspark_shared_w1w3_swiglu_quant_m32_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu,    // [2, M, N]
    uint32_t* __restrict__ blk_arrive, // [((M+31)/32) * (N/32)] zero-init, self-resetting
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_scale,
    int M, int N, int K
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    constexpr int M_TILE = 32, N_TILE = 8, K_U4 = K_BLKS_STEP * 2;
    constexpr int K_U4_SH = (K_BLKS_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH = (K_BLKS_STEP == 16) ? 4 : 3;
    constexpr int THREADS = 128;

    const int n_tiles8 = N >> 3;
    const int bid = static_cast<int>(blockIdx.x);
    const int mt  = static_cast<int>(blockIdx.y);
    const int m0  = mt * M_TILE;
    if (bid >= n_tiles8 * 2 || m0 >= M) return;

    const int m_valid = min(M_TILE, M - m0);
    const int is_w3 = (bid >= n_tiles8) ? 1 : 0;
    const int t8    = is_w3 ? (bid - n_tiles8) : bid;
    const int n_cta = t8 * 8;
    const int nb    = n_cta >> 5;
    const uint8_t* W_fp8 = is_w3 ? W3_fp8 : W1_fp8;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int k_blocks = K >> 5, n_blocks = N >> 5;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][N_TILE][K_U4];
    __shared__               uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * K_U4; u += THREADS) {
            const int r = m_valid + (u >> K_U4_SH), c = u & (K_U4 - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_TILE - m_valid) * K_BLKS_STEP; u += THREADS) {
            const int r = m_valid + (u >> K_SC_SH), s = u & (K_BLKS_STEP - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    auto issue_stage = [&](int kb0, int st) {
        #pragma unroll
        for (int u = tid; u < N_TILE * K_U4; u += THREADS) {
            const int lr = u >> K_U4_SH, c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(&smB[st][lr][c16 ^ (lr & 7)],
                                     W_fp8 + static_cast<size_t>(n_cta + lr) * K + kb0 * 32 + c16 * 16, ef);
        }
        for (int u = tid; u < m_valid * K_U4; u += THREADS) {
            const int r = u >> K_U4_SH, c16 = u & (K_U4 - 1);
            detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & 7)],
                                     A_fp8 + static_cast<size_t>(m0 + r) * K + kb0 * 32 + c16 * 16, el);
        }
        detail::cp_async_commit();
        for (int u = tid; u < m_valid * K_BLKS_STEP; u += THREADS) {
            const int r = u >> K_SC_SH, s = u & (K_BLKS_STEP - 1);
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m0 + r) * k_blocks + kb0 + s);
        }
        if (tid < K_BLKS_STEP) smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);

    // Warp 0 handles rows [0..15], Warp 1 handles rows [16..31] in parallel!
    const int ar = (warp_id * 16) + (lane & 15);
    const int a_lc = lane >> 4;
    const int sfa_row = (warp_id * 16) + ((t & 1) ? (g + 8) : g);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step % STAGES, nxt_step = step + (STAGES - 1);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < 2) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                detail::mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                                               smSFA[cur][sfa_row][kb_in], smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id < 2) {
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * N;
        const int c0 = n_cta + t * 2;
        const int r0 = warp_id * 16 + g;
        const int r1 = r0 + 8;
        if (r0 < m_valid) {
            dst_base[static_cast<size_t>(m0 + r0) * N + c0]     = d0;
            dst_base[static_cast<size_t>(m0 + r0) * N + c0 + 1] = d1;
        }
        if (r1 < m_valid) {
            dst_base[static_cast<size_t>(m0 + r1) * N + c0]     = d2;
            dst_base[static_cast<size_t>(m0 + r1) * N + c0 + 1] = d3;
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    const int arrive_idx = mt * n_blocks + nb;
    if (tid == 0) {
        sm_is_last = ds41::prim::last_arrival_gpu(blk_arrive + arrive_idx, 8u) ? 1 : 0;
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int n_blk_col = nb * 32 + lane;
    for (int mr = warp_id; mr < m_valid; mr += 4) {
        const int gm = m0 + mr;
        const float ga = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(gm) * N + n_blk_col)));
        const float ua = __bfloat162float(__float2bfloat16_rn(detail::ld_cg_f32(scratch_gu + static_cast<size_t>(M + gm) * N + n_blk_col)));
        const float g_c = fminf(ga, kSwiGluLimit), u_c = fmaxf(-kSwiGluLimit, fminf(ua, kSwiGluLimit));
        const float v = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g_c / (1.0f + expf(-g_c)), u_c)));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
        out_fp8[static_cast<size_t>(gm) * N + n_blk_col] =
            detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * detail::ue8m0_to_inv_float(s))));
        if (lane == 0) out_scale[static_cast<size_t>(gm) * n_blocks + nb] = s;
    }
}

// 3b. Fast DSpark BF16 TC Router GEMM (`E = 128`, `sqrt(softplus(dot))`, 0-ULP batch-invariant across M=1..96!)
template <int M_SUB>
__global__ __launch_bounds__(128, 4) void dspark_router_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [E, K]
    float* __restrict__ raw_scores,      // [M, E]
    int M, int E, int K
) {
    // Grid: dim3(E / 8, (M + M_TILE - 1) / M_TILE), Block: 128 threads = 4 warps!
    constexpr int M_TILE = M_SUB * 16;
    constexpr int N_TILE = 8;
    constexpr int K_STEP = 64; // 64 BF16s = 8 uint4s/row
    constexpr int SM_STRIDE = 72; // 64 + 8 pad (16B aligned, 0 bank conflicts)

    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    if (n_cta >= E || m_cta >= M) return;
    const int m_valid = min(M_TILE, M - m_cta);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const uint64_t ef = detail::evict_first_pol();
    const uint64_t el = detail::evict_last_pol();

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB[2][N_TILE][SM_STRIDE];

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * 8; u += 128) {
            const int r = m_valid + (u >> 3), c8 = u & 7;
            *reinterpret_cast<uint4*>(&smA[0][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smA[1][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_k64 = [&](int k0, int st) {
        // B: 8 rows * 8 uint4 = 64 copies
        if (tid < 64) {
            const int r = tid >> 3, c8 = tid & 7;
            detail::cp_async_16b_pol(&smB[st][r][c8 * 8], W + static_cast<size_t>(n_cta + r) * K + k0 + c8 * 8, ef);
        }
        // A: m_valid rows * 8 uint4
        for (int u = tid; u < m_valid * 8; u += 128) {
            const int r = u >> 3, c8 = u & 7;
            detail::cp_async_16b_pol(&smA[st][r][c8 * 8], X + static_cast<size_t>(m_cta + r) * K + k0 + c8 * 8, el);
        }
        detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = K / K_STEP;
    issue_k64(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_k64((step + 1) * K_STEP, nxt);
            detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < M_SUB) {
            const int wm = warp_id * 16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][g][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][g][ko + 8 + t * 2]);
                detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id < M_SUB) {
        auto act_fn = [](float v) -> float {
            const float sp = (v > 20.0f) ? v : log1pf(expf(v));
            return sqrtf(sp);
        };
        const int r0 = warp_id * 16 + g, r1 = r0 + 8;
        const int c0 = n_cta + t * 2;
        if (r0 < m_valid) {
            raw_scores[static_cast<size_t>(m_cta + r0) * E + c0 + 0] = act_fn(d0);
            raw_scores[static_cast<size_t>(m_cta + r0) * E + c0 + 1] = act_fn(d1);
        }
        if (r1 < m_valid) {
            raw_scores[static_cast<size_t>(m_cta + r1) * E + c0 + 0] = act_fn(d2);
            raw_scores[static_cast<size_t>(m_cta + r1) * E + c0 + 1] = act_fn(d3);
        }
    }
}

// C1 router. A single warp owns the full 16x8 fragment. Load the same
// BF16 pairs directly in MMA order, avoiding two CTA barriers per K=64.
// Invalid rows alias row zero and their accumulators are never stored.
template<int K>
__global__ void dspark_router_warp_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                           float* scores, int m, int e) {
    const int g = threadIdx.x >> 2, t = threadIdx.x & 3;
    const int n = blockIdx.x * 8;
    const auto* a = reinterpret_cast<const uint32_t*>(x) + t;
    const auto* a0 = a + (g < m ? g : 0) * (K/2);
    const auto* a1 = a + (g+8 < m ? g+8 : 0) * (K/2);
    const auto* b = reinterpret_cast<const uint32_t*>(w) + (n+g)*(K/2) + t;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 8
    for (int k = 0; k < K/2; k += 8) {
        detail::mma_m16n8k16_bf16(d0,d1,d2,d3,
            __ldg(a0+k),__ldg(a1+k),__ldg(a0+k+4),__ldg(a1+k+4),
            __ldg(b+k),__ldg(b+k+4));
    }
    auto act = [](float v) { return sqrtf(v > 20.f ? v : log1pf(expf(v))); };
    const int col = n + 2*t;
    if (g < m) {
        scores[g*e+col] = act(d0);
        scores[g*e+col+1] = act(d1);
    }
    if (g+8 < m) {
        scores[(g+8)*e+col] = act(d2);
        scores[(g+8)*e+col+1] = act(d3);
    }
}

// 3c. 1-CTA Fused Canonical Top-3 + Fast O(1) Parallel CSR Packer + `pair_slot` + `work_ctr` Reset (`E <= 128, topk = 3`)!
//     0-ULP bit-exact to `rt_router_topk_generic_canonical_kernel` + `rt_moe_pack_csr_generic_kernel`!
__global__ __launch_bounds__(256, 1) void dspark_router_topk3_csr_kernel(
    const float* __restrict__ raw_scores, // [M, E] (E <= 128)
    const void* __restrict__ gate_bias,   // [E]
    uint32_t bias_dtype,
    int32_t* __restrict__ out_ids,        // [M, 3]
    float* __restrict__ out_weights,      // [M, 3]
    int32_t* __restrict__ active_exp,     // [E]
    int32_t* __restrict__ expert_offs,    // [E + 1]
    int32_t* __restrict__ expert_rows,    // [M * 3]
    float* __restrict__ pair_rw,          // [M * 3]
    int32_t* __restrict__ tok_to_pairs,   // [M * 3]
    uint8_t* __restrict__ pair_slot,      // [M * 3] (slot in {0, 1, 2} for fused W2 combine!)
    int32_t* __restrict__ out_num_active, // [1]
    uint32_t* __restrict__ out_work_ctr,  // [2] reset to {0, 0} for W1W3 + W2!
    int M, int E
) {
    constexpr int TOPK = kDsparkTopK; // 3
    constexpr int MAX_M = kDsparkRouterRows;
    static_assert(MAX_M == 32 * kDsparkRouterWords);
    constexpr int MAX_E = kDsparkRoutedExperts; // 128
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   sm_bias[MAX_E];
    __shared__ int32_t sm_eids[MAX_M * TOPK];
    __shared__ float   sm_rw[MAX_M * TOPK];
    __shared__ unsigned sm_members[kDsparkRouterWords][MAX_E];
    __shared__ int32_t sm_cursor[MAX_E];

    if (tid < E) {
        sm_bias[tid] = detail::load_dense_elem(gate_bias, bias_dtype, tid);
        #pragma unroll
        for (int j = 0; j < kDsparkRouterWords; ++j) sm_members[j][tid] = 0;
    }
    if (tid < 2 && out_work_ctr != nullptr) out_work_ctr[tid] = 0u;
    __syncthreads();

    // 8 warps process `M` tokens in parallel (`E <= 128` -> 4 experts/lane!)
    const int n_tiles = (E + 31) >> 5;
    for (int m = wid; m < M; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * E;
        float r_reg[4], b_reg[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = t * 32 + lane;
            if (e < E) {
                const float r = __ldg(rs + e);
                r_reg[t] = r;
                b_reg[t] = r + sm_bias[e];
            } else {
                r_reg[t] = 0.0f;
                b_reg[t] = -1e30f;
            }
        }

        uint32_t used_mask = 0u;
        int32_t top_id[TOPK];
        float   top_r[TOPK];
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float   lb = -1e30f, lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tiles) {
                    const int ce = t * 32 + lane;
                    if (ce < E && (used_mask & (1u << t)) == 0u) {
                        const float cb = b_reg[t];
                        if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                    }
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            // NaNs never replace the local sentinel. Match the original
            // tie break, including +/-0, before broadcasting the raw score.
            const int key = p37d::score_key(__float_as_uint(lb),le);
            const int high = __reduce_max_sync(0xffffffffu,key);
            le = __reduce_min_sync(0xffffffffu,key == high ? le : INT32_MAX);
            lr = __shfl_sync(0xffffffffu,lr,le & 31);
#else
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
#endif
            if (le < E && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }

        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) denom += static_cast<double>(top_r[k]);
            // Sort 3 elements in ascending expert ID order (exact bubble order matching canonical!)
            #pragma unroll
            for (int i = 0; i < TOPK; ++i) {
                for (int j = i + 1; j < TOPK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            // The drafter only proposes tokens, so an invalid row is made safe but not reported.
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m, TOPK, E, false);
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                sm_eids[m * TOPK + k] = top_id[k];
                sm_rw[m * TOPK + k]   = w;
                if (out_ids != nullptr)     out_ids[m * TOPK + k] = top_id[k];
                if (out_weights != nullptr) out_weights[m * TOPK + k] = w;
            }
        }
    }
    __syncthreads();

    // Each expert occurs at most once per token. A bit per token gives
    // both a count and a deterministic scatter rank, without a cursor race.
    const int n_pairs = M * TOPK;
    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / TOPK;
        if (unsigned(e) < unsigned(E)) atomicOr(&sm_members[m >> 5][e],1u << (m & 31));
    }
    __syncthreads();

    // Scan four 32-expert groups in one warp. Pack pair and active
    // counts in separate 16-bit fields (at most 768 pairs, 128 experts).
    if (wid == 0) {
        int carry = 0;
        if (lane == 0) expert_offs[0] = 0;
        for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            int count = 0;
            if (e < E) {
                #pragma unroll
                for (int j = 0; j < kDsparkRouterWords; ++j) count += __popc(sm_members[j][e]);
            }
            int sum = count + ((count != 0) << 16);
            #pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int prev = __shfl_up_sync(0xffffffffu,sum,d);
                if (lane >= d) sum += prev;
            }
            sum += carry;
            if (count) {
                const int end = sum & 65535, active = sum >> 16;
                sm_cursor[e] = end - count;
                active_exp[active-1] = e;
                expert_offs[active] = end;
            }
            carry = __shfl_sync(0xffffffffu,sum,31);
        }
        const int active = carry >> 16;
        if (lane == 0) *out_num_active = active;
        for (int i = active + lane; i < E; i += 32) {
            active_exp[i] = 0;
            expert_offs[i+1] = carry & 65535;
        }
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / TOPK;
        if (unsigned(e) >= unsigned(E)) continue;
        int dst = sm_cursor[e];
        #pragma unroll
        for (int j = 0; j < kDsparkRouterWords - 1; ++j)
            if (j < (m >> 5)) dst += __popc(sm_members[j][e]);
        dst += __popc(sm_members[m >> 5][e] & ((1u << (m & 31))-1u));
        expert_rows[dst] = m;
        pair_rw[dst] = sm_rw[i];
        tok_to_pairs[i] = dst;
        if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % TOPK);
    }
}

// 3d. Fast DSpark MoE W2 + Self-Resetting Ticket-Ordered In-Place Canonical Combine (`TOPK = 3`, 255+ GB/s!)
//     - Eliminates `d_moe_pair_out_` DRAM spill (`4.9 MB` at C16!) AND eliminates `rt_moe_canonical_combine_generic_kernel`!
//     - Parameterized on `TOPK` (`slot == TOPK - 1` resets `*tptr = 0u` -> 100% deadlock-free & CUDA-Graph safe!).
//     - 100% 0-ULP bit-exact to `rt_moe_exact1214_w2_resident_kernel` + `rt_moe_canonical_combine_generic_kernel`!
// Pass 20A: Direct-MR 1-Wave sink for DSpark MoE W2 (writes directly to mapped
// ring TX MR & signals the NIC from the last finishing CTA -> 0-ULP bit-exact!).
struct DsparkW2DirectMrSink {
    ds41::comm::GpuDirectRingControl*       ring_ctrl = nullptr;
    ds41::comm::GpuRingDevState*            ring_ds   = nullptr;
    ds41::wormhole::WormholeSharedWaveSync* wave_sync = nullptr;
    ds41::comm::GpuDirectRingOp             op        = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
    uint32_t                                flags     = 0u;
    int                                     M         = 0;

    __host__ __device__ __forceinline__ bool active() const noexcept {
        return ring_ctrl != nullptr && ring_ds != nullptr && wave_sync != nullptr && M > 0;
    }
};

template <int K_DIM, int M_SUB, int N_LOOPS, int TOPK = kDsparkTopK, bool DIRECT_MR = false>
__global__ __launch_bounds__(128, (M_SUB == 1 ? ds41::moe_w2::Geom<K_DIM>::kCtasSub1 : ds41::moe_w2::Geom<K_DIM>::kCtasSub2))
void dspark_moe_w2_fused_combine_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*TOPK, K_DIM]
    const uint8_t* __restrict__ act_scale,     // [M*TOPK, K_DIM/32]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ moe_out,               // [M, N]
    int N,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,     // [M*TOPK] in {0 .. TOPK-1}
    const float*   __restrict__ shared_out,    // [M, N] (nullable)
    uint32_t*      __restrict__ ticket,        // [M, N/N_CTA] zero-init, self-resetting
    DsparkW2DirectMrSink dmr_sink = {}
) {
    static_assert(ds41::moe_w2::kDsparkKernelWidth<K_DIM>);
    using W2Geom = ds41::moe_w2::Geom<K_DIM>;
    constexpr int SFW = W2Geom::kSfWords;
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(N_LOOPS == 1 || N_LOOPS == 2 || N_LOOPS == 4);
    static_assert(TOPK >= 1 && TOPK <= 8);
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_CTA        = N_LOOPS * 32;
    constexpr int K_BLKS       = W2Geom::kTotalBlks;
    constexpr int CHUNK_BLKS   = W2Geom::kBlks;
    constexpr int NUM_CHUNKS   = W2Geom::kNumChunks;
    constexpr int U4_ROW       = K_DIM >> 4;
    constexpr int SM_A_STRIDE  = W2Geom::kAStride;
    constexpr int SM_B_STRIDE  = W2Geom::kBStride;
    constexpr int BURST_U4     = W2Geom::kBurstU4;
    constexpr int BURST_ITERS  = W2Geom::kBurstIters;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;
    constexpr uint32_t LAST_SLOT = static_cast<uint32_t>(TOPK - 1);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;

    __shared__ float* sm_dmr_tx;
    if constexpr (DIRECT_MR) {
        if (tid < 32) {
            const uint64_t next_seq = dmr_sink.ring_ds->gpu_seq_counter + 1ull;
            const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                dmr_sink.ring_ctrl, dmr_sink.ring_ds, next_seq);
            if (tid == 0) {
                if (ok) {
                    const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, dmr_sink.ring_ds->initial_seq);
                    sm_dmr_tx = reinterpret_cast<float*>(dmr_sink.ring_ds->tx_buf[sidx]);
                } else {
                    sm_dmr_tx = moe_out;
                }
            }
        }
        __syncthreads();
    }
    float* const eff_out = DIRECT_MR ? sm_dmr_tx : moe_out;

    const int n_act = *d_num_active;
    const int n_ntiles    = (N + N_CTA - 1) / N_CTA;
    const int total_tasks = (n_act > 0) ? (n_act * n_ntiles) : 0;

    const uint64_t ef = detail::evict_first_pol();
    const uint64_t el = detail::evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][SM_A_STRIDE];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][SFW];
    __shared__ __align__(16) union {
        uint4 smB[32][SM_B_STRIDE];
        float smOut[16][36];
    } smb;
    __shared__ uint32_t smSFB[N_CTA][SFW];
    __shared__ int32_t  sm_tok[M_TILE];
    __shared__ uint8_t  sm_slot[M_TILE];
    __shared__ int32_t  sm_task;

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        // ei OUTER, nt INNER -> strictly ascending ei per (tok, nt) -> 100% deadlock-free!
        const int ei = task / n_ntiles;
        const int nt = task - ei * n_ntiles;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) continue;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w2_e  = w2_ptrs[e];
        const uint8_t* s2_e  = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        if constexpr (NUM_CHUNKS == 1) {
        if (tid < N_CTA) {
            if constexpr (K_BLKS == 24) {
                uint32_t w[6];
                ds41::decode_moe_opt::detail::decode_row_scales_24(s2_e, o2_e, n_cta_base + tid, N, w);
                #pragma unroll
                for (int i = 0; i < 6; ++i) smSFB[tid][i] = w[i];
            } else {
            uint32_t w0, w1, w2, w3, w4;
            detail::decode_row_scales_k<K_BLKS>(s2_e, o2_e, n_cta_base + tid, N, w0, w1, w2, w3, w4);
            smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
            }
        }
        }

        const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = (m_valid + 15) >> 4;
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            if (tid < m_valid) {
                sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }

            if constexpr (NUM_CHUNKS > 1) {
                constexpr int CHUNK_DIM = W2Geom::kChunkDim;
                constexpr int CHUNK_U4  = CHUNK_DIM >> 4;
                auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[5]) {
                    const int n_tile = n_cta_base + nl_idx * 32;
                    const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                    const bool full32 = (n_tile + 32 <= N);
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < 576) {
                            const int r  = (u * 3641) >> 16;
                            const int kb = u - r * CHUNK_BLKS;
                            wreg[it] = (full32 || (n_tile + r < N))
                                ? detail::ld_u4_pol(w2_tile_u4 + r * K_BLKS + kc * CHUNK_BLKS + kb, w_pol)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                };
                auto store_nl_chunk = [&](const uint4 wreg[5]) {
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < 576) {
                            const int r  = (u * 3641) >> 16;
                            const int kb = u - r * CHUNK_BLKS;
                            smb.smB[r][kb] = wreg[it];
                        }
                    }
                };

                float dc0[N_LOOPS][M_SUB], dc1[N_LOOPS][M_SUB], dc2[N_LOOPS][M_SUB], dc3[N_LOOPS][M_SUB];
                #pragma unroll
                for (int nl = 0; nl < N_LOOPS; ++nl) {
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        dc0[nl][ms] = dc1[nl][ms] = dc2[nl][ms] = dc3[nl][ms] = 0.0f;
                    }
                }

                uint4 wreg[5];
                issue_nl_chunk(0, 0, wreg);
                const int tot_a_u4 = m_valid * CHUNK_U4;

                #pragma unroll 1
                for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                    if (kc > 0) __syncthreads();
                    if (tid < N_CTA) {
                        uint32_t w0, w1, w2, w3, w4;
                        ds41::decode_moe_opt::detail::decode_row_scales_chunk<K_BLKS>(
                            s2_e, o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
                        smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2;
                        smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                    }
                    for (int u = tid; u < tot_a_u4; u += 128) {
                        const int mr  = u / CHUNK_U4;
                        const int c16 = u - mr * CHUNK_U4;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * CHUNK_DIM);
                        smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                    }
                    if (tid < m_valid) {
                        const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kc * CHUNK_BLKS;
                        smSFA[tid][0] = detail::load_u32_unaligned(sp + 0);
                        smSFA[tid][1] = detail::load_u32_unaligned(sp + 4);
                        smSFA[tid][2] = detail::load_u32_unaligned(sp + 8);
                        smSFA[tid][3] = detail::load_u32_unaligned(sp + 12);
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    }
                    store_nl_chunk(wreg);
                    __syncthreads();

                    uint32_t sfa[M_SUB][5];
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int r0 = ms * 16 + g;
                            const int row = r0 + (t & 1) * 8;
                            const int sr = row < m_valid ? row : 0;
                            sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                            sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                            sfa[ms][4] = smSFA[sr][4];
                        }
                    }

                    #pragma unroll 1
                    for (int nl = 0; nl < num_nl; ++nl) {
                        if (nl + 1 < num_nl) issue_nl_chunk(nl + 1, kc, wreg);
                        else if (kc + 1 < NUM_CHUNKS) issue_nl_chunk(0, kc + 1, wreg);

                        const int sf_row = nl * 32 + col_w;
                        const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                                       sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                        auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                            constexpr int bid = decltype(bid_tag)::value;
                            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                            const uint32_t pk = __byte_perm(
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                            uint32_t b0, b1;
                            detail::expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                            #pragma unroll
                            for (int ms = 0; ms < M_SUB; ++ms) {
                                if (ms < m_sub_act) {
                                    const int row = ms * 16 + a_lane_r;
                                    const int ar = row < m_valid ? row : 0;
                                    const int ac = kb * 2 + a_lane_c;
                                    uint32_t a0, a1, a2, a3;
                                    detail::ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                                    detail::mma_m16n8k32_e4m3_e2m1_bid<bid>(
                                        dc0[nl][ms], dc1[nl][ms], dc2[nl][ms], dc3[nl][ms],
                                        a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                                }
                            }
                        };

                        step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                        step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                        step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                        step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                        step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                        step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                        step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                        step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                        step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                        step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                        step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                        step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                        step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                        step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                        step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                        step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                        step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                        step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);

                        if (nl + 1 < num_nl) {
                            __syncthreads();
                            store_nl_chunk(wreg);
                            __syncthreads();
                        }
                    }
                }

                if (tid < m_valid) {
                    const int tok = sm_tok[tid];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                    if (slot > 0u) {
                        const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                        uint32_t backoff = 16u;
                        while (detail::ld_acquire_gpu_u32(tptr) != slot) {
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
                            #endif
                        }
                    }
                }

                #pragma unroll 1
                for (int nl = 0; nl < num_nl; ++nl) {
                    const int n_tile = n_cta_base + nl * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r_cnt = min(16, max(0, m_valid - ms * 16));
                        if (r_cnt <= 0) break;
                        __syncthreads();
                        smb.smOut[g][local_c0 + 0]     = dc0[nl][ms];
                        smb.smOut[g][local_c0 + 1]     = dc1[nl][ms];
                        smb.smOut[g + 8][local_c0 + 0] = dc2[nl][ms];
                        smb.smOut[g + 8][local_c0 + 1] = dc3[nl][ms];
                        __syncthreads();
                        if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                            const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                            const int mr = ms * 16 + ep_r;
                            const int tok = sm_tok[mr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                            const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                            float4* dst = reinterpret_cast<float4*>(eff_out + off);
                            float4 acc;
                            if (slot == 0u) {
                                acc = (shared_out != nullptr)
                                    ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            } else {
                                acc = detail::ld_f4_cg_pol(dst, el);
                            }
                            acc.x = __fadd_rn(acc.x, ov.x);
                            acc.y = __fadd_rn(acc.y, ov.y);
                            acc.z = __fadd_rn(acc.z, ov.z);
                            acc.w = __fadd_rn(acc.w, ov.w);
                            detail::st_f4_cg_pol(dst, acc, el);
                        }
                    }
                }
            } else {
            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
                const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            // Only stage valid activations. Unused MMA rows read row zero
            // with its own swizzle and scale, and never reach the epilogue.
            if (tid < m_valid) {
                const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                smSFA[tid][0] = detail::load_u32_unaligned(sp + 0);
                smSFA[tid][1] = detail::load_u32_unaligned(sp + 4);
                smSFA[tid][2] = detail::load_u32_unaligned(sp + 8);
                smSFA[tid][3] = detail::load_u32_unaligned(sp + 12);
                if constexpr (K_BLKS == 18) {
                    smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                  | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                } else if constexpr (K_BLKS == 24) {
                    smSFA[tid][4] = detail::load_u32_unaligned(sp + 16);
                    smSFA[tid][5] = detail::load_u32_unaligned(sp + 20);
                } else {
                    smSFA[tid][4] = 0x7F7F7F7Fu;
                }
            }

            auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? detail::ld_u4_pol(w2_tile_u4 + u, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r  = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                        const int kb = u - r * K_BLKS;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
            };

            uint4 wreg[BURST_ITERS];
            issue_nl(0, wreg);
            store_nl(wreg);
            __syncthreads();

            uint32_t sfa[M_SUB][SFW];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int row = r0 + (t & 1)*8;
                    const int sr = row < m_valid ? row : 0;
                    sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                    sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    sfa[ms][4] = smSFA[sr][4];
                    if constexpr (SFW == 6) sfa[ms][5] = smSFA[sr][5];
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                if (nl + 1 < num_nl) issue_nl(nl + 1, wreg);

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                               sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                    constexpr int bid = decltype(bid_tag)::value;
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                    uint32_t b0, b1;
                    detail::expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int row = ms * 16 + a_lane_r;
                            const int ar = row < m_valid ? row : 0;
                            const int ac = kb * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            detail::ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                            detail::mma_m16n8k32_e4m3_e2m1_bid<bid>(
                                d0[ms], d1[ms], d2[ms], d3[ms],
                                a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                        }
                    }
                };

                step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                if constexpr (K_BLKS >= 18) {
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                }
                if constexpr (K_BLKS == 24) {
                    const uint32_t sf5 = smSFB[sf_row][5];
                    step_kb(std::integral_constant<int, 2>{}, 18, sf4, 4);
                    step_kb(std::integral_constant<int, 3>{}, 19, sf4, 4);
                    step_kb(std::integral_constant<int, 0>{}, 20, sf5, 5);
                    step_kb(std::integral_constant<int, 1>{}, 21, sf5, 5);
                    step_kb(std::integral_constant<int, 2>{}, 22, sf5, 5);
                    step_kb(std::integral_constant<int, 3>{}, 23, sf5, 5);
                }

                if (nl == 0) {
                    if (tid < m_valid) {
                        const int tok = sm_tok[tid];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                        if (slot > 0u) {
                            const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                            uint32_t backoff = 16u;
                            while (detail::ld_acquire_gpu_u32(tptr) != slot) {
                                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                __nanosleep(backoff);
                                if (backoff < 256u) backoff <<= 1;
                                #endif
                            }
                        }
                    }
                }

                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                    smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    __syncthreads();
                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        const int mr = ms * 16 + ep_r;
                        const int tok = sm_tok[mr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                        const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                        float4* dst = reinterpret_cast<float4*>(eff_out + off);
                        float4 acc;
                        if (slot == 0u) {
                            acc = (shared_out != nullptr)
                                ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        } else {
                            acc = detail::ld_f4_cg_pol(dst, el);
                        }
                        acc.x = __fadd_rn(acc.x, ov.x);
                        acc.y = __fadd_rn(acc.y, ov.y);
                        acc.z = __fadd_rn(acc.z, ov.z);
                        acc.w = __fadd_rn(acc.w, ov.w);
                        detail::st_f4_cg_pol(dst, acc, el);
                    }
                }

                if (nl + 1 < num_nl) {
                    __syncthreads();
                    store_nl(wreg);
                    __syncthreads();
                }
            }
            } // end NUM_CHUNKS > 1 vs else (fused_combine)

            __syncthreads();
            bool need_fence_any = false;
            for (int i = tid; i < m_valid; i += 128) {
                if (static_cast<uint32_t>(sm_slot[i]) < LAST_SLOT) need_fence_any = true;
            }
            if (__syncthreads_or(need_fence_any)) {
                __threadfence();
            }
            if (tid < m_valid) {
                const int tok = sm_tok[tid];
                const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                if (slot < LAST_SLOT) {
                    detail::st_release_gpu_u32(tptr, slot + 1u);
                } else {
                    *tptr = 0u;
                }
            }

            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }

    if constexpr (DIRECT_MR) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x);
            uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&dmr_sink.wave_sync->direct_mr_cta_done) : "memory");
#else
            prev = atomicAdd(&dmr_sink.wave_sync->direct_mr_cta_done, 1u);
#endif
            if (prev + 1u == total_ctas) {
                dmr_sink.wave_sync->direct_mr_cta_done = 0u;
                (void)ds41::comm::ds41_ring_signal_ready_device(
                    dmr_sink.ring_ctrl, dmr_sink.op,
                    static_cast<uint64_t>(dmr_sink.M) * static_cast<uint64_t>(N),
                    static_cast<uint32_t>(sizeof(float)), dmr_sink.flags,
                    dmr_sink.ring_ds, /*skip_ctrl_fault_check=*/false);
            }
        }
    }
}

// ============================================================================
// SECTION 3e: Opt-In DSpark M3 1-Stream Dual-PDL MoE (`DS41_DSPARK_MOE_M3_PDL=1`)
//   router_warp_pdl -> router_topk3_csr_pdl -> w1w3_fused_pdl (shared+routed)
//   -> w2_compact_pdl (exact FP32 SMEM fold + full Direct-MR 1-Wave protocol).
//   - Strict wait-before-trigger invariant on every kernel in the chain.
//   - ZERO mutable CSR/activation reads before pdl_wait() (only immutable
//     static model weights are preloaded prior to pdl_wait()).
//   - Exact FP32 SMEM ascending-slot fold (0-ULP bit-exact to stock M0).
// ============================================================================

static_assert(
    ds41::dspark_moe_m3::kRingOpAllreduceF32_1Hop ==
    static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP),
    "M3 Direct-MR op constant mismatch for ALLREDUCE_F32_1HOP");
static_assert(
    ds41::dspark_moe_m3::kRingOpRsF32AgBf16_2Round ==
    static_cast<uint32_t>(ds41::comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND),
    "M3 Direct-MR op constant mismatch for RS_F32_AG_BF16_2ROUND");

template <int K, bool USE_PDL>
__global__ void __launch_bounds__(32) dspark_router_warp_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ scores,
    int m, int e
) {
    // P0 Gate 3: wait for upstream activation producer before reading x.
    ds41::decode_fused::detail::pdl_wait<USE_PDL>();

    const int g = static_cast<int>(threadIdx.x) >> 2;
    const int t = static_cast<int>(threadIdx.x) & 3;
    const int n = static_cast<int>(blockIdx.x) * 8;
    const auto* a = reinterpret_cast<const uint32_t*>(x) + t;
    const auto* a0 = a + (g < m ? g : 0) * (K / 2);
    const auto* a1 = a + (g + 8 < m ? g + 8 : 0) * (K / 2);
    const auto* b = reinterpret_cast<const uint32_t*>(w) + (n + g) * (K / 2) + t;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < K / 2; k += 8) {
        detail::mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            __ldg(a0 + k), __ldg(a1 + k), __ldg(a0 + k + 4), __ldg(a1 + k + 4),
            __ldg(b + k), __ldg(b + k + 4));
    }
    auto act = [](float v) { return sqrtf(v > 20.f ? v : log1pf(expf(v))); };
    const int col = n + 2 * t;
    if (g < m) {
        scores[g * e + col]     = act(d0);
        scores[g * e + col + 1] = act(d1);
    }
    if (g + 8 < m) {
        scores[(g + 8) * e + col]     = act(d2);
        scores[(g + 8) * e + col + 1] = act(d3);
    }
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL, int MAX_M = ds41::dspark_moe_m3::kDsparkM3MaxM>
__global__ void __launch_bounds__(256, 1) dspark_router_topk3_csr_pdl_kernel(
    const float* __restrict__ raw_scores,
    const void* __restrict__ gate_bias,
    uint32_t bias_dtype,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ active_exp,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ expert_rows,
    float* __restrict__ pair_rw,
    int32_t* __restrict__ tok_to_pairs,
    uint8_t* __restrict__ pair_slot,
    int32_t* __restrict__ out_num_active,
    uint32_t* __restrict__ out_work_ctr,
    int M, int E
) {
    constexpr int TOPK  = kDsparkTopK;          // 3
    static_assert(MAX_M == 8 || MAX_M == 16, "M3 topk3_csr supports MAX_M in {8, 16}");
    constexpr int MAX_E = kDsparkRoutedExperts; // 128
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float    sm_bias[MAX_E];
    __shared__ int32_t  sm_eids[MAX_M * TOPK];
    __shared__ float    sm_rw[MAX_M * TOPK];
    __shared__ unsigned sm_members[MAX_E];
    __shared__ int32_t  sm_cursor[MAX_E];

    // Preload immutable gate_bias and initialize CTA-local SMEM before pdl_wait().
    if (tid < E) {
        sm_bias[tid] = detail::load_dense_elem(gate_bias, bias_dtype, tid);
        sm_members[tid] = 0u;
    }

    // Strict wait-before-trigger: wait for router_warp scores, then allow
    // Fused W1W3 to launch and preload immutable sh_w1/sh_w3 behind topk3_csr.
    ds41::decode_fused::detail::pdl_wait<USE_PDL>();
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();

    if (tid < 2 && out_work_ctr != nullptr) out_work_ctr[tid] = 0u;
    __syncthreads();

    const int n_tiles = (E + 31) >> 5;
    for (int m = wid; m < M; m += 8) {
        const float* rs = raw_scores + static_cast<size_t>(m) * E;
        float r_reg[4], b_reg[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = t * 32 + lane;
            if (e < E) {
                const float r = __ldg(rs + e);
                r_reg[t] = r;
                b_reg[t] = r + sm_bias[e];
            } else {
                r_reg[t] = 0.0f;
                b_reg[t] = -1e30f;
            }
        }
        uint32_t used_mask = 0u;
        int32_t top_id[TOPK];
        float top_r[TOPK];
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            float lb = -1e30f, lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n_tiles) {
                    const int ce = t * 32 + lane;
                    if (ce < E && (used_mask & (1u << t)) == 0u) {
                        const float cb = b_reg[t];
                        if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
                    }
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int key = p37d::score_key(__float_as_uint(lb), le);
            const int high = __reduce_max_sync(0xFFFFFFFFu, key);
            le = __reduce_min_sync(0xFFFFFFFFu, key == high ? le : INT32_MAX);
            lr = __shfl_sync(0xFFFFFFFFu, lr, le & 31);
#else
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
            }
#endif
            if (le < E && (le & 31) == lane) used_mask |= (1u << (le >> 5));
            if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
        }
        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) denom += static_cast<double>(top_r[k]);
            #pragma unroll
            for (int i = 0; i < TOPK; ++i) {
                for (int j = i + 1; j < TOPK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m, TOPK, E, false);
            #pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                sm_eids[m * TOPK + k] = top_id[k];
                sm_rw[m * TOPK + k]   = w;
                if (out_ids != nullptr)     out_ids[m * TOPK + k] = top_id[k];
                if (out_weights != nullptr) out_weights[m * TOPK + k] = w;
            }
        }
    }
    __syncthreads();

    const int n_pairs = M * TOPK;
    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / TOPK;
        if (unsigned(e) < unsigned(E)) atomicOr(&sm_members[e], 1u << m);
    }
    __syncthreads();

    if (wid == 0) {
        int carry = 0;
        if (lane == 0) expert_offs[0] = 0;
        for (int base = 0; base < E; base += 32) {
            const int e = base + lane;
            int count = (e < E) ? __popc(sm_members[e]) : 0;
            int sum = count + ((count != 0) << 16);
            #pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int prev = __shfl_up_sync(0xFFFFFFFFu, sum, d);
                if (lane >= d) sum += prev;
            }
            sum += carry;
            if (count) {
                const int end = sum & 65535, active = sum >> 16;
                sm_cursor[e] = end - count;
                active_exp[active - 1] = e;
                expert_offs[active] = end;
            }
            carry = __shfl_sync(0xFFFFFFFFu, sum, 31);
        }
        const int active = carry >> 16;
        if (lane == 0) *out_num_active = active;
        for (int i = active + lane; i < E; i += 32) {
            active_exp[i] = 0;
            expert_offs[i + 1] = carry & 65535;
        }
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += 256) {
        const int e = sm_eids[i], m = i / TOPK;
        if (unsigned(e) >= unsigned(E)) continue;
        const int dst = sm_cursor[e] + __popc(sm_members[e] & ((1u << m) - 1u));
        expert_rows[dst] = m;
        pair_rw[dst] = sm_rw[i];
        tok_to_pairs[i] = dst;
        if (pair_slot != nullptr) pair_slot[dst] = static_cast<uint8_t>(i % TOPK);
    }
}

template <bool USE_PDL, int M_TILE = ds41::dspark_moe_m3::kDsparkM3MaxM>
__global__ __launch_bounds__(128, (M_TILE <= 8 ? 4 : 3))
void dspark_moe_w1w3_fused_pdl_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ sh_w1_fp8,
    const uint8_t* __restrict__ sh_w1_sc,
    const uint8_t* __restrict__ sh_w3_fp8,
    const uint8_t* __restrict__ sh_w3_sc,
    uint8_t* __restrict__ sh_act_fp8_out,
    uint8_t* __restrict__ sh_act_sc_out,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M, int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(M_TILE == 8 || M_TILE == 16, "M3 w1w3_fused supports M_TILE in {8, 16}");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_blocks = K >> 5;
    const int n_blocks = N >> 5; // 18 or 24
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32];
            uint4 smW1[32][16];
            uint4 smW3[32][16];
        } p;
        float smAct[M_TILE][36];
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][4];
    __shared__ uint8_t smSFA_sh[M_TILE][8];
    __shared__ uint8_t smSFB1_sh[8];
    __shared__ uint8_t smSFB3_sh[8];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    // Preload ONLY immutable step-0 shared_w1/shared_w3 weights before pdl_wait().
    const int bid = static_cast<int>(blockIdx.x);
    const bool pre_sh = (bid < n_blocks);
    if (pre_sh) {
        const int n_tile = bid * 32;
        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* sw1_warp = reinterpret_cast<const uint4*>(sh_w1_fp8 + static_cast<size_t>(warp_n_base) * K);
        const uint4* sw3_warp = reinterpret_cast<const uint4*>(sh_w3_fp8 + static_cast<size_t>(warp_n_base) * K);
        const int row_u4_sh = K >> 4; // 320
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = it * 2 + hw;
            const int gr = warp_id * 8 + r;
            const int sw = hl ^ (gr & 7);
            sm.p.smW1[gr][sw] = ld_u4_pol(sw1_warp + r * row_u4_sh + hl, ef);
            sm.p.smW3[gr][sw] = ld_u4_pol(sw3_warp + r * row_u4_sh + hl, ef);
        }
        if (tid < 8) {
            smSFB1_sh[tid] = __ldg(sh_w1_sc + static_cast<size_t>(bid) * k_blocks + tid);
            smSFB3_sh[tid] = __ldg(sh_w3_sc + static_cast<size_t>(bid) * k_blocks + tid);
        }
    }

    // Strict wait-before-trigger: wait for router_topk3_csr before reading any
    // CSR metadata/work_ctr or launching Compact W2 (which only preloads immutable sh_w2).
    ds41::decode_fused::detail::pdl_wait<USE_PDL>();
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();

    const int n_act = min(kDsparkRoutedExperts, max(0, *d_num_active));
    const int total_tasks = (1 + n_act) * n_blocks;
    int task = bid;
    bool used_pre = pre_sh;

    while (task < total_tasks) {
        if (task < n_blocks) {
            // --- Shared Expert Task (MXFP8, K_STEP_SH = 8 -> 20 steps, 0-ULP) ---
            const int nb = task;
            const int n_tile = nb * 32;
            const int warp_n_base = n_tile + warp_id * 8;
            const uint4* sw1_warp = reinterpret_cast<const uint4*>(sh_w1_fp8 + static_cast<size_t>(warp_n_base) * K);
            const uint4* sw3_warp = reinterpret_cast<const uint4*>(sh_w3_fp8 + static_cast<size_t>(warp_n_base) * K);
            const int row_u4_sh = K >> 4;

            if (M < M_TILE) {
                for (int u = tid; u < (M_TILE - M) * 16; u += 128)
                    sm.p.smA[M + (u >> 4)][u & 15] = make_uint4(0u, 0u, 0u, 0u);
                for (int u = tid; u < (M_TILE - M) * 8; u += 128)
                    smSFA_sh[M + (u >> 3)][u & 7] = 127u;
            }

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            const int n_steps_sh = k_blocks >> 3; // 20

            #pragma unroll 1
            for (int ks = 0; ks < n_steps_sh; ++ks) {
                const int kb0 = ks * 8;
                for (int u = tid; u < M * 16; u += 128) {
                    const int mr = u >> 4, c16 = u & 15;
                    const uint4* src = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(mr) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                for (int u = tid; u < M * 8; u += 128) {
                    const int mr = u >> 3, s = u & 7;
                    smSFA_sh[mr][s] = __ldg(x_scale + static_cast<size_t>(mr) * k_blocks + kb0 + s);
                }
                if (!(ks == 0 && used_pre)) {
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = it * 2 + hw;
                        const int gr = warp_id * 8 + r;
                        const int sw = hl ^ (gr & 7);
                        sm.p.smW1[gr][sw] = ld_u4_pol(sw1_warp + r * row_u4_sh + kb0 * 2 + hl, ef);
                        sm.p.smW3[gr][sw] = ld_u4_pol(sw3_warp + r * row_u4_sh + kb0 * 2 + hl, ef);
                    }
                    if (tid < 8) {
                        smSFB1_sh[tid] = __ldg(sh_w1_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
                        smSFB3_sh[tid] = __ldg(sh_w3_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
                    }
                }
                __syncthreads();

                const int ar = (M_TILE <= 8) ? (a_lane_r & 7) : a_lane_r;
                const int row_sfa_sh = (M_TILE <= 8) ? g : (g + (t & 1) * 8);
                #pragma unroll
                for (int kb_in = 0; kb_in < 8; ++kb_in) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][(kb_in * 2 + a_lane_c) ^ (ar & 7)]);
                    if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
                    const uint32_t b1_0 = reinterpret_cast<const uint32_t*>(&sm.p.smW1[col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                    const uint32_t b1_1 = reinterpret_cast<const uint32_t*>(&sm.p.smW1[col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                    const uint32_t b3_0 = reinterpret_cast<const uint32_t*>(&sm.p.smW3[col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                    const uint32_t b3_1 = reinterpret_cast<const uint32_t*>(&sm.p.smW3[col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                    const uint8_t sfa = smSFA_sh[row_sfa_sh][kb_in];
                    ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(g0, g1, g2, g3, a0, a1, a2, a3, b1_0, b1_1, sfa, smSFB1_sh[kb_in]);
                    ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(u0, u1, u2, u3, a0, a1, a2, a3, b3_0, b3_1, sfa, smSFB3_sh[kb_in]);
                }
                __syncthreads();
            }
            used_pre = false;

            const int local_c0 = warp_id * 8 + t * 2;
            if (g < M) {
                sm.smAct[g][local_c0 + 0] = exact1214_swiglu_rw(g0, u0, 1.0f);
                sm.smAct[g][local_c0 + 1] = exact1214_swiglu_rw(g1, u1, 1.0f);
            }
            if constexpr (M_TILE > 8) {
                if (g + 8 < M) {
                    sm.smAct[g + 8][local_c0 + 0] = exact1214_swiglu_rw(g2, u2, 1.0f);
                    sm.smAct[g + 8][local_c0 + 1] = exact1214_swiglu_rw(g3, u3, 1.0f);
                }
            }
            __syncthreads();
            for (int mr = warp_id; mr < M; mr += 4) {
                const float v = sm.smAct[mr][lane];
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                st_u8_pol(sh_act_fp8_out + static_cast<size_t>(mr) * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(sh_act_sc_out + static_cast<size_t>(mr) * n_blocks + nb, s, el);
            }
            __syncthreads();
        } else {
            // --- Routed Expert Task (MXFP4, K_STEP = 16 -> 10 steps, 0-ULP) ---
            const int rtask = task - n_blocks;
            const int ei = rtask / n_blocks;
            const int nb = rtask - ei * n_blocks;
            const int n_tile = nb * 32;
            const int p0 = expert_offs[ei];
            const int p1 = expert_offs[ei + 1];
            const int m_cnt = p1 - p0;
            if (m_cnt > 0) {
                const int e = active_exp[ei];
                const uint8_t* w1_e = w1_ptrs[e];
                const uint8_t* s1_e = s1_ptrs[e];
                const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
                const uint8_t* w3_e = w3_ptrs[e];
                const uint8_t* s3_e = s3_ptrs[e];
                const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;
                const int gn_g = n_tile + col_w;
                const uint8_t* sp1_row;
                const uint8_t* sp3_row;
                uint8_t mode1_row = 255u, base1_row = 127u;
                uint8_t mode3_row = 255u, base3_row = 127u;
                if (o1_e != nullptr) {
                    sp1_row = s1_e + __ldg(o1_e + gn_g);
                    mode1_row = __ldg(sp1_row);
                    if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
                } else {
                    sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
                }
                if (o3_e != nullptr) {
                    sp3_row = s3_e + __ldg(o3_e + gn_g);
                    mode3_row = __ldg(sp3_row);
                    if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
                } else {
                    sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
                }
                const uint32_t sc_mb =
                    static_cast<uint32_t>(mode1_row) |
                    (static_cast<uint32_t>(base1_row) << 8) |
                    (static_cast<uint32_t>(mode3_row) << 16) |
                    (static_cast<uint32_t>(base3_row) << 24);
                const int warp_n_base = n_tile + warp_id * 8;
                const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
                const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
                const int row_u4_stride = K >> 5;
                const int m_valid = min(M_TILE, m_cnt);
                if (tid < M_TILE) {
                    sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + tid] : -1;
                    sm_rw[tid] = (tid < m_valid) ? __ldg(pair_rw + p0 + tid) : 0.0f;
                }
                if (m_valid < M_TILE) {
                    for (int u = tid; u < (M_TILE - m_valid) * 32; u += 128)
                        sm.p.smA[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                    if (tid >= m_valid && tid < M_TILE) {
                        smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                        smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                    }
                }
                __syncthreads();

                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                const int k_steps = k_blocks >> 4;
                #pragma unroll 1
                for (int ks = 0; ks < k_steps; ++ks) {
                    const int kb0 = ks * 16;
                    for (int u = tid; u < m_valid * 32; u += 128) {
                        const int mr = u >> 5, c16 = u & 31;
                        const int rid = sm_rids[mr];
                        const uint4* src = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                        sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                    }
                    if (tid < m_valid) {
                        const int rid = sm_rids[tid];
                        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                        smSFA[tid][0] = sv.x; smSFA[tid][1] = sv.y; smSFA[tid][2] = sv.z; smSFA[tid][3] = sv.w;
                    }
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int r = it * 2 + hw;
                        const int gr = warp_id * 8 + r;
                        const int sw = hl ^ (gr & 7);
                        sm.p.smW1[gr][sw] = ld_u4_pol(w1_warp + r * row_u4_stride + kb0 + hl, ef);
                        sm.p.smW3[gr][sw] = ld_u4_pol(w3_warp + r * row_u4_stride + kb0 + hl, ef);
                    }
                    const uint32_t my_sf1 = read_4sc_hoisted(
                        sp1_row, static_cast<uint8_t>(sc_mb & 0xFFu),
                        static_cast<uint8_t>((sc_mb >> 8) & 0xFFu), kb0 + t * 4, k_blocks);
                    const uint32_t my_sf3 = read_4sc_hoisted(
                        sp3_row, static_cast<uint8_t>((sc_mb >> 16) & 0xFFu),
                        static_cast<uint8_t>((sc_mb >> 24) & 0xFFu), kb0 + t * 4, k_blocks);
                    __syncthreads();

                    const uint32_t sf1_q[4] = {
                        __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0), __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1),
                        __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2), __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3)
                    };
                    const uint32_t sf3_q[4] = {
                        __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0), __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1),
                        __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2), __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3)
                    };
                    const int row_sfa_r = (M_TILE <= 8) ? g : (g + (t & 1) * 8);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t sfa_pk = smSFA[row_sfa_r][q];
                        const uint32_t sfb1_pk = sf1_q[q];
                        const uint32_t sfb3_pk = sf3_q[q];
                        const int base_kb = q * 4;
                        auto one = [&](auto bid_tag) {
                            constexpr int bid_k = decltype(bid_tag)::value;
                            const int kb_in = base_kb + bid_k;
                            const int swb = kb_in ^ (col_w & 7);
                            const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                            const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                            const uint32_t pk1 = __byte_perm(
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)), 0x5410u);
                            const uint32_t pk3 = __byte_perm(
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)), 0x5410u);
                            uint32_t b1_0, b1_1, b3_0, b3_1;
                            expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                            expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                            const int ar = (M_TILE <= 8) ? (a_lane_r & 7) : a_lane_r;
                            const int ac = kb_in * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                            if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
                            mma_m16n8k32_e4m3_e2m1_bid<bid_k>(g0, g1, g2, g3, a0, a1, a2, a3, b1_0, b1_1, sfa_pk, sfb1_pk);
                            mma_m16n8k32_e4m3_e2m1_bid<bid_k>(u0, u1, u2, u3, a0, a1, a2, a3, b3_0, b3_1, sfa_pk, sfb3_pk);
                        };
                        one(std::integral_constant<int, 0>{});
                        one(std::integral_constant<int, 1>{});
                        one(std::integral_constant<int, 2>{});
                        one(std::integral_constant<int, 3>{});
                    }
                    __syncthreads();
                }

                const int local_c0 = warp_id * 8 + t * 2;
                if (g < m_valid) {
                    const float rw = sm_rw[g];
                    sm.smAct[g][local_c0 + 0] = exact1214_swiglu_rw(g0, u0, rw);
                    sm.smAct[g][local_c0 + 1] = exact1214_swiglu_rw(g1, u1, rw);
                }
                if constexpr (M_TILE > 8) {
                    if (g + 8 < m_valid) {
                        const float rw1 = sm_rw[g + 8];
                        sm.smAct[g + 8][local_c0 + 0] = exact1214_swiglu_rw(g2, u2, rw1);
                        sm.smAct[g + 8][local_c0 + 1] = exact1214_swiglu_rw(g3, u3, rw1);
                    }
                }
                __syncthreads();
                for (int mr = warp_id; mr < m_valid; mr += 4) {
                    const float v = sm.smAct[mr][lane];
                    float amax = fabsf(v);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                    const uint8_t s = ue8m0_from_amax_fp8(amax);
                    const float inv_s = ue8m0_to_inv_float(s);
                    const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                    const size_t pair_idx = static_cast<size_t>(p0 + mr);
                    st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                    if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
                }
                __syncthreads();
            }
        }

        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
        } else {
            task += static_cast<int>(gridDim.x);
        }
    }
}

// K_DIM: expert width of the rank, 576 (four ranks) or 768 (three).
template <bool USE_PDL, bool DIRECT_MR, int M_TILE = ds41::dspark_moe_m3::kDsparkM3MaxM,
          int K_DIM = ds41::dspark_moe_m3::kDsparkM3InterDim>
__global__ __launch_bounds__(128, (ds41::dspark_moe_m3::compact_w2_ctas_per_sm(M_TILE, K_DIM)))
void dspark_moe_w2_compact_pdl_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*3, K_DIM]
    const uint8_t* __restrict__ act_scale,     // [M*3, K_DIM / 32]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const uint8_t* __restrict__ sh_act_fp8,    // [M, K_DIM]
    const uint8_t* __restrict__ sh_act_sc,     // [M, K_DIM / 32]
    const uint8_t* __restrict__ sh_w2_fp8,     // [5120, K_DIM]
    const uint8_t* __restrict__ sh_w2_sc,      // [160, K_DIM / 32]
    float* __restrict__ moe_out,               // [M, 5120]
    int M, int N,
    DsparkW2DirectMrSink dmr_sink = {}
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(M_TILE == 8 || M_TILE == 16, "M3 w2_compact supports M_TILE in {8, 16}");
    static_assert(K_DIM == 576 || K_DIM == 768 || K_DIM == 1152 || K_DIM == 2304,
                  "M3 w2_compact supports expert widths 576, 768, 1152, and 2304");
    using W2Geom = ds41::moe_w2::Geom<K_DIM>;
    constexpr int K_BLKS       = W2Geom::kBlks;       // 18 (576/1152/2304 chunk) or 24 (768)
    constexpr int TOTAL_BLKS   = W2Geom::kTotalBlks;  // 18, 24, 36, or 72
    constexpr int CHUNK_DIM    = W2Geom::kChunkDim;   // 576 or 768
    constexpr int NUM_CHUNKS   = W2Geom::kNumChunks;  // 1, 1, 2, or 4
    constexpr int HALF_BLKS    = K_BLKS / 2;          // shared W2 runs in 2 halves per chunk
    constexpr int SFW          = W2Geom::kSfWords;    // 5 or 6
    constexpr int U4_ROW       = CHUNK_DIM >> 4;      // 36 or 48
    constexpr int BURST_U4     = W2Geom::kBurstU4;    // 576 or 768
    constexpr int BURST_ITERS  = W2Geom::kBurstIters; // 5 or 6
    constexpr int W2_ROW_BYTES = K_DIM >> 1;          // 288, 384, 576, or 1152: routed MXFP4 row
    constexpr int CHUNK_BYTES  = CHUNK_DIM >> 1;      // 288 or 384: half a shared MXFP8 chunk

    const int n_cta_base = static_cast<int>(blockIdx.x) * 32;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;
    const uint64_t ef  = evict_first_pol();

    // At 768 and M_TILE = 8 these arrays leave only a few bytes of the 24 KiB that four CTAs per SM allow.
    __shared__ __align__(16) uint4    smA[M_TILE][W2Geom::kAStride];
    __shared__ __align__(16) uint4    smB[32][W2Geom::kBStride];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][SFW];
    __shared__ __align__(16) uint32_t smSFB[32][SFW];
    __shared__ uint8_t  smSFA_sh[M_TILE][K_BLKS];
    __shared__ uint8_t  smSFB_sh[K_BLKS];
    __shared__ int32_t  sm_tok[M_TILE];
    __shared__ uint8_t  sm_slot[M_TILE];
    // Exact FP32 SMEM fold: slot 0 = shared, slots 1..3 = routed pair_slot 0..2.
    __shared__ __align__(16) float    smOut[M_TILE][4][34];

    auto load_sh_half = [&](int kh, uint4 wreg[BURST_ITERS]) {
        const uint8_t* sh_base = sh_w2_fp8 + static_cast<size_t>(n_cta_base) * K_DIM + kh * CHUNK_BYTES;
        #pragma unroll
        for (int it = 0; it < BURST_ITERS; ++it) {
            const int u = it * 128 + tid;
            if (it < 4 || u < BURST_U4) {
                const int r = W2Geom::burst_row(u);
                const int c16 = u - r * K_BLKS;
                const uint4* src = reinterpret_cast<const uint4*>(sh_base + static_cast<size_t>(r) * K_DIM) + c16;
                wreg[it] = ld_u4_pol(src, ef);
            }
        }
    };
    auto store_chunk = [&](const uint4 wreg[BURST_ITERS]) {
        #pragma unroll
        for (int it = 0; it < BURST_ITERS; ++it) {
            const int u = it * 128 + tid;
            if (it < 4 || u < BURST_U4) {
                const int r = W2Geom::burst_row(u);
                const int kb = u - r * K_BLKS;
                smB[r][kb] = wreg[it];
            }
        }
    };
    auto load_routed_e_chunk = [&](int e, int kc, uint4 wreg[BURST_ITERS]) {
        const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_ptrs[e] + static_cast<size_t>(n_cta_base) * W2_ROW_BYTES);
        #pragma unroll
        for (int it = 0; it < BURST_ITERS; ++it) {
            const int u = it * 128 + tid;
            if (it < 4 || u < BURST_U4) {
                if constexpr (NUM_CHUNKS > 1) {
                    const int r  = W2Geom::burst_row(u);
                    const int kb = u - r * K_BLKS;
                    wreg[it] = ld_u4_pol(w2_u4 + r * TOTAL_BLKS + kc * K_BLKS + kb, ef);
                } else {
                    wreg[it] = ld_u4_pol(w2_u4 + u, ef);
                }
            }
        }
    };
    auto load_routed_e = [&](int e, uint4 wreg[BURST_ITERS]) {
        load_routed_e_chunk(e, 0, wreg);
    };

    // P0 Gate 3: BEFORE pdl_wait(), initialize CTA-private smOut and preload ONLY
    // 100% immutable shared_w2 half-0 weights & scales into CTA-private SMEM.
    // ZERO mutable CSR metadata (d_num_active/active_exp/expert_offs) or activations
    // are read prior to pdl_wait()!
    if (n_cta_base < N) {
        for (int i = tid; i < M * 4 * 32; i += 128) {
            const int c = i & 31;
            const int s = (i >> 5) & 3;
            const int m = i >> 7;
            smOut[m][s][c] = 0.0f;
        }
        if (tid < K_BLKS) smSFB_sh[tid] = __ldg(sh_w2_sc + static_cast<size_t>(blockIdx.x) * TOTAL_BLKS + tid);
        uint4 tmp_sh0[BURST_ITERS];
        load_sh_half(0, tmp_sh0);
        store_chunk(tmp_sh0);
    }

    // Wait for Fused W1W3 (and transitively router_topk3_csr) to finish completely.
    ds41::decode_fused::detail::pdl_wait<USE_PDL>();

    if (n_cta_base < N) {
        if constexpr (NUM_CHUNKS > 1) {
            // ---- PHASE 1 (TP=1/2): SHARED EXPERT W2 (NUM_CHUNKS chunks of 576 = 4 or 8 halves of 9 K-blocks, 0-ULP) ----
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            const int ar_sh = (M_TILE <= 8) ? (a_lane_r & 7) : a_lane_r;
            const int row_sfa_sh = (M_TILE <= 8) ? g : (g + (t & 1) * 8);
            const int n_act = min(kDsparkRoutedExperts, max(0, *d_num_active));
            uint4 pre_r0[BURST_ITERS];

            #pragma unroll 1
            for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                if (kc > 0) {
                    __syncthreads();
                    if (tid < K_BLKS) {
                        smSFB_sh[tid] = __ldg(sh_w2_sc + static_cast<size_t>(blockIdx.x) * TOTAL_BLKS + kc * K_BLKS + tid);
                    }
                    uint4 tmp_sh_c[BURST_ITERS];
                    load_sh_half(kc * 2, tmp_sh_c);
                    store_chunk(tmp_sh_c);
                }
                for (int u = tid; u < M * U4_ROW; u += 128) {
                    const int mr = u / U4_ROW;
                    const int c16 = u - mr * U4_ROW;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        sh_act_fp8 + static_cast<size_t>(mr) * K_DIM + kc * CHUNK_DIM);
                    smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (kc == 0 && M < M_TILE) {
                    for (int u = tid; u < (M_TILE - M) * U4_ROW; u += 128) {
                        const int mr = M + u / U4_ROW;
                        const int c16 = u - (mr - M) * U4_ROW;
                        smA[mr][c16 ^ (mr & 7)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                for (int u = tid; u < M * K_BLKS; u += 128) {
                    const int mr = u / K_BLKS;
                    const int kb = u - mr * K_BLKS;
                    smSFA_sh[mr][kb] = __ldg(sh_act_sc + static_cast<size_t>(mr) * TOTAL_BLKS + kc * K_BLKS + kb);
                }
                if (kc == 0 && M < M_TILE) {
                    for (int u = tid; u < (M_TILE - M) * K_BLKS; u += 128) {
                        const int mr = M + u / K_BLKS;
                        const int kb = u - (mr - M) * K_BLKS;
                        smSFA_sh[mr][kb] = 127u;
                    }
                }
                __syncthreads();

                uint4 pre_sh1[BURST_ITERS];
                load_sh_half(kc * 2 + 1, pre_sh1);
                #pragma unroll
                for (int kb_in = 0; kb_in < HALF_BLKS; ++kb_in) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &smA[ar_sh][(kb_in * 2 + a_lane_c) ^ (ar_sh & 7)]);
                    if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 1])[t];
                    ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(
                        sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1, smSFA_sh[row_sfa_sh][kb_in], smSFB_sh[kb_in]);
                }
                __syncthreads();
                store_chunk(pre_sh1);
                __syncthreads();

                if (kc + 1 == NUM_CHUNKS && n_act > 0) {
                    load_routed_e_chunk(active_exp[0], 0, pre_r0);
                }
                #pragma unroll
                for (int kb_in = 0; kb_in < HALF_BLKS; ++kb_in) {
                    const int kb = HALF_BLKS + kb_in;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &smA[ar_sh][(kb * 2 + a_lane_c) ^ (ar_sh & 7)]);
                    if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 0])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 1])[t];
                    ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(
                        sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1, smSFA_sh[row_sfa_sh][kb], smSFB_sh[kb]);
                }
            }
            if (g < M) {
                smOut[g][0][local_c0 + 0] = sd0;
                smOut[g][0][local_c0 + 1] = sd1;
            }
            if constexpr (M_TILE > 8) {
                if (g + 8 < M) {
                    smOut[g + 8][0][local_c0 + 0] = sd2;
                    smOut[g + 8][0][local_c0 + 1] = sd3;
                }
            }
            __syncthreads();

            // ---- PHASE 2 (TP=1/2): ROUTED EXPERTS W2 (NUM_CHUNKS chunks of 576, 0-ULP) ----
            if (n_act > 0) {
                #pragma unroll 1
                for (int ei = 0; ei < n_act; ++ei) {
                    const int p0 = expert_offs[ei];
                    const int p1 = expert_offs[ei + 1];
                    const int m_cnt = min(M_TILE, max(0, p1 - p0));
                    const int e = active_exp[ei];
                    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

                    if (tid < m_cnt) {
                        sm_tok[tid] = __ldg(expert_rows + p0 + tid);
                        sm_slot[tid] = __ldg(pair_slot + p0 + tid);
                    }

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll 1
                    for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                        if (kc > 0) __syncthreads();
                        store_chunk(pre_r0);
                        if (tid < 32) {
                            uint32_t w0, w1, w2, w3, w4;
                            decode_row_scales_chunk<TOTAL_BLKS>(s2_ptrs[e], o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
                            smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2;
                            smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                        }
                        if (tid < m_cnt) {
                            const uint8_t* sp = act_scale + static_cast<size_t>(p0 + tid) * TOTAL_BLKS + kc * K_BLKS;
                            smSFA[tid][0] = load_u32_unaligned(sp + 0);
                            smSFA[tid][1] = load_u32_unaligned(sp + 4);
                            smSFA[tid][2] = load_u32_unaligned(sp + 8);
                            smSFA[tid][3] = load_u32_unaligned(sp + 12);
                            smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                          | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                        }
                        for (int u = tid; u < m_cnt * U4_ROW; u += 128) {
                            const int mr = u / U4_ROW;
                            const int c16 = u - mr * U4_ROW;
                            const uint4* src = reinterpret_cast<const uint4*>(
                                act_fp8 + static_cast<size_t>(p0 + mr) * K_DIM + kc * CHUNK_DIM);
                            smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                        }
                        __syncthreads();

                        if (kc + 1 < NUM_CHUNKS) {
                            load_routed_e_chunk(e, kc + 1, pre_r0);
                        } else if (ei + 1 < n_act) {
                            load_routed_e_chunk(active_exp[ei + 1], 0, pre_r0);
                        }

                        if (m_cnt > 0) {
                            const int row_sfa = g + (t & 1) * 8;
                            const int sr = (row_sfa < m_cnt) ? row_sfa : 0;
                            const uint32_t sfa0 = smSFA[sr][0], sfa1 = smSFA[sr][1], sfa2 = smSFA[sr][2], sfa3 = smSFA[sr][3], sfa4 = smSFA[sr][4];
                            const uint32_t sf0 = smSFB[col_w][0], sf1 = smSFB[col_w][1], sf2 = smSFB[col_w][2], sf3 = smSFB[col_w][3], sf4 = smSFB[col_w][4];

                            auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, uint32_t sfa_pk) {
                                constexpr int bid_k = decltype(bid_tag)::value;
                                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[col_w][kb]);
                                const uint32_t pk = __byte_perm(
                                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                                uint32_t b0, b1;
                                expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                                const int ar = (a_lane_r < m_cnt) ? a_lane_r : 0;
                                const int ac = kb * 2 + a_lane_c;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                                mma_m16n8k32_e4m3_e2m1_bid<bid_k>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                            };
                            step_kb(std::integral_constant<int, 0>{},  0, sf0, sfa0);
                            step_kb(std::integral_constant<int, 1>{},  1, sf0, sfa0);
                            step_kb(std::integral_constant<int, 2>{},  2, sf0, sfa0);
                            step_kb(std::integral_constant<int, 3>{},  3, sf0, sfa0);
                            step_kb(std::integral_constant<int, 0>{},  4, sf1, sfa1);
                            step_kb(std::integral_constant<int, 1>{},  5, sf1, sfa1);
                            step_kb(std::integral_constant<int, 2>{},  6, sf1, sfa1);
                            step_kb(std::integral_constant<int, 3>{},  7, sf1, sfa1);
                            step_kb(std::integral_constant<int, 0>{},  8, sf2, sfa2);
                            step_kb(std::integral_constant<int, 1>{},  9, sf2, sfa2);
                            step_kb(std::integral_constant<int, 2>{}, 10, sf2, sfa2);
                            step_kb(std::integral_constant<int, 3>{}, 11, sf2, sfa2);
                            step_kb(std::integral_constant<int, 0>{}, 12, sf3, sfa3);
                            step_kb(std::integral_constant<int, 1>{}, 13, sf3, sfa3);
                            step_kb(std::integral_constant<int, 2>{}, 14, sf3, sfa3);
                            step_kb(std::integral_constant<int, 3>{}, 15, sf3, sfa3);
                            step_kb(std::integral_constant<int, 0>{}, 16, sf4, sfa4);
                            step_kb(std::integral_constant<int, 1>{}, 17, sf4, sfa4);
                        }
                    }

                    if (m_cnt > 0) {
                        if (g < m_cnt) {
                            const int tok = sm_tok[g];
                            const int slot = ds41::dspark_moe_m3::compact_w2_smout_slot(static_cast<int>(sm_slot[g]));
                            if (static_cast<unsigned>(tok) < static_cast<unsigned>(M) &&
                                static_cast<unsigned>(slot - 1) < 3u) {
                                smOut[tok][slot][local_c0 + 0] = d0;
                                smOut[tok][slot][local_c0 + 1] = d1;
                            }
                        }
                        if constexpr (M_TILE > 8) {
                            if (g + 8 < m_cnt) {
                                const int tok = sm_tok[g + 8];
                                const int slot = ds41::dspark_moe_m3::compact_w2_smout_slot(static_cast<int>(sm_slot[g + 8]));
                                if (static_cast<unsigned>(tok) < static_cast<unsigned>(M) &&
                                    static_cast<unsigned>(slot - 1) < 3u) {
                                    smOut[tok][slot][local_c0 + 0] = d2;
                                    smOut[tok][slot][local_c0 + 1] = d3;
                                }
                            }
                        }
                    }
                    if (ei + 1 < n_act) __syncthreads();
                }
            }
        } else {
        // ---- PHASE 1: SHARED EXPERT W2 (MXFP8, 2 halves of 9 or 12 K-blocks, 0-ULP) ----
        for (int u = tid; u < M * U4_ROW; u += 128) {
            const int mr = u / U4_ROW;
            const int c16 = u - mr * U4_ROW;
            const uint4* src = reinterpret_cast<const uint4*>(sh_act_fp8 + static_cast<size_t>(mr) * K_DIM);
            smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
        }
        if (M < M_TILE) {
            for (int u = tid; u < (M_TILE - M) * U4_ROW; u += 128) {
                const int mr = M + u / U4_ROW;
                const int c16 = u - (mr - M) * U4_ROW;
                smA[mr][c16 ^ (mr & 7)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int u = tid; u < M * K_BLKS; u += 128) {
            const int mr = u / K_BLKS;
            const int kb = u - mr * K_BLKS;
            smSFA_sh[mr][kb] = __ldg(sh_act_sc + static_cast<size_t>(mr) * K_BLKS + kb);
        }
        if (M < M_TILE) {
            for (int u = tid; u < (M_TILE - M) * K_BLKS; u += 128) {
                const int mr = M + u / K_BLKS;
                const int kb = u - (mr - M) * K_BLKS;
                smSFA_sh[mr][kb] = 127u;
            }
        }
        __syncthreads();

        uint4 pre_sh1[BURST_ITERS];
        load_sh_half(1, pre_sh1);
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        const int ar_sh = (M_TILE <= 8) ? (a_lane_r & 7) : a_lane_r;
        const int row_sfa_sh = (M_TILE <= 8) ? g : (g + (t & 1) * 8);
        #pragma unroll
        for (int kb_in = 0; kb_in < HALF_BLKS; ++kb_in) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smA[ar_sh][(kb_in * 2 + a_lane_c) ^ (ar_sh & 7)]);
            if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 0])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 1])[t];
            ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1, smSFA_sh[row_sfa_sh][kb_in], smSFB_sh[kb_in]);
        }
        __syncthreads();
        store_chunk(pre_sh1);
        __syncthreads();

        // Strictly AFTER pdl_wait(): overlap routed expert e0 weight load behind sh_w2 half-1 compute.
        const int n_act = min(kDsparkRoutedExperts, max(0, *d_num_active));
        uint4 pre_r0[BURST_ITERS];
        if (n_act > 0) {
            load_routed_e(active_exp[0], pre_r0);
        }
        #pragma unroll
        for (int kb_in = 0; kb_in < HALF_BLKS; ++kb_in) {
            const int kb = HALF_BLKS + kb_in;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smA[ar_sh][(kb * 2 + a_lane_c) ^ (ar_sh & 7)]);
            if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 0])[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[col_w][kb_in * 2 + 1])[t];
            ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1, smSFA_sh[row_sfa_sh][kb], smSFB_sh[kb]);
        }
        if (g < M) {
            smOut[g][0][local_c0 + 0] = sd0;
            smOut[g][0][local_c0 + 1] = sd1;
        }
        if constexpr (M_TILE > 8) {
            if (g + 8 < M) {
                smOut[g + 8][0][local_c0 + 0] = sd2;
                smOut[g + 8][0][local_c0 + 1] = sd3;
            }
        }
        __syncthreads();

        // ---- PHASE 2: ROUTED EXPERTS W2 (MXFP4, pipelined across 0..n_act-1) ----
        if (n_act > 0) {
            #pragma unroll 1
            for (int ei = 0; ei < n_act; ++ei) {
                const int p0 = expert_offs[ei];
                const int p1 = expert_offs[ei + 1];
                const int m_cnt = min(M_TILE, max(0, p1 - p0));
                const int e = active_exp[ei];

                store_chunk(pre_r0);
                if (tid < 32) {
                    const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
                    if constexpr (K_BLKS == 24) {
                        uint32_t w[6];
                        decode_row_scales_24(s2_ptrs[e], o2_e, n_cta_base + tid, N, w);
                        #pragma unroll
                        for (int i = 0; i < 6; ++i) smSFB[tid][i] = w[i];
                    } else {
                        uint32_t w0, w1, w2, w3, w4;
                        decode_row_scales_k<K_BLKS>(s2_ptrs[e], o2_e, n_cta_base + tid, N, w0, w1, w2, w3, w4);
                        smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                    }
                }
                if (tid < m_cnt) {
                    sm_tok[tid] = __ldg(expert_rows + p0 + tid);
                    sm_slot[tid] = __ldg(pair_slot + p0 + tid);
                    const uint8_t* sp = act_scale + static_cast<size_t>(p0 + tid) * K_BLKS;
                    smSFA[tid][0] = load_u32_unaligned(sp + 0);
                    smSFA[tid][1] = load_u32_unaligned(sp + 4);
                    smSFA[tid][2] = load_u32_unaligned(sp + 8);
                    smSFA[tid][3] = load_u32_unaligned(sp + 12);
                    if constexpr (K_BLKS == 24) {
                        smSFA[tid][4] = load_u32_unaligned(sp + 16);
                        smSFA[tid][5] = load_u32_unaligned(sp + 20);
                    } else {
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    }
                }
                for (int u = tid; u < m_cnt * U4_ROW; u += 128) {
                    const int mr = u / U4_ROW;
                    const int c16 = u - mr * U4_ROW;
                    const uint4* src = reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(p0 + mr) * K_DIM);
                    smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                __syncthreads();

                if (ei + 1 < n_act) {
                    load_routed_e(active_exp[ei + 1], pre_r0);
                }

                if (m_cnt > 0) {
                    const int row_sfa = g + (t & 1) * 8;
                    const int sr = (row_sfa < m_cnt) ? row_sfa : 0;
                    const uint32_t sfa0 = smSFA[sr][0], sfa1 = smSFA[sr][1], sfa2 = smSFA[sr][2], sfa3 = smSFA[sr][3], sfa4 = smSFA[sr][4];
                    const uint32_t sf0 = smSFB[col_w][0], sf1 = smSFB[col_w][1], sf2 = smSFB[col_w][2], sf3 = smSFB[col_w][3], sf4 = smSFB[col_w][4];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

                    auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, uint32_t sfa_pk) {
                        constexpr int bid_k = decltype(bid_tag)::value;
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[col_w][kb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ar = (a_lane_r < m_cnt) ? a_lane_r : 0;
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                        mma_m16n8k32_e4m3_e2m1_bid<bid_k>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    step_kb(std::integral_constant<int, 0>{},  0, sf0, sfa0);
                    step_kb(std::integral_constant<int, 1>{},  1, sf0, sfa0);
                    step_kb(std::integral_constant<int, 2>{},  2, sf0, sfa0);
                    step_kb(std::integral_constant<int, 3>{},  3, sf0, sfa0);
                    step_kb(std::integral_constant<int, 0>{},  4, sf1, sfa1);
                    step_kb(std::integral_constant<int, 1>{},  5, sf1, sfa1);
                    step_kb(std::integral_constant<int, 2>{},  6, sf1, sfa1);
                    step_kb(std::integral_constant<int, 3>{},  7, sf1, sfa1);
                    step_kb(std::integral_constant<int, 0>{},  8, sf2, sfa2);
                    step_kb(std::integral_constant<int, 1>{},  9, sf2, sfa2);
                    step_kb(std::integral_constant<int, 2>{}, 10, sf2, sfa2);
                    step_kb(std::integral_constant<int, 3>{}, 11, sf2, sfa2);
                    step_kb(std::integral_constant<int, 0>{}, 12, sf3, sfa3);
                    step_kb(std::integral_constant<int, 1>{}, 13, sf3, sfa3);
                    step_kb(std::integral_constant<int, 2>{}, 14, sf3, sfa3);
                    step_kb(std::integral_constant<int, 3>{}, 15, sf3, sfa3);
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, sfa4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, sfa4);
                    if constexpr (K_BLKS == 24) {
                        const uint32_t sfa5 = smSFA[sr][5], sf5 = smSFB[col_w][5];
                        step_kb(std::integral_constant<int, 2>{}, 18, sf4, sfa4);
                        step_kb(std::integral_constant<int, 3>{}, 19, sf4, sfa4);
                        step_kb(std::integral_constant<int, 0>{}, 20, sf5, sfa5);
                        step_kb(std::integral_constant<int, 1>{}, 21, sf5, sfa5);
                        step_kb(std::integral_constant<int, 2>{}, 22, sf5, sfa5);
                        step_kb(std::integral_constant<int, 3>{}, 23, sf5, sfa5);
                    }

                    if (g < m_cnt) {
                        const int tok = sm_tok[g];
                        const int slot = ds41::dspark_moe_m3::compact_w2_smout_slot(static_cast<int>(sm_slot[g]));
                        if (static_cast<unsigned>(tok) < static_cast<unsigned>(M) &&
                            static_cast<unsigned>(slot - 1) < 3u) {
                            smOut[tok][slot][local_c0 + 0] = d0;
                            smOut[tok][slot][local_c0 + 1] = d1;
                        }
                    }
                    if constexpr (M_TILE > 8) {
                        if (g + 8 < m_cnt) {
                            const int tok = sm_tok[g + 8];
                            const int slot = ds41::dspark_moe_m3::compact_w2_smout_slot(static_cast<int>(sm_slot[g + 8]));
                            if (static_cast<unsigned>(tok) < static_cast<unsigned>(M) &&
                                static_cast<unsigned>(slot - 1) < 3u) {
                                smOut[tok][slot][local_c0 + 0] = d2;
                                smOut[tok][slot][local_c0 + 1] = d3;
                            }
                        }
                    }
                }
                if (ei + 1 < n_act) __syncthreads();
            }
        }
        } // end NUM_CHUNKS > 1 vs else (compact_pdl)
    }

    // ---- PHASE 3: DIRECT-MR 1-WAVE CREDIT + EXACT FP32 ASCENDING-SLOT FOLD EPILOGUE ----
    __shared__ float* sm_dmr_tx;
    if constexpr (DIRECT_MR) {
        if (tid < 32) {
            const uint64_t next_seq = dmr_sink.ring_ds->gpu_seq_counter + 1ull;
            const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                dmr_sink.ring_ctrl, dmr_sink.ring_ds, next_seq);
            if (tid == 0) {
                if (ok) {
                    const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, dmr_sink.ring_ds->initial_seq);
                    sm_dmr_tx = reinterpret_cast<float*>(dmr_sink.ring_ds->tx_buf[sidx]);
                } else {
                    sm_dmr_tx = moe_out;
                }
            }
        }
    }
    __syncthreads();

    if (n_cta_base < N) {
        float* const eff_out = DIRECT_MR ? sm_dmr_tx : moe_out;
        for (int i = tid; i < M * 32; i += 128) {
            const int m = i >> 5;
            const int c = i & 31;
            float acc = smOut[m][0][c];
            acc = __fadd_rn(acc, smOut[m][1][c]);
            acc = __fadd_rn(acc, smOut[m][2][c]);
            acc = __fadd_rn(acc, smOut[m][3][c]);
            const size_t off = static_cast<size_t>(m) * N + n_cta_base + c;
            if constexpr (DIRECT_MR) {
                __stcg(eff_out + off, acc);
            } else {
                eff_out[off] = acc;
            }
        }
    }

    if constexpr (DIRECT_MR) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x);
            uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&dmr_sink.wave_sync->direct_mr_cta_done) : "memory");
#else
            prev = atomicAdd(&dmr_sink.wave_sync->direct_mr_cta_done, 1u);
#endif
            if (prev + 1u == total_ctas) {
                dmr_sink.wave_sync->direct_mr_cta_done = 0u;
                (void)ds41::comm::ds41_ring_signal_ready_device(
                    dmr_sink.ring_ctrl, dmr_sink.op,
                    static_cast<uint64_t>(dmr_sink.M) * static_cast<uint64_t>(N),
                    static_cast<uint32_t>(sizeof(float)), dmr_sink.flags,
                    dmr_sink.ring_ds, /*skip_ctrl_fault_check=*/false);
            }
        }
    }
}

// ============================================================================
// SECTION 4: Compact 2064 B Top-256 Sorted Shortlist Merge
//   Clean-room port of `kimi-fast/src/dspark_shortlist.cuh` +
//   `kimi_dspark_shortlist.h` for TP4 sampled `top_k <= 256` target/draft
//   merges (avoids full-vocab AllGather!).
//   - Wire row = exact 2064 B: `ids[256]` (1024 B) + `vals[256]` (1024 B) +
//     `lse` (4 B) + 12 B padding (16B aligned).
//   - 256-thread warp-parallel binary-search `merge_sorted`: 0-byte / 0-ULP
//     bit-exact to reference `winner_search` across all tie & spent edge cases!
// ============================================================================

inline constexpr uint32_t kShortlistCount  = 256u;
inline constexpr float    kShortlistSpent  = -1e38f;
inline constexpr uint32_t kShortlistIdMask = 0xFFFFFu; // 20 bits (up to 1,048,575 >= kVocabSize 129,280)

struct alignas(16) DsparkShortlistRow256 {
    uint32_t ids[kShortlistCount];
    float    vals[kShortlistCount];
    float    lse;
};
static_assert(sizeof(DsparkShortlistRow256) == 2064u, "DsparkShortlistRow256 must be exactly 2064 bytes");
static_assert(offsetof(DsparkShortlistRow256, vals) == 1024u, "vals must be at byte offset 1024");
static_assert(offsetof(DsparkShortlistRow256, lse) == 2048u, "lse must be at byte offset 2048");
static_assert(static_cast<uint32_t>(kVocabSize) <= kShortlistIdMask, "DS41 vocab fits 20-bit shortlist id mask");

struct ShortlistEntry {
    uint32_t id;
    float    score;
};

__host__ __device__ __forceinline__ bool shortlist_precedes(ShortlistEntry a, ShortlistEntry b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// Partition the first `k` winners between two descending 256-element lists (`O(log2(256)) = 8` steps).
__host__ __device__ __forceinline__ ShortlistEntry shortlist_merge_at(
    const ShortlistEntry* left, const ShortlistEntry* right, uint32_t k
) {
    uint32_t lo = 0u, hi = k;
    while (lo < hi) {
        const uint32_t i = (lo + hi) >> 1;
        if (shortlist_precedes(right[k - 1u - i], left[i])) hi = i;
        else lo = i + 1u;
    }
    const ShortlistEntry a = left[lo];
    const ShortlistEntry b = right[k - lo];
    return shortlist_precedes(b, a) ? b : a;
}

// Matches winner-search tie-breaking when all remaining scores equal `kShortlistSpent`.
__host__ __device__ __forceinline__ ShortlistEntry shortlist_finish(ShortlistEntry e, uint32_t min_id) {
    return {(e.score == kShortlistSpent ? min_id : e.id) & kShortlistIdMask, e.score};
}

template <unsigned MaxRanks, class RowAccessor>
__device__ __forceinline__ float shortlist_global_lse(RowAccessor rows, unsigned ranks) {
    float max_l = -1e30f;
    float lses[MaxRanks];
    for (uint32_t rk = 0u; rk < ranks; ++rk) {
        lses[rk] = rows(rk)->lse;
        if (lses[rk] > max_l) max_l = lses[rk];
    }
    float s = 0.0f;
    for (uint32_t rk = 0u; rk < ranks; ++rk) s += expf(lses[rk] - max_l);
    return max_l + logf(s);
}

template <class RowAccessor>
__device__ __forceinline__ ShortlistEntry shortlist_merge_sorted(RowAccessor rows, uint32_t ranks) {
    __shared__ ShortlistEntry left[kShortlistCount];
    __shared__ ShortlistEntry right[kShortlistCount];
    __shared__ uint32_t min_id;
    const uint32_t tid = threadIdx.x;
    const DsparkShortlistRow256* first = rows(0u);
    ShortlistEntry best{first->ids[tid], first->vals[tid]};
    uint32_t lane_min = best.id;
    for (uint32_t rk = 1u; rk < ranks; ++rk) {
        const DsparkShortlistRow256* next = rows(rk);
        const ShortlistEntry b{next->ids[tid], next->vals[tid]};
        lane_min = min(lane_min, b.id);
        left[tid]  = best;
        right[tid] = b;
        __syncthreads();
        best = shortlist_merge_at(left, right, tid);
        __syncthreads();
    }
    if (tid == 0u) min_id = 0xFFFFFFFFu;
    if (__syncthreads_or(best.score == kShortlistSpent)) {
        atomicMin(&min_id, lane_min);
        __syncthreads();
        return shortlist_finish(best, min_id);
    }
    return best;
}

template <unsigned MaxRanks, class RowAccessor>
__device__ __forceinline__ ShortlistEntry shortlist_winner_search(RowAccessor rows, unsigned ranks) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float    sm_wv[8];
    __shared__ uint32_t sm_wi[8];
    __shared__ uint32_t sm_win_slot;
    __shared__ uint32_t sm_out_ids[kShortlistCount];
    __shared__ float    sm_out_vals[kShortlistCount];

    uint32_t my_id[MaxRanks];
    float    my_val[MaxRanks];
    for (uint32_t rk = 0u; rk < MaxRanks; ++rk) {
        if (rk < ranks) {
            const DsparkShortlistRow256* r = rows(rk);
            my_id[rk]  = r->ids[tid];
            my_val[rk] = r->vals[tid];
        } else {
            my_id[rk]  = 0xFFFFFFFFu;
            my_val[rk] = kShortlistSpent;
        }
    }

    for (uint32_t k = 0u; k < kShortlistCount; ++k) {
        float bv = my_val[0];
        uint32_t bi = my_id[0];
        uint32_t bslot = tid;
        for (uint32_t rk = 1u; rk < MaxRanks; ++rk) {
            if (my_val[rk] > bv || (my_val[rk] == bv && my_id[rk] < bi)) {
                bv = my_val[rk]; bi = my_id[rk]; bslot = rk * kShortlistCount + tid;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bslot, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bslot = os; }
        }
        if (lane == 0u) {
            sm_wv[warp] = bv;
            sm_wi[warp] = (bi & kShortlistIdMask) | ((bslot & 0xFFFu) << 20u);
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? sm_wv[lane] : kShortlistSpent;
            uint32_t wp = (lane < 8u) ? sm_wi[lane] : kShortlistIdMask;
            uint32_t wi = wp & kShortlistIdMask;
            uint32_t ws = wp >> 20u;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0u) {
                sm_win_slot    = ws;
                sm_out_ids[k]  = wi;
                sm_out_vals[k] = wv;
            }
        }
        __syncthreads();
        const uint32_t win_s = sm_win_slot;
        if ((win_s & 255u) == tid) {
            const uint32_t rk = win_s >> 8u;
            if (rk < MaxRanks) my_val[rk] = kShortlistSpent;
        }
        __syncthreads();
    }
    return {sm_out_ids[tid], sm_out_vals[tid]};
}

struct ContiguousShortlistRows {
    const DsparkShortlistRow256* base;
    uint32_t row_stride; // num_rows per rank
    uint32_t row;

    __device__ __forceinline__ const DsparkShortlistRow256* operator()(uint32_t rk) const {
        return base + static_cast<size_t>(rk) * row_stride + row;
    }
};

struct Ptr4ShortlistRows {
    const DsparkShortlistRow256* r0;
    const DsparkShortlistRow256* r1;
    const DsparkShortlistRow256* r2;
    const DsparkShortlistRow256* r3;
    uint32_t row;

    __device__ __forceinline__ const DsparkShortlistRow256* operator()(uint32_t rk) const {
        const DsparkShortlistRow256* p = (rk == 0u) ? r0 : ((rk == 1u) ? r1 : ((rk == 2u) ? r2 : r3));
        return p + row;
    }
};

template <bool USE_SORTED_MERGE>
__global__ __launch_bounds__(256, 2) void dspark_shortlist_merge4_contig_kernel(
    const DsparkShortlistRow256* __restrict__ ag_rows, // [num_ranks, num_rows]
    DsparkShortlistRow256* __restrict__ out_rows,      // [num_rows]
    uint32_t num_rows,
    uint32_t num_ranks
) {
    for (uint32_t row = blockIdx.x; row < num_rows; row += gridDim.x) {
        ContiguousShortlistRows rows{ag_rows, num_rows, row};
        if (threadIdx.x == 0u) {
            out_rows[row].lse = shortlist_global_lse<4u>(rows, num_ranks);
        }
        ShortlistEntry e;
        if constexpr (USE_SORTED_MERGE) {
            e = shortlist_merge_sorted(rows, num_ranks);
        } else {
            e = shortlist_winner_search<4u>(rows, num_ranks);
        }
        out_rows[row].ids[threadIdx.x]  = e.id;
        out_rows[row].vals[threadIdx.x] = e.score;
        __syncthreads();
    }
}

template <bool USE_SORTED_MERGE>
__global__ __launch_bounds__(256, 2) void dspark_shortlist_merge4_ptrs_kernel(
    const DsparkShortlistRow256* __restrict__ r0,
    const DsparkShortlistRow256* __restrict__ r1,
    const DsparkShortlistRow256* __restrict__ r2,
    const DsparkShortlistRow256* __restrict__ r3,
    DsparkShortlistRow256* __restrict__ out_rows,
    uint32_t num_rows,
    uint32_t num_ranks
) {
    for (uint32_t row = blockIdx.x; row < num_rows; row += gridDim.x) {
        Ptr4ShortlistRows rows{r0, r1, r2, r3, row};
        if (threadIdx.x == 0u) {
            out_rows[row].lse = shortlist_global_lse<4u>(rows, num_ranks);
        }
        ShortlistEntry e;
        if constexpr (USE_SORTED_MERGE) {
            e = shortlist_merge_sorted(rows, num_ranks);
        } else {
            e = shortlist_winner_search<4u>(rows, num_ranks);
        }
        out_rows[row].ids[threadIdx.x]  = e.id;
        out_rows[row].vals[threadIdx.x] = e.score;
        __syncthreads();
    }
}

// ============================================================================
// SECTION 5: Clean Host-Side Launch Wrappers
// ============================================================================

inline void launch_dspark_dedup_scatter_rope_tail64_bf16(
    const __nv_bfloat16* d_q_dedup, const int32_t* d_positions, const float* d_freqs32,
    __nv_bfloat16* d_q_full, int B, int blk, int H_local, int D, cudaStream_t stream
) {
    const int M_d = B * blk;
    if (M_d <= 0 || H_local <= 0) return;
    dspark_dedup_scatter_rope_tail64_bf16_kernel<<<dim3(H_local, M_d), 64, 0, stream>>>(
        d_q_dedup, d_positions, d_freqs32, d_q_full, B, blk, H_local, D);
}

inline void launch_dspark_dedup_kv_norm_rope_qdq(
    const __nv_bfloat16* d_kv_dedup, const void* d_kv_norm_w, uint32_t kv_norm_dtype,
    const int32_t* d_positions, const float* d_freqs32,
    __nv_bfloat16* d_kv_full, int B, int blk, float eps, cudaStream_t stream
) {
    const int M_d = B * blk;
    if (M_d <= 0) return;
    dspark_dedup_kv_norm_rope_qdq_kernel<<<M_d, 256, 0, stream>>>(
        d_kv_dedup, d_kv_norm_w, kv_norm_dtype, d_positions, d_freqs32, d_kv_full, B, blk, eps);
}

inline void launch_dspark_dedup_wq_b_rope(
    const uint8_t* d_qr_dedup_fp8, const uint8_t* d_qr_dedup_sc,
    const uint8_t* d_wqb_fp8, const uint8_t* d_wqb_sc,
    const int32_t* d_positions, const float* d_freqs32,
    __nv_bfloat16* d_q_full, int B, int blk, int N, int K, int w_row_off, cudaStream_t stream
) {
    const int M_ded = B + 1;
    if (M_ded <= 0 || N <= 0) return;
    if (M_ded <= 16) {
        dspark_dedup_wq_b_rope_kernel<1, 4, 8, 2><<<N / 32, 128, 0, stream>>>(
            d_qr_dedup_fp8, d_qr_dedup_sc, d_wqb_fp8, d_wqb_sc,
            d_positions, d_freqs32, d_q_full, B, blk, N, K, w_row_off);
    } else {
        dspark_dedup_wq_b_rope_kernel<2, 4, 8, 2><<<N / 32, 256, 0, stream>>>(
            d_qr_dedup_fp8, d_qr_dedup_sc, d_wqb_fp8, d_wqb_sc,
            d_positions, d_freqs32, d_q_full, B, blk, N, K, w_row_off);
    }
}

inline void launch_dspark_inv_rope_tail64_quant_fp8(
    const __nv_bfloat16* d_o_local, const int32_t* d_positions, const float* d_freqs32,
    uint8_t* d_out_fp8, uint8_t* d_out_sc, int M, int H_local, cudaStream_t stream
) {
    if (M <= 0 || H_local <= 0) return;
    dspark_inv_rope_tail64_quant_fp8_kernel<<<dim3(H_local, M), 128, 0, stream>>>(
        d_o_local, d_positions, d_freqs32, d_out_fp8, d_out_sc, M, H_local);
}

inline void launch_dspark_dedup_embed_mhc_init_norm_quant(
    const int32_t* d_dedup_token_ids,
    const void* d_embed_w, uint32_t embed_dtype,
    const void* d_norm_w, uint32_t norm_dtype,
    __nv_bfloat16* d_h4_dedup, float* d_rsqrt_dedup,
    __nv_bfloat16* d_x_norm_dedup, uint8_t* d_act_fp8_dedup, uint8_t* d_act_sc_dedup,
    int M_dedup, int H, int vocab_size, float eps, cudaStream_t stream
) {
    if (M_dedup <= 0) return;
    dspark_dedup_embed_mhc_init_norm_quant_kernel<<<M_dedup, 256, 0, stream>>>(
        d_dedup_token_ids, d_embed_w, embed_dtype, d_norm_w, norm_dtype,
        d_h4_dedup, d_rsqrt_dedup, d_x_norm_dedup, d_act_fp8_dedup, d_act_sc_dedup,
        M_dedup, H, vocab_size, eps);
}

inline cudaError_t launch_dspark_mhc_project_sinkhorn(
    const __nv_bfloat16* d_h4, const void* d_hc_fn, uint32_t fn_dtype,
    const float* d_rsqrt, float* d_split_scratch, uint32_t* d_arrive_ctr,
    const void* d_hc_scale, uint32_t scale_dtype,
    const void* d_hc_base,  uint32_t base_dtype,
    float* d_out_pre, float* d_out_post, float* d_out_comb,
    int M, int H4, cudaStream_t stream, bool parallel_finish = true
) {
    if (M <= 0) return cudaSuccess;
    const bool tiled = parallel_finish && M > 8;
    if (fn_dtype == ds41::pack::DTYPE_BF16) {
        dspark_mhc_project_sinkhorn_kernel<true, 8><<<dim3(24, 1, 8), 128, 0, stream>>>(
            d_h4, d_hc_fn, d_rsqrt, d_split_scratch, tiled ? nullptr : d_arrive_ctr,
            d_hc_scale, scale_dtype, d_hc_base, base_dtype,
            d_out_pre, d_out_post, d_out_comb, M, H4);
    } else {
        dspark_mhc_project_sinkhorn_kernel<false, 8><<<dim3(24, 1, 8), 128, 0, stream>>>(
            d_h4, d_hc_fn, d_rsqrt, d_split_scratch, tiled ? nullptr : d_arrive_ctr,
            d_hc_scale, scale_dtype, d_hc_base, base_dtype,
            d_out_pre, d_out_post, d_out_comb, M, H4);
    }
    cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess) return lerr;
    if (tiled) {
        dspark_sinkhorn_tiles_kernel<<<(M + 7) / 8, 128, 0, stream>>>(
            d_split_scratch, d_rsqrt, d_hc_scale, scale_dtype, d_hc_base, base_dtype,
            d_out_pre, d_out_post, d_out_comb, M);
        lerr = cudaGetLastError();
    }
    return lerr;
}

template <bool SubOutIsBf16 = false, bool DEDUP_IN = false, bool WRITE_FP8 = true, bool WRITE_X_PRE = false>
inline void launch_dspark_mhc_post_update_norm_quant(
    const __nv_bfloat16* d_h4_in, const void* d_sub_out,
    const float* d_hc_post, const float* d_hc_comb, const float* d_next_pre_mix,
    const void* d_next_norm_w, uint32_t next_norm_dtype,
    __nv_bfloat16* d_h4_out, float* d_out_rsqrt,
    __nv_bfloat16* d_x_out, uint8_t* d_act_fp8_out, uint8_t* d_act_sc_out,
    __nv_bfloat16* d_x_pre_out,
    int M, int B, int blk, int H, float eps, cudaStream_t stream
) {
    if (M <= 0) return;
    dspark_mhc_post_update_norm_quant_256t_kernel<SubOutIsBf16, DEDUP_IN, WRITE_FP8, WRITE_X_PRE>
        <<<M, 256, 0, stream>>>(
            d_h4_in, d_sub_out, d_hc_post, d_hc_comb, d_next_pre_mix,
            d_next_norm_w, next_norm_dtype, d_h4_out, d_out_rsqrt,
            d_x_out, d_act_fp8_out, d_act_sc_out, d_x_pre_out,
            M, B, blk, H, eps);
}

inline cudaError_t launch_dspark_shared_w1w3_swiglu_quant(
    const uint8_t* d_a_fp8, const uint8_t* d_a_sc,
    const uint8_t* d_w1_fp8, const uint8_t* d_w1_sc,
    const uint8_t* d_w3_fp8, const uint8_t* d_w3_sc,
    float* d_scratch_gu, uint32_t* d_blk_arrive,
    uint8_t* d_out_fp8, uint8_t* d_out_sc,
    int M, int I_shared, int H, cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    if (M <= 16) {
        return ds41::decode_fused::launch_shared_w1w3_swiglu_quant_p12(
            d_a_fp8, d_a_sc, d_w1_fp8, d_w1_sc, d_w3_fp8, d_w3_sc,
            d_scratch_gu, d_blk_arrive, d_out_fp8, d_out_sc, M, I_shared, H, stream);
    }
    const int m_tiles = (M + 31) / 32;
    dspark_shared_w1w3_swiglu_quant_m32_kernel<16, 2>
        <<<dim3((I_shared / 8) * 2, m_tiles), 128, 0, stream>>>(
            d_a_fp8, d_a_sc, d_w1_fp8, d_w1_sc, d_w3_fp8, d_w3_sc,
            d_scratch_gu, d_blk_arrive, d_out_fp8, d_out_sc, M, I_shared, H);
    return cudaGetLastError();
}

inline cudaError_t launch_dspark_shared_w2(
    const uint8_t* d_sh_fp8, const uint8_t* d_sh_sc,
    const uint8_t* d_w2_fp8, const uint8_t* d_w2_sc,
    float* d_out_f32, int M, int H, int I_shared, cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    return ds41::decode_fused::launch_shared_w2_p12(
        d_sh_fp8, d_sh_sc, d_w2_fp8, d_w2_sc, d_out_f32, M, H, I_shared, 0, I_shared, stream);
}

inline cudaError_t launch_dspark_router_topk3_csr(
    const __nv_bfloat16* d_x_in, const __nv_bfloat16* d_gate_w,
    const void* d_gate_bias, uint32_t bias_dtype,
    float* d_raw_scores, int32_t* d_out_ids, float* d_out_weights,
    int32_t* d_active_exp, int32_t* d_expert_offs, int32_t* d_expert_rows,
    float* d_pair_rw, int32_t* d_tok_to_pairs, uint8_t* d_pair_slot,
    int32_t* d_out_num_active, uint32_t* d_out_work_ctr,
    int M, int E, int H, cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    if (!dspark_router_rows_ok(M) || E < kDsparkTopK || E > kDsparkRoutedExperts)
        return cudaErrorInvalidValue;
    if (M <= 16 && H == 5120 && (E & 7) == 0) {
        dspark_router_warp_kernel<5120><<<E/8, 32, 0, stream>>>(
            d_x_in, d_gate_w, d_raw_scores, M, E);
    } else if (M <= 16) {
        dspark_router_bf16_tc_kernel<1><<<dim3((E + 7) / 8, 1), 128, 0, stream>>>(
            d_x_in, d_gate_w, d_raw_scores, M, E, H);
    } else if (M <= 32) {
        dspark_router_bf16_tc_kernel<2><<<dim3((E + 7) / 8, 1), 128, 0, stream>>>(
            d_x_in, d_gate_w, d_raw_scores, M, E, H);
    } else {
        const int my = (M + 31) / 32;
        dspark_router_bf16_tc_kernel<2><<<dim3((E + 7) / 8, my), 128, 0, stream>>>(
            d_x_in, d_gate_w, d_raw_scores, M, E, H);
    }
    cudaError_t lerr = cudaGetLastError();
    if (lerr != cudaSuccess) return lerr;
    dspark_router_topk3_csr_kernel<<<1, 256, 0, stream>>>(
        d_raw_scores, d_gate_bias, bias_dtype,
        d_out_ids, d_out_weights,
        d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw, d_tok_to_pairs,
        d_pair_slot, d_out_num_active, d_out_work_ctr, M, E);
    return cudaGetLastError();
}

inline void launch_dspark_moe_w1w3(
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw,
    const int32_t* d_expert_offs, const int32_t* d_active_exp,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    uint8_t* d_act_fp8_out, uint8_t* d_act_sc_out,
    int M, int E_mtp, int topk, int K, int I_rank, int sm_count,
    const int32_t* d_num_active, uint32_t* d_work_ctr,
    cudaStream_t stream
) {
    const int max_active = (M * topk < E_mtp) ? (M * topk) : E_mtp;
    const int w1w3_ntiles = (I_rank + 31) / 32;
    if (M <= 16) {
        // At C1 an expert has at most eight rows, i.e. one M tile.
        // Schedule one block per possible task. The existing static path
        // checks n_act before loading pointers and needs no counter or CTA
        // barrier to claim work. W2 still uses its own ordered ticket queue.
        const bool single_tile = M <= 8;
        const int tasks = max_active * w1w3_ntiles;
        const int grid = single_tile || tasks < sm_count*4 ? tasks : sm_count*4;
        ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k16_m8_kernel<<<grid, 128, 0, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, I_rank, d_num_active, single_tile ? nullptr : d_work_ctr);
    } else if (M <= 48) {
        const int grid = (max_active * w1w3_ntiles < sm_count * 4) ? (max_active * w1w3_ntiles) : (sm_count * 4);
        ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<8><<<grid, 128, 0, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, I_rank, d_num_active, d_work_ctr);
    } else {
        const int grid = (max_active * w1w3_ntiles < sm_count * 3) ? (max_active * w1w3_ntiles) : (sm_count * 3);
        ds41::decode_moe_opt::rt_moe_decode_w1w3_p13c_k32pp_kernel<16><<<grid, 128, 0, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, I_rank, d_num_active, d_work_ctr);
    }
}

inline cudaError_t launch_dspark_moe_w2_fused_combine(
    const uint8_t* d_act_fp8, const uint8_t* d_act_scale,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    const int32_t* d_expert_rows, const uint8_t* d_pair_slot, const float* d_shared_out,
    float* d_moe_out, uint32_t* d_ticket, uint32_t* d_work_ctr,
    int M, int E_mtp, int topk, int I_rank, int H, int sm_count,
    cudaStream_t stream,
    DsparkW2DirectMrSink w2_dmr = {}
) {
    const int max_active = (M * topk < E_mtp) ? (M * topk) : E_mtp;
    const int ntiles = (H + 63) / 64;
    auto launch = [&](auto k_tag, auto sub_tag, auto dmr_tag) {
        constexpr int K = decltype(k_tag)::value, M_SUB = decltype(sub_tag)::value;
        // Tasks spin on tickets of earlier tasks, so the grid is never larger than what is resident.
        constexpr int CPSM = M_SUB == 1 ? ds41::moe_w2::Geom<K>::kCtasSub1 : ds41::moe_w2::Geom<K>::kCtasSub2;
        const int grid = (max_active * ntiles < sm_count * CPSM) ? (max_active * ntiles) : (sm_count * CPSM);
        dspark_moe_w2_fused_combine_kernel<K, M_SUB, 2, kDsparkTopK, decltype(dmr_tag)::value><<<grid, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
            d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, H, d_work_ctr,
            d_expert_rows, d_pair_slot, d_shared_out, d_ticket, w2_dmr);
        return cudaPeekAtLastError();
    };
    auto dispatch = [&](auto k_tag) {
        constexpr std::integral_constant<int, 1> one{};
        constexpr std::integral_constant<int, 2> two{};
        if (w2_dmr.active()) return M <= 48 ? launch(k_tag, one, std::true_type{}) : launch(k_tag, two, std::true_type{});
        return M <= 48 ? launch(k_tag, one, std::false_type{}) : launch(k_tag, two, std::false_type{});
    };
    if (I_rank == 576) return dispatch(std::integral_constant<int, 576>{});
    if (I_rank == 768) return dispatch(std::integral_constant<int, 768>{});
    if (I_rank == 1152) return dispatch(std::integral_constant<int, 1152>{});
    if (I_rank == 2304) return dispatch(std::integral_constant<int, 2304>{});
    if (I_rank == 512) return dispatch(std::integral_constant<int, 512>{});
    return cudaErrorInvalidValue; // nothing was launched
}

// Clean all-in-one DSpark MoE sublayer dispatcher (`E = 128, topk = 3`, fused shared + 255 GB/s routed!)
inline cudaError_t launch_dspark_moe_sublayer_fast(
    const __nv_bfloat16* d_x_in,
    const uint8_t* d_x_fp8, const uint8_t* d_x_sc,
    const __nv_bfloat16* d_gate_w, const void* d_gate_bias, uint32_t bias_dtype,
    const uint8_t* d_sh_w1_fp8, const uint8_t* d_sh_w1_sc,
    const uint8_t* d_sh_w3_fp8, const uint8_t* d_sh_w3_sc,
    const uint8_t* d_sh_w2_fp8, const uint8_t* d_sh_w2_sc,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    // Scratch & outputs
    float* d_raw_scores, int32_t* d_router_eids, float* d_router_rw,
    int32_t* d_active_exp, int32_t* d_expert_offs, int32_t* d_expert_rows,
    float* d_pair_rw, int32_t* d_tok_to_pairs, uint8_t* d_pair_slot,
    int32_t* d_num_active, uint32_t* d_work_ctr, uint32_t* d_ticket,
    float* d_sh_scratch_gu, uint32_t* d_sh_arrive,
    uint8_t* d_sh_act_fp8, uint8_t* d_sh_act_sc, float* d_shared_out,
    uint8_t* d_moe_act_fp8, uint8_t* d_moe_act_sc,
    float* d_moe_out,
    bool run_shared, int M, int E_mtp, int I_rank, int I_shared, int H, int sm_count,
    cudaStream_t stream,
    cudaStream_t aux_stream = nullptr,
    cudaEvent_t ev_in_ready = nullptr,
    cudaEvent_t ev_shared_done = nullptr,
    ds41::dspark_diet_p20a::DsparkMxfp4SharedBundle sh_fp4 = {},
    DsparkW2DirectMrSink w2_dmr = {},
    const ds41::dspark_expert_cache::DsparkExpertWait& expert_wait = {}
) {
    // 1. Fork before routing. Shared reads the already quantized input and
    // uses private scratch. Only routed W2 needs the result.
    // Fused Shared Expert (`w1+w3+SwiGLU+quant -> w2`, MXFP4 when Pass 20A dense FP4 active!)
    const bool use_sh_fp4 = sh_fp4.valid() && (sh_fp4.w1.rows == I_shared) && (sh_fp4.w1.cols == H);
    auto run_shared_on = [&](cudaStream_t st) -> cudaError_t {
        cudaError_t serr = cudaSuccess;
        if (use_sh_fp4) {
            ds41::dspark_diet_p20a::cuda::launch_dspark_shared_w1w3_swiglu_quant_mxfp4_p20a(
                d_x_fp8, d_x_sc, sh_fp4.w1, sh_fp4.w3,
                d_sh_scratch_gu, d_sh_arrive, d_sh_act_fp8, d_sh_act_sc, M, I_shared, H, st);
            if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
            ds41::dspark_diet_p20a::cuda::launch_shared_w2_mxfp4_p20a(
                d_sh_act_fp8, d_sh_act_sc, sh_fp4.w2, d_shared_out, M, H, I_shared, st);
            return cudaGetLastError();
        }
        if ((serr = launch_dspark_shared_w1w3_swiglu_quant(
                d_x_fp8, d_x_sc, d_sh_w1_fp8, d_sh_w1_sc, d_sh_w3_fp8, d_sh_w3_sc,
                d_sh_scratch_gu, d_sh_arrive, d_sh_act_fp8, d_sh_act_sc, M, I_shared, H, st)) != cudaSuccess) {
            return serr;
        }
        if ((serr = cudaGetLastError()) != cudaSuccess) return serr;
        if ((serr = launch_dspark_shared_w2(
                d_sh_act_fp8, d_sh_act_sc, d_sh_w2_fp8, d_sh_w2_sc, d_shared_out, M, H, I_shared, st)) != cudaSuccess) {
            return serr;
        }
        return cudaGetLastError();
    };
    const bool overlap_shared = run_shared && (aux_stream != nullptr) &&
                                (ev_in_ready != nullptr) && (ev_shared_done != nullptr);
    cudaError_t lerr = cudaSuccess;
    if (overlap_shared) {
        if ((lerr = cudaEventRecord(ev_in_ready, stream)) != cudaSuccess) return lerr;
        if ((lerr = cudaStreamWaitEvent(aux_stream, ev_in_ready, 0)) != cudaSuccess) return lerr;
        if ((lerr = run_shared_on(aux_stream)) != cudaSuccess) return lerr;
        if ((lerr = cudaEventRecord(ev_shared_done, aux_stream)) != cudaSuccess) return lerr;
    } else if (run_shared) {
        if ((lerr = run_shared_on(stream)) != cudaSuccess) return lerr;
    }

    // 2. Router + Canonical Top-3 + Parallel CSR + pair_slot + work_ctr reset
    if ((lerr = launch_dspark_router_topk3_csr(
            d_x_in, d_gate_w, d_gate_bias, bias_dtype,
            d_raw_scores, d_router_eids, d_router_rw,
            d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw, d_tok_to_pairs,
            d_pair_slot, d_num_active, d_work_ctr, M, E_mtp, H, stream)) != cudaSuccess) return lerr;
    if ((lerr = ds41::dspark_expert_cache::launch_dspark_expert_wait(
            expert_wait, d_active_exp, d_num_active, /*pdl=*/false, stream)) != cudaSuccess) return lerr;

    // 3. Fast Routed W1+W3+SwiGLU+Quant (`ds41_decode_moe_opt`, 250+ GB/s!)
    launch_dspark_moe_w1w3(
        d_x_fp8, d_x_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
        d_moe_act_fp8, d_moe_act_sc, M, E_mtp, kDsparkTopK, H, I_rank, sm_count,
        d_num_active, d_work_ctr + 0, stream);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

    // Wait for shared_out right before W2's fused combine reads it!
    if (overlap_shared) {
        if ((lerr = cudaStreamWaitEvent(stream, ev_shared_done, 0)) != cudaSuccess) return lerr;
    }

    // 4. Fast Routed W2 + Self-Resetting Ticketed Canonical Combine (`TOPK = 3`, 255+ GB/s, optional Direct-MR 1-Wave!)
    if ((lerr = launch_dspark_moe_w2_fused_combine(
            d_moe_act_fp8, d_moe_act_sc, d_expert_offs, d_active_exp, d_num_active,
            d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_expert_rows, d_pair_slot,
            run_shared ? d_shared_out : nullptr,
            d_moe_out, d_ticket, d_work_ctr + 1,
            M, E_mtp, kDsparkTopK, I_rank, H, sm_count, stream, w2_dmr)) != cudaSuccess) return lerr;
    return cudaGetLastError();
}

// 1-Stream Dual-PDL M3 DSpark MoE dispatcher (M <= 8, I_rank == I_shared, an m3_width(),
// H == 5120, raw UE8M0 or hybrid DTYPE_SCALE_HYB routed scales, shared owned by this rank).
// Zero aux stream / events / shared_out spill / ticket polling; exact FP32 SMEM fold + Direct-MR 1-Wave.
inline cudaError_t launch_dspark_moe_m3_pdl(
    const __nv_bfloat16* d_x_in,
    const uint8_t* d_x_fp8, const uint8_t* d_x_sc,
    const __nv_bfloat16* d_gate_w, const void* d_gate_bias, uint32_t bias_dtype,
    const uint8_t* d_sh_w1_fp8, const uint8_t* d_sh_w1_sc,
    const uint8_t* d_sh_w3_fp8, const uint8_t* d_sh_w3_sc,
    const uint8_t* d_sh_w2_fp8, const uint8_t* d_sh_w2_sc,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    float* d_raw_scores, int32_t* d_router_eids, float* d_router_rw,
    int32_t* d_active_exp, int32_t* d_expert_offs, int32_t* d_expert_rows,
    float* d_pair_rw, int32_t* d_tok_to_pairs, uint8_t* d_pair_slot,
    int32_t* d_num_active, uint32_t* d_work_ctr,
    uint8_t* d_sh_act_fp8, uint8_t* d_sh_act_sc,
    uint8_t* d_moe_act_fp8, uint8_t* d_moe_act_sc,
    float* d_moe_out,
    int M, int E_mtp, int I_rank, int H, int sm_count,
    bool use_pdl,
    cudaStream_t stream,
    DsparkW2DirectMrSink w2_dmr = {},
    const ds41::dspark_expert_cache::DsparkExpertWait& expert_wait = {}
) {
    if (M <= 0 || M > ds41::dspark_moe_m3::kDsparkM3ExtMaxM ||
        E_mtp <= 0 || (E_mtp & 7) != 0 || H <= 0 ||
        !ds41::dspark_moe_m3::m3_width(I_rank)) {
        return cudaErrorInvalidValue;
    }
    const int grid_router = E_mtp / 8;
    const int grid_fused  = ds41::dspark_moe_m3::fused_w1w3_grid_ctas(sm_count, I_rank / 32);
    const int grid_w2     = ds41::dspark_moe_m3::compact_w2_grid_ctas(H);
    const bool use_dmr    = w2_dmr.active() && (w2_dmr.M == M);

    auto launch_chain = [&](auto k_tag, auto pdl_tag, auto dmr_tag, auto mtile_tag) -> cudaError_t {
        constexpr bool PDL    = decltype(pdl_tag)::value;
        constexpr bool DMR    = decltype(dmr_tag)::value;
        constexpr int  M_TILE = decltype(mtile_tag)::value;
        cudaError_t err = ds41::decode_fused::detail::launch_pdl_kernel<PDL>(
            dim3(grid_router), dim3(32), 0, stream,
            dspark_router_warp_pdl_kernel<ds41::dspark_moe_m3::kDsparkM3Hidden, PDL>,
            d_x_in, d_gate_w, d_raw_scores, M, E_mtp);
        if (err != cudaSuccess) return err;

        err = ds41::decode_fused::detail::launch_pdl_kernel<PDL>(
            dim3(1), dim3(256), 0, stream,
            dspark_router_topk3_csr_pdl_kernel<PDL, M_TILE>,
            d_raw_scores, d_gate_bias, bias_dtype,
            d_router_eids, d_router_rw,
            d_active_exp, d_expert_offs, d_expert_rows, d_pair_rw, d_tok_to_pairs,
            d_pair_slot, d_num_active, d_work_ctr, M, E_mtp);
        if (err != cudaSuccess) return err;

        err = ds41::dspark_expert_cache::launch_dspark_expert_wait(expert_wait, d_active_exp, d_num_active, PDL, stream);
        if (err != cudaSuccess) return err;

        err = ds41::decode_fused::detail::launch_pdl_kernel<PDL>(
            dim3(grid_fused), dim3(128), 0, stream,
            dspark_moe_w1w3_fused_pdl_kernel<PDL, M_TILE>,
            d_x_fp8, d_x_sc,
            d_sh_w1_fp8, d_sh_w1_sc, d_sh_w3_fp8, d_sh_w3_sc,
            d_sh_act_fp8, d_sh_act_sc,
            d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_moe_act_fp8, d_moe_act_sc,
            M, H, I_rank, d_num_active, d_work_ctr + 0);
        if (err != cudaSuccess) return err;

        return ds41::decode_fused::detail::launch_pdl_kernel<PDL>(
            dim3(grid_w2), dim3(128), 0, stream,
            dspark_moe_w2_compact_pdl_kernel<PDL, DMR, M_TILE, decltype(k_tag)::value>,
            d_moe_act_fp8, d_moe_act_sc, d_expert_offs, d_active_exp, d_num_active,
            d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_expert_rows, d_pair_slot,
            d_sh_act_fp8, d_sh_act_sc, d_sh_w2_fp8, d_sh_w2_sc,
            d_moe_out, M, H, w2_dmr);
    };

    auto dispatch_k = [&](auto k_tag, auto mtile_tag) -> cudaError_t {
        if (use_pdl) {
            return use_dmr ? launch_chain(k_tag, std::true_type{}, std::true_type{}, mtile_tag)
                           : launch_chain(k_tag, std::true_type{}, std::false_type{}, mtile_tag);
        }
        return use_dmr ? launch_chain(k_tag, std::false_type{}, std::true_type{}, mtile_tag)
                       : launch_chain(k_tag, std::false_type{}, std::false_type{}, mtile_tag);
    };
    auto dispatch_mtile = [&](auto mtile_tag) -> cudaError_t {
        if (I_rank == 2304) return dispatch_k(std::integral_constant<int, 2304>{}, mtile_tag);
        if (I_rank == 1152) return dispatch_k(std::integral_constant<int, 1152>{}, mtile_tag);
        return I_rank == 768 ? dispatch_k(std::integral_constant<int, 768>{}, mtile_tag)
                             : dispatch_k(std::integral_constant<int, 576>{}, mtile_tag);
    };

    if (M <= ds41::dspark_moe_m3::kDsparkM3MaxM) {
        return dispatch_mtile(std::integral_constant<int, ds41::dspark_moe_m3::kDsparkM3MaxM>{});
    }
    return dispatch_mtile(std::integral_constant<int, ds41::dspark_moe_m3::kDsparkM3ExtMaxM>{});
}

inline void launch_dspark_shortlist_merge4(
    const DsparkShortlistRow256* d_ag_rows, // [num_ranks, num_rows]
    DsparkShortlistRow256* d_out_rows,      // [num_rows]
    int num_rows,
    int num_ranks,
    cudaStream_t stream
) {
    if (num_rows <= 0 || num_ranks <= 0) return;
    const uint32_t grid = static_cast<uint32_t>(num_rows);
    dspark_shortlist_merge4_contig_kernel<true><<<grid, kShortlistCount, 0, stream>>>(
        d_ag_rows, d_out_rows, static_cast<uint32_t>(num_rows), static_cast<uint32_t>(num_ranks));
}

inline void launch_dspark_shortlist_merge4(
    const DsparkShortlistRow256* d_r0,
    const DsparkShortlistRow256* d_r1,
    const DsparkShortlistRow256* d_r2,
    const DsparkShortlistRow256* d_r3,
    DsparkShortlistRow256* d_out_rows,
    int num_rows,
    int num_ranks,
    cudaStream_t stream
) {
    if (num_rows <= 0 || num_ranks <= 0) return;
    const uint32_t grid = static_cast<uint32_t>(num_rows);
    dspark_shortlist_merge4_ptrs_kernel<true><<<grid, kShortlistCount, 0, stream>>>(
        d_r0, d_r1, d_r2, d_r3, d_out_rows,
        static_cast<uint32_t>(num_rows), static_cast<uint32_t>(num_ranks));
}

inline void launch_dspark_shortlist_winner_search4(
    const DsparkShortlistRow256* d_ag_rows,
    DsparkShortlistRow256* d_out_rows,
    int num_rows,
    int num_ranks,
    cudaStream_t stream
) {
    if (num_rows <= 0 || num_ranks <= 0) return;
    const uint32_t grid = static_cast<uint32_t>(num_rows);
    dspark_shortlist_merge4_contig_kernel<false><<<grid, kShortlistCount, 0, stream>>>(
        d_ag_rows, d_out_rows, static_cast<uint32_t>(num_rows), static_cast<uint32_t>(num_ranks));
}

} // namespace ds41::dspark_body_opt
