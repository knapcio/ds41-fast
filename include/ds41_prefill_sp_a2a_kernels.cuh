#pragma once
// ============================================================================
// include/ds41_prefill_sp_a2a_kernels.cuh — Pass 15K Prefill Compute Optimization
//   0-ULP Bit-Exact Kernels for Blackwell GB10 (sm_121a: 48 SMs, 24 MiB L2)
//
// Self-contained header in `namespace ds41::prefill_p15k` — zero symbol
// conflicts with `ds41_prefill_attn_opt.cuh`, `ds41_prefill_opt.cuh`, or
// `ds41_prefill_superbatch.cuh`.
//
// Contents:
//   1. Fused `wo_a + Block-32 MXFP8 Quant + Direct SP A2A Pack` (`wo_a_sp_a2a`)
//      - Eliminates `rt_sp_wo_a2a_pack_kernel` and `mid_fp8`/`mid_sc` DRAM roundtrip
//      - Writes directly to `a2a_tx[4, M_sp_stride, 2112]` (including tail pad rows)
//      - 100% 0-ULP bit-exact vs `launch_prefill_wo_a_quant` + `rt_sp_wo_a2a_pack_kernel`
//   2. Fused Direct-from-`a2a_rx` 4-Quarter `wo_b` + Exact `((y0+y1)+(y2+y3)) -> BF16`
//      - Eliminates `rt_sp_wo_a2a_unpack_kernel` (-70 MB DRAM)
//      - Eliminates 4x FP32 DRAM output writes (-335.5 MB DRAM)
//      - Eliminates `rt_sp_wo_a2a_reduce4_to_bf16_kernel` (-377.5 MB DRAM)
//      - 100% 0-ULP bit-exact vs `unpack + 4x wo_b + reduce4_to_bf16`
//   3. Fused SP QKV AllGather MXFP8 KV Pack & Unpack (`1856 B/row` vs `2352 B/row`)
//      - `-21.1%` QKV AllGather wire traffic, 100% 0-ULP bit-exact!
//   4. Prefill SWA-128 + CSA2 Top-512 FlashAttention (0-ULP exact)
//   5. Prefill MoE `w1w3` 2-CTA/SM 3-Stage MXFP8xMXFP4 kernel (0-ULP exact)
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_tp_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ds41::prefill_p15k {

using ds41::prefill_attn_opt::pa_cp_async_16b_pol;
using ds41::prefill_attn_opt::pa_cp_async_commit;
using ds41::prefill_attn_opt::pa_cp_async_wait0;
using ds41::prefill_attn_opt::pa_cp_async_wait_n;
using ds41::prefill_attn_opt::pa_evict_first_pol;
using ds41::prefill_attn_opt::pa_evict_last_pol;
using ds41::prefill_attn_opt::pa_float_to_fp8_e4m3;
using ds41::prefill_attn_opt::pa_ldmatrix_x4;
using ds41::prefill_attn_opt::pa_mma_m16n8k32_e4m3_e4m3_bid;
using ds41::prefill_attn_opt::pa_st_f4_cg_pol;
using ds41::prefill_attn_opt::pa_st_u4_pol;
using ds41::prefill_attn_opt::pa_ue8m0_from_amax_fp8;
using ds41::prefill_attn_opt::pa_ue8m0_to_inv_float;

static constexpr int kSpWoA2aRowBytes = 2112; // 2048 FP8 + 64 UE8M0 = 132 x uint4
static constexpr int kSpWoA2aRowU4    = 132;

__device__ __forceinline__ float4 p15k_ld_f4_pol(const float4* ptr, uint64_t pol) { return ds41::prim::ld_f4_pol(ptr, pol); }

__device__ __forceinline__ void p15k_st_f4_wb_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.wb.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

// ============================================================================
// 1A. Fused `wo_a` + Block-32 MXFP8 Quant + Direct `a2a_tx[4, M_sp_stride, 2112]` Pack
//     - 128x128x64 3-Stage 256T TRUE 2-CTA/SM (49,944 B SMEM <= 50,176 B)
//     - Streams A (`evict_first`), pins W (`evict_last`) -> avoids 134 MB A thrashing 8 MB W!
//     - Writes directly to `a2a_tx` (FP8 at +0..2047, UE8M0 scale at +2048..2111)
//     - Zeroes/0x7F-fills padding rows `[M, 4*M_sp_stride)` directly -> ZERO pack kernel!
//     - 100% 0-ULP bit-exact to `launch_prefill_wo_a_quant` + `rt_sp_wo_a2a_pack_kernel`!
// ============================================================================
__global__ __launch_bounds__(256, 2) void rt_p15k_wo_a_quant_sp_a2a_kernel(
    const uint8_t* __restrict__ A_fp8,     // [M, 8192] (a_row_stride=8192, a_group_off=4096)
    const uint8_t* __restrict__ A_scale,   // [M, 256]
    const uint8_t* __restrict__ W_fp8,     // [groups*1024, 4096]
    const uint8_t* __restrict__ W_scale,   // [groups*32, 128]
    uint8_t* __restrict__ a2a_tx,          // [M_pad, 2112]
    int M, int M_pad,
    int N_per_grp, int K_per_grp,
    int a_row_stride, int a_group_off,
    int w_row_off, int w_group_row_stride,
    int c4_q_off = -1, int M_sp_stride = 0
) {
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 64;
    constexpr int STAGES = 3;
    constexpr int N_BLKS = 4; // 128 / 32

    const int grp_id = static_cast<int>(blockIdx.z);
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 64;
    const int wn = nw * 32;

    const int k_steps = K_per_grp >> 6;
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = K_per_grp >> 5;
    const int g_a_col_off = grp_id * a_group_off;
    const int g_a_kb_off = g_a_col_off >> 5;
    const int g_w_row_off = w_row_off + grp_id * w_group_row_stride;
    const int g_c_col_off = grp_id * N_per_grp; // 0 or 1024

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    // Exact 49,944 B SMEM <= 50,176 B (TRUE 2 CTAs/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4]; // 24,576 B
            uint4 smB[STAGES][N_TILE][4]; // 24,576 B
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE]; // 32,768 B
        struct {
            uint8_t fp8[M_TILE][N_TILE];      // 16,384 B
            uint8_t sc[M_TILE][N_BLKS];       //    512 B
        } q;
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE]; // 768 B
    __shared__ __align__(16) uint16_t smSFB[STAGES][N_BLKS]; //  24 B

    if (m_cta >= M) {
        // Pure padding CTA (M <= gm < M_pad): fill 0 FP8 and 0x7F scales directly!
        const int c_kb_off = (g_c_col_off + n_cta) >> 5;
        for (int u = tid; u < M_TILE * 8; u += 256) {
            const int r = u >> 3;
            const int c16 = u & 7;
            const int gm = m_cta + r;
            if (gm < M_pad) {
                const int dst_row = (c4_q_off >= 0)
                    ? (((c4_q_off + gm) & 3) * M_sp_stride + (gm >> 2))
                    : gm;
                uint8_t* row_ptr = a2a_tx + static_cast<size_t>(dst_row) * kSpWoA2aRowBytes;
                pa_st_u4_pol(reinterpret_cast<uint4*>(row_ptr + g_c_col_off + n_cta) + c16,
                             make_uint4(0u, 0u, 0u, 0u), ef);
                if (c16 == 0) {
                    *reinterpret_cast<uint32_t*>(row_ptr + 2048 + c_kb_off) = 0x7F7F7F7Fu;
                }
            }
        }
        return;
    }

    float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = (tid + 256) >> 2, c1 = (tid + 256) & 3, sw1 = c1 ^ ((r1 >> 1) & 3);
    const int gm0 = m_cta + r0, gm1 = m_cta + r1;
    const int gn0 = n_cta + r0, gn1 = n_cta + r1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 2;
        const int k_off = ks_step * K_STEP;
        // Both A (reused 8x across N-tiles in GROUP_M=8) and W (4 MB/group) stay L2-resident!
        if (gm0 < M) {
            pa_cp_async_16b_pol(&sm.p.smA[st][r0][sw0],
                A_fp8 + static_cast<size_t>(gm0) * a_row_stride + g_a_col_off + k_off + c0 * 16, el);
        } else {
            sm.p.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gm1 < M) {
            pa_cp_async_16b_pol(&sm.p.smA[st][r1][sw1],
                A_fp8 + static_cast<size_t>(gm1) * a_row_stride + g_a_col_off + k_off + c1 * 16, el);
        } else {
            sm.p.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 < N_per_grp) {
            pa_cp_async_16b_pol(&sm.p.smB[st][r0][sw0],
                W_fp8 + static_cast<size_t>(g_w_row_off + gn0) * K_per_grp + k_off + c0 * 16, el);
        } else {
            sm.p.smB[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 < N_per_grp) {
            pa_cp_async_16b_pol(&sm.p.smB[st][r1][sw1],
                W_fp8 + static_cast<size_t>(g_w_row_off + gn1) * K_per_grp + k_off + c1 * 16, el);
        } else {
            sm.p.smB[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        pa_cp_async_commit();

        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[st][tid] = (gm < M)
                ? __ldg(reinterpret_cast<const uint16_t*>(A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0))
                : static_cast<uint16_t>(0x7F7Fu);
        } else if (tid < M_TILE + N_BLKS) {
            const int b_idx = tid - M_TILE;
            const int gn = n_cta + b_idx * 32;
            smSFB[st][b_idx] = (gn < N_per_grp)
                ? __ldg(reinterpret_cast<const uint16_t*>(W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + kb0))
                : static_cast<uint16_t>(0x7F7Fu);
        }
    };

    auto compute_kb = [&](auto st_tag, auto kb_tag, const uint32_t (&sfa_pk)[4], uint32_t sfb_pk) {
        constexpr int ST = decltype(st_tag)::value;
        constexpr int kb_in = decltype(kb_tag)::value;
        uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
        {
            const int br = wn + b_lane_r;
            const int bc = kb_in * 2 + b_lane_c;
            pa_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
        }
        {
            const int br = wn + 16 + b_lane_r;
            const int bc = kb_in * 2 + b_lane_c;
            pa_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
        }
        uint32_t a0, a1, a2, a3;
        {
            const int ar = wm + a_lane_r;
            const int ac = kb_in * 2 + a_lane_c;
            pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t na0, na1, na2, na3;
            if (mi + 1 < 4) {
                const int nar = wm + (mi + 1) * 16 + a_lane_r;
                const int nac = kb_in * 2 + a_lane_c;
                pa_ldmatrix_x4(na0, na1, na2, na3, &sm.p.smA[ST][nar][nac ^ ((nar >> 1) & 3)]);
            }
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb_pk);
            if (mi + 1 < 4) {
                a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            }
        }
    };

    auto compute_stage = [&](auto st_tag) {
        constexpr int ST = decltype(st_tag)::value;
        uint32_t sfa_pk[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0_s = wm + mi * 16 + g;
            sfa_pk[mi] = static_cast<uint32_t>(smSFA[ST][(t & 1) ? (r0_s + 8) : r0_s]);
        }
        const uint32_t sfb_pk = static_cast<uint32_t>(smSFB[ST][nw]);
        compute_kb(st_tag, std::integral_constant<int, 0>{}, sfa_pk, sfb_pk);
        compute_kb(st_tag, std::integral_constant<int, 1>{}, sfa_pk, sfb_pk);
    };

    if (k_steps > 0) issue_step(0, 0);
    if (k_steps > 1) {
        issue_step(1, 1);
        pa_cp_async_wait_n<1>();
    } else if (k_steps == 1) {
        pa_cp_async_wait0();
    }
    __syncthreads();

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ks += 3) {
        if (ks + 2 < k_steps) issue_step(2, ks + 2);
        compute_stage(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            if (ks + 2 < k_steps) pa_cp_async_wait_n<1>();
            else                  pa_cp_async_wait0();
            __syncthreads();
            if (ks + 3 < k_steps) issue_step(0, ks + 3);
            compute_stage(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                if (ks + 3 < k_steps) pa_cp_async_wait_n<1>();
                else                  pa_cp_async_wait0();
                __syncthreads();
                if (ks + 4 < k_steps) issue_step(1, ks + 4);
                compute_stage(std::integral_constant<int, 2>{});
                if (ks + 3 < k_steps) {
                    if (ks + 4 < k_steps) pa_cp_async_wait_n<1>();
                    else                  pa_cp_async_wait0();
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    // Register-only Block-32 BF16->MXFP8 quant (ZERO smC_bf roundtrip! Each warp owns exact 32-col block `wn`!)
    // Exact 0-ULP match to `rt_prefill_mxfp8_128x128_k64_s3_kernel<true, true>`:
    //   each row has 32 elements = 4 x 8 cols held by 4 threads (`t = 0..3`) in the SAME warp!
    //   -> amax reduction across `t = 0..3` via 2 warp shuffles (`xor 1`, `xor 2`)!
    //   -> write quantized FP8 into `sm.q.fp8[128][128]` + `sm.q.sc[128][4]` -> coalesced 16B stores to `a2a_tx`!
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int lr0 = wm + mi * 16 + g;
        const int lr1 = lr0 + 8;
#if DS41_HAS_PTX92_DEQUANT
        __nv_bfloat162 b0[4], b1[4];
        __nv_bfloat162 amax0_b2 = ds41::prim::u32_to_bf16x2(0u);
        __nv_bfloat162 amax1_b2 = ds41::prim::u32_to_bf16x2(0u);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            b0[ni] = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
            b1[ni] = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
            amax0_b2 = __hmax2(amax0_b2, __habs2(b0[ni]));
            amax1_b2 = __hmax2(amax1_b2, __habs2(b1[ni]));
        }
        const float2 a0f = __bfloat1622float2(amax0_b2);
        const float2 a1f = __bfloat1622float2(amax1_b2);
        float amax0 = fmaxf(a0f.x, a0f.y);
        float amax1 = fmaxf(a1f.x, a1f.y);
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
        const uint16_t sf01 = ds41::prim::ue8m0x2_from_amax_fp8(amax0, amax1);
        const uint8_t s0 = static_cast<uint8_t>(sf01 & 0xFFu);
        const uint8_t s1 = static_cast<uint8_t>(sf01 >> 8);
        const uint32_t inv_bf2_0 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s0);
        const uint32_t inv_bf2_1 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s1);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn + ni * 8 + t * 2;
            const uint16_t p0 = ds41::prim::bf16x2_scale_to_fp8_e4m3x2_clamped(
                ds41::prim::bf16x2_to_u32(b0[ni]), inv_bf2_0);
            const uint16_t p1 = ds41::prim::bf16x2_scale_to_fp8_e4m3x2_clamped(
                ds41::prim::bf16x2_to_u32(b1[ni]), inv_bf2_1);
            std::memcpy(&sm.q.fp8[lr0][lc], &p0, sizeof(p0));
            std::memcpy(&sm.q.fp8[lr1][lc], &p1, sizeof(p1));
        }
#else
        float2 f0[4], f1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f0[ni] = __bfloat1622float2(__floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]));
            f1[ni] = __bfloat1622float2(__floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]));
            amax0 = fmaxf(amax0, fmaxf(fabsf(f0[ni].x), fabsf(f0[ni].y)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(f1[ni].x), fabsf(f1[ni].y)));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
        const uint8_t s0 = pa_ue8m0_from_amax_fp8(amax0);
        const uint8_t s1 = pa_ue8m0_from_amax_fp8(amax1);
        const float is0 = pa_ue8m0_to_inv_float(s0);
        const float is1 = pa_ue8m0_to_inv_float(s1);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn + ni * 8 + t * 2;
            const uint16_t p0 = static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[ni].x * is0))))
                              | (static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[ni].y * is0)))) << 8);
            const uint16_t p1 = static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[ni].x * is1))))
                              | (static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[ni].y * is1)))) << 8);
            *reinterpret_cast<uint16_t*>(&sm.q.fp8[lr0][lc]) = p0;
            *reinterpret_cast<uint16_t*>(&sm.q.fp8[lr1][lc]) = p1;
        }
#endif
        if (t == 0) {
            sm.q.sc[lr0][nw] = s0;
            sm.q.sc[lr1][nw] = s1;
        }
    }
    __syncthreads();

    // Coalesced 16B stores directly into `a2a_tx[dst_row, 2112]` (Block-SP OR Pass 16H Cyclic-4)!
    const int c_kb_off = (g_c_col_off + n_cta) >> 5;
    const uint4* sm_fp8_u4 = reinterpret_cast<const uint4*>(&sm.q.fp8[0][0]);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u = it * 256 + tid; // 0..1023 -> 128 rows x 8 uint4
        const int r = u >> 3;
        const int c16 = u & 7;
        const int gm = m_cta + r;
        if (gm < M) {
            const int dst_row = (c4_q_off >= 0)
                ? (((c4_q_off + gm) & 3) * M_sp_stride + (gm >> 2))
                : gm;
            uint8_t* row_ptr = a2a_tx + static_cast<size_t>(dst_row) * kSpWoA2aRowBytes;
            pa_st_u4_pol(reinterpret_cast<uint4*>(row_ptr + g_c_col_off + n_cta) + c16, sm_fp8_u4[u], ef);
            if (c16 == 0) {
                *reinterpret_cast<uint32_t*>(row_ptr + 2048 + c_kb_off) =
                    *reinterpret_cast<const uint32_t*>(&sm.q.sc[r][0]);
            }
        } else if (gm < M_pad) {
            const int dst_row = (c4_q_off >= 0)
                ? (((c4_q_off + gm) & 3) * M_sp_stride + (gm >> 2))
                : gm;
            uint8_t* row_ptr = a2a_tx + static_cast<size_t>(dst_row) * kSpWoA2aRowBytes;
            pa_st_u4_pol(reinterpret_cast<uint4*>(row_ptr + g_c_col_off + n_cta) + c16,
                         make_uint4(0u, 0u, 0u, 0u), ef);
            if (c16 == 0) {
                *reinterpret_cast<uint32_t*>(row_ptr + 2048 + c_kb_off) = 0x7F7F7F7Fu;
            }
        }
    }
}

inline cudaError_t launch_p15k_wo_a_quant_sp_a2a(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    uint8_t* a2a_tx,
    int M, int M_sp_stride,
    int N_per_grp, int K_per_grp, int num_groups,
    int a_row_stride, int a_group_off,
    int w_row_off, int w_group_row_stride,
    cudaStream_t stream,
    int c4_q_off = -1
) {
    const int M_pad = M_sp_stride * 4;
    const dim3 grid((N_per_grp + 127) / 128, (M_pad + 127) / 128, num_groups);
    rt_p15k_wo_a_quant_sp_a2a_kernel<<<grid, 256, 0, stream>>>(
        A_fp8, A_scale, W_fp8, W_scale, a2a_tx,
        M, M_pad, N_per_grp, K_per_grp,
        a_row_stride, a_group_off, w_row_off, w_group_row_stride,
        c4_q_off, M_sp_stride);
    return cudaPeekAtLastError();
}


// ============================================================================
// 1B-2. ZERO-STASH Pure-Register Direct-from-`a2a_rx` 4-Quarter `wo_b` (64x128x64 3-Stage)
//       - 256T (2 M-warps x 4 N-warps -> 32x32/warp = 32 floats/quarter!)
//       - Holds `cur[32]`, `s01[32]`, `s2[32]` = 96 acc floats -> ZERO external stash!
//       - SMEM = 3 * (64*64 + 128*64) + scales = 37,272 B <= 50,176 B!
//       - 100% 0-ULP BIT-EXACT to `unpack + 4x wo_b + reduce4_to_bf16`!
// ============================================================================
template <int GROUP_M = 8>
__global__ __launch_bounds__(256, 2) void rt_p15k_wo_b_sp_a2a_64x128_reg_kernel(
    const uint8_t* __restrict__ a2a_rx,   // [4, M_sp_stride, 2112]
    const uint8_t* __restrict__ W_fp8,    // [H, 8192]
    const uint8_t* __restrict__ W_scale,  // [H/32, 256]
    __nv_bfloat16* __restrict__ out_bf16, // [M_sp, H] BF16
    int M_sp, int M_sp_stride, int H
) {
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 128;
    constexpr int K_Q    = 2048;
    constexpr int K_STEP = 64;
    constexpr int K_STEPS_Q = K_Q / K_STEP; // 32
    constexpr int STAGES = 3;
    constexpr int N_BLKS = 4;
    constexpr int W_COLS = 8192;
    constexpr int W_K_BLKS = W_COLS >> 5;

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;
    if (m_cta >= M_sp || n_cta >= H) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 32;
    const int wn = nw * 32;

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4]; // 12,288 B
            uint4 smB[STAGES][N_TILE][4]; // 24,576 B -> 36,864 B total!
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE]; // 16,384 B
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE]; // 384 B
    __shared__ __align__(16) uint16_t smSFB[STAGES][N_BLKS]; //  24 B

    const int ar0 = tid >> 2, ac0 = tid & 3, asw0 = ac0 ^ ((ar0 >> 1) & 3);
    const int br0 = tid >> 2, bc0 = tid & 3, bsw0 = bc0 ^ ((br0 >> 1) & 3);
    const int br1 = (tid + 256) >> 2, bc1 = (tid + 256) & 3, bsw1 = bc1 ^ ((br1 >> 1) & 3);
    const int gm0 = m_cta + ar0;
    const int gn0 = n_cta + br0, gn1 = n_cta + br1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;
    const size_t q_rx_stride = static_cast<size_t>(M_sp_stride) * kSpWoA2aRowBytes;

    // 96 accumulators per thread -> ZERO external stash!
    float s01_0[2][4], s01_1[2][4], s01_2[2][4], s01_3[2][4];
    float s2_0[2][4],  s2_1[2][4],  s2_2[2][4],  s2_3[2][4];
    float d0[2][4],    d1[2][4],    d2[2][4],    d3[2][4];

    #pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        const uint8_t* rx_q = a2a_rx + static_cast<size_t>(q) * q_rx_stride;
        const int w_col_off = q * K_Q;
        const int w_kb_off  = w_col_off >> 5;

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        auto issue_step = [&](int st, int ks_step) {
            const int kb0 = ks_step * 2;
            const int k_off = ks_step * K_STEP;
            if (gm0 < M_sp) {
                pa_cp_async_16b_pol(&sm.p.smA[st][ar0][asw0],
                    rx_q + static_cast<size_t>(gm0) * kSpWoA2aRowBytes + k_off + ac0 * 16, el);
            } else {
                sm.p.smA[st][ar0][asw0] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn0 < H) {
                pa_cp_async_16b_pol(&sm.p.smB[st][br0][bsw0],
                    W_fp8 + static_cast<size_t>(gn0) * W_COLS + w_col_off + k_off + bc0 * 16, el);
            } else {
                sm.p.smB[st][br0][bsw0] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn1 < H) {
                pa_cp_async_16b_pol(&sm.p.smB[st][br1][bsw1],
                    W_fp8 + static_cast<size_t>(gn1) * W_COLS + w_col_off + k_off + bc1 * 16, el);
            } else {
                sm.p.smB[st][br1][bsw1] = make_uint4(0u, 0u, 0u, 0u);
            }
            pa_cp_async_commit();

            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                smSFA[st][tid] = (gm < M_sp)
                    ? __ldg(reinterpret_cast<const uint16_t*>(rx_q + static_cast<size_t>(gm) * kSpWoA2aRowBytes + 2048 + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            } else if (tid < M_TILE + N_BLKS) {
                const int b_idx = tid - M_TILE;
                const int gn = n_cta + b_idx * 32;
                smSFB[st][b_idx] = (gn < H)
                    ? __ldg(reinterpret_cast<const uint16_t*>(W_scale + static_cast<size_t>(gn >> 5) * W_K_BLKS + w_kb_off + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
        };

        auto compute_kb = [&](auto st_tag, auto kb_tag, const uint32_t (&sfa_pk)[2], uint32_t sfb_pk) {
            constexpr int ST = decltype(st_tag)::value;
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                pa_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
            }
            {
                const int br = wn + 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                pa_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
            }
            uint32_t a0, a1, a2, a3;
            {
                const int ar = wm + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
            }
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[0], sfb_pk);
            {
                const int ar = wm + 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
            }
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[1], sfb_pk);
        };

        auto compute_stage = [&](auto st_tag) {
            constexpr int ST = decltype(st_tag)::value;
            uint32_t sfa_pk[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0_s = wm + mi * 16 + g;
                sfa_pk[mi] = static_cast<uint32_t>(smSFA[ST][(t & 1) ? (r0_s + 8) : r0_s]);
            }
            const uint32_t sfb_pk = static_cast<uint32_t>(smSFB[ST][nw]);
            compute_kb(st_tag, std::integral_constant<int, 0>{}, sfa_pk, sfb_pk);
            compute_kb(st_tag, std::integral_constant<int, 1>{}, sfa_pk, sfb_pk);
        };

        issue_step(0, 0);
        issue_step(1, 1);
        pa_cp_async_wait_n<1>();
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS_Q; ks += 3) {
            if (ks + 2 < K_STEPS_Q) issue_step(2, ks + 2);
            compute_stage(std::integral_constant<int, 0>{});
            if (ks + 1 < K_STEPS_Q) {
                if (ks + 2 < K_STEPS_Q) pa_cp_async_wait_n<1>();
                else                    pa_cp_async_wait0();
                __syncthreads();
                if (ks + 3 < K_STEPS_Q) issue_step(0, ks + 3);
                compute_stage(std::integral_constant<int, 1>{});
                if (ks + 2 < K_STEPS_Q) {
                    if (ks + 3 < K_STEPS_Q) pa_cp_async_wait_n<1>();
                    else                    pa_cp_async_wait0();
                    __syncthreads();
                    if (ks + 4 < K_STEPS_Q) issue_step(1, ks + 4);
                    compute_stage(std::integral_constant<int, 2>{});
                    if (ks + 3 < K_STEPS_Q) {
                        if (ks + 4 < K_STEPS_Q) pa_cp_async_wait_n<1>();
                        else                    pa_cp_async_wait0();
                        __syncthreads();
                    }
                }
            }
        }
        __syncthreads();

        if (q == 0) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s01_0[mi][ni] = d0[mi][ni]; s01_1[mi][ni] = d1[mi][ni];
                    s01_2[mi][ni] = d2[mi][ni]; s01_3[mi][ni] = d3[mi][ni];
                }
        } else if (q == 1) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s01_0[mi][ni] = __fadd_rn(s01_0[mi][ni], d0[mi][ni]);
                    s01_1[mi][ni] = __fadd_rn(s01_1[mi][ni], d1[mi][ni]);
                    s01_2[mi][ni] = __fadd_rn(s01_2[mi][ni], d2[mi][ni]);
                    s01_3[mi][ni] = __fadd_rn(s01_3[mi][ni], d3[mi][ni]);
                }
        } else if (q == 2) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s2_0[mi][ni] = d0[mi][ni]; s2_1[mi][ni] = d1[mi][ni];
                    s2_2[mi][ni] = d2[mi][ni]; s2_3[mi][ni] = d3[mi][ni];
                }
        }
    }

    // Final exact ((y0+y1) + (y2+y3)) -> BF16 via smC_bf -> coalesced 16B stores!
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc0 = wn + ni * 8 + t * 2;
            const float f0 = __fadd_rn(s01_0[mi][ni], __fadd_rn(s2_0[mi][ni], d0[mi][ni]));
            const float f1 = __fadd_rn(s01_1[mi][ni], __fadd_rn(s2_1[mi][ni], d1[mi][ni]));
            const float f2 = __fadd_rn(s01_2[mi][ni], __fadd_rn(s2_2[mi][ni], d2[mi][ni]));
            const float f3 = __fadd_rn(s01_3[mi][ni], __fadd_rn(s2_3[mi][ni], d3[mi][ni]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(f0, f1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(f2, f3);
        }
    }
    __syncthreads();

    const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.smC_bf[0][0]);
    #pragma unroll
    for (int u = tid; u < M_TILE * 16; u += 256) {
        const int r = u >> 4, c8 = u & 15;
        const int gm = m_cta + r, gn = n_cta + c8 * 8;
        if (gm < M_sp && gn + 7 < H) {
            pa_st_u4_pol(reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(gm) * H + gn), smC4[u], ef);
        }
    }
}


inline cudaError_t launch_p15k_wo_b_sp_a2a_64x128_reg(
    const uint8_t* a2a_rx, const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* out_bf16,
    int M_sp, int M_sp_stride, int H, cudaStream_t stream
) {
    const dim3 grid((H + 127) / 128, (M_sp + 63) / 64);
    if (M_sp >= 2048) {
        rt_p15k_wo_b_sp_a2a_64x128_reg_kernel<24><<<grid, 256, 0, stream>>>(
            a2a_rx, W_fp8, W_scale, out_bf16, M_sp, M_sp_stride, H);
    } else {
        rt_p15k_wo_b_sp_a2a_64x128_reg_kernel<16><<<grid, 256, 0, stream>>>(
            a2a_rx, W_fp8, W_scale, out_bf16, M_sp, M_sp_stride, H);
    }
    return cudaPeekAtLastError();
}

// ============================================================================
// 1B-3. ZERO-STASH Pure-Register Direct-from-`a2a_rx` 4-Quarter `wo_b` (64x128x128 2-Stage!)
//       - 256T (2 M-warps x 4 N-warps -> 32x32/warp = 32 floats/quarter, 0 spills!)
//       - SMEM = 2 * (64*128 + 128*128) + uint32 scales = 49,704 B <= 50,176 B (TRUE 2 CTAs/SM!)
//       - K_STEP = 128 -> HALF the __syncthreads(), 4-scale uint32 loads with byte_id=0..3!
//       - GROUP_M=24 -> 1536 rows/group -> minimal W DRAM traffic!
//       - 100% 0-ULP BIT-EXACT to `unpack + 4x wo_b + reduce4_to_bf16`!
// ============================================================================
template <int GROUP_M = 24>
__global__ __launch_bounds__(256, 2) void rt_p15k_wo_b_sp_a2a_64x128_k128_kernel(
    const uint8_t* __restrict__ a2a_rx,   // [4, M_sp_stride, 2112]
    const uint8_t* __restrict__ W_fp8,    // [H, 8192]
    const uint8_t* __restrict__ W_scale,  // [H/32, 256]
    __nv_bfloat16* __restrict__ out_bf16, // [M_sp, H] BF16
    int M_sp, int M_sp_stride, int H
) {
    constexpr int M_TILE = 64;
    constexpr int N_TILE = 128;
    constexpr int K_Q    = 2048;
    constexpr int K_STEP = 128;
    constexpr int K_STEPS_Q = K_Q / K_STEP; // 16
    constexpr int STAGES = 2;
    constexpr int N_BLKS = 4;
    constexpr int W_COLS = 8192;
    constexpr int W_K_BLKS = W_COLS >> 5;

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;
    if (m_cta >= M_sp || n_cta >= H) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 32;
    const int wn = nw * 32;

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    // 2 * (64*8 + 128*8) * 16 = 49,152 B + 544 B scales = 49,696 B <= 50,176 B (TRUE 2 CTAs/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][8]; // 16,384 B
            uint4 smB[STAGES][N_TILE][8]; // 32,768 B
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE]; // 16,384 B
    } sm;
    __shared__ __align__(16) uint32_t smSFA[STAGES][M_TILE]; // 512 B
    __shared__ __align__(16) uint32_t smSFB[STAGES][N_BLKS]; //  32 B

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;
    const size_t q_rx_stride = static_cast<size_t>(M_sp_stride) * kSpWoA2aRowBytes;

    float s01_0[2][4], s01_1[2][4], s01_2[2][4], s01_3[2][4];
    float s2_0[2][4],  s2_1[2][4],  s2_2[2][4],  s2_3[2][4];
    float d0[2][4],    d1[2][4],    d2[2][4],    d3[2][4];

    #pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        const uint8_t* rx_q = a2a_rx + static_cast<size_t>(q) * q_rx_stride;
        const int w_col_off = q * K_Q;
        const int w_kb_off  = w_col_off >> 5;

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        auto issue_step = [&](int st, int ks_step) {
            const int kb0 = ks_step * 4;
            const int k_off = ks_step * K_STEP;
            // A: 64 rows x 8 uint4 = 512 -> 2 cp.async/thread
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u = it * 256 + tid;
                const int r = u >> 3, c = u & 7, sw = c ^ (r & 7);
                const int gm = m_cta + r;
                if (gm < M_sp) {
                    pa_cp_async_16b_pol(&sm.p.smA[st][r][sw],
                        rx_q + static_cast<size_t>(gm) * kSpWoA2aRowBytes + k_off + c * 16, el);
                } else {
                    sm.p.smA[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            // B: 128 rows x 8 uint4 = 1024 -> 4 cp.async/thread
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int u = it * 256 + tid;
                const int r = u >> 3, c = u & 7, sw = c ^ (r & 7);
                const int gn = n_cta + r;
                if (gn < H) {
                    pa_cp_async_16b_pol(&sm.p.smB[st][r][sw],
                        W_fp8 + static_cast<size_t>(gn) * W_COLS + w_col_off + k_off + c * 16, el);
                } else {
                    sm.p.smB[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            pa_cp_async_commit();

            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                smSFA[st][tid] = (gm < M_sp)
                    ? __ldg(reinterpret_cast<const uint32_t*>(rx_q + static_cast<size_t>(gm) * kSpWoA2aRowBytes + 2048 + kb0))
                    : 0x7F7F7F7Fu;
            } else if (tid < M_TILE + N_BLKS) {
                const int b_idx = tid - M_TILE;
                const int gn = n_cta + b_idx * 32;
                smSFB[st][b_idx] = (gn < H)
                    ? __ldg(reinterpret_cast<const uint32_t*>(W_scale + static_cast<size_t>(gn >> 5) * W_K_BLKS + w_kb_off + kb0))
                    : 0x7F7F7F7Fu;
            }
        };

        auto compute_kb = [&](int st, auto kb_tag, const uint32_t (&sfa_pk)[2], uint32_t sfb_pk) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                pa_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            {
                const int br = wn + 16 + b_lane_r;
                const int bc = kb_in * 2 + b_lane_c;
                pa_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[st][br][bc ^ (br & 7)]);
            }
            uint32_t a0, a1, a2, a3;
            {
                const int ar = wm + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[st][ar][ac ^ (ar & 7)]);
            }
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[0], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[0], sfb_pk);
            {
                const int ar = wm + 16 + a_lane_r;
                const int ac = kb_in * 2 + a_lane_c;
                pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[st][ar][ac ^ (ar & 7)]);
            }
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[1], sfb_pk);
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[1], sfb_pk);
        };

        int cur = 0;
        issue_step(0, 0);
        pa_cp_async_wait0();
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < K_STEPS_Q; ++ks) {
            const int nxt = cur ^ 1;
            if (ks + 1 < K_STEPS_Q) issue_step(nxt, ks + 1);
            uint32_t sfa_pk[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0_s = wm + mi * 16 + g;
                sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0_s + 8) : r0_s];
            }
            const uint32_t sfb_pk = smSFB[cur][nw];
            compute_kb(cur, std::integral_constant<int, 0>{}, sfa_pk, sfb_pk);
            compute_kb(cur, std::integral_constant<int, 1>{}, sfa_pk, sfb_pk);
            compute_kb(cur, std::integral_constant<int, 2>{}, sfa_pk, sfb_pk);
            compute_kb(cur, std::integral_constant<int, 3>{}, sfa_pk, sfb_pk);
            if (ks + 1 < K_STEPS_Q) {
                pa_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        if (q == 0) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s01_0[mi][ni] = d0[mi][ni]; s01_1[mi][ni] = d1[mi][ni];
                    s01_2[mi][ni] = d2[mi][ni]; s01_3[mi][ni] = d3[mi][ni];
                }
        } else if (q == 1) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s01_0[mi][ni] = __fadd_rn(s01_0[mi][ni], d0[mi][ni]);
                    s01_1[mi][ni] = __fadd_rn(s01_1[mi][ni], d1[mi][ni]);
                    s01_2[mi][ni] = __fadd_rn(s01_2[mi][ni], d2[mi][ni]);
                    s01_3[mi][ni] = __fadd_rn(s01_3[mi][ni], d3[mi][ni]);
                }
        } else if (q == 2) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    s2_0[mi][ni] = d0[mi][ni]; s2_1[mi][ni] = d1[mi][ni];
                    s2_2[mi][ni] = d2[mi][ni]; s2_3[mi][ni] = d3[mi][ni];
                }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc0 = wn + ni * 8 + t * 2;
            const float f0 = __fadd_rn(s01_0[mi][ni], __fadd_rn(s2_0[mi][ni], d0[mi][ni]));
            const float f1 = __fadd_rn(s01_1[mi][ni], __fadd_rn(s2_1[mi][ni], d1[mi][ni]));
            const float f2 = __fadd_rn(s01_2[mi][ni], __fadd_rn(s2_2[mi][ni], d2[mi][ni]));
            const float f3 = __fadd_rn(s01_3[mi][ni], __fadd_rn(s2_3[mi][ni], d3[mi][ni]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(f0, f1);
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(f2, f3);
        }
    }
    __syncthreads();

    const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.smC_bf[0][0]);
    #pragma unroll
    for (int u = tid; u < M_TILE * 16; u += 256) {
        const int r = u >> 4, c8 = u & 15;
        const int gm = m_cta + r, gn = n_cta + c8 * 8;
        if (gm < M_sp && gn + 7 < H) {
            pa_st_u4_pol(reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(gm) * H + gn), smC4[u], ef);
        }
    }
}

inline cudaError_t launch_p15k_wo_b_sp_a2a_64x128_k128(
    const uint8_t* a2a_rx, const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* out_bf16,
    int M_sp, int M_sp_stride, int H, cudaStream_t stream
) {
    const dim3 grid((H + 127) / 128, (M_sp + 63) / 64);
    if (M_sp >= 2048) {
        rt_p15k_wo_b_sp_a2a_64x128_k128_kernel<24><<<grid, 256, 0, stream>>>(
            a2a_rx, W_fp8, W_scale, out_bf16, M_sp, M_sp_stride, H);
    } else {
        rt_p15k_wo_b_sp_a2a_64x128_k128_kernel<16><<<grid, 256, 0, stream>>>(
            a2a_rx, W_fp8, W_scale, out_bf16, M_sp, M_sp_stride, H);
    }
    return cudaPeekAtLastError();
}


// ============================================================================
// 2. Prefill SWA-128 + CSA2 Top-512 FlashAttention (0-ULP exact)
//    P15K-HalfQ-2CTA (V4_5): 128T (4 Warps) x 2 CTAs/SM = 8 Warps/SM
//    - Half-Q in registers (`qreg[16][4]` = 64 regs/thread -> 50% fewer smQ ldmatrix!)
//    - Un-aliased `smRed` & `sm_win_ptrs` in freed lower-Q SMEM -> eliminates
//      20 intra-tile `__syncthreads()` barriers per query (4 SWA + 16 CSA)!
//    - Vectorized `cvt.rn.satfinite.e4m3x2.f32` epilogue quant
//    - Exact `50,176 B` dynamic SMEM (0 static SMEM, 0 spills, 239 regs) ->
//      TRUE 2 CTAs/SM on GB10 (sm_121a)
//    - 100.000% 0-ULP BIT-EXACT to `rt_prefill_csa2_flash_attn_opt_kernel`!
// ============================================================================

using ds41::prefill_attn_opt::pa_dequant_fp4_to_bf16_smem;
using ds41::prefill_attn_opt::pa_fast_exp2f;
using ds41::prefill_attn_opt::pa_ld_i32_pol;
using ds41::prefill_attn_opt::pa_ld_u2_pol;
using ds41::prefill_attn_opt::pa_ldmatrix_x4_trans;
using ds41::prefill_attn_opt::pa_load_dense_elem;
using ds41::prefill_attn_opt::pa_mma_m16n8k16_bf16;

__device__ __forceinline__ uint16_t p15k_f2_to_e4m3x2(float a, float b) {
    a = fmaxf(-448.0f, fminf(448.0f, a));
    b = fmaxf(-448.0f, fminf(448.0f, b));
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

inline constexpr size_t kP15kFlashOptSmemBytes = 50176u; // 49 KiB -> TRUE 2 CTAs/SM (0 static SMEM!)

// HEADS_PER_CTA = 8: the tail tile of 24 local heads (tp::head16_window). It loads and stores eight heads only.
// mma.m16n8k16 has 16 rows either way, so the instructions stay the same: rows 8..15 of Q hold leftover shared
// memory, which reaches rows 8..15 of the products only, and those are not stored.
// ROPE_Q: Q_local comes without its RoPE and gets it here (needs freqs32).
// Unhinted 16B cp.async (avoids ptxas sm_121a desc[UR<odd>] bug on HEADS_PER_CTA==8 Q/SWA loads).
__device__ __forceinline__ void p15k_cp_async_16b_nohint(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

template <int HEADS_PER_CTA = 16, bool ROPE_Q = false>
__global__ __launch_bounds__(128, 2) void rt_p15k_csa2_flash_attn_opt_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const uint8_t* __restrict__ comp_kv_fp4_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ O_local,
    uint8_t* __restrict__ O_fp8_out,
    uint8_t* __restrict__ O_sc_out,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1,
    const int32_t* comp_topk_phys = nullptr
) {
    static_assert(HEADS_PER_CTA == 16 || HEADS_PER_CTA == 8, "a full tile or the tail tile");
    const int m = static_cast<int>(blockIdx.y);
    const int h_tile = static_cast<int>(blockIdx.x) * HEADS_PER_CTA;
    if (m >= M || h_tile >= H_local) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    // Dynamic SMEM layout (exact 50,176 B, 0 static SMEM!):
    //   [0 .. 8192)     : smQ_lo initially -> freed after reg load -> smRed (256B) + sm_win_ptrs (256B)!
    //   [8192 .. 16384) : smQ_hi (D=256..511, 16x32 uint4s)
    //   [16384 .. 49152): smKV (32x64 uint4s = 32 KiB)
    //   [49152 .. 50176): smP  (16x16 uint32_t = 1 KiB) -> NEVER aliases smRed!
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint4* smQ_u4     = reinterpret_cast<uint4*>(dyn_smem);
    uint4* smQ_hi     = smQ_u4 + 512;
    uint4* smKV_u4    = reinterpret_cast<uint4*>(dyn_smem + 16384);
    uint32_t* smP_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 49152);
    float* smRed      = reinterpret_cast<float*>(dyn_smem + 0);
    const __nv_bfloat16** sm_win_ptrs = reinterpret_cast<const __nv_bfloat16**>(dyn_smem + 256);

    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * ds41::kHeadDim);
    #pragma unroll
    for (int u = tid; u < HEADS_PER_CTA * 64; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        const int half = c >> 5;
        const int ch = c & 31;
        if constexpr (HEADS_PER_CTA == 8) {
            p15k_cp_async_16b_nohint(&smQ_u4[half * 512 + r * 32 + (ch ^ (r & 7))], q_src + u);
        } else {
            pa_cp_async_16b_pol(&smQ_u4[half * 512 + r * 32 + (ch ^ (r & 7))], q_src + u, ef);
        }
    }
    pa_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;
    float row_m0 = pa_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g) * kLog2E;
    // With 8 heads per block, rows 8..15 hold no head: the sinks behind the tile may lie outside the table.
    float row_m1 = -CUDART_INF_F;
    if constexpr (HEADS_PER_CTA == 16) {
        row_m1 = pa_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g + 8) * kLog2E;
    }
    float row_l0 = (wid == 0) ? 1.0f : 0.0f;
    float row_l1 = (wid == 0) ? 1.0f : 0.0f;
    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};

    const int slot = slot_ids[m];
    const int pos = positions[m];
    const int win_start = max(0, pos - 127);
    const int win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0 && comp_kv_fp4_pool != nullptr) ? comp_topk_n[m] : 0;
    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * 128) : nullptr;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * 128;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * 4 + src_idx) * max_pages_per_slot) : nullptr;
    const bool use_phys = (ratio > 0 && src_idx >= 0 && comp_topk_phys != nullptr);
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? ((use_phys ? comp_topk_phys : comp_topk) + static_cast<size_t>(m) * 512) : nullptr;

    const int q_ld_row = lane & 15, q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = wid * 8 + (lane & 7), k_ld_swz = k_ld_row & 7, k_ld_c3 = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16;

    int32_t lane_cidx_next = -1;
    if (tk > 0 && lane < 8) {
        const int ki = wid * 8 + lane;
        if (ki < tk) lane_cidx_next = pa_ld_i32_pol(idx_row + ki, ef);
    }

    float2 rope_q[4];
    if constexpr (ROPE_Q) {                          // while Q is in flight: each lane computes one of the 32 pairs
        const float2 mine = ds41::prim::inv_rope_sincos(pos, freqs32, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) rope_q[j] = ds41::prim::inv_rope_shfl(mine, (lane & 7) * 4 + j);
    }

    pa_cp_async_wait0();
    __syncthreads();
    if constexpr (ROPE_Q) {                          // d = 448..511, one uint4 per thread; read after the next barrier
        if (tid < HEADS_PER_CTA * 8) {
            const int r = tid >> 3;
            uint4* p = &smQ_hi[r * 32 + ((24 + (tid & 7)) ^ (r & 7))];
            *p = ds41::prim::rope_u4(*p, rope_q);
        }
    }

    // Load lower half of Q (D=0..255) permanently into 64 registers/thread, freeing smQ_lo!
    uint32_t qreg[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        pa_ldmatrix_x4(qreg[i][0], qreg[i][1], qreg[i][2], qreg[i][3],
                       &smQ_u4[q_ld_row * 32 + ((i * 2 + q_ld_c1) ^ q_ld_swz)]);
    }
    __syncthreads();

    if (win_len > 0 && tid < 32) {
        if (tid < min(32, win_len)) {
            const int bm = (prev_row != nullptr)
                ? pa_ld_i32_pol(prev_row + tid, ef)
                : ((win_start + tid) - inline_win_p0);
            sm_win_ptrs[tid] = (bm >= 0)
                ? (kv_win_cur + static_cast<size_t>(bm) * ds41::kHeadDim)
                : (win_ring + (ring_layer_base + ((win_start + tid) & 127)) * ds41::kHeadDim);
        } else {
            sm_win_ptrs[tid] = nullptr;
        }
    }
    __syncthreads();

    auto run_k32 = [&](int tile_cnt, uint8_t my_wmask, bool do_pf, int32_t lane_cidx_in,
                       uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
        int32_t lane_ro = -1;
        if (do_pf && lane < 8 && lane_cidx_in >= 0) {
            if (use_phys) {
                lane_ro = lane_cidx_in;
            } else {
                const int pg = __ldg(pt + (lane_cidx_in >> 6));
                if (pg >= 0) lane_ro = (pg << 6) + (lane_cidx_in & 63);
            }
        }

        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        {
            uint32_t b0, b1, b2, b3;
            pa_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t nb0, nb1, nb2, nb3;
                pa_ldmatrix_x4(nb0, nb1, nb2, nb3,
                               &smKV_u4[k_ld_row * 64 + (((i + 1) * 4 + k_ld_c3) ^ k_ld_swz)]);
                pa_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3,
                                     qreg[i * 2 + 0][0], qreg[i * 2 + 0][1], qreg[i * 2 + 0][2], qreg[i * 2 + 0][3],
                                     b0, b1);
                pa_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3,
                                     qreg[i * 2 + 1][0], qreg[i * 2 + 1][1], qreg[i * 2 + 1][2], qreg[i * 2 + 1][3],
                                     b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
            uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
            pa_ldmatrix_x4(a0, a1, a2, a3, &smQ_hi[q_ld_row * 32 + ((0 + q_ld_c1) ^ q_ld_swz)]);
            pa_ldmatrix_x4(na0, na1, na2, na3, &smQ_hi[q_ld_row * 32 + ((2 + q_ld_c1) ^ q_ld_swz)]);
            #pragma unroll
            for (int dc = 0; dc < 28; dc += 4) {
                uint32_t nb0, nb1, nb2, nb3, pa0, pa1, pa2, pa3, pna0, pna1, pna2, pna3;
                pa_ldmatrix_x4(nb0, nb1, nb2, nb3,
                               &smKV_u4[k_ld_row * 64 + ((32 + dc + 4 + k_ld_c3) ^ k_ld_swz)]);
                pa_ldmatrix_x4(pa0, pa1, pa2, pa3,
                               &smQ_hi[q_ld_row * 32 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
                pa_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                pa_ldmatrix_x4(pna0, pna1, pna2, pna3,
                               &smQ_hi[q_ld_row * 32 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
                pa_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                a0 = pa0; a1 = pa1; a2 = pa2; a3 = pa3;
                na0 = pna0; na1 = pna1; na2 = pna2; na3 = pna3;
            }
            pa_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            pa_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
        }
        sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;

        if (do_pf) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t ro = __shfl_sync(0xFFFFFFFFu, lane_ro, r);
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * 288;
                    raw_io[r] = pa_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_io[r]  = __ldg(kp + 256 + lane);
                    nm |= static_cast<uint8_t>(1u << r);
                } else {
                    raw_io[r] = make_uint2(0u, 0u);
                    sc_io[r]  = 0u;
                }
            }
            next_wmask = nm;
        }

        const int kc0 = wid * 8 + t * 2, kc1 = kc0 + 1;
        const bool v0 = (kc0 < tile_cnt) && (((my_wmask >> (t * 2 + 0)) & 1u) != 0u);
        const bool v1 = (kc1 < tile_cnt) && (((my_wmask >> (t * 2 + 1)) & 1u) != 0u);
        const float l00 = v0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
        const float l01 = v1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
        const float l10 = v0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
        const float l11 = v1 ? (sa3 * scale_log2e) : -CUDART_INF_F;
        float m0 = fmaxf(l00, l01);
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        float m1 = fmaxf(l10, l11);
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        if (t == 0) {
            smRed[g * 4 + wid] = m0;
            smRed[(g + 8) * 4 + wid] = m1;
        }
        __syncthreads();
        const float tm0 = fmaxf(fmaxf(smRed[g * 4 + 0], smRed[g * 4 + 1]),
                                fmaxf(smRed[g * 4 + 2], smRed[g * 4 + 3]));
        const float tm1 = fmaxf(fmaxf(smRed[(g + 8) * 4 + 0], smRed[(g + 8) * 4 + 1]),
                                fmaxf(smRed[(g + 8) * 4 + 2], smRed[(g + 8) * 4 + 3]));
        const float m_new0 = fmaxf(row_m0, tm0);
        const float m_new1 = fmaxf(row_m1, tm1);
        const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : pa_fast_exp2f(row_m0 - m_new0);
        const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : pa_fast_exp2f(row_m1 - m_new1);
        const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
        const bool rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
        row_m0 = m_new0;
        row_m1 = m_new1;

        const float p00 = v0 ? pa_fast_exp2f(l00 - m_new0) : 0.0f;
        const float p01 = v1 ? pa_fast_exp2f(l01 - m_new0) : 0.0f;
        const float p10 = v0 ? pa_fast_exp2f(l10 - m_new1) : 0.0f;
        const float p11 = v1 ? pa_fast_exp2f(l11 - m_new1) : 0.0f;
        float ls0 = p00 + p01;
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        float ls1 = p10 + p11;
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        row_l0 = fmaf(row_l0, al0, ls0);
        row_l1 = fmaf(row_l1, al1, ls1);

        // No barrier needed here: smRed (offset 0) does NOT alias smP_u32 (offset 49152)!
        const __nv_bfloat162 pk0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 pk1 = __floats2bfloat162_rn(p10, p11);
        smP_u32[g * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk0);
        smP_u32[(g + 8) * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk1);
        if (rs0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; }
        }
        if (rs1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o2[j] *= al1; o3[j] *= al1; }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t pa0, pa1, pa2, pa3;
            pa_ldmatrix_x4(pa0, pa1, pa2, pa3,
                           &smP_u32[(lane & 15) * 16 + ks * 8 + (lane >> 4) * 4]);
            const int v_base = ks * 16 + v_ld_row;
            uint32_t bl0, bl1, br0, br1;
            pa_ldmatrix_x4_trans(bl0, bl1, br0, br1,
                                 &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
            #pragma unroll
            for (int j2 = 0; j2 < 7; ++j2) {
                uint32_t nbl0, nbl1, nbr0, nbr1;
                pa_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1,
                    &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                pa_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                                     pa0, pa1, pa2, pa3, bl0, bl1);
                pa_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                                     pa0, pa1, pa2, pa3, br0, br1);
                bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
            }
            pa_mma_m16n8k16_bf16(o0[14], o1[14], o2[14], o3[14], pa0, pa1, pa2, pa3, bl0, bl1);
            pa_mma_m16n8k16_bf16(o0[15], o1[15], o2[15], o3[15], pa0, pa1, pa2, pa3, br0, br1);
        }
    };

    uint2 raw_cur[8];
    uint8_t sc_cur[8];
    uint8_t wmask_cur = 0u;
    for (int w0 = 0; w0 < win_len; w0 += 32) {
        const int cnt = min(32, win_len - w0);
        if (w0 > 0) {
            if (tid < 32) {
                if (tid < cnt) {
                    const int bm = (prev_row != nullptr)
                        ? pa_ld_i32_pol(prev_row + w0 + tid, ef)
                        : ((win_start + w0 + tid) - inline_win_p0);
                    sm_win_ptrs[tid] = (bm >= 0)
                        ? (kv_win_cur + static_cast<size_t>(bm) * ds41::kHeadDim)
                        : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & 127)) * ds41::kHeadDim);
                } else {
                    sm_win_ptrs[tid] = nullptr;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int u = tid; u < 2048; u += 128) {
            const int kr = u >> 6, c = u & 63;
            const __nv_bfloat16* kp = sm_win_ptrs[kr];
            uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
            if (kp != nullptr) {
                if constexpr (HEADS_PER_CTA == 8) p15k_cp_async_16b_nohint(dst, reinterpret_cast<const uint4*>(kp) + c);
                else                              pa_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        pa_cp_async_commit();
        pa_cp_async_wait0();
        __syncthreads();
        run_k32(cnt, 0xFFu, (w0 + 32 >= win_len) && (tk > 0), lane_cidx_next, raw_cur, sc_cur, wmask_cur);
        __syncthreads();
    }

    if (tk > 0) {
        for (int t0 = 0; t0 < tk; t0 += 32) {
            const int cnt = min(32, tk - t0);
            const uint8_t wm = wmask_cur;
            lane_cidx_next = -1;
            if (t0 + 32 < tk && lane < 8) {
                const int ki = (t0 + 32) + wid * 8 + lane;
                if (ki < tk) lane_cidx_next = pa_ld_i32_pol(idx_row + ki, ef);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int kr = wid * 8 + r;
                if ((wm >> r) & 1u) {
                    pa_dequant_fp4_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                } else {
                    const int swz = kr & 7;
                    smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            run_k32(cnt, wm, (t0 + 32 < tk), lane_cidx_next, raw_cur, sc_cur, wmask_cur);
            if (t0 + 32 < tk) __syncthreads();
        }
    }

    __syncthreads();
    if (t == 0) {
        smRed[g * 4 + wid] = row_l0;
        smRed[(g + 8) * 4 + wid] = row_l1;
    }
    __syncthreads();
    const float inv0 = 1.0f / fmaxf(
        (smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]), 1e-20f);
    const float inv1 = 1.0f / fmaxf(
        (smRed[(g + 8) * 4 + 0] + smRed[(g + 8) * 4 + 1]) + (smRed[(g + 8) * 4 + 2] + smRed[(g + 8) * 4 + 3]), 1e-20f);
    __syncthreads(); // Ensure all warps finish reading smRed before smOut_fp8 reuses offset 0!

    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;
    const size_t h_r0 = h_base + g;
    const size_t h_r1 = h_base + g + 8;
    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc  = smOut_fp8 + 8192;

    float2 rope_sc = make_float2(0.0f, 1.0f);
    if (freqs32 != nullptr && wid == 3) rope_sc = ds41::prim::inv_rope_sincos(pos, freqs32, lane);
    #pragma unroll
    for (int bh = 0; bh < 4; ++bh) {
        __nv_bfloat162 bf0[4], bf1[4];
        float2 f0[4], f1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
        const bool do_rope = (freqs32 != nullptr) && (wid == 3) && (bh >= 2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            float x0 = o0[j] * inv0, x1 = o1[j] * inv0;
            float y0 = o2[j] * inv1, y1 = o3[j] * inv1;
            if (do_rope) {
                ds41::prim::inv_rope_pair(ds41::prim::inv_rope_shfl(rope_sc, (j - 8) * 4 + t), x0, x1, y0, y1);
            }
            bf0[k] = __floats2bfloat162_rn(x0, x1);
            bf1[k] = __floats2bfloat162_rn(y0, y1);
            f0[k] = __bfloat1622float2(bf0[k]);
            f1[k] = __bfloat1622float2(bf1[k]);
            amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
        }
        if (O_local != nullptr) {
            __nv_bfloat16* o_r0 = O_local + h_r0 * ds41::kHeadDim + d_warp_base;
            __nv_bfloat16* o_r1 = O_local + h_r1 * ds41::kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                if constexpr (HEADS_PER_CTA == 16) *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
            }
        }
        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            const uint8_t s0_u8 = pa_ue8m0_from_amax_fp8(amax0);
            const uint8_t s1_u8 = pa_ue8m0_from_amax_fp8(amax1);
            const float is0 = pa_ue8m0_to_inv_float(s0_u8);
            const float is1 = pa_ue8m0_to_inv_float(s1_u8);
            uint8_t* sm_r0 = smOut_fp8 + g * ds41::kHeadDim + d_warp_base;
            uint8_t* sm_r1 = smOut_fp8 + (g + 8) * ds41::kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p15k_f2_to_e4m3x2(f0[k].x * is0, f0[k].y * is0);
                *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p15k_f2_to_e4m3x2(f1[k].x * is1, f1[k].y * is1);
            }
            if (t == 0) {
                smOut_sc[g * 16 + wid * 4 + bh]       = s0_u8;
                smOut_sc[(g + 8) * 16 + wid * 4 + bh] = s1_u8;
            }
        }
    }
    if (O_fp8_out != nullptr && O_sc_out != nullptr) {
        __syncthreads();
        uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_base * ds41::kHeadDim);
        const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
        #pragma unroll
        for (int u = tid; u < HEADS_PER_CTA * (ds41::kHeadDim / 16); u += 128) {
            pa_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < HEADS_PER_CTA) {
            pa_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * 16) + tid,
                         reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}

inline cudaError_t init_p15k_kernel_attributes() {
    const cudaError_t err = cudaFuncSetAttribute(
        rt_p15k_csa2_flash_attn_opt_kernel<16>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kP15kFlashOptSmemBytes));
    if (err != cudaSuccess) return err;
    return cudaFuncSetAttribute(
        rt_p15k_csa2_flash_attn_opt_kernel<8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kP15kFlashOptSmemBytes));
}

// The ROPE_Q kernels are loaded only when DS41_PREFILL_DENSE_PERSIST uses them.
inline cudaError_t init_p15k_rope_q_kernel_attributes() {
    const int bytes = static_cast<int>(kP15kFlashOptSmemBytes);
    const cudaError_t err = cudaFuncSetAttribute(
        rt_p15k_csa2_flash_attn_opt_kernel<16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    return err != cudaSuccess ? err : cudaFuncSetAttribute(
        rt_p15k_csa2_flash_attn_opt_kernel<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

inline cudaError_t launch_p15k_csa2_flash_attn_opt(
    const __nv_bfloat16* Q_local,
    const __nv_bfloat16* kv_win_cur,
    const __nv_bfloat16* win_ring,
    const int32_t* batch_win_prev,
    const uint8_t* comp_kv_fp4_pool,
    const int32_t* page_tables,
    const int32_t* comp_topk,
    const int32_t* comp_topk_n,
    const int32_t* slot_ids,
    const int32_t* positions,
    const void* attn_sink,
    uint32_t sink_dtype,
    const float* freqs32,
    __nv_bfloat16* O_local,
    uint8_t* O_fp8_out,
    uint8_t* O_sc_out,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream,
    int inline_win_p0 = -1,
    const int32_t* comp_topk_phys = nullptr,
    bool rope_q = false                              // Q_local has no forward RoPE yet: apply it here
) {
    if (rope_q && freqs32 == nullptr) return cudaErrorInvalidValue;
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaError_t err = init_p15k_kernel_attributes();
        if (err != cudaSuccess) return err;
        s_attr_set = true;
    }
    if (rope_q) {
        static const cudaError_t s_rope_attr = init_p15k_rope_q_kernel_attributes();
        if (s_rope_attr != cudaSuccess) return s_rope_attr;
    }
    const int windows = ds41::tp::num_head16_windows(H_local); // 1, or 2 for 24 local heads: 16 + 8
    if (windows == 0) return cudaErrorInvalidValue;
    for (int i = 0; i < windows; ++i) {
        const ds41::tp::HeadWindow w = ds41::tp::head16_window(H_local, i);
        const size_t d0 = static_cast<size_t>(w.first) * ds41::kHeadDim;
        auto kernel = w.heads == 16 ? rt_p15k_csa2_flash_attn_opt_kernel<16> : rt_p15k_csa2_flash_attn_opt_kernel<8>;
        if (rope_q) kernel = w.heads == 16 ? rt_p15k_csa2_flash_attn_opt_kernel<16, true> : rt_p15k_csa2_flash_attn_opt_kernel<8, true>;
        kernel<<<dim3(w.tiles, M), 128, kP15kFlashOptSmemBytes, stream>>>(
            Q_local + d0, kv_win_cur, win_ring, batch_win_prev,
            comp_kv_fp4_pool, page_tables, comp_topk, comp_topk_n,
            slot_ids, positions, attn_sink, sink_dtype, freqs32,
            O_local ? O_local + d0 : nullptr,
            O_fp8_out ? O_fp8_out + d0 : nullptr,
            O_sc_out ? O_sc_out + d0 / 32 : nullptr, softmax_scale,
            M, H_local, head_base_global + w.first, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
            inline_win_p0, comp_topk_phys);
    }
    return cudaPeekAtLastError();
}

// ============================================================================
// 3. Fused SP QKV AllGather MXFP8 KV Pack & Unpack (1856 B/row vs 2352 B/row)
//    - `-21.1%` QKV AllGather RoCE wire (`-121.9 MB/20L` per rank @ M=16384!)
//    - Eliminates standalone `rt_sp_pack_qkv_ag_kernel` completely (fused into
//      `rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel`)!
//    - Row layout (`1856 B = 116 x uint4`, 16B-aligned per row):
//        u4[0..79]   (   0..1279): qr_fp8 [1280 B]
//        u4[80..82]  (1280..1327): qr_sc  [40 B] + 8 B zero pad
//        u4[83]      (1328..1343): kv_sc  [16 B UE8M0]
//        u4[84..115] (1344..1855): kv_fp8 [512 B E4M3]
//    - 100.000% 0-ULP BIT-EXACT to `rt_kv_win_norm_rope_fp8qdq_kernel` +
//      `rt_sp_pack_qkv_ag_kernel` + `rt_sp_unpack_qkv_ag_kernel`!
// ============================================================================
static constexpr int kSpQkvAgMxfp8RowBytes = 1856; // 116 x uint4 (-21.1% vs 2352 B!)
static constexpr int kSpQkvAgMxfp8RowU4    = 116;

// Local variant: omits s==0/255 guards for branchless QKV-AG unpack (only valid finite scales [1..254]).
__device__ __forceinline__ float p15k_ue8m0_to_float(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

// Local variant: direct reinterpret_cast form preserved for QKV-AG unpack SASS parity.
__device__ __forceinline__ float p15k_fp8_e4m3_to_float(uint8_t b) {
    return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
}

__global__ void rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel(
    __nv_bfloat16* __restrict__ kv_sp,         // [M_sp, 512] in-place RMSNorm+RoPE+FP8QDQ
    const void* __restrict__ w,                // [512]
    uint32_t w_dtype,
    const int32_t* __restrict__ positions,     // [M_sp]
    const float* __restrict__ freqs32,         // [32]
    const uint8_t* __restrict__ qr_fp8_sp,     // [M_sp, 1280]
    const uint8_t* __restrict__ qr_sc_sp,      // [M_sp, 40]
    uint8_t* __restrict__ packed_q,            // [M_sp_stride, 1856]
    int M_sp, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_sp) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = kv_sp + static_cast<size_t>(m) * ds41::kHeadDim;

    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHeadDim];
    __shared__ __align__(16) uint8_t sm_kv_fp8[ds41::kHeadDim];
    __shared__ __align__(16) uint8_t sm_kv_sc[16];
    __shared__ double sm_sq[8];

    // 1. Load 512 BF16 (64 uint4s -> tid < 64) + exact FP64 sum_sq
    double sq = 0.0;
    if (tid < 64) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + tid);
        reinterpret_cast<uint4*>(sm_x)[tid] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        sq = static_cast<double>(lsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const double tot = sm_sq[0] + sm_sq[1];
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(tot / static_cast<double>(ds41::kHeadDim) + static_cast<double>(eps)));

    // 2. Apply RMSNorm in SMEM (2 elems/thread)
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = k * 256 + tid;
        const float nw = pa_load_dense_elem(w, w_dtype, d);
        sm_x[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
    }
    __syncthreads();

    // 3. Apply Tail-64 RoPE in SMEM (tid < 32)
    if (tid < 32) {
        const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const int d0 = (ds41::kHeadDim - 64) + 2 * tid;
        const float x0 = __bfloat162float(sm_x[d0]);
        const float x1 = __bfloat162float(sm_x[d0 + 1]);
        sm_x[d0]     = __float2bfloat16(x0 * cs - x1 * sn);
        sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
    }
    __syncthreads();

    // 4. Exact Block-32 FP8 Quant + local BF16 Dequant in SMEM (16 blocks -> 2 blocks/warp)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kb = it * 8 + wid;
        const int col = kb * 32 + lane;
        const __nv_bfloat16 xb = sm_x[col];
        const float v = __bfloat162float(xb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = pa_ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
        sm_kv_fp8[col] = q;
        if (lane == 0) sm_kv_sc[kb] = s;
        // Preserve exact p15k_ue8m0_to_float semantics for s==0 (+0) and s==255 (+Inf),
        // matching the remote unpack kernel on receiving ranks 0-ULP!
        sm_x[col] = (s == 0u || s == 255u)
            ? __float2bfloat16(p15k_fp8_e4m3_to_float(q) * p15k_ue8m0_to_float(s))
            : ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
#else
        const float sc = p15k_ue8m0_to_float(s);
        const float inv_s = pa_ue8m0_to_inv_float(s);
        const uint8_t q = pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        sm_kv_fp8[col] = q;
        if (lane == 0) sm_kv_sc[kb] = s;
        sm_x[col] = __float2bfloat16(p15k_fp8_e4m3_to_float(q) * sc);
#endif
    }
    __syncthreads();

    // 5. Coalesced stores: local `kv_sp` BF16 + packed `packed_q[m, 1856]` in parallel!
    uint4* dst_row = reinterpret_cast<uint4*>(packed_q + static_cast<size_t>(m) * kSpQkvAgMxfp8RowBytes);
    if (tid < 64) {
        reinterpret_cast<uint4*>(xm)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    }
    if (tid < 80) {
        dst_row[tid] = __ldg(reinterpret_cast<const uint4*>(qr_fp8_sp + static_cast<size_t>(m) * 1280u) + tid);
    } else if (tid < 83) {
        const uint8_t* srow = qr_sc_sp + static_cast<size_t>(m) * 40u;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tid == 80) {
            const uint2 a = *reinterpret_cast<const uint2*>(srow + 0u);
            const uint2 b = *reinterpret_cast<const uint2*>(srow + 8u);
            v = make_uint4(a.x, a.y, b.x, b.y);
        } else if (tid == 81) {
            const uint2 a = *reinterpret_cast<const uint2*>(srow + 16u);
            const uint2 b = *reinterpret_cast<const uint2*>(srow + 24u);
            v = make_uint4(a.x, a.y, b.x, b.y);
        } else {
            const uint2 a = *reinterpret_cast<const uint2*>(srow + 32u);
            v.x = a.x;
            v.y = a.y;
        }
        dst_row[tid] = v;
    } else if (tid == 83) {
        dst_row[83] = *reinterpret_cast<const uint4*>(sm_kv_sc);
    } else if (tid < 116) {
        dst_row[tid] = reinterpret_cast<const uint4*>(sm_kv_fp8)[tid - 84];
    }
}

__global__ void rt_p15k_sp_unpack_qkv_ag_mxfp8_kernel(
    const uint8_t* __restrict__ packed_all,    // [4, M_sp_stride, 1856]
    uint8_t* __restrict__ qr_fp8_full,         // [M, 1280]
    uint8_t* __restrict__ qr_sc_full,          // [M, 40]
    __nv_bfloat16* __restrict__ kv_full,       // [M, 512]
    int M, int M_sp_stride, int self_rank
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int owner = m / M_sp_stride;
    if (owner == self_rank) return; // Own quarter already in place!

    const int tid = static_cast<int>(threadIdx.x); // 128 threads/row
    const uint8_t* row_b = packed_all + static_cast<size_t>(m) * kSpQkvAgMxfp8RowBytes;
    const uint4* row_u4  = reinterpret_cast<const uint4*>(row_b);

    __shared__ __align__(16) uint8_t sm_ksc[16];
    if (tid == 0) {
        *reinterpret_cast<uint4*>(sm_ksc) = __ldg(row_u4 + 83);
    }
    if (tid < 80) {
        reinterpret_cast<uint4*>(qr_fp8_full + static_cast<size_t>(m) * 1280u)[tid] = __ldg(row_u4 + tid);
    } else if (tid < 83) {
        const uint4 v = __ldg(row_u4 + tid);
        uint8_t* srow = qr_sc_full + static_cast<size_t>(m) * 40u;
        if (tid == 80) {
            *reinterpret_cast<uint2*>(srow + 0u)  = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(srow + 8u)  = make_uint2(v.z, v.w);
        } else if (tid == 81) {
            *reinterpret_cast<uint2*>(srow + 16u) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(srow + 24u) = make_uint2(v.z, v.w);
        } else {
            *reinterpret_cast<uint2*>(srow + 32u) = make_uint2(v.x, v.y);
        }
    }
    __syncthreads();

    // All 128 threads dequant 4 FP8 bytes -> 4 BF16 elems (exact 0-ULP match!)
    const uint32_t pk4 = __ldg(reinterpret_cast<const uint32_t*>(row_b + 1344u) + tid);
    const float sc = p15k_ue8m0_to_float(sm_ksc[tid >> 3]);
    const __nv_bfloat16 b0 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 0))  * sc);
    const __nv_bfloat16 b1 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 8))  * sc);
    const __nv_bfloat16 b2 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 16)) * sc);
    const __nv_bfloat16 b3 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 24)) * sc);
    const __nv_bfloat162 b01 = __halves2bfloat162(b0, b1);
    const __nv_bfloat162 b23 = __halves2bfloat162(b2, b3);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&b01);
    out2.y = *reinterpret_cast<const uint32_t*>(&b23);
    reinterpret_cast<uint2*>(kv_full + static_cast<size_t>(m) * ds41::kHeadDim)[tid] = out2;
}

inline cudaError_t launch_p15k_kv_win_norm_rope_qkv_ag_pack(
    __nv_bfloat16* kv_sp, const void* w, uint32_t w_dtype,
    const int32_t* positions, const float* freqs32,
    const uint8_t* qr_fp8_sp, const uint8_t* qr_sc_sp,
    uint8_t* packed_q, int M_sp, float eps, cudaStream_t stream
) {
    if (M_sp <= 0) return cudaSuccess;
    rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel<<<M_sp, 256, 0, stream>>>(
        kv_sp, w, w_dtype, positions, freqs32, qr_fp8_sp, qr_sc_sp, packed_q, M_sp, eps);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_p15k_sp_unpack_qkv_ag_mxfp8(
    const uint8_t* packed_all,
    uint8_t* qr_fp8_full, uint8_t* qr_sc_full, __nv_bfloat16* kv_full,
    int M, int M_sp_stride, int self_rank, cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    rt_p15k_sp_unpack_qkv_ag_mxfp8_kernel<<<M, 128, 0, stream>>>(
        packed_all, qr_fp8_full, qr_sc_full, kv_full, M, M_sp_stride, self_rank);
    return cudaPeekAtLastError();
}

// Pass 16H: Cyclic-4 MXFP8 QKV AllGather Unpack (1,856 B/row vs 2,352 B/row -> -21.1% wire + 0-ULP exact!)
// Unpacks all W ranks from `[W, M_sp_stride, 1856]` into contiguous `kv_full[0..M_win)` and
// trimmed `qr_fp8_q[0..M_q)` / `qr_sc_q[0..M_q)` where `delta_q = M_win - M_q`.
template <int W = 4>
__global__ void rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel(
    const uint8_t* __restrict__ packed_all, // [W, M_sp_stride, 1856]
    uint8_t* __restrict__ qr_fp8_q,         // [M_q, 1280]
    uint8_t* __restrict__ qr_sc_q,          // [M_q, 40]
    __nv_bfloat16* __restrict__ kv_full,    // [M_win, 512]
    int trim_off, int M_win, int delta_q, int M_sp_stride
) {
    const int gi = static_cast<int>(blockIdx.x);
    if (gi >= M_win) return;
    // Of any W rows in sequence each rank owns one, so row gi is row gi / W of its owner.
    const int r    = ds41::tp::CyclicRows<W>::owner(trim_off + gi);
    const int slot = ds41::tp::CyclicRows<W>::slot(gi);
    const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(M_sp_stride) + static_cast<size_t>(slot);
    const uint8_t* row_b = packed_all + src_row * kSpQkvAgMxfp8RowBytes;
    const uint4* row_u4  = reinterpret_cast<const uint4*>(row_b);

    const int tid = static_cast<int>(threadIdx.x); // 128 threads/row
    __shared__ __align__(16) uint8_t sm_ksc[16];
    if (tid == 0) {
        *reinterpret_cast<uint4*>(sm_ksc) = __ldg(row_u4 + 83);
    }
    if (gi >= delta_q) {
        const size_t gq = static_cast<size_t>(gi - delta_q);
        if (tid < 80) {
            reinterpret_cast<uint4*>(qr_fp8_q + gq * 1280u)[tid] = __ldg(row_u4 + tid);
        } else if (tid < 83) {
            const uint4 v = __ldg(row_u4 + tid);
            uint8_t* srow = qr_sc_q + gq * 40u;
            if (tid == 80) {
                *reinterpret_cast<uint2*>(srow + 0u)  = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(srow + 8u)  = make_uint2(v.z, v.w);
            } else if (tid == 81) {
                *reinterpret_cast<uint2*>(srow + 16u) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(srow + 24u) = make_uint2(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(srow + 32u) = make_uint2(v.x, v.y);
            }
        }
    }
    __syncthreads();

    const uint32_t pk4 = __ldg(reinterpret_cast<const uint32_t*>(row_b + 1344u) + tid);
    const float sc = p15k_ue8m0_to_float(sm_ksc[tid >> 3]);
    const __nv_bfloat16 b0 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 0))  * sc);
    const __nv_bfloat16 b1 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 8))  * sc);
    const __nv_bfloat16 b2 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 16)) * sc);
    const __nv_bfloat16 b3 = __float2bfloat16(p15k_fp8_e4m3_to_float(static_cast<uint8_t>(pk4 >> 24)) * sc);
    const __nv_bfloat162 b01 = __halves2bfloat162(b0, b1);
    const __nv_bfloat162 b23 = __halves2bfloat162(b2, b3);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&b01);
    out2.y = *reinterpret_cast<const uint32_t*>(&b23);
    reinterpret_cast<uint2*>(kv_full + static_cast<size_t>(gi) * ds41::kHeadDim)[tid] = out2;
}

inline cudaError_t launch_p15k_c4_unpack_qkv_ag_mxfp8(
    const uint8_t* packed_all,
    uint8_t* qr_fp8_q, uint8_t* qr_sc_q, __nv_bfloat16* kv_full,
    int trim_off, int M_win, int delta_q, int M_sp_stride, cudaStream_t stream, int world = 4
) {
    if (M_win <= 0) return cudaSuccess;
    if (world == 3) {
        rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel<3><<<M_win, 128, 0, stream>>>(
            packed_all, qr_fp8_q, qr_sc_q, kv_full, trim_off, M_win, delta_q, M_sp_stride);
    } else {
        rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel<4><<<M_win, 128, 0, stream>>>(
            packed_all, qr_fp8_q, qr_sc_q, kv_full, trim_off, M_win, delta_q, M_sp_stride);
    }
    return cudaPeekAtLastError();
}

} // namespace ds41::prefill_p15k
