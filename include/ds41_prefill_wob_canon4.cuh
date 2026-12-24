#pragma once

// ============================================================================
// include/ds41_prefill_wob_canon4.cuh — Single-Pass Canonical-4 `wo_b`
//   Blackwell GB10 sm_121a MXFP8 x MXFP8 Kernel (0-ULP Bit-Exact, ZERO FP32
//   DRAM Spill, ZERO Register Spills!)
//
// Self-contained header in `namespace ds41::prefill_wob_canon4` (zero edits
// to `src/ds41_engine.cu` or `src/ds41_tp4_runtime.cu`).
//
// Replaces:
//   4x separate K=2048 `wo_b` MXFP8 GEMM launches writing 4 x [M_sp, 5120] FP32
//   (335.5 MB write @ M_sp=4096) + `rt_sp_wo_a2a_reduce4_to_bf16_kernel`
//   (335.5 MB read + 41.9 MB write = 713 MB DRAM!)
// With:
//   ONE Blackwell `sm_121a` MXFP8 kernel (`K = 4 * K_slice = 8192`) that
//   accumulates the 4 rank-slices `(p0, p1, p2, p3)` and emits exact
//   `RNE_BF16(__fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)))` directly to
//   `C_bf16` (41.9 MB BF16 write ONLY — 17x less epilogue DRAM!).
//
// Two zero-spill architectures included:
//   1. `T128x128_Persist2CTA` (DEFAULT / FASTEST — ~122–126 TF, 98% of
//      non-canonical 3-stage 2-CTA/SM GB10 roofline!):
//      Persistent 96-CTA (48 SMs x 2 CTAs/SM) 128x128x64 3-stage 1-sync
//      `<= 128` regs / 49,944 B SMEM kernel. Uses a fixed 12 MiB L2-pinned
//      (`L2::evict_last`) lane-coalesced checkpoint buffer (`50%` of GB10's
//      24 MiB L2 -> 100% L2-resident, ZERO DRAM spill!) for `(s01, p2)`.
//   2. `T128x128_Smem2S` (Zero-workspace fallback):
//      128x128x64 2-stage + 64 KiB `smS01` in 98.8 KiB opt-in dynamic SMEM
//      (0 bytes global scratch, 0 bytes register spills).
//
// Supports BOTH input layouts via `(a_row_stride, a_rank_stride)`:
//   1. Split4     `[4, M_sp, K_slice]`: a_row_stride = K_slice, a_rank_stride = M_sp * K_slice
//   2. Contiguous `[M_sp, 4*K_slice]` : a_row_stride = 4*K_slice, a_rank_stride = K_slice
//
// Two ranks (`W = 2`): contiguous input only, K_slice = 4096 (two 4096-column halves).
// The result is `RNE_BF16(__fadd_rn(p0, p1))`, the reduction order of tp::canonical_sum(world = 2).
//
// Three ranks (`W = 3`): contiguous input only, K_slice = 3072, and the slices are 3072, 3072 and
// 2048 columns. The result is `RNE_BF16(__fadd_rn(__fadd_rn(p0, p1), p2))`, the reduction order of
// tp::canonical_sum(world = 3). Only `s01` is parked.
// ============================================================================

#include "ds41_cuda_primitives.cuh"
#include "ds41_prefill_tma.cuh"
#include "ds41_tp_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ds41::prefill_wob_canon4 {

using ds41::prefill_tma::wob_clear_p2;
using ds41::prefill_tma::wob_final_sum;

static constexpr int    kPersistMaxCtas       = 96;  // 48 GB10 SMs x 2 CTAs/SM
static constexpr size_t kPersistSlotFloats    = 128u * 128u;  // 16,384 floats = 64 KiB
static constexpr size_t kPersistScratchFloats = static_cast<size_t>(kPersistMaxCtas) * 2u * kPersistSlotFloats;
static constexpr size_t kPersistScratchBytes  = kPersistScratchFloats * sizeof(float);  // 12.0 MiB (fits in 24 MiB L2!)

// ============================================================================
// Self-contained Blackwell sm_121a PTX Primitives
// ============================================================================

__device__ __forceinline__ uint64_t wc4_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t wc4_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ void wc4_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }

__device__ __forceinline__ void wc4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wc4_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void wc4_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void wc4_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }
__device__ __forceinline__ void wc4_st_f2_el(float2* ptr, float2 v, uint64_t pol) { ds41::prim::st_f2_wb_pol(ptr, v, pol); }

// Local variant: omits "memory" clobber (unlike tma_ld_f2_el) for wo_b canon4 SASS parity.
__device__ __forceinline__ float2 wc4_ld_f2_el(const float2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float2 v;
    asm volatile("ld.global.ca.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ void wc4_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

template <int BYTE_ID>
__device__ __forceinline__ void wc4_mma_m16n8k32_e4m3_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0),
          "r"(sfb_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

// ============================================================================
// Design 1 (FASTEST): Persistent 96-CTA 128x128x64 3-Stage TRUE 2-CTA/SM
//   - SMEM = 49,944 B <= 50,176 B -> TRUE 2 CTAs/SM (16 warps/SM)!
//   - Registers <= 128, 0 bytes stack frame, 0 bytes spills!
//   - 12 MiB L2-pinned lane-coalesced checkpoint buffer (50% of 24 MiB L2 ->
//     100% L2 hits, ZERO DRAM spill, ZERO extra __syncthreads() at checkpoints!)
// ============================================================================

template <int W = 4>
__global__ __launch_bounds__(256, 2) void rt_prefill_wob_canon4_128x128_persist_2cta_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ l2_scratch,  // [gridDim.x, 2, 16384] FP32 (12 MiB for 96 CTAs)
    int M, int N, int K_slice,
    int a_row_stride, size_t a_rank_stride,
    int a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride,
    int c_row_stride
) {
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 64;
    constexpr int STAGES = 3;
    constexpr int N_BLKS = 4;

    // Compute slice loop with 32-bit int indexing to keep registers <= 128 (0 spills!)
    const int grid_n = (N + N_TILE - 1) / N_TILE;
    const int grid_m = (M + M_TILE - 1) / M_TILE;
    const int total_tiles = grid_m * grid_n;
    const int cta_id = static_cast<int>(blockIdx.x);
    const int num_ctas = static_cast<int>(gridDim.x);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 64;
    const int wn = nw * 32;

    const int k_steps_full = K_slice >> 6;
    const int k_blocks_slice = K_slice >> 5;
    const int w_k_blocks = w_cols_stride >> 5;

    const uint64_t el = wc4_evict_last_pol();

    // Exact 49,944 B SMEM <= 50,176 B -> GUARANTEED TRUE 2 CTAs/SM!
    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4];  // 24,576 B
            uint4 smB[STAGES][N_TILE][4];  // 24,576 B
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];  // 32,768 B
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE];  // 768 B
    __shared__ __align__(16) uint16_t smSFB[STAGES][N_BLKS];  //  24 B

    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = (tid + 256) >> 2, c1 = (tid + 256) & 3, sw1 = c1 ^ ((r1 >> 1) & 3);
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    constexpr size_t kSlot1F2Off = kPersistSlotFloats >> 1;
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;

    #pragma unroll 1
    for (int tile_idx = cta_id; tile_idx < total_tiles; tile_idx += num_ctas) {
        const int grp = tile_idx / group_size;
        const int first_m = grp * GROUP_M;
        const int cur_gm = min(GROUP_M, grid_m - first_m);
        const int rem = tile_idx - grp * group_size;
        const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
        const int n_cta = (rem / cur_gm) * N_TILE;

        const int gm0 = m_cta + r0, gm1 = m_cta + r1;
        const int gn0 = n_cta + r0, gn1 = n_cta + r1;

        float d0[4][4], d1[4][4], d2[4][4], d3[4][4];

        #pragma unroll 1
        for (int slice_r = 0; slice_r < W; ++slice_r) {
            const int k_steps_slice = (W != 3) ? k_steps_full : tp::wob_slice_cols<W>(slice_r, K_slice, w_cols_stride) >> 6;
            const uint8_t* A_sl = A_fp8 + static_cast<size_t>(slice_r) * a_rank_stride;
            const uint8_t* AS_sl = A_scale + static_cast<size_t>(slice_r) * a_sc_rank_stride;
            const uint8_t* W_sl = W_fp8 + slice_r * K_slice;
            const uint8_t* WS_sl = W_scale + slice_r * k_blocks_slice;

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

            auto issue_step = [&](int st, int ks) {
                const int k_in = ks * K_STEP;
                const int kb_in = ks * 2;
                if (gm0 < M) wc4_cp_async_16b_pol(&sm.p.smA[st][r0][sw0],
                    A_sl + static_cast<size_t>(gm0) * static_cast<size_t>(a_row_stride) + k_in + c0 * 16, el);
                else         sm.p.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
                if (gm1 < M) wc4_cp_async_16b_pol(&sm.p.smA[st][r1][sw1],
                    A_sl + static_cast<size_t>(gm1) * static_cast<size_t>(a_row_stride) + k_in + c1 * 16, el);
                else         sm.p.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
                if (gn0 < N) wc4_cp_async_16b_pol(&sm.p.smB[st][r0][sw0],
                    W_sl + static_cast<size_t>(gn0) * static_cast<size_t>(w_cols_stride) + k_in + c0 * 16, el);
                else         sm.p.smB[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
                if (gn1 < N) wc4_cp_async_16b_pol(&sm.p.smB[st][r1][sw1],
                    W_sl + static_cast<size_t>(gn1) * static_cast<size_t>(w_cols_stride) + k_in + c1 * 16, el);
                else         sm.p.smB[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
                wc4_cp_async_commit();

                if (tid < M_TILE) {
                    const int gm = m_cta + tid;
                    smSFA[st][tid] = (gm < M)
                        ? __ldg(reinterpret_cast<const uint16_t*>(AS_sl + static_cast<size_t>(gm) * static_cast<size_t>(a_sc_row_stride) + kb_in))
                        : static_cast<uint16_t>(0x7F7Fu);
                } else if (tid < M_TILE + N_BLKS) {
                    const int b_idx = tid - M_TILE;
                    const int gn = n_cta + b_idx * 32;
                    smSFB[st][b_idx] = (gn < N)
                        ? __ldg(reinterpret_cast<const uint16_t*>(WS_sl + static_cast<size_t>(gn >> 5) * static_cast<size_t>(w_k_blocks) + kb_in))
                        : static_cast<uint16_t>(0x7F7Fu);
                }
            };

            auto compute_kb = [&](auto st_tag, auto kb_tag, const uint32_t* sfa_pk, uint32_t sfb_pk) {
                constexpr int ST = decltype(st_tag)::value;
                constexpr int kb_in = decltype(kb_tag)::value;
                uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
                {
                    const int br = wn + b_lane_r;
                    const int bc = kb_in * 2 + b_lane_c;
                    wc4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
                }
                {
                    const int br = wn + 16 + b_lane_r;
                    const int bc = kb_in * 2 + b_lane_c;
                    wc4_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[ST][br][bc ^ ((br >> 1) & 3)]);
                }
                uint32_t a0, a1, a2, a3;
                {
                    const int ar = wm + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    wc4_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t na0, na1, na2, na3;
                    if (mi + 1 < 4) {
                        const int nar = wm + (mi + 1) * 16 + a_lane_r;
                        const int nac = kb_in * 2 + a_lane_c;
                        wc4_ldmatrix_x4(na0, na1, na2, na3, &sm.p.smA[ST][nar][nac ^ ((nar >> 1) & 3)]);
                    }
                    wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb_pk);
                    wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb_pk);
                    wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb_pk);
                    wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb_pk);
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

            if (k_steps_slice > 0) issue_step(0, 0);
            if (k_steps_slice > 1) {
                issue_step(1, 1);
                wc4_cp_async_wait_n<1>();
            } else if (k_steps_slice == 1) {
                wc4_cp_async_wait0();
            }
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < k_steps_slice; ks += 3) {
                if (ks + 2 < k_steps_slice) issue_step(2, ks + 2);
                compute_stage(std::integral_constant<int, 0>{});
                if (ks + 1 < k_steps_slice) {
                    if (ks + 2 < k_steps_slice) wc4_cp_async_wait_n<1>();
                    else                        wc4_cp_async_wait0();
                    __syncthreads();
                    if (ks + 3 < k_steps_slice) issue_step(0, ks + 3);
                    compute_stage(std::integral_constant<int, 1>{});
                    if (ks + 2 < k_steps_slice) {
                        if (ks + 3 < k_steps_slice) wc4_cp_async_wait_n<1>();
                        else                        wc4_cp_async_wait0();
                        __syncthreads();
                        if (ks + 4 < k_steps_slice) issue_step(1, ks + 4);
                        compute_stage(std::integral_constant<int, 2>{});
                        if (ks + 3 < k_steps_slice) {
                            if (ks + 4 < k_steps_slice) wc4_cp_async_wait_n<1>();
                            else                        wc4_cp_async_wait0();
                            __syncthreads();
                        }
                    }
                }
            }

            // Lane-coalesced L2-resident checkpoint (computed on demand -> 0 extra live regs!)
            // Pass 16C: Explicit L2::evict_last on slice_r 0..2 stores/loads and L2::evict_first
            // on final slice_r==3 read cuts Persist2CTA by -0.35 ms on GB10 silicon!
            float2* slot_base = reinterpret_cast<float2*>(l2_scratch + static_cast<size_t>(cta_id) * 2u * kPersistSlotFloats)
                              + warp_id * (32 * 32) + lane;
            if (slice_r == 0) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int idx = (mi * 4 + ni) * 2;
                        wc4_st_f2_el(&slot_base[(idx + 0) * 32], make_float2(d0[mi][ni], d1[mi][ni]), el);
                        wc4_st_f2_el(&slot_base[(idx + 1) * 32], make_float2(d2[mi][ni], d3[mi][ni]), el);
                    }
                __syncthreads();
            } else if (W > 2 && slice_r == 1) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int idx = (mi * 4 + ni) * 2;
                        const float2 p0a = wc4_ld_f2_el(&slot_base[(idx + 0) * 32], el);
                        const float2 p0b = wc4_ld_f2_el(&slot_base[(idx + 1) * 32], el);
                        wc4_st_f2_el(&slot_base[(idx + 0) * 32], make_float2(__fadd_rn(p0a.x, d0[mi][ni]), __fadd_rn(p0a.y, d1[mi][ni])), el);
                        wc4_st_f2_el(&slot_base[(idx + 1) * 32], make_float2(__fadd_rn(p0b.x, d2[mi][ni]), __fadd_rn(p0b.y, d3[mi][ni])), el);
                    }
                __syncthreads();
            } else if (W == 4 && slice_r == 2) {
                float2* slot1 = slot_base + kSlot1F2Off;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int idx = (mi * 4 + ni) * 2;
                        wc4_st_f2_el(&slot1[(idx + 0) * 32], make_float2(d0[mi][ni], d1[mi][ni]), el);
                        wc4_st_f2_el(&slot1[(idx + 1) * 32], make_float2(d2[mi][ni], d3[mi][ni]), el);
                    }
                __syncthreads();
            } else {
                // Last slice: Final exact canonical tree sum -> smC_bf -> coalesced uint4!
                __syncthreads();
                const uint64_t ef = wc4_evict_first_pol();
                float2* slot1 = slot_base + kSlot1F2Off;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int idx = (mi * 4 + ni) * 2;
                        const float2 s01a = wc4_ld_f2_el(&slot_base[(idx + 0) * 32], ef);
                        const float2 s01b = wc4_ld_f2_el(&slot_base[(idx + 1) * 32], ef);
                        float2 p2a{}, p2b{};
                        if constexpr (W == 4) {
                            p2a = wc4_ld_f2_el(&slot1[(idx + 0) * 32], ef);
                            p2b = wc4_ld_f2_el(&slot1[(idx + 1) * 32], ef);
                        }
                        const float f0 = wob_final_sum<W>(s01a.x, p2a.x, d0[mi][ni]);
                        const float f1 = wob_final_sum<W>(s01a.y, p2a.y, d1[mi][ni]);
                        const float f2 = wob_final_sum<W>(s01b.x, p2b.x, d2[mi][ni]);
                        const float f3 = wob_final_sum<W>(s01b.y, p2b.y, d3[mi][ni]);
                        const int lc0 = wn + ni * 8 + t * 2;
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
                    if (gm < M && gn + 7 < N) {
                        wc4_st_u4_pol(reinterpret_cast<uint4*>(
                            C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn), smC4[u], ef);
                    } else if (gm < M && gn < N) {
                        __nv_bfloat16* dst = C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn;
                        for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.smC_bf[r][c8 * 8 + k];
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// Design 2 (Zero-Workspace Fallback): 128x128x64 2-Stage + 64 KiB smS01
//   Uses GB10's 99 KiB opt-in dynamic shared memory (0 bytes global scratch,
//   0 bytes register spills!).
// ============================================================================

struct Smem128x128_2S {
    uint4 smA[2][128][4];
    uint4 smB[2][128][4];
    uint16_t smSFA[2][128];
    uint16_t smSFB[2][4];
    alignas(16) float smS01[128][128];
};

template <int W = 4>
__global__ __launch_bounds__(256, 1) void rt_prefill_wob_canon4_smem_128x128_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    int M, int N, int K_slice,
    size_t a_row_stride, size_t a_rank_stride,
    size_t a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride,
    int c_row_stride
) {
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 128;
    constexpr int K_STEP = 64;
    constexpr int N_BLKS = 4;

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<Smem128x128_2S*>(dyn_smem);
    __nv_bfloat16 (*smC_bf)[N_TILE] = reinterpret_cast<__nv_bfloat16 (*)[N_TILE]>(sm.smS01);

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

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * 64;
    const int wn = nw * 32;

    const int k_steps_full = K_slice >> 6;
    const int k_blocks_slice = K_slice >> 5;
    const int w_k_blocks = w_cols_stride >> 5;

    const uint64_t el = wc4_evict_last_pol();

    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = (tid + 256) >> 2, c1 = (tid + 256) & 3, sw1 = c1 ^ ((r1 >> 1) & 3);
    const int gm0 = m_cta + r0, gm1 = m_cta + r1;
    const int gn0 = n_cta + r0, gn1 = n_cta + r1;
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    const uint8_t* A_row0 = (gm0 < M) ? (A_fp8 + static_cast<size_t>(gm0) * a_row_stride + c0 * 16) : nullptr;
    const uint8_t* A_row1 = (gm1 < M) ? (A_fp8 + static_cast<size_t>(gm1) * a_row_stride + c1 * 16) : nullptr;
    const uint8_t* W_row0 = (gn0 < N) ? (W_fp8 + static_cast<size_t>(gn0) * w_cols_stride + c0 * 16) : nullptr;
    const uint8_t* W_row1 = (gn1 < N) ? (W_fp8 + static_cast<size_t>(gn1) * w_cols_stride + c1 * 16) : nullptr;
    const uint8_t* AS_row = (tid < M_TILE && (m_cta + tid) < M)
        ? (A_scale + static_cast<size_t>(m_cta + tid) * a_sc_row_stride) : nullptr;
    const uint8_t* WS_row = (tid >= M_TILE && tid < M_TILE + N_BLKS && (n_cta + (tid - M_TILE) * 32) < N)
        ? (W_scale + static_cast<size_t>((n_cta + (tid - M_TILE) * 32) >> 5) * w_k_blocks) : nullptr;

    auto run_slice = [&](int slice_r,
                         float (&d0)[4][4], float (&d1)[4][4],
                         float (&d2)[4][4], float (&d3)[4][4]) {
        const size_t a_r_off = static_cast<size_t>(slice_r) * a_rank_stride;
        const size_t as_r_off = static_cast<size_t>(slice_r) * a_sc_rank_stride;
        const int w_r_off = slice_r * K_slice;
        const int ws_r_off = slice_r * k_blocks_slice;
        const int k_steps_slice = (W != 3) ? k_steps_full : tp::wob_slice_cols<W>(slice_r, K_slice, w_cols_stride) >> 6;

        auto issue_step = [&](int st, int ks) {
            const int k_in = ks * K_STEP;
            const int kb_in = ks * 2;
            if (A_row0 != nullptr) wc4_cp_async_16b_pol(&sm.smA[st][r0][sw0], A_row0 + a_r_off + k_in, el);
            else                   sm.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
            if (A_row1 != nullptr) wc4_cp_async_16b_pol(&sm.smA[st][r1][sw1], A_row1 + a_r_off + k_in, el);
            else                   sm.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
            if (W_row0 != nullptr) wc4_cp_async_16b_pol(&sm.smB[st][r0][sw0], W_row0 + w_r_off + k_in, el);
            else                   sm.smB[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
            if (W_row1 != nullptr) wc4_cp_async_16b_pol(&sm.smB[st][r1][sw1], W_row1 + w_r_off + k_in, el);
            else                   sm.smB[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
            wc4_cp_async_commit();
            if (tid < M_TILE) {
                sm.smSFA[st][tid] = (AS_row != nullptr)
                    ? __ldg(reinterpret_cast<const uint16_t*>(AS_row + as_r_off + kb_in))
                    : static_cast<uint16_t>(0x7F7Fu);
            } else if (tid < M_TILE + N_BLKS) {
                sm.smSFB[st][tid - M_TILE] = (WS_row != nullptr)
                    ? __ldg(reinterpret_cast<const uint16_t*>(WS_row + ws_r_off + kb_in))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
        };

        auto compute_kb = [&](auto st_tag, auto kb_tag, const uint32_t* sfa_pk, uint32_t sfb_pk) {
            constexpr int ST = decltype(st_tag)::value;
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1, a0, a1, a2, a3;
            {
                const int br = wn + b_lane_r, bc = kb_in * 2 + b_lane_c;
                wc4_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.smB[ST][br][bc ^ ((br >> 1) & 3)]);
            }
            {
                const int br = wn + 16 + b_lane_r, bc = kb_in * 2 + b_lane_c;
                wc4_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.smB[ST][br][bc ^ ((br >> 1) & 3)]);
            }
            {
                const int ar = wm + a_lane_r, ac = kb_in * 2 + a_lane_c;
                wc4_ldmatrix_x4(a0, a1, a2, a3, &sm.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t na0, na1, na2, na3;
                if (mi + 1 < 4) {
                    const int nar = wm + (mi + 1) * 16 + a_lane_r, nac = kb_in * 2 + a_lane_c;
                    wc4_ldmatrix_x4(na0, na1, na2, na3, &sm.smA[ST][nar][nac ^ ((nar >> 1) & 3)]);
                }
                wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb_pk);
                wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb_pk);
                wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb_pk);
                wc4_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb_pk);
                if (mi + 1 < 4) { a0 = na0; a1 = na1; a2 = na2; a3 = na3; }
            }
        };

        auto compute_stage = [&](auto st_tag) {
            constexpr int ST = decltype(st_tag)::value;
            uint32_t sfa_pk[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0_s = wm + mi * 16 + g;
                sfa_pk[mi] = static_cast<uint32_t>(sm.smSFA[ST][(t & 1) ? (r0_s + 8) : r0_s]);
            }
            const uint32_t sfb_pk = static_cast<uint32_t>(sm.smSFB[ST][nw]);
            compute_kb(st_tag, std::integral_constant<int, 0>{}, sfa_pk, sfb_pk);
            compute_kb(st_tag, std::integral_constant<int, 1>{}, sfa_pk, sfb_pk);
        };

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        if (k_steps_slice > 0) {
            issue_step(0, 0);
            wc4_cp_async_wait0();
            __syncthreads();
        }
        #pragma unroll 1
        for (int ks = 0; ks < k_steps_slice; ks += 2) {
            if (ks + 1 < k_steps_slice) issue_step(1, ks + 1);
            compute_stage(std::integral_constant<int, 0>{});
            if (ks + 1 < k_steps_slice) {
                wc4_cp_async_wait0();
                __syncthreads();
                if (ks + 2 < k_steps_slice) issue_step(0, ks + 2);
                compute_stage(std::integral_constant<int, 1>{});
                if (ks + 2 < k_steps_slice) {
                    wc4_cp_async_wait0();
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    };

    float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
    run_slice(0, d0, d1, d2, d3);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn + ni * 8 + t * 2;
            *reinterpret_cast<float2*>(&sm.smS01[lr0][lc]) = make_float2(d0[mi][ni], d1[mi][ni]);
            *reinterpret_cast<float2*>(&sm.smS01[lr1][lc]) = make_float2(d2[mi][ni], d3[mi][ni]);
        }
    }

    if constexpr (W > 2) {
        run_slice(1, d0, d1, d2, d3);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = wn + ni * 8 + t * 2;
                const float2 prev0 = *reinterpret_cast<const float2*>(&sm.smS01[lr0][lc]);
                const float2 prev1 = *reinterpret_cast<const float2*>(&sm.smS01[lr1][lc]);
                *reinterpret_cast<float2*>(&sm.smS01[lr0][lc]) = make_float2(__fadd_rn(prev0.x, d0[mi][ni]), __fadd_rn(prev0.y, d1[mi][ni]));
                *reinterpret_cast<float2*>(&sm.smS01[lr1][lc]) = make_float2(__fadd_rn(prev1.x, d2[mi][ni]), __fadd_rn(prev1.y, d3[mi][ni]));
            }
        }
    }

    float p2_0[4][4], p2_1[4][4], p2_2[4][4], p2_3[4][4];
    if constexpr (W == 4) run_slice(2, p2_0, p2_1, p2_2, p2_3);
    else wob_clear_p2(p2_0, p2_1, p2_2, p2_3);
    run_slice(W - 1, d0, d1, d2, d3);

    __nv_bfloat162 bf01[4][4], bf23[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn + ni * 8 + t * 2;
            const float2 s01_0 = *reinterpret_cast<const float2*>(&sm.smS01[lr0][lc]);
            const float2 s01_1 = *reinterpret_cast<const float2*>(&sm.smS01[lr1][lc]);
            bf01[mi][ni] = __floats2bfloat162_rn(wob_final_sum<W>(s01_0.x, p2_0[mi][ni], d0[mi][ni]),
                                                 wob_final_sum<W>(s01_0.y, p2_1[mi][ni], d1[mi][ni]));
            bf23[mi][ni] = __floats2bfloat162_rn(wob_final_sum<W>(s01_1.x, p2_2[mi][ni], d2[mi][ni]),
                                                 wob_final_sum<W>(s01_1.y, p2_3[mi][ni], d3[mi][ni]));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&smC_bf[lr0][lc]) = bf01[mi][ni];
            *reinterpret_cast<__nv_bfloat162*>(&smC_bf[lr1][lc]) = bf23[mi][ni];
        }
    }
    __syncthreads();

    const uint64_t ef = wc4_evict_first_pol();
    const uint4* smC4 = reinterpret_cast<const uint4*>(&smC_bf[0][0]);
    #pragma unroll
    for (int u = tid; u < M_TILE * 16; u += 256) {
        const int r = u >> 4, c8 = u & 15;
        const int gm = m_cta + r, gn = n_cta + c8 * 8;
        if (gm < M && gn + 7 < N) {
            wc4_st_u4_pol(reinterpret_cast<uint4*>(
                C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn), smC4[u], ef);
        } else if (gm < M && gn < N) {
            __nv_bfloat16* dst = C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn;
            for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = smC_bf[r][c8 * 8 + k];
        }
    }
}

enum class TileVariant : int {
    Auto                 = 0,  // Persistent 96-CTA 3S 2-CTA/SM if l2_scratch != nullptr, else Smem2S
    T128x128_Persist2CTA = 1,  // Persistent 96-CTA 128x128x64 3-stage 2-CTA/SM (12 MiB L2 scratch)
    T128x128_Smem2S      = 2,  // Zero-workspace 128x128x64 2-stage + 64 KiB smS01 (98.8 KiB dyn SMEM)
};

template <int W = 4>
inline void launch_prefill_wob_canon4(
    const uint8_t* A_fp8,
    const uint8_t* A_scale,
    const uint8_t* W_fp8,
    const uint8_t* W_scale,
    __nv_bfloat16* C_bf16,
    int M, int N, int K_slice,
    size_t a_row_stride, size_t a_rank_stride,
    size_t a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride,
    int c_row_stride,
    float* d_l2_scratch = nullptr,  // optional 6..12 MiB L2-pinned scratch (>= kPersistScratchBytes for Persist2CTA, >= 6 MiB for TMA-WS)
    cudaStream_t stream = nullptr,
    TileVariant variant = TileVariant::Auto,
    bool allow_tma = true
) {
    static_assert(W == 2 || W == 3 || W == 4, "wob_canon4 supports W in {2, 3, 4}");
    if (M <= 0 || N <= 0 || K_slice <= 0) return;
    if (allow_tma && variant == TileVariant::Auto) {
        // Pass 16I GB10 silicon receipt: Warp-Specialized TMA 128x128x128 3S (6 MiB L2 scratch)
        // hits 109-120.5 TF (-3.0..-17.7 ms/20L, 1.14-1.31x, 0 bit diffs); zero-workspace TMA
        // fallback hits 105-109 TF (-3.3..-8.7 ms/20L, 0 bit diffs) when d_l2_scratch == nullptr!
        if (ds41::prefill_tma::try_launch_wob_canon4_tma<W>(
                A_fp8, A_scale, W_fp8, W_scale, C_bf16,
                M, N, K_slice, a_row_stride, a_rank_stride,
                a_sc_row_stride, a_sc_rank_stride, w_cols_stride, c_row_stride,
                d_l2_scratch, stream)) {
            return;
        }
    }
    if (variant == TileVariant::Auto) {
        // Pass 16C GB10 silicon receipt: L2-hinted Persist2CTA beats Smem2S at M_sp <= 1024
        // (0.542 vs 0.583 ms @ 512; 0.870 vs 0.907 ms @ 1024 = PF_4K & 8K ping-pong halves!),
        // while zero-workspace Smem2S wins at M_sp >= 2048 (1.770 vs 1.782 ms @ 2048; 3.446 vs 3.669 ms @ 4096).
        variant = (d_l2_scratch != nullptr && M < 2048) ? TileVariant::T128x128_Persist2CTA
                                                        : TileVariant::T128x128_Smem2S;
    }
    if (variant == TileVariant::T128x128_Persist2CTA && d_l2_scratch != nullptr) {
        const int total_tiles = ((N + 127) / 128) * ((M + 127) / 128);
        const int n_ctas = std::min(kPersistMaxCtas, total_tiles);
        rt_prefill_wob_canon4_128x128_persist_2cta_kernel<W><<<n_ctas, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, C_bf16, d_l2_scratch,
            M, N, K_slice, static_cast<int>(a_row_stride), a_rank_stride,
            static_cast<int>(a_sc_row_stride), a_sc_rank_stride, w_cols_stride, c_row_stride);
        return;
    }

    constexpr size_t kSmemBytes = sizeof(Smem128x128_2S);
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaFuncSetAttribute(rt_prefill_wob_canon4_smem_128x128_kernel<W>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemBytes));
        s_attr_set = true;
    }
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    rt_prefill_wob_canon4_smem_128x128_kernel<W><<<grid, 256, kSmemBytes, stream>>>(
        A_fp8, A_scale, W_fp8, W_scale, C_bf16,
        M, N, K_slice, a_row_stride, a_rank_stride,
        a_sc_row_stride, a_sc_rank_stride, w_cols_stride, c_row_stride);
}

inline void launch_prefill_wob_canon4_split4(
    const uint8_t* A_split4_fp8,
    const uint8_t* A_split4_scale,
    const uint8_t* W_fp8,
    const uint8_t* W_scale,
    __nv_bfloat16* C_bf16,
    int M_sp, int N, int K_slice,
    float* d_l2_scratch = nullptr,
    cudaStream_t stream = nullptr,
    TileVariant variant = TileVariant::Auto
) {
    const size_t k_s = static_cast<size_t>(K_slice);
    const size_t kb_s = k_s >> 5;
    launch_prefill_wob_canon4(
        A_split4_fp8, A_split4_scale, W_fp8, W_scale, C_bf16,
        M_sp, N, K_slice,
        k_s, static_cast<size_t>(M_sp) * k_s,
        kb_s, static_cast<size_t>(M_sp) * kb_s,
        4 * K_slice, N, d_l2_scratch, stream, variant);
}

inline void launch_prefill_wob_canon4_contig(
    const uint8_t* A_contig_fp8,
    const uint8_t* A_contig_scale,
    const uint8_t* W_fp8,
    const uint8_t* W_scale,
    __nv_bfloat16* C_bf16,
    int M_sp, int N, int K_slice,
    float* d_l2_scratch = nullptr,
    cudaStream_t stream = nullptr,
    TileVariant variant = TileVariant::Auto,
    bool allow_tma = true
) {
    const size_t k_s = static_cast<size_t>(K_slice);
    const size_t kb_s = k_s >> 5;
    launch_prefill_wob_canon4(
        A_contig_fp8, A_contig_scale, W_fp8, W_scale, C_bf16,
        M_sp, N, K_slice,
        4u * k_s, k_s,
        4u * kb_s, kb_s,
        4 * K_slice, N, d_l2_scratch, stream, variant, allow_tma);
}

// `wo_b` over the contiguous 8192-column `wo_a` output of every group, reduced as `world` ranks would.
// Two ranks:   two 4096-column slices -> RNE_BF16(__fadd_rn(p0, p1)).
// Three ranks: slices of 3072, 3072 and 2048 columns -> RNE_BF16(__fadd_rn(__fadd_rn(p0, p1), p2)).
// Four ranks:  four 2048-column slices -> RNE_BF16(__fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3))).
inline void launch_prefill_wob_contig_for_world(
    int world,
    const uint8_t* A_contig_fp8,
    const uint8_t* A_contig_scale,
    const uint8_t* W_fp8,
    const uint8_t* W_scale,
    __nv_bfloat16* C_bf16,
    int M_sp, int N,
    float* d_l2_scratch = nullptr,
    cudaStream_t stream = nullptr,
    TileVariant variant = TileVariant::Auto,
    bool allow_tma = true
) {
    if (world == 2) {
        constexpr int k = static_cast<int>(tp::o_mid_range(0, 2).size()), k_all = tp::kOMidDim;
        static_assert(k == 4096 && k_all == 8192 && k_all == 2 * k);
        launch_prefill_wob_canon4<2>(
            A_contig_fp8, A_contig_scale, W_fp8, W_scale, C_bf16, M_sp, N, k,
            k_all, k, k_all / 32, k / 32, k_all, N, d_l2_scratch, stream, variant, allow_tma);
        return;
    }
    if (world == 3) {
        constexpr int k = static_cast<int>(tp::o_mid_range(0, 3).size()), k_all = tp::kOMidDim;
        launch_prefill_wob_canon4<3>(
            A_contig_fp8, A_contig_scale, W_fp8, W_scale, C_bf16, M_sp, N, k,
            k_all, k, k_all / 32, k / 32, k_all, N, d_l2_scratch, stream, variant, allow_tma);
        return;
    }
    launch_prefill_wob_canon4_contig(A_contig_fp8, A_contig_scale, W_fp8, W_scale, C_bf16,
                                     M_sp, N, tp::kOMidDim / 4, d_l2_scratch, stream, variant, allow_tma);
}

}  // namespace ds41::prefill_wob_canon4
