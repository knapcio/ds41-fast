#pragma once
// ============================================================================
// include/ds41_prefill_attn_opt.cuh — Pass 13D 0-ULP Exact Prefill Dense
//   MXFP8/BF16 GEMM & SWA-128 + CSA2 Top-512 Tensor-Core FlashAttention
//   (NVIDIA Blackwell GB10 sm_121a: 48 SMs, 24 MiB L2)
//
// Self-contained header in `namespace ds41::prefill_attn_opt` with zero symbol
// conflicts when included from `src/ds41_tp4_runtime.cu` or standalone tests.
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_pack.h"
#include "ds41_prefill_tma.cuh"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace ds41::prefill_attn_opt {

// ============================================================================
// Self-contained Blackwell sm_121a Device Primitives
// ============================================================================

__device__ __forceinline__ float pa_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float pa_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t pa_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t pa_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }
__device__ __forceinline__ uint64_t pa_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t pa_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ void pa_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }

__device__ __forceinline__ void pa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pa_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void pa_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ uint4 pa_ld_u4_pol(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }
__device__ __forceinline__ uint2 pa_ld_u2_pol(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }
__device__ __forceinline__ int32_t pa_ld_i32_pol(const int32_t* ptr, uint64_t pol) { return ds41::prim::ld_i32_pol(ptr, pol); }
__device__ __forceinline__ void pa_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }
__device__ __forceinline__ void pa_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) { ds41::prim::st_f4_cg_pol(ptr, v, pol); }

__device__ __forceinline__ void pa_st_f2_cg_pol(float2* ptr, float2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void pa_ldmatrix_x4(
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

__device__ __forceinline__ void pa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ float pa_fast_exp2f(float x) {
    float r;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

__device__ __forceinline__ void pa_mma_m16n8k16_bf16(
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

template <int BYTE_ID>
__device__ __forceinline__ void pa_mma_m16n8k32_e4m3_e4m3_bid(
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

__device__ __forceinline__ uint32_t pa_load_u32_scale(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)))
         | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) << 16);
}

// SwiGLU of one W1 / W3 output pair, rounded to BF16 the way the split kernels round it.
__device__ __forceinline__ __nv_bfloat16 pa_swiglu_bf16(float ga, float ua) {
    float g_bf = __bfloat162float(__float2bfloat16_rn(ga));
    float u_bf = __bfloat162float(__float2bfloat16_rn(ua));
    float g_c = fminf(g_bf, ds41::kSwiGluLimit);
    float u_c = fmaxf(-ds41::kSwiGluLimit, fminf(u_bf, ds41::kSwiGluLimit));
    float silu_g = g_c / (1.0f + expf(-g_c));
    return __float2bfloat16_rn(__fmul_rn(silu_g, u_c));
}

// MXFP8 quantization of one 32-column block. Eight consecutive lanes hold four BF16 values each;
// every lane gets the block's scale and its own four FP8 bytes.
__device__ __forceinline__ uint32_t pa_quant_block32(uint2 v2, uint8_t& scale) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    scale = pa_ue8m0_from_amax_fp8(amax);
    const float inv_s = pa_ue8m0_to_inv_float(scale);
    const uint32_t q0 = pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
    const uint32_t q1 = pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
    const uint32_t q2 = pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
    const uint32_t q3 = pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// ============================================================================
// 1. Prefill Dense MXFP8 GEMM Kernel A: 128x128x64 3-Stage 256T 2-CTA/SM
//    - SMEM = 49,944 B <= 50,176 B -> GUARANTEED 2 CTAs/SM (16 warps/SM)!
//    - 2x arithmetic intensity vs 64x128 (64x32/warp = 16 MMAs per kb_in, 0.375 ldmatrix/MMA!)
//    - Native Blackwell `byte_id=0..1` direct UE8M0 scale selection (ZERO bit shifts!)
//    - Zero-bank-conflict `c ^ ((r >> 1) & 3)` XOR swizzle!
//    - Handles K % 64 == 0 (including K=576 shared_w2!) natively with ZERO tail branch!
//    - Supports:
//        * Grouped batched `wo_a` + FUSE_QUANT (direct FP8+UE8M0 output)
//        * Single-pass / 2-half coalesced FP32 output (`wo_b`, `shared_w2`)
//        * BF16 output + optional FUSE_ROPE_TAIL64 (`wq_b` + tail-64 RoPE!)
//        * DUAL_OUT (`wq_a` + `wkv` fused in 1 launch, 1x read of A, 0 SFA swizzles!)
//    - 100% 0-ULP BIT-EXACT to baseline MXFP8 MMA & cuBLASLt VEC32_UE8M0!
// ============================================================================
template <bool OUT_BF16, bool FUSE_QUANT = false, bool FUSE_ROPE_TAIL64 = false, bool DUAL_OUT = false, bool A_EVICT_FIRST = false>
__global__ __launch_bounds__(256, 2) void rt_prefill_mxfp8_128x128_k64_s3_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out = nullptr,
    bool c_evict_last = false,
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32 = nullptr,
    const uint8_t* __restrict__ W2_fp8 = nullptr,
    const uint8_t* __restrict__ W2_scale = nullptr,
    void* __restrict__ C2_out = nullptr,
    int N2 = 0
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
    const int n_cta_raw = (rem / cur_gm) * N_TILE;

    bool is_second = false;
    int n_cta = n_cta_raw;
    int N_eff = N;
    const uint8_t* W_eff = W_fp8;
    const uint8_t* WS_eff = W_scale;
    void* C_eff = C_out;
    int c_stride_eff = c_row_stride;
    int g_w_row_off = w_row_off + grp_id * w_group_row_stride;
    if constexpr (DUAL_OUT) {
        if (n_cta_raw >= N) {
            is_second = true;
            n_cta = n_cta_raw - N;
            N_eff = N2;
            W_eff = W2_fp8;
            WS_eff = W2_scale;
            C_eff = C2_out;
            c_stride_eff = N2;
            g_w_row_off = 0;
        }
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    // 2 M-warps x 4 N-warps -> each warp owns 64x32 (M_SUB=4, N_SUB=4 -> 64 acc floats!)
    const int mw = warp_id >> 2;                   // 0..1
    const int nw = warp_id & 3;                    // 0..3
    const int wm = mw * 64;
    const int wn = nw * 32;

    const int k_steps = K >> 6;        // K / 64
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off = w_col_off >> 5;
    const int g_a_col_off = grp_id * a_group_off;
    const int g_a_kb_off = g_a_col_off >> 5;
    const int g_c_col_off = grp_id * c_group_off;

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();
    const uint64_t a_pol = A_EVICT_FIRST ? ef : el;

    // Exact 49,152 B union + 792 B scales = 49,944 B <= 50,176 B (TRUE 2 CTAs/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4]; // 24,576 B
            uint4 smB[STAGES][N_TILE][4]; // 24,576 B
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE]; // 32,768 B (1-pass BF16!)
        float         smC_f32[64][N_TILE];    // 32,768 B (2-half FP32!)
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE]; // 768 B
    __shared__ __align__(16) uint16_t smSFB[STAGES][N_BLKS]; //  24 B

    float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    // 128 rows x 4 uint4 = 512 -> 2 cp.async/thread for A, 2 cp.async/thread for B!
    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = (tid + 256) >> 2, c1 = (tid + 256) & 3, sw1 = c1 ^ ((r1 >> 1) & 3);
    const int gm0 = m_cta + r0, gm1 = m_cta + r1;
    const int gn0 = n_cta + r0, gn1 = n_cta + r1;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 2;
        const int k_off = ks_step * K_STEP;
        if (gm0 < M) {
            pa_cp_async_16b_pol(&sm.p.smA[st][r0][sw0],
                A_fp8 + static_cast<size_t>(gm0) * a_row_stride + g_a_col_off + k_off + c0 * 16, a_pol);
        } else {
            sm.p.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gm1 < M) {
            pa_cp_async_16b_pol(&sm.p.smA[st][r1][sw1],
                A_fp8 + static_cast<size_t>(gm1) * a_row_stride + g_a_col_off + k_off + c1 * 16, a_pol);
        } else {
            sm.p.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn0 < N_eff) {
            pa_cp_async_16b_pol(&sm.p.smB[st][r0][sw0],
                W_eff + static_cast<size_t>(g_w_row_off + gn0) * w_cols_stride + w_col_off + k_off + c0 * 16, el);
        } else {
            sm.p.smB[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (gn1 < N_eff) {
            pa_cp_async_16b_pol(&sm.p.smB[st][r1][sw1],
                W_eff + static_cast<size_t>(g_w_row_off + gn1) * w_cols_stride + w_col_off + k_off + c1 * 16, el);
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
            smSFB[st][b_idx] = (gn < N_eff)
                ? __ldg(reinterpret_cast<const uint16_t*>(WS_eff + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0))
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

    // Prologue: prime stages 0 & 1, wait for stage 0 ONLY -> 1-sync 3-stage loop!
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
        // Stage 0
        if (ks + 2 < k_steps) issue_step(2, ks + 2);
        compute_stage(std::integral_constant<int, 0>{});
        if (ks + 1 < k_steps) {
            if (ks + 2 < k_steps) pa_cp_async_wait_n<1>();
            else                  pa_cp_async_wait0();
            __syncthreads();
            // Stage 1
            if (ks + 3 < k_steps) issue_step(0, ks + 3);
            compute_stage(std::integral_constant<int, 1>{});
            if (ks + 2 < k_steps) {
                if (ks + 3 < k_steps) pa_cp_async_wait_n<1>();
                else                  pa_cp_async_wait0();
                __syncthreads();
                // Stage 2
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

    if constexpr (OUT_BF16) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int lr0 = wm + mi * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc0 = wn + ni * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
            }
        }
        __syncthreads();

        // Optional 0-ULP fused tail-64 forward RoPE for wq_b (cols 448..511 of each 512-dim head!).
        // Executed in-place on BF16-rounded smC_bf AFTER all 64 accumulator registers are dead:
        // zero register pressure, 1x zero-stack sincosf_exact_nostack site (instead of 32x unrolled
        // Payne-Hanek slowpaths), zero SMEM bank conflicts (32 consecutive uint32 pairs/warp), 0-ULP!
        if constexpr (FUSE_ROPE_TAIL64) {
            if (positions != nullptr && freqs32 != nullptr && ((n_cta & 511) == 384)) {
                const int pair = tid & 31;
                const float freq = __ldg(freqs32 + pair);
                const int col_off = 64 + pair * 2;
                #pragma unroll 1
                for (int r = (tid >> 5); r < M_TILE; r += 8) {
                    const int gm = m_cta + r;
                    if (gm < M) {
                        const float pos = static_cast<float>(__ldg(positions + gm));
                        const float2 v = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&sm.smC_bf[r][col_off]));
                        float sn, cs;
                        ds41::prim::sincosf_exact_nostack(pos * freq, &sn, &cs);
                        *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[r][col_off]) = __floats2bfloat162_rn(
                            __fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                            __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (FUSE_QUANT) {
            const int c_k_blocks = c_stride_eff >> 5;
            const int g_c_kb_off = g_c_col_off >> 5;
            const int q_sub = tid & 7;
            const int q_unit = tid >> 3; // 0..31 -> 128*4 / 32 = 16 iters
            #pragma unroll
            for (int it = 0; it < (M_TILE * N_BLKS) / 32; ++it) {
                const int u = it * 32 + q_unit;
                const int r = u >> 2;
                const int nb = u & 3;
                const int gm = m_cta + r;
                const int gn_blk = n_cta + nb * 32;
                if (gm < M && gn_blk < N_eff) {
                    const uint2 v2 = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][nb * 32 + q_sub * 4]);
                    uint8_t s;
                    const uint32_t q = pa_quant_block32(v2, s);
                    *reinterpret_cast<uint32_t*>(
                        C_fp8_out + static_cast<size_t>(gm) * c_stride_eff + g_c_col_off + gn_blk + q_sub * 4) = q;
                    if (q_sub == 0) {
                        C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (gn_blk >> 5)] = s;
                    }
                }
            }
        } else {
            const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.smC_bf[0][0]);
            const int g_off_c = is_second ? 0 : g_c_col_off;
            #pragma unroll
            for (int u = tid; u < M_TILE * 16; u += 256) {
                const int r = u >> 4, c8 = u & 15;
                const int gm = m_cta + r, gn = n_cta + c8 * 8;
                if (gm < M && gn + 7 < N_eff) {
                    pa_st_u4_pol(reinterpret_cast<uint4*>(
                        static_cast<__nv_bfloat16*>(C_eff) + static_cast<size_t>(gm) * c_stride_eff + g_off_c + gn),
                        smC4[u], ef);
                } else if (gm < M && gn < N_eff) {
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C_eff) + static_cast<size_t>(gm) * c_stride_eff + g_off_c + gn;
                    for (int k = 0; k < 8 && gn + k < N_eff; ++k) dst[k] = sm.smC_bf[r][c8 * 8 + k];
                }
            }
        }
    } else {
        // 2-half coalesced 128B FP32 epilogue (zero bank conflicts via XOR-swizzled smC_f32!)
        const uint64_t c_pol = c_evict_last ? el : ef;
        const float4* smF4 = reinterpret_cast<const float4*>(&sm.smC_f32[0][0]);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (mw == half) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int lr0 = mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        const int c4 = lc >> 2, sub = lc & 3;
                        *reinterpret_cast<float2*>(&sm.smC_f32[lr0][(c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        *reinterpret_cast<float2*>(&sm.smC_f32[lr1][(c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int u = tid; u < 64 * 32; u += 256) {
                const int r = u >> 5, c4 = u & 31;
                const int gm = m_cta + half * 64 + r, gn = n_cta + c4 * 4;
                const float4 v = smF4[r * 32 + (c4 ^ (r & 7))];
                if (gm < M && gn + 3 < N_eff) {
                    pa_st_f4_cg_pol(reinterpret_cast<float4*>(
                        static_cast<float*>(C_eff) + static_cast<size_t>(gm) * c_stride_eff + g_c_col_off + gn),
                        v, c_pol);
                } else if (gm < M && gn < N_eff) {
                    float* dst = static_cast<float*>(C_eff) + static_cast<size_t>(gm) * c_stride_eff + g_c_col_off + gn;
                    const float arr[4] = {v.x, v.y, v.z, v.w};
                    for (int k = 0; k < 4 && gn + k < N_eff; ++k) dst[k] = arr[k];
                }
            }
            if (half == 0) __syncthreads();
        }
    }
}

// ============================================================================
// 2. Fused Shared W1+W3+SwiGLU+MXFP8 Quant: 128x64x64 3-Stage 256T TRUE 2-CTA/SM
//    - SMEM = 49,944 B <= 50,176 B -> TRUE 2 CTAs/SM (16 warps/SM)!
//    - 2x LESS W1+W3 traffic & 2x higher B reuse vs 64x64x128!
//    - 3-stage cp.async pipeline + byte_id=0..1 PTX MMA + 0-ULP bit-exact!
// ============================================================================
__global__ __launch_bounds__(256, 2) void rt_prefill_shared_w1w3_128x64_k64_s3_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8,
    const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8,
    const uint8_t* __restrict__ W3_scale,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int M, int N, int K,
    int a_row_stride = 0,
    int a_sc_row_stride = 0
) {
    constexpr int M_TILE = 128;
    constexpr int N_TILE = 64;
    constexpr int K_STEP = 64;
    constexpr int STAGES = 3;
    constexpr int N_BLKS = 2;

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
    // 4 M-warps x 2 N-warps -> each warp owns 32x32 (M_SUB=2, N_SUB=4 -> 64 acc floats total!)
    const int mw = warp_id >> 1; // 0..3
    const int nw = warp_id & 1;  // 0..1
    const int wm = mw * 32;
    const int wn = nw * 32;

    const int k_blocks = K >> 5;
    const int k_steps = K >> 6;
    const int n_blocks = N >> 5;
    const int a_rstride = (a_row_stride > 0) ? a_row_stride : K;
    const int a_sstride = (a_sc_row_stride > 0) ? a_sc_row_stride : k_blocks;
    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4];  // 24,576 B
            uint4 smB1[STAGES][N_TILE][4]; // 12,288 B
            uint4 smB3[STAGES][N_TILE][4]; // 12,288 B
        } p;
        uint8_t smOut[M_TILE][N_TILE]; // 8,192 B
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE];  // 768 B
    __shared__ __align__(16) uint16_t smSFB1[STAGES][N_BLKS]; //  12 B
    __shared__ __align__(16) uint16_t smSFB3[STAGES][N_BLKS]; //  12 B

    float g0[2][4], g1[2][4], g2[2][4], g3[2][4];
    float u0[2][4], u1[2][4], u2[2][4], u3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }

    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = (tid + 256) >> 2, c1 = (tid + 256) & 3, sw1 = c1 ^ ((r1 >> 1) & 3);
    const int gm0 = m_cta + r0, gm1 = m_cta + r1;
    const int gn0 = n_cta + r0; // 0..63 (exact 256 threads = 64 rows x 4 uint4!)

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 2;
        const int k_off = ks_step * K_STEP;
        if (gm0 < M) pa_cp_async_16b_pol(&sm.p.smA[st][r0][sw0], A_fp8 + static_cast<size_t>(gm0) * a_rstride + k_off + c0 * 16, el);
        else         sm.p.smA[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        if (gm1 < M) pa_cp_async_16b_pol(&sm.p.smA[st][r1][sw1], A_fp8 + static_cast<size_t>(gm1) * a_rstride + k_off + c1 * 16, el);
        else         sm.p.smA[st][r1][sw1] = make_uint4(0u, 0u, 0u, 0u);

        if (gn0 < N) {
            pa_cp_async_16b_pol(&sm.p.smB1[st][r0][sw0], W1_fp8 + static_cast<size_t>(gn0) * K + k_off + c0 * 16, el);
            pa_cp_async_16b_pol(&sm.p.smB3[st][r0][sw0], W3_fp8 + static_cast<size_t>(gn0) * K + k_off + c0 * 16, el);
        } else {
            sm.p.smB1[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
            sm.p.smB3[st][r0][sw0] = make_uint4(0u, 0u, 0u, 0u);
        }
        pa_cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[st][tid] = (gm < M)
                ? __ldg(reinterpret_cast<const uint16_t*>(A_scale + static_cast<size_t>(gm) * a_sstride + kb0))
                : static_cast<uint16_t>(0x7F7Fu);
        } else if (tid < M_TILE + N_BLKS) {
            const int b_idx = tid - M_TILE;
            const int nb = (n_cta >> 5) + b_idx;
            if (nb < n_blocks) {
                smSFB1[st][b_idx] = __ldg(reinterpret_cast<const uint16_t*>(W1_scale + static_cast<size_t>(nb) * k_blocks + kb0));
                smSFB3[st][b_idx] = __ldg(reinterpret_cast<const uint16_t*>(W3_scale + static_cast<size_t>(nb) * k_blocks + kb0));
            } else {
                smSFB1[st][b_idx] = static_cast<uint16_t>(0x7F7Fu);
                smSFB3[st][b_idx] = static_cast<uint16_t>(0x7F7Fu);
            }
        }
    };

    auto compute_kb = [&](auto st_tag, auto kb_tag, const uint32_t (&sfa_pk)[2], uint32_t sfb1_pk, uint32_t sfb3_pk) {
        constexpr int ST = decltype(st_tag)::value;
        constexpr int kb_in = decltype(kb_tag)::value;
        uint32_t a0[2], a1[2], a2[2], a3[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int ar = wm + mi * 16 + a_lane_r;
            const int ac = kb_in * 2 + a_lane_c;
            pa_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {
            const int br = wn + ni2 * 16 + b_lane_r;
            const int bc = kb_in * 2 + b_lane_c;
            const int swb = bc ^ ((br >> 1) & 3);
            uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
            pa_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &sm.p.smB1[ST][br][swb]);
            pa_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &sm.p.smB3[ST][br][swb]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(g0[mi][ni2*2+0], g1[mi][ni2*2+0], g2[mi][ni2*2+0], g3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_pk[mi], sfb1_pk);
                pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(g0[mi][ni2*2+1], g1[mi][ni2*2+1], g2[mi][ni2*2+1], g3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b1_2, b1_3, sfa_pk[mi], sfb1_pk);
                pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(u0[mi][ni2*2+0], u1[mi][ni2*2+0], u2[mi][ni2*2+0], u3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_pk[mi], sfb3_pk);
                pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(u0[mi][ni2*2+1], u1[mi][ni2*2+1], u2[mi][ni2*2+1], u3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b3_2, b3_3, sfa_pk[mi], sfb3_pk);
            }
        }
    };

    auto compute_stage = [&](auto st_tag) {
        constexpr int ST = decltype(st_tag)::value;
        uint32_t sfa_pk[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r_sfa = wm + mi * 16 + g + ((t & 1) ? 8 : 0);
            sfa_pk[mi] = static_cast<uint32_t>(smSFA[ST][r_sfa]);
        }
        const uint32_t sfb1_pk = static_cast<uint32_t>(smSFB1[ST][nw]);
        const uint32_t sfb3_pk = static_cast<uint32_t>(smSFB3[ST][nw]);
        compute_kb(st_tag, std::integral_constant<int, 0>{}, sfa_pk, sfb1_pk, sfb3_pk);
        compute_kb(st_tag, std::integral_constant<int, 1>{}, sfa_pk, sfb1_pk, sfb3_pk);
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

    auto emit_row = [&](int mi, int lr, bool hi) {
        const int gm = m_cta + lr;
        float h[8];
        float amax = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            h[ni * 2 + 0] = __bfloat162float(pa_swiglu_bf16(hi ? g2[mi][ni] : g0[mi][ni], hi ? u2[mi][ni] : u0[mi][ni]));
            h[ni * 2 + 1] = __bfloat162float(pa_swiglu_bf16(hi ? g3[mi][ni] : g1[mi][ni], hi ? u3[mi][ni] : u1[mi][ni]));
            amax = fmaxf(amax, fmaxf(fabsf(h[ni * 2 + 0]), fabsf(h[ni * 2 + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s_u8 = pa_ue8m0_from_amax_fp8(amax);
        const float inv_s = pa_ue8m0_to_inv_float(s_u8);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t pk = static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 0] * inv_s))))
                              | (static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, h[ni * 2 + 1] * inv_s)))) << 8);
            *reinterpret_cast<uint16_t*>(&sm.smOut[lr][wn + ni * 8 + t * 2]) = pk;
        }
        if (t == 0 && gm < M) {
            out_scale[static_cast<size_t>(gm) * n_blocks + ((n_cta + wn) >> 5)] = s_u8;
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        emit_row(mi, wm + mi * 16 + g, false);
        emit_row(mi, wm + mi * 16 + g + 8, true);
    }
    __syncthreads();

    const uint4* smO4 = reinterpret_cast<const uint4*>(&sm.smOut[0][0]);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int u = it * 256 + tid;
        const int r = u >> 2, c16 = u & 3, gm = m_cta + r;
        if (gm < M) {
            pa_st_u4_pol(reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(gm) * N + n_cta) + c16, smO4[u], ef);
        }
    }
}

// ============================================================================
// 3. Prefill Dense BF16 GEMM Kernel: 64x128x64 2-Stage 256T 2-CTA/SM
//    - Saturates GB10 BF16 TC + DRAM on Router (N=384) & Compressor (N=512)!
//    - SMEM = 49,152 B -> TRUE 2 CTAs/SM (16 warps/SM)!
//    - W pinned in L2 (`evict_last`), X streamed (`evict_first`), L2-swizzled CTAs!
//    - Vectorized float2 / bfloat162 stores, 0-ULP bit-exact!
// ============================================================================
template <int EPILOGUE>
__device__ __forceinline__ float pa_dense_bf16_epilogue(
    float v, float scale_out, const float* row_scale, int gm
) {
    if constexpr (EPILOGUE == 0) {
        return v * scale_out;
    } else if constexpr (EPILOGUE == 1) {
        return v * row_scale[gm];
    } else {
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        return sqrtf(sp);
    }
}

// P43B: the FFN router is the only BF16 consumer after mHC. Normalize its
// input in shared memory and emit MXFP8 once across the three N tiles.
struct FfnNormP43b {
    const __nv_bfloat16* weight;
    const float* inv_rms;
    uint8_t* fp8;
    uint8_t* scales;
    uint8_t* packed;
    int stride;
};

__device__ __forceinline__ void pa_ffn_norm_p43b(
    uint4& tile, uint4 weight, float inv, int row, int col, int rows,
    bool emit, const FfnNormP43b& out
) {
    constexpr int H = ds41::kHiddenSize;
    const uint4 x = tile;
    const uint32_t a[] = {x.x, x.y, x.z, x.w};
    const uint32_t w[] = {weight.x, weight.y, weight.z, weight.w};
    uint32_t y[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]));
        const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        const auto b = __floats2bfloat162_rn(g.x * (f.x * inv), g.y * (f.y * inv));
        y[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    tile = make_uint4(y[0], y[1], y[2], y[3]);
    if (!emit) return; // warp uniform, including padded rows

    float2 fy[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        fy[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y[i]));
        amax = fmaxf(amax, fmaxf(fabsf(fy[i].x), fabsf(fy[i].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (row >= rows) return;
    const uint8_t s = pa_ue8m0_from_amax_fp8(amax);
    const float is = pa_ue8m0_to_inv_float(s);
    uint32_t q[2] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = fmaxf(-448.0f, fminf(448.0f, fy[i].x * is));
        const float hi = fmaxf(-448.0f, fminf(448.0f, fy[i].y * is));
        const uint32_t bits = __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
        q[i / 2] |= bits << ((i & 1) * 16);
    }
    const uint2 pair = make_uint2(q[0], q[1]);
    if (out.fp8) *reinterpret_cast<uint2*>(out.fp8 + row * H + col) = pair;
    if (out.packed) *reinterpret_cast<uint2*>(out.packed + row * out.stride + col) = pair;
    if ((col & 31) == 0) {
        if (out.scales) out.scales[row * (H / 32) + col / 32] = s;
        if (out.packed) out.packed[row * out.stride + H + col / 32] = s;
    }
}

// W_ONCE: evict_first on W, for a single row tile that reads it once.
template <bool OUT_BF16, int EPILOGUE, bool FUSE_FFN = false, bool W_ONCE = false>
__global__ __launch_bounds__(256, 2) void rt_prefill_bf16_64x128_k64_opt_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale,
    FfnNormP43b ffn = {}
) {
    constexpr int BM = 64, BN = 128, BK = 64, ROW_U4 = 8;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (m0 >= M || n0 >= N) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wid = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int mw = wid >> 2, nw = wid & 3;
    const int wm = mw * 32, wn = nw * 32;

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t w_pol = W_ONCE ? ef : pa_evict_last_pol();

    __shared__ __align__(16) uint4 smA[2][BM][ROW_U4]; // 16,384 B
    __shared__ __align__(16) uint4 smB[2][BN][ROW_U4]; // 32,768 B (total 49,152 B -> 2 CTAs/SM!)

    const int ar0 = tid >> 3, ac0 = tid & 7, asw0 = ac0 ^ (ar0 & 7);
    const int ar1 = (tid + 256) >> 3, ac1 = (tid + 256) & 7, asw1 = ac1 ^ (ar1 & 7);
    const int gm0 = m0 + ar0, gm1 = m0 + ar1;

    float inv0 = 0.0f, inv1 = 0.0f;
    if constexpr (FUSE_FFN) {
        if (gm0 < M) inv0 = __ldg(ffn.inv_rms + gm0);
        if (gm1 < M) inv1 = __ldg(ffn.inv_rms + gm1);
    }
    uint4 norm_w;
    auto load_st = [&](int st, int k0) {
        if (gm0 < M) pa_cp_async_16b_pol(&smA[st][ar0][asw0], reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + k0) + ac0, ef);
        else         smA[st][ar0][asw0] = make_uint4(0u, 0u, 0u, 0u);
        if (gm1 < M) pa_cp_async_16b_pol(&smA[st][ar1][asw1], reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + k0) + ac1, ef);
        else         smA[st][ar1][asw1] = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 3, c = u & 7, sw = c ^ (r & 7), gn = n0 + r;
            if (gn < N) pa_cp_async_16b_pol(&smB[st][r][sw], reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k0) + c, w_pol);
            else        smB[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (FUSE_FFN)
            norm_w = __ldg(reinterpret_cast<const uint4*>(ffn.weight + k0) + ac0);
        pa_cp_async_commit();
    };

    auto finish_st = [&](int st, int k0) {
        pa_cp_async_wait0();
        if constexpr (FUSE_FFN) {
            // Each lane consumes its own completed cp.async before the CTA
            // barrier publishes the BF16 tile to the unchanged MMA loop.
            const int col = k0 + ac0 * 8;
            pa_ffn_norm_p43b(smA[st][ar0][asw0], norm_w, inv0, gm0, col, M, wid % 3 == blockIdx.x, ffn);
            pa_ffn_norm_p43b(smA[st][ar1][asw1], norm_w, inv1, gm1, col, M, (wid + 8) % 3 == blockIdx.x, ffn);
        }
        __syncthreads();
    };

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_r = lane & 15, a_c = lane >> 4;
    const int b_sub = lane & 7, b_hi = (lane & 8) ? 1 : 0, b_c = (lane >> 4) & 1;

    int cur = 0;
    if (K > 0) {
        load_st(0, 0);
        finish_st(0, 0);
    }
    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        if (k0 + BK < K) load_st(nxt, k0 + BK);
        #pragma unroll
        for (int ki = 0; ki < BK; ki += 16) {
            const int c0 = ki >> 3;
            uint32_t ra0[2], ra1[2], ra2[2], ra3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = wm + mi * 16 + a_r;
                pa_ldmatrix_x4(ra0[mi], ra1[mi], ra2[mi], ra3[mi], &smA[cur][r][(c0 + a_c) ^ (r & 7)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni += 2) {
                const int rr = wn + (ni + b_hi) * 8 + b_sub;
                const int cc = c0 + b_c;
                uint32_t rb0, rb1, rb2, rb3;
                pa_ldmatrix_x4(rb0, rb1, rb2, rb3, &smB[cur][rr][cc ^ (rr & 7)]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    pa_mma_m16n8k16_bf16(d0[mi][ni],     d1[mi][ni],     d2[mi][ni],     d3[mi][ni],     ra0[mi], ra1[mi], ra2[mi], ra3[mi], rb0, rb2);
                    pa_mma_m16n8k16_bf16(d0[mi][ni + 1], d1[mi][ni + 1], d2[mi][ni + 1], d3[mi][ni + 1], ra0[mi], ra1[mi], ra2[mi], ra3[mi], rb1, rb3);
                }
            }
        }
        if (k0 + BK < K) {
            finish_st(nxt, k0 + BK);
        }
        cur = nxt;
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gr0 = m0 + wm + mi * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc = n0 + wn + ni * 8 + t * 2;
            if (gr0 < M && gc + 1 < N) {
                float v0 = pa_dense_bf16_epilogue<EPILOGUE>(d0[mi][ni], scale_out, row_scale, gr0);
                float v1 = pa_dense_bf16_epilogue<EPILOGUE>(d1[mi][ni], scale_out, row_scale, gr0);
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(Y) + static_cast<size_t>(gr0) * N + gc) =
                        __floats2bfloat162_rn(v0, v1);
                } else {
                    pa_st_f2_cg_pol(reinterpret_cast<float2*>(static_cast<float*>(Y) + static_cast<size_t>(gr0) * N + gc),
                                    make_float2(v0, v1), ef);
                }
            }
            if (gr1 < M && gc + 1 < N) {
                float v2 = pa_dense_bf16_epilogue<EPILOGUE>(d2[mi][ni], scale_out, row_scale, gr1);
                float v3 = pa_dense_bf16_epilogue<EPILOGUE>(d3[mi][ni], scale_out, row_scale, gr1);
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(Y) + static_cast<size_t>(gr1) * N + gc) =
                        __floats2bfloat162_rn(v2, v3);
                } else {
                    pa_st_f2_cg_pol(reinterpret_cast<float2*>(static_cast<float*>(Y) + static_cast<size_t>(gr1) * N + gc),
                                    make_float2(v2, v3), ef);
                }
            }
        }
    }
}

// ============================================================================
// 4. Prefill SWA-128 + CSA2 Top-512 MQA Tensor-Core FlashAttention (0-ULP exact)
//    128T (4 Warps) x 2 CTAs/SM (50,176 B SMEM exact, 225 regs, 0 spills!)
//    - 3-Stage Zero-Stall Warp-Parallel Top-512 Prefetch:
//        * Stage 1 (before dequant): lanes 0..7 load `comp_topk` (L2::evict_first)
//        * Stage 2 (start of Q@K^T): lanes 0..7 resolve `page_tables[c_idx >> 6]`
//        * Stage 3 (end of Q@K^T):   __shfl_sync broadcast + coalesced 32-lane
//          8x 288B FP4 L2::evict_last gather (100% hidden by Softmax + P@V!)
//    - L2 Pinning: Q (134 MB), O_fp8 (69 MB), comp_topk (16.8 MB), and prev_row
//      stream with L2::evict_first so comp_kv_fp4_pool (9.4 MB) + swa_kv (8.4 MB)
//      stay resident inside GB10's 24 MiB L2!
//    - Full-unroll dual-accumulator BF16 TC Q@K^T + coalesced SWA-128 +
//      fused tail-64 inverse-RoPE + Block-32 UE8M0 MXFP8 Quant epilogue.
//    - 100% 0-ULP BIT-EXACT (0 fp8 diffs, 0 scale diffs) vs production
//      `rt_csa2_swa_flash_attn_cqsp_v2_kernel`!
// ============================================================================

__device__ __forceinline__ void pa_dequant_fp4_to_bf16_smem(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte
) {
#if DS41_HAS_PTX92_DEQUANT
    const uint16_t sc_u16 = static_cast<uint16_t>(sc_byte);
    uint32_t sc_bf2_lo;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sc_bf2_lo) : "h"(sc_u16));
    const __nv_bfloat162 sc_b2 = __bfloat162bfloat162(
        __low2bfloat16(ds41::prim::u32_to_bf16x2(sc_bf2_lo)));
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
        : "r"(raw.x)
    );
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(raw.y)
    );
    const __nv_bfloat162 m0 = __hmul2(ds41::prim::u32_to_bf16x2(t0), sc_b2);
    const __nv_bfloat162 m1 = __hmul2(ds41::prim::u32_to_bf16x2(t1), sc_b2);
    const __nv_bfloat162 m2 = __hmul2(ds41::prim::u32_to_bf16x2(t2), sc_b2);
    const __nv_bfloat162 m3 = __hmul2(ds41::prim::u32_to_bf16x2(t3), sc_b2);
    const __nv_bfloat162 m4 = __hmul2(ds41::prim::u32_to_bf16x2(t4), sc_b2);
    const __nv_bfloat162 m5 = __hmul2(ds41::prim::u32_to_bf16x2(t5), sc_b2);
    const __nv_bfloat162 m6 = __hmul2(ds41::prim::u32_to_bf16x2(t6), sc_b2);
    const __nv_bfloat162 m7 = __hmul2(ds41::prim::u32_to_bf16x2(t7), sc_b2);
    const uint4 out0 = make_uint4(
        ds41::prim::bf16x2_to_u32(m0), ds41::prim::bf16x2_to_u32(m1),
        ds41::prim::bf16x2_to_u32(m2), ds41::prim::bf16x2_to_u32(m3));
    const uint4 out1 = make_uint4(
        ds41::prim::bf16x2_to_u32(m4), ds41::prim::bf16x2_to_u32(m5),
        ds41::prim::bf16x2_to_u32(m6), ds41::prim::bf16x2_to_u32(m7));
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out0;
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out1;
#else
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const uint32_t words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __hmul2(
                __nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
            const float2 vals = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
#endif
}

inline constexpr size_t kPrefillFlashOptSmemBytes = 50176u; // 49 KiB exact => 2 CTAs/SM on GB10!

__global__ __launch_bounds__(128, 2) void rt_prefill_csa2_flash_attn_opt_kernel(
    const __nv_bfloat16* __restrict__ Q_local,      // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,     // [M, 128]
    const uint8_t* __restrict__ comp_kv_fp4_pool,   // [total_pages, 64, 288]
    const int32_t* __restrict__ page_tables,        // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,          // [M, 512]
    const int32_t* __restrict__ comp_topk_n,        // [M]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,              // [32] if non-null => fuse inverse-RoPE on d=448..511
    __nv_bfloat16* __restrict__ O_local,            // [M, H_local, 512] (nullable if O_fp8_out set)
    uint8_t* __restrict__ O_fp8_out,                // [M, H_local * 512] (nullable)
    uint8_t* __restrict__ O_sc_out,                 // [M, H_local * 16]  (nullable)
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h_tile = static_cast<int>(blockIdx.x) * 16;
    if (m >= M || h_tile >= H_local) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wid = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    // Exact 50,176 B layout (49 KiB -> guaranteed 2 CTAs/SM on GB10 100 KiB SMEM):
    //   [0 .. 16384)     smQ_u4      (16 x 512 BF16, XOR-swizzled)
    //   [16384 .. 49152) smKV_u4     (32 x 512 BF16, XOR-swizzled)
    //   [49152 .. 50176) smP_u32     (16 x 32 BF16 = 1024 B)
    //   [49152 .. 49408) smRed       (16 x 4 FP32 = 256 B, disjoint in time from smP)
    //   [49408 .. 49664) sm_win_ptrs (32 x 8 B = 256 B, disjoint in time from smP)
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint4* smQ_u4  = reinterpret_cast<uint4*>(dyn_smem);
    uint4* smKV_u4 = reinterpret_cast<uint4*>(dyn_smem + 16384);
    uint32_t* smP_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 49152);
    float* smRed = reinterpret_cast<float*>(dyn_smem + 49152);
    const __nv_bfloat16** sm_win_ptrs = reinterpret_cast<const __nv_bfloat16**>(dyn_smem + 49408);

    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * ds41::kHeadDim);
    #pragma unroll
    for (int u = tid; u < 1024; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        pa_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
    }
    pa_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;
    float row_m0 = pa_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g) * kLog2E;
    float row_m1 = pa_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g + 8) * kLog2E;
    float row_l0 = (wid == 0) ? 1.0f : 0.0f;
    float row_l1 = (wid == 0) ? 1.0f : 0.0f;
    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};

    const int slot = slot_ids[m];
    const int pos = positions[m];
    const int win_start = max(0, pos - ds41::kSwaWindow + 1);
    const int win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0 && comp_kv_fp4_pool != nullptr) ? comp_topk_n[m] : 0;
    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow)
        : nullptr;
    const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * ds41::kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * ds41::kNumKvSources + src_idx) * max_pages_per_slot)
        : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * ds41::kIndexTopK)
        : nullptr;

    const int q_ld_row = lane & 15, q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = wid * 8 + (lane & 7), k_ld_swz = k_ld_row & 7, k_ld_c3 = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16;

    // Stage 1 Prefetch for Top-512 tile 0 (hidden behind Q cp.async + SWA!)
    int32_t lane_cidx_next = -1;
    if (tk > 0 && lane < 8) {
        const int ki = wid * 8 + lane;
        if (ki < tk) lane_cidx_next = pa_ld_i32_pol(idx_row + ki, ef);
    }
    if (win_len > 0 && tid < 32) {
        if (tid < min(32, win_len)) {
            const int bm = (prev_row != nullptr)
                ? pa_ld_i32_pol(prev_row + tid, ef)
                : ((win_start + tid) - inline_win_p0);
            sm_win_ptrs[tid] = (bm >= 0)
                ? (kv_win_cur + static_cast<size_t>(bm) * ds41::kHeadDim)
                : (win_ring + (ring_layer_base + ((win_start + tid) & (ds41::kSwaWindow - 1))) * ds41::kHeadDim);
        } else {
            sm_win_ptrs[tid] = nullptr;
        }
    }
    pa_cp_async_wait0();
    __syncthreads();

    auto run_k32 = [&](int tile_cnt, uint8_t my_wmask, bool do_pf, int32_t lane_cidx_in,
                       uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
        // Stage 2 Prefetch: resolve 8 page-table entries per warp at START of Q@K^T!
        int32_t lane_ro = -1;
        if (do_pf && lane < 8 && lane_cidx_in >= 0) {
            const int pg = __ldg(pt + (lane_cidx_in >> 6));
            if (pg >= 0) lane_ro = (pg << 6) + (lane_cidx_in & 63);
        }

        // Full-unroll dual-accumulator BF16 TC Q@K^T (16x512 @ 32x512^T -> 16x8/warp)
        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        uint32_t b0, b1, b2, b3, a0, a1, a2, a3, na0, na1, na2, na3;
        pa_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        pa_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
        pa_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
        #pragma unroll
        for (int dc = 0; dc < 60; dc += 4) {
            uint32_t nb0, nb1, nb2, nb3, pa0, pa1, pa2, pa3, pna0, pna1, pna2, pna3;
            pa_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
            pa_ldmatrix_x4(pa0, pa1, pa2, pa3, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
            pa_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            pa_ldmatrix_x4(pna0, pna1, pna2, pna3, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
            pa_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            a0 = pa0; a1 = pa1; a2 = pa2; a3 = pa3;
            na0 = pna0; na1 = pna1; na2 = pna2; na3 = pna3;
        }
        pa_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
        pa_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
        sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;

        // Stage 3 Prefetch: broadcast 8 row offsets + issue coalesced 8x 288B FP4 L2::evict_last loads
        // (100% hidden by Softmax + 32 P@V MMAs!)
        if (do_pf) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t ro = __shfl_sync(0xFFFFFFFFu, lane_ro, r);
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * ds41::kKvEntryBytes;
                    raw_io[r] = pa_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_io[r] = __ldg(kp + 256 + lane);
                    nm |= static_cast<uint8_t>(1u << r);
                } else {
                    raw_io[r] = make_uint2(0u, 0u);
                    sc_io[r] = 0u;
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
        __syncthreads();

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
            pa_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP_u32[(lane & 15) * 16 + ks * 8 + (lane >> 4) * 4]);
            const int v_base = ks * 16 + v_ld_row;
            uint32_t bl0, bl1, br0, br1;
            pa_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
            #pragma unroll
            for (int j2 = 0; j2 < 7; ++j2) {
                uint32_t nbl0, nbl1, nbr0, nbr1;
                pa_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1,
                    &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                pa_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                pa_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
            }
            pa_mma_m16n8k16_bf16(o0[14], o1[14], o2[14], o3[14], pa0, pa1, pa2, pa3, bl0, bl1);
            pa_mma_m16n8k16_bf16(o0[15], o1[15], o2[15], o3[15], pa0, pa1, pa2, pa3, br0, br1);
        }
    };

    // Phase 1: 100% Coalesced SWA-128 (32 KV tokens / tile)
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
                        : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & (ds41::kSwaWindow - 1))) * ds41::kHeadDim);
                } else {
                    sm_win_ptrs[tid] = nullptr;
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int u = tid; u < 2048; u += 128) {
            const int kr = u >> 6;
            const int c = u & 63;
            const __nv_bfloat16* kp = sm_win_ptrs[kr];
            uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
            if (kp != nullptr) pa_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
            else               *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        pa_cp_async_commit();
        pa_cp_async_wait0();
        __syncthreads();
        run_k32(cnt, 0xFFu, (w0 + 32 >= win_len) && (tk > 0), lane_cidx_next, raw_cur, sc_cur, wmask_cur);
        __syncthreads();
    }

    // Phase 2: CSA2 Top-512 (32 KV tokens / tile, 3-stage zero-stall prefetch!)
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

    // Epilogue: Cross-warp lsum reduction + fused inv-RoPE (d=448..511) + BF16 / Block-32 MXFP8 output
    __syncthreads();
    if (t == 0) {
        smRed[g * 4 + wid] = row_l0;
        smRed[(g + 8) * 4 + wid] = row_l1;
    }
    __syncthreads();
    const float inv0 = 1.0f / fmaxf((smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]), 1e-20f);
    const float inv1 = 1.0f / fmaxf((smRed[(g + 8) * 4 + 0] + smRed[(g + 8) * 4 + 1]) + (smRed[(g + 8) * 4 + 2] + smRed[(g + 8) * 4 + 3]), 1e-20f);

    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;
    const size_t h_r0 = h_base + g;
    const size_t h_r1 = h_base + g + 8;
    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc = smOut_fp8 + 8192;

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
                *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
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
                const uint16_t p0 = static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0))))
                                  | (static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                const uint16_t p1 = static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1))))
                                  | (static_cast<uint16_t>(pa_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p1;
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
        for (int u = tid; u < 512; u += 128) {
            pa_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < 16) {
            pa_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * (ds41::kHeadDim >> 5)) + tid,
                         reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}

// ============================================================================
// 5. Narrow N tiles for chunks of up to 128 rows
//    A single 128-row M tile leaves few blocks on 48 SMs: 14 for wq_a + wkv, 16 for the two local
//    groups of wo_a and 9 for shared W1 + W3. Blocks of 32 columns, and of 16 columns of both W1 and
//    W3, give 56, 64 and 36.
//    Same bits as kernels 1 and 2 above. An output element keeps its place in the same m16n8k32 MMA
//    (PTX leaves the accumulation order inside one MMA open), and its accumulator takes the K blocks
//    in the same ascending order. No partial sum leaves a block: only the 32-column quantization
//    block of shared W1 + W3 spans two blocks, and they exchange finished BF16 values.
//    `make test-prefill-narrow-gpu` compares every row count byte for byte.
// ============================================================================
inline constexpr int kNarrowMaxRows = 128;
inline constexpr int kNarrowN       = 32; // columns per block
inline constexpr int kNarrowSharedN = 16; // columns of W1 and of W3 per block
inline constexpr int kGb10Sms       = 48;

constexpr int pa_tiles(int n, int tile) { return (n + tile - 1) / tile; }
// Narrow blocks read A more often, so they are for launches that would leave SMs idle.
constexpr bool use_narrow_tiles(int rows, int wide_blocks) {
    return rows > 0 && rows <= kNarrowMaxRows && wide_blocks < kGb10Sms;
}
static_assert(pa_tiles(kQLoraRank + kHeadDim, 128) == 14 && pa_tiles(kQLoraRank + kHeadDim, kNarrowN) == 56);
static_assert(2 * pa_tiles(kOLoraRank, 128) == 16 && 2 * pa_tiles(kOLoraRank, kNarrowN) == 64);
static_assert(pa_tiles(576, 64) == 9 && pa_tiles(576, kNarrowSharedN) == 36);

enum class NarrowOut { Bf16, Quant, SharedSwiglu };

struct NarrowArgs {
    const uint8_t* A_fp8 = nullptr;
    const uint8_t* A_scale = nullptr;
    const uint8_t* W_fp8 = nullptr;    // wq_a, wo_a or W1
    const uint8_t* W_scale = nullptr;
    const uint8_t* W2_fp8 = nullptr;   // wkv or W3
    const uint8_t* W2_scale = nullptr;
    __nv_bfloat16* C_out = nullptr;    // Bf16: wq_a and wkv outputs
    __nv_bfloat16* C2_out = nullptr;
    uint8_t* C_fp8_out = nullptr;      // Quant, SharedSwiglu
    uint8_t* C_sc_out = nullptr;
    __nv_bfloat16* pair_buf = nullptr; // SharedSwiglu: [128, N] values of both halves of a 32-column block
    uint32_t* pair_ctr = nullptr;      // SharedSwiglu: [N / 32] arrivals, zero between launches
    int M = 0, N = 0, N2 = 0, K = 0;
    int a_row_stride = 0, a_sc_stride = 0, a_group_off = 0;
    int c_row_stride = 0, c_group_off = 0;
    int w_row_off = 0, w_group_row_stride = 0;
};

// Counts the blocks that finished their half. True for the last one, which also resets the counter.
__device__ __forceinline__ bool pa_last_arrival(uint32_t* counter, uint32_t expected) {
    ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> ctr(*counter);
    if (ctr.fetch_add(1u, ::cuda::memory_order_acq_rel) + 1u != expected) return false;
    ctr.store(0u, ::cuda::memory_order_relaxed);
    return true;
}

// Reads past L1, which may hold a line from before another block wrote its half.
__device__ __forceinline__ uint2 pa_ld_u2_cg(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}

template <NarrowOut OUT>
__global__ __launch_bounds__(256, 2) void rt_prefill_mxfp8_narrow_k64_s4_kernel(const NarrowArgs a) {
    constexpr bool SHARED = (OUT == NarrowOut::SharedSwiglu);
    constexpr int M_TILE = kNarrowMaxRows;
    constexpr int N_TILE = SHARED ? kNarrowSharedN : kNarrowN;
    constexpr int B_ROWS = 32;
    constexpr int STAGES = 4;

    const int M = a.M, K = a.K;
    const int k_steps  = K >> 6;
    const int k_blocks = K >> 5;
    const int grp_id   = static_cast<int>(blockIdx.z);
    const int n_raw    = static_cast<int>(blockIdx.x) * N_TILE;
    const bool second  = (OUT == NarrowOut::Bf16) && (n_raw >= a.N);
    const int n_cta    = second ? (n_raw - a.N) : n_raw;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp_id * 16; // each warp owns 16 rows x 32 B rows
    const bool active = wm < M;

    const uint64_t ef = pa_evict_first_pol();
    const uint64_t el = pa_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4]; // 32,768 B
            uint4 smB[STAGES][B_ROWS][4]; //  8,192 B
        } p;
        __nv_bfloat16 smC[M_TILE][kNarrowN]; // 8,192 B
    } sm;
    __shared__ __align__(16) uint16_t smSFA[STAGES][M_TILE]; // 1,024 B
    __shared__ __align__(16) uint16_t smSFB[STAGES][2];      //    16 B
    static_assert(sizeof(sm) + sizeof(smSFA) + sizeof(smSFB) <= 50176u, "two blocks per SM");

    // B rows 0..15 and 16..31: one 32-column block of W, or 16 columns of W1 and of W3.
    const uint8_t *b_lo, *b_hi, *b_sc_lo, *b_sc_hi;
    if constexpr (SHARED) {
        const size_t w_off = static_cast<size_t>(n_cta) * K, s_off = static_cast<size_t>(n_cta >> 5) * k_blocks;
        b_lo = a.W_fp8 + w_off;      b_hi = a.W2_fp8 + w_off;
        b_sc_lo = a.W_scale + s_off; b_sc_hi = a.W2_scale + s_off;
    } else {
        const int w_row = (second ? 0 : a.w_row_off + grp_id * a.w_group_row_stride) + n_cta;
        b_lo = (second ? a.W2_fp8 : a.W_fp8) + static_cast<size_t>(w_row) * K;
        b_hi = b_lo + static_cast<size_t>(16) * K;
        b_sc_lo = b_sc_hi = (second ? a.W2_scale : a.W_scale) + static_cast<size_t>(w_row >> 5) * k_blocks;
    }

    float d0[4], d1[4], d2[4], d3[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;

    // 128 A rows and 32 B rows of 4 uint4: at most 2 + 1 cp.async per thread and step.
    const int g_a_col_off = grp_id * a.a_group_off;
    const int r0 = tid >> 2, c0 = tid & 3, sw0 = c0 ^ ((r0 >> 1) & 3);
    const int r1 = r0 + 64, sw1 = c0 ^ ((r1 >> 1) & 3);
    const uint8_t* a_src = a.A_fp8 + static_cast<size_t>(r0) * a.a_row_stride + g_a_col_off + c0 * 16;
    const size_t a_half = static_cast<size_t>(64) * a.a_row_stride;
    const uint8_t* b_src = (r0 < 16 ? b_lo : b_hi) + static_cast<size_t>(r0 & 15) * K + c0 * 16; // tid < 128
    const uint8_t* b_sc_src = (tid & 1) ? b_sc_hi : b_sc_lo;                                     // tid 254, 255
    const uint8_t* a_sc_src = a.A_scale + static_cast<size_t>(tid) * a.a_sc_stride + (g_a_col_off >> 5);

    // Zero rows of the last partly used warp, once per stage.
    const int m_end = min((M + 15) & ~15, M_TILE);
    #pragma unroll
    for (int st = 0; st < STAGES; ++st) {
        if (tid < (m_end - M) * 4) sm.p.smA[st][M + r0][c0] = make_uint4(0u, 0u, 0u, 0u);
        if (tid < m_end - M)       smSFA[st][M + tid] = static_cast<uint16_t>(0x7F7Fu);
    }

    auto issue_step = [&](int st, int ks) {
        const int k_off = ks * 64;
        if (r0 < M) pa_cp_async_16b_pol(&sm.p.smA[st][r0][sw0], a_src + k_off, el);
        if (r1 < M) pa_cp_async_16b_pol(&sm.p.smA[st][r1][sw1], a_src + a_half + k_off, el);
        if (r0 < B_ROWS) pa_cp_async_16b_pol(&sm.p.smB[st][r0][sw0], b_src + k_off, el);
        pa_cp_async_commit();
        if (tid < M) smSFA[st][tid] = __ldg(reinterpret_cast<const uint16_t*>(a_sc_src + ks * 2));
        if (tid >= 254) smSFB[st][tid - 254] = __ldg(reinterpret_cast<const uint16_t*>(b_sc_src + ks * 2));
    };

    // Waits for step `next`. Steps after it, at most STAGES - 2, stay in flight.
    auto wait_step = [&](int next) {
        static_assert(STAGES == 4);
        const int in_flight = min(k_steps - 1, next + STAGES - 2) - next;
        if (in_flight >= 2)      pa_cp_async_wait_n<2>();
        else if (in_flight == 1) pa_cp_async_wait_n<1>();
        else                     pa_cp_async_wait0();
        __syncthreads();
    };

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto compute_kb = [&](auto st_tag, auto kb_tag, uint32_t sfa_pk, uint32_t sfb0_pk, uint32_t sfb1_pk) {
        constexpr int ST = decltype(st_tag)::value;
        constexpr int kb_in = decltype(kb_tag)::value;
        uint32_t a0, a1, a2, a3, b0[4], b1[4];
        const int ar = wm + a_lane_r, br0 = b_lane_r, br1 = 16 + b_lane_r;
        const int ac = kb_in * 2 + a_lane_c, bc = kb_in * 2 + b_lane_c;
        pa_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ST][ar][ac ^ ((ar >> 1) & 3)]);
        pa_ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &sm.p.smB[ST][br0][bc ^ ((br0 >> 1) & 3)]);
        pa_ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &sm.p.smB[ST][br1][bc ^ ((br1 >> 1) & 3)]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            pa_mma_m16n8k32_e4m3_e4m3_bid<kb_in>(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0[ni], b1[ni],
                                                 sfa_pk, ni < 2 ? sfb0_pk : sfb1_pk);
    };

    auto run_step = [&](auto st_tag, int ks) {
        constexpr int ST = decltype(st_tag)::value;
        if (ks >= k_steps) return;
        // The slot of step ks - 1: every warp left it before the barrier in wait_step(ks).
        if (ks + STAGES - 1 < k_steps) issue_step((ST + STAGES - 1) % STAGES, ks + STAGES - 1);
        if (active) {
            const uint32_t sfa_pk = smSFA[ST][wm + g + ((t & 1) ? 8 : 0)];
            const uint32_t sfb0_pk = smSFB[ST][0], sfb1_pk = smSFB[ST][1];
            compute_kb(st_tag, std::integral_constant<int, 0>{}, sfa_pk, sfb0_pk, sfb1_pk);
            compute_kb(st_tag, std::integral_constant<int, 1>{}, sfa_pk, sfb0_pk, sfb1_pk);
        }
        wait_step(ks + 1);
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < k_steps) issue_step(st, st);
    wait_step(0);
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ks += STAGES) {
        run_step(std::integral_constant<int, 0>{}, ks);
        run_step(std::integral_constant<int, 1>{}, ks + 1);
        run_step(std::integral_constant<int, 2>{}, ks + 2);
        run_step(std::integral_constant<int, 3>{}, ks + 3);
    }

    // Quantization: eight lanes per row (32 columns), four rows per warp and pass. All lanes of a warp
    // take part in the shuffles; rows from M on are computed and dropped.
    const int q_sub = tid & 7, q_row = lane >> 3;

    if constexpr (SHARED) {
        if (active) {
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int gm = wm + g + hi * 8;
                if (gm < M) {
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const __nv_bfloat16 h0 = pa_swiglu_bf16(hi ? d2[ni] : d0[ni], hi ? d2[ni + 2] : d0[ni + 2]);
                        const __nv_bfloat16 h1 = pa_swiglu_bf16(hi ? d3[ni] : d1[ni], hi ? d3[ni + 2] : d1[ni + 2]);
                        *reinterpret_cast<__nv_bfloat162*>(
                            a.pair_buf + static_cast<size_t>(gm) * a.N + n_cta + ni * 8 + t * 2) = __halves2bfloat162(h0, h1);
                    }
                }
            }
        }
        // The barrier hands this block's half to thread 0, the counter hands it to the last block.
        __threadfence();
        __syncthreads();
        __shared__ int sm_last;
        const int nb = n_cta >> 5;
        if (tid == 0) sm_last = pa_last_arrival(a.pair_ctr + nb, 32u / kNarrowSharedN) ? 1 : 0;
        __syncthreads();
        if (!sm_last) return;
        for (int rw = warp_id * 4; rw < M; rw += 32) {
            const int r = rw + q_row;
            uint8_t s;
            const uint32_t q = pa_quant_block32(
                pa_ld_u2_cg(a.pair_buf + static_cast<size_t>(r) * a.N + nb * 32 + q_sub * 4), s);
            if (r >= M) continue;
            *reinterpret_cast<uint32_t*>(a.C_fp8_out + static_cast<size_t>(r) * a.N + nb * 32 + q_sub * 4) = q;
            if (q_sub == 0) a.C_sc_out[static_cast<size_t>(r) * (a.N >> 5) + nb] = s;
        }
    } else {
        if (active) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = ni * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC[wm + g][lc])     = __floats2bfloat162_rn(d0[ni], d1[ni]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC[wm + g + 8][lc]) = __floats2bfloat162_rn(d2[ni], d3[ni]);
            }
        }
        __syncthreads();
        if constexpr (OUT == NarrowOut::Quant) {
            const int c_col = grp_id * a.c_group_off + n_cta;
            for (int rw = warp_id * 4; rw < M; rw += 32) {
                const int r = rw + q_row;
                uint8_t s;
                const uint32_t q = pa_quant_block32(*reinterpret_cast<const uint2*>(&sm.smC[r][q_sub * 4]), s);
                if (r >= M) continue;
                *reinterpret_cast<uint32_t*>(
                    a.C_fp8_out + static_cast<size_t>(r) * a.c_row_stride + c_col + q_sub * 4) = q;
                if (q_sub == 0) a.C_sc_out[static_cast<size_t>(r) * (a.c_row_stride >> 5) + (c_col >> 5)] = s;
            }
        } else {
            __nv_bfloat16* dst = (second ? a.C2_out : a.C_out) + n_cta;
            const int c_stride = second ? a.N2 : a.N;
            const uint4* src = reinterpret_cast<const uint4*>(&sm.smC[0][0]);
            for (int u = tid; u < M * 4; u += 256)
                pa_st_u4_pol(reinterpret_cast<uint4*>(dst + static_cast<size_t>(u >> 2) * c_stride) + (u & 3), src[u], ef);
        }
    }
}

// ============================================================================
// 6. Clean Host Launchers for Drop-In Runtime Integration
// ============================================================================

// Pass 18D GB10 silicon receipt (Cold-L2, 64 MiB flush, 0 bit diffs):
//   M=1024 -> 256T 1-Sync TMA `128x128x64` 3S-2CTA M-Major (93.5 vs 86.3 TF, -0.017 ms/L)
//   M=2048/4096/16384 -> 256T 1-Sync TMA `128x256x128` 2S-1CTA M-Major (114.9/138.4/147.0 TF, -0.010..-0.129 ms/L)
inline cudaError_t launch_prefill_wq_a_wkv_fused(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* Wqa_fp8, const uint8_t* Wqa_scale, __nv_bfloat16* C_qa_out, int N_qa,
    const uint8_t* Wkv_fp8, const uint8_t* Wkv_scale, __nv_bfloat16* C_kv_out, int N_kv,
    int M, int K, cudaStream_t stream,
    bool allow_tma = true,
    bool allow_narrow = true
) {
    if (allow_tma && ds41::prefill_tma::try_launch_wq_a_wkv_tma(
            A_fp8, A_scale, Wqa_fp8, Wqa_scale, C_qa_out, N_qa,
            Wkv_fp8, Wkv_scale, C_kv_out, N_kv, M, K, stream)) {
        return cudaPeekAtLastError();
    }
    if (allow_narrow && use_narrow_tiles(M, pa_tiles(N_qa + N_kv, 128)) && ((N_qa | N_kv) & 31) == 0) {
        NarrowArgs a;
        a.A_fp8 = A_fp8;   a.A_scale = A_scale;
        a.W_fp8 = Wqa_fp8; a.W_scale = Wqa_scale; a.C_out = C_qa_out;
        a.W2_fp8 = Wkv_fp8; a.W2_scale = Wkv_scale; a.C2_out = C_kv_out;
        a.M = M; a.N = N_qa; a.N2 = N_kv; a.K = K;
        a.a_row_stride = K; a.a_sc_stride = K >> 5;
        rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::Bf16>
            <<<(N_qa + N_kv) / kNarrowN, 256, 0, stream>>>(a);
        return cudaPeekAtLastError();
    }
    const dim3 grid((N_qa + N_kv + 127) / 128, (M + 127) / 128);
    rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, false, true><<<grid, 256, 0, stream>>>(
        A_fp8, A_scale, Wqa_fp8, Wqa_scale, C_qa_out, M, N_qa, K,
        0, 0, K, K, 0, N_qa, 0, 0, nullptr, nullptr, false, nullptr, nullptr,
        Wkv_fp8, Wkv_scale, C_kv_out, N_kv);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_prefill_wq_b_rope_fused(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* Q_out,
    const int32_t* positions, const float* freqs32,
    int M, int N, int K, int w_row_off, cudaStream_t stream,
    bool allow_tma = true
) {
    if (allow_tma && ds41::prefill_tma::try_launch_wq_b_rope_tma(
            A_fp8, A_scale, W_fp8, W_scale, Q_out, positions, freqs32, M, N, K, w_row_off, stream)) {
        return cudaPeekAtLastError();
    }
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, true, false><<<grid, 256, 0, stream>>>(
        A_fp8, A_scale, W_fp8, W_scale, Q_out, M, N, K,
        w_row_off, 0, K, K, 0, N, 0, 0, nullptr, nullptr, false, positions, freqs32);
    return cudaPeekAtLastError();
}

// Pass 16C GB10 silicon receipt (M_sp=4096, 8 groups, GM=8):
//   A=evict_last, W=evict_last -> 2.055 ms (133.8 TF) because grid.z=8 runs 1 group at a time
//   (4 MiB A_wave + 4 MiB W_grp = 8 MiB << 24 MiB L2) with 8x A reuse across N-tiles!
//   A=evict_first regresses to 2.977 ms (92.3 TF, +0.922 ms). Default stays a_evict_first=false;
//   parameterized here for reproducible 0-ULP A/B ablation.
// Pass 16I GB10 silicon receipt: 256T 1-Sync TMA `128x256x128` 2-stage (`SWIZZLE_128B`)
//   pushes wo_a + quant to 140.2-146.7 TF (-3.3..-6.2 ms/20L, 0 bit diffs) when DS41_PREFILL_TMA != 0.
inline cudaError_t launch_prefill_wo_a_quant(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    uint8_t* C_fp8_out, uint8_t* C_sc_out,
    int M, int N_per_grp, int K_per_grp, int num_groups,
    int a_row_stride, int a_group_off, int c_row_stride, int c_group_off,
    int w_row_off, int w_group_row_stride, cudaStream_t stream,
    bool a_evict_first = false,
    bool allow_tma = true,
    bool allow_narrow = true
) {
    if (allow_tma && ds41::prefill_tma::try_launch_wo_a_quant_tma(
            A_fp8, A_scale, W_fp8, W_scale, C_fp8_out, C_sc_out,
            M, N_per_grp, K_per_grp, num_groups,
            a_row_stride, a_group_off, c_row_stride, c_group_off,
            w_row_off, w_group_row_stride, stream, a_evict_first)) {
        return cudaPeekAtLastError();
    }
    if (allow_narrow && !a_evict_first && use_narrow_tiles(M, num_groups * pa_tiles(N_per_grp, 128)) &&
        (N_per_grp & 31) == 0) {
        NarrowArgs a;
        a.A_fp8 = A_fp8; a.A_scale = A_scale;
        a.W_fp8 = W_fp8; a.W_scale = W_scale;
        a.C_fp8_out = C_fp8_out; a.C_sc_out = C_sc_out;
        a.M = M; a.N = N_per_grp; a.K = K_per_grp;
        a.a_row_stride = a_row_stride; a.a_sc_stride = a_row_stride >> 5; a.a_group_off = a_group_off;
        a.c_row_stride = c_row_stride; a.c_group_off = c_group_off;
        a.w_row_off = w_row_off; a.w_group_row_stride = w_group_row_stride;
        rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::Quant>
            <<<dim3(N_per_grp / kNarrowN, 1, num_groups), 256, 0, stream>>>(a);
        return cudaPeekAtLastError();
    }
    const dim3 grid((N_per_grp + 127) / 128, (M + 127) / 128, num_groups);
    if (a_evict_first) {
        rt_prefill_mxfp8_128x128_k64_s3_kernel<true, true, false, false, true><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, nullptr, M, N_per_grp, K_per_grp,
            w_row_off, 0, K_per_grp, a_row_stride, a_group_off, c_row_stride, c_group_off,
            w_group_row_stride, C_fp8_out, C_sc_out, false);
    } else {
        rt_prefill_mxfp8_128x128_k64_s3_kernel<true, true, false, false, false><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, nullptr, M, N_per_grp, K_per_grp,
            w_row_off, 0, K_per_grp, a_row_stride, a_group_off, c_row_stride, c_group_off,
            w_group_row_stride, C_fp8_out, C_sc_out, false);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_prefill_mxfp8_128x128(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    void* C_out, bool out_bf16,
    int M, int N, int K, int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int c_row_stride, bool c_evict_last, cudaStream_t stream,
    bool allow_tma = true
) {
    if (allow_tma && !out_bf16 && ds41::prefill_tma::try_launch_dense_fp32_tma(
            A_fp8, A_scale, W_fp8, W_scale, C_out, M, N, K,
            w_row_off, w_col_off, w_cols_stride, a_row_stride, c_row_stride, c_evict_last, stream)) {
        return cudaPeekAtLastError();
    }
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    if (out_bf16) {
        rt_prefill_mxfp8_128x128_k64_s3_kernel<true, false, false, false><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, C_out, M, N, K,
            w_row_off, w_col_off, w_cols_stride, a_row_stride, 0, c_row_stride, 0, 0,
            nullptr, nullptr, c_evict_last);
    } else {
        rt_prefill_mxfp8_128x128_k64_s3_kernel<false, false, false, false><<<grid, 256, 0, stream>>>(
            A_fp8, A_scale, W_fp8, W_scale, C_out, M, N, K,
            w_row_off, w_col_off, w_cols_stride, a_row_stride, 0, c_row_stride, 0, 0,
            nullptr, nullptr, c_evict_last);
    }
    return cudaPeekAtLastError();
}

// pair_buf ([128, N] BF16) and pair_ctr ([N / 32], zeroed) let chunks of up to 128 rows run on narrow
// tiles. Launches that may overlap need their own pair; without one the wide kernel runs.
inline cudaError_t launch_prefill_shared_w1w3_opt(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W1_fp8, const uint8_t* W1_scale,
    const uint8_t* W3_fp8, const uint8_t* W3_scale,
    uint8_t* out_fp8, uint8_t* out_scale,
    int M, int N, int K, cudaStream_t stream,
    bool allow_tma = true,
    int a_row_stride = 0,
    int a_sc_row_stride = 0,
    __nv_bfloat16* pair_buf = nullptr,
    uint32_t* pair_ctr = nullptr
) {
    if (allow_tma && ds41::prefill_tma::try_launch_shared_w1w3_tma(
            A_fp8, A_scale, W1_fp8, W1_scale, W3_fp8, W3_scale, out_fp8, out_scale, M, N, K, stream,
            -999, a_row_stride, a_sc_row_stride)) {
        return cudaPeekAtLastError();
    }
    if (pair_buf && pair_ctr && use_narrow_tiles(M, pa_tiles(N, 64)) && (N & 31) == 0) {
        NarrowArgs a;
        a.A_fp8 = A_fp8;  a.A_scale = A_scale;
        a.W_fp8 = W1_fp8; a.W_scale = W1_scale;
        a.W2_fp8 = W3_fp8; a.W2_scale = W3_scale;
        a.C_fp8_out = out_fp8; a.C_sc_out = out_scale;
        a.pair_buf = pair_buf; a.pair_ctr = pair_ctr;
        a.M = M; a.N = N; a.K = K;
        a.a_row_stride = a_row_stride > 0 ? a_row_stride : K;
        a.a_sc_stride = a_sc_row_stride > 0 ? a_sc_row_stride : K >> 5;
        rt_prefill_mxfp8_narrow_k64_s4_kernel<NarrowOut::SharedSwiglu>
            <<<N / kNarrowSharedN, 256, 0, stream>>>(a);
        return cudaPeekAtLastError();
    }
    const dim3 grid((N + 63) / 64, (M + 127) / 128);
    rt_prefill_shared_w1w3_128x64_k64_s3_kernel<<<grid, 256, 0, stream>>>(
        A_fp8, A_scale, W1_fp8, W1_scale, W3_fp8, W3_scale, out_fp8, out_scale, M, N, K,
        a_row_stride, a_sc_row_stride);
    return cudaPeekAtLastError();
}

template <bool OUT_BF16 = false, int EPILOGUE = 1>
inline cudaError_t launch_prefill_bf16_opt(
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y,
    int M, int N, int K, float scale_out, const float* row_scale, cudaStream_t stream
) {
    const dim3 grid((N + 127) / 128, (M + 63) / 64);
    rt_prefill_bf16_64x128_k64_opt_kernel<OUT_BF16, EPILOGUE><<<grid, 256, 0, stream>>>(
        X, W, Y, M, N, K, scale_out, row_scale);
    return cudaPeekAtLastError();
}

// The decode router for one row tile, at most 64 rows (DS41_DECODE_EVICT_FIRST bit 2). Same bits as
// launch_prefill_bf16_opt<false, 2>, which pins W for the next row tile.
inline cudaError_t launch_router_bf16_once(
    const __nv_bfloat16* X, const __nv_bfloat16* W, void* Y,
    int M, int N, int K, float scale_out, const float* row_scale, cudaStream_t stream
) {
    const dim3 grid((N + 127) / 128, (M + 63) / 64);
    rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, false, true><<<grid, 256, 0, stream>>>(
        X, W, Y, M, N, K, scale_out, row_scale);
    return cudaPeekAtLastError();
}

inline void launch_ffn_router_p43b(
    const __nv_bfloat16* mix, const __nv_bfloat16* gate, float* scores,
    int rows, FfnNormP43b ffn, cudaStream_t stream
) {
    static_assert(kNumRoutedExperts == 3 * 128 && kHiddenSize == 5120);
    rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, true>
        <<<dim3(3, (rows + 63) / 64), 256, 0, stream>>>(
            mix, gate, scores, rows, kNumRoutedExperts, kHiddenSize, 1.0f, nullptr, ffn);
}

inline cudaError_t launch_prefill_csa2_flash_attn_opt(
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
    int inline_win_p0 = -1
) {
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaError_t err = cudaFuncSetAttribute(
            rt_prefill_csa2_flash_attn_opt_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kPrefillFlashOptSmemBytes));
        if (err != cudaSuccess) return err;
        s_attr_set = true;
    }
    const dim3 grid((H_local + 15) / 16, M);
    rt_prefill_csa2_flash_attn_opt_kernel<<<grid, 128, kPrefillFlashOptSmemBytes, stream>>>(
        Q_local, kv_win_cur, win_ring, batch_win_prev,
        comp_kv_fp4_pool, page_tables, comp_topk, comp_topk_n,
        slot_ids, positions, attn_sink, sink_dtype, freqs32,
        O_local, O_fp8_out, O_sc_out, softmax_scale,
        M, H_local, head_base_global, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
        inline_win_p0);
    return cudaPeekAtLastError();
}

} // namespace ds41::prefill_attn_opt
