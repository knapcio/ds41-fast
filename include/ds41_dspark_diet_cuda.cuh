#pragma once

// ============================================================================
// include/ds41_dspark_diet_cuda.cuh — Pass 20A DSpark Diet CUDA Kernels
//   (Blackwell GB10 sm_121a — 0 nvcc warnings, 100% CUDA-Graph safe, BINV=1)
//
// Kernels:
//   1. On-Load FP8 (32x32 UE8M0) -> Blackwell MXFP4 (1x32 MSE-optimal UE8M0 + E2M1)
//   2. On-Load BF16 -> Per-Row Symmetric INT8 Markov-256 Quantizer
//   3. Unified Blackwell `m16n8k32.e4m3.e2m1` MXFP4 Linear Kernel:
//        - EPILOGUE=0: BF16 or FP32 (`main_proj`, unsharded `wq_a/wkv`, `shared_w2`,
//                      and `wo_b` with Direct-MR 1-Wave `WormholeEpilogueSink`!)
//        - EPILOGUE=1: Fused tail-64 RoPE (`wq_b` Layers 1 & 2)
//        - EPILOGUE=3: Fused MXFP8 re-quant (`wo_a` grouped)
//   4. Fused Blackwell MXFP4 Sharded QKV + Direct-MR QKV AllGather (`QkvDirectMrSink`)
//   5. Fused Blackwell MXFP4 Shared Expert `W1 + W3 + SwiGLU + MXFP8 Quant`
//   6. 1-AllGather Top-128 Shortlist Extract + 0-Barrier K-Step GPU Rollout
// ============================================================================

#include "ds41_dspark_diet.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_engram_draft_prefetch.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::dspark_diet_p20a::cuda {

namespace detail {

using ds41::decode_fused::detail::cp_async_16b_pol;
using ds41::decode_fused::detail::cp_async_commit;
using ds41::decode_fused::detail::cp_async_wait0;
using ds41::decode_fused::detail::cp_async_wait_n;
using ds41::decode_fused::detail::evict_first_pol;
using ds41::decode_fused::detail::evict_last_pol;
using ds41::decode_fused::detail::float_to_fp8_e4m3;
using ds41::decode_fused::detail::ld_cg_f32;
using ds41::decode_fused::detail::ldmatrix_x4;
using ds41::decode_fused::detail::pdl_launch_dependents;
using ds41::decode_fused::detail::pdl_wait;
using ds41::decode_fused::detail::ue8m0_from_amax_fp8;
using ds41::decode_fused::detail::ue8m0_to_inv_float;

using ds41::decode_moe_opt::detail::expand_8fp4_to_mxf8f6f4_b;
using ds41::decode_moe_opt::detail::mma_m16n8k32_e4m3_e2m1_bid;

} // namespace detail

// ============================================================================
// 1. On-Load FP8 [rows, cols] (32x32 UE8M0) -> Blackwell MXFP4 [rows, cols/2]
//    with per-row-per-32 MSE-optimal UE8M0 scales [rows, cols/32]
// ============================================================================

__global__ void dspark_quant_fp8_to_mxfp4_kernel(
    const uint8_t* __restrict__ w_fp8,       // [rows, cols] E4M3FN
    const uint8_t* __restrict__ s_fp8_32x32, // [rows/32, cols/32] UE8M0
    uint8_t* __restrict__ out_w_fp4,         // [rows, cols/2] packed E2M1
    uint8_t* __restrict__ out_s_ue8m0,       // [rows, cols/32] per-row per-32 UE8M0
    int rows,
    int cols
) {
    const int k_blks = cols >> 5;
    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(k_blks);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    const int r  = static_cast<int>(idx / static_cast<size_t>(k_blks));
    const int kb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(k_blks));
    const int r_blk = r >> 5;

    const uint8_t s_fp8_u8 = __ldg(s_fp8_32x32 + static_cast<size_t>(r_blk) * k_blks + kb);
    const float s_fp8 = ue8m0_to_float_p20a(s_fp8_u8);

    const uint8_t* src = w_fp8 + static_cast<size_t>(r) * cols + kb * 32;
    float vals[32];
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src + 0));
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src + 16));
    uint8_t raw[32];
    *reinterpret_cast<uint4*>(raw + 0)  = v0;
    *reinterpret_cast<uint4*>(raw + 16) = v1;

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        vals[i] = fp8_e4m3fn_to_float_p20a(raw[i]) * s_fp8;
    }

    uint8_t packed[16];
    const uint8_t s4 = quantize_block32_to_mxfp4_mse(vals, packed);

    *reinterpret_cast<uint4*>(out_w_fp4 + static_cast<size_t>(r) * (cols >> 1) + kb * 16) =
        *reinterpret_cast<const uint4*>(packed);
    out_s_ue8m0[static_cast<size_t>(r) * k_blks + kb] = s4;
}

inline void launch_quant_fp8_to_mxfp4(
    const uint8_t* d_w_fp8,
    const uint8_t* d_s_fp8_32x32,
    uint8_t* d_out_w_fp4,
    uint8_t* d_out_s_ue8m0,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0 || (cols & 31) != 0) return;
    const size_t total_blks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5);
    const unsigned int grid = static_cast<unsigned int>((total_blks + 255u) / 256u);
    dspark_quant_fp8_to_mxfp4_kernel<<<grid, 256, 0, stream>>>(
        d_w_fp8, d_s_fp8_32x32, d_out_w_fp4, d_out_s_ue8m0, rows, cols);
}

// ============================================================================
// 2. On-Load BF16 -> Per-Row Symmetric INT8 Markov-256 Quantizer
//    Slices `[head_off .. head_off + V_local)` into contiguous `[V_local, D_mk]`
// ============================================================================

__global__ void dspark_quant_mk_head_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ mk_head_bf16, // [mk_head_rows, D_mk]
    int mk_head_rows,
    int head_off,
    int8_t* __restrict__ out_w_i8,                  // [V_local, D_mk]
    float* __restrict__ out_row_scale,              // [V_local]
    int V_local,
    int D_mk
) {
    const int warp_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                            (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= V_local) return;

    const int src_row = head_off + warp_global;
    const int n8 = D_mk >> 3;
    float amax = 0.0f;

    // Supports D_mk <= 512 (CHUNKS <= 2 passes of 256 elems/warp)
    for (int d8 = lane; d8 < n8; d8 += 32) {
        if (src_row < mk_head_rows) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        out_row_scale[warp_global] = scale;
    }

    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv_scale);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };

    for (int d8 = lane; d8 < n8; d8 += 32) {
        uint2 pk = make_uint2(0u, 0u);
        if (src_row < mk_head_rows && amax > 0.0f) {
            const uint4 hv = __ldg(
                reinterpret_cast<const uint4*>(mk_head_bf16 + static_cast<size_t>(src_row) * D_mk) + d8);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
            pk.x = q8(f0.x) | (q8(f0.y) << 8) | (q8(f1.x) << 16) | (q8(f1.y) << 24);
            pk.y = q8(f2.x) | (q8(f2.y) << 8) | (q8(f3.x) << 16) | (q8(f3.y) << 24);
        }
        reinterpret_cast<uint2*>(out_w_i8 + static_cast<size_t>(warp_global) * D_mk)[d8] = pk;
    }
}

inline void launch_quant_mk_head_bf16_to_i8(
    const __nv_bfloat16* d_mk_head_bf16,
    int mk_head_rows,
    int head_off,
    int8_t* d_out_w_i8,
    float* d_out_row_scale,
    int V_local,
    int D_mk,
    cudaStream_t stream
) {
    if (V_local <= 0 || D_mk <= 0 || (D_mk & 7) != 0) return;
    constexpr int WARPS_PER_CTA = 4;
    const unsigned int grid = static_cast<unsigned int>((V_local + WARPS_PER_CTA - 1) / WARPS_PER_CTA);
    dspark_quant_mk_head_bf16_to_i8_kernel<<<grid, WARPS_PER_CTA * 32, 0, stream>>>(
        d_mk_head_bf16, mk_head_rows, head_off, d_out_w_i8, d_out_row_scale, V_local, D_mk);
}

// ============================================================================
// 3. Unified Blackwell sm_121a MXFP8 x MXFP4 Decode Tensor Core Linear Kernel
//    - Half the weight DRAM traffic of MXFP8 (`16 B / 32-K block` vs `32 B`)!
//    - Supports:
//        EPILOGUE_MODE == 0: BF16 or FP32 + optional Direct-MR 1-Wave (`wo_b`!)
//        EPILOGUE_MODE == 1: Fused tail-64 RoPE (`wq_b`!)
//        EPILOGUE_MODE == 3: Fused MXFP8 re-quant (`wo_a` grouped!)
// ============================================================================

template <bool OUT_BF16, int M_WARPS, int N_WARPS, int K_BLKS_STEP, int STAGES,
          int EPILOGUE_MODE = 0, int HEAD_DIM = 512, bool USE_PDL = false, int M_SMEM = M_WARPS * 16>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS <= 2 ? 4 : (STAGES == 2 ? 2 : 1)))
void rt_linear_mxfp4_tc_decode_p20a_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp4, const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out, int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off, int c_row_stride, int c_group_off, int w_group_row_stride,
    const int32_t* __restrict__ positions = nullptr, const float* __restrict__ freqs32 = nullptr,
    uint8_t* __restrict__ C_fp8_out = nullptr, uint8_t* __restrict__ C_sc_out = nullptr,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {}
) {
    static_assert(K_BLKS_STEP == 6 || K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(STAGES == 2 || STAGES == 3);
    static_assert(M_SMEM == M_WARPS * 16 || (M_WARPS == 1 && M_SMEM == 8));
    constexpr int M_TILE    = M_SMEM;
    constexpr int N_TILE    = N_WARPS * 8;
    constexpr int K_U4      = K_BLKS_STEP * 2;
    constexpr int SWZ_MASK  = ((K_U4 & 7) == 0) ? 7 : 3;
    constexpr int SM_B_STR  = K_BLKS_STEP + 1;
    constexpr int TOTAL_W   = M_WARPS * N_WARPS;
    constexpr int THREADS   = TOTAL_W * 32;

    const int gl    = static_cast<int>(blockIdx.z);
    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= N) {
        detail::pdl_wait<USE_PDL>();
        if (wh_sink.direct_mr_1wave && wh_sink.ring_ctrl != nullptr &&
            wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                            static_cast<uint32_t>(gridDim.y) *
                                            static_cast<uint32_t>(gridDim.z);
                uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(&wh_sink.wave_sync->direct_mr_cta_done) : "memory");
#else
                prev = atomicAdd(&wh_sink.wave_sync->direct_mr_cta_done, 1u);
#endif
                if (prev + 1u == total_ctas) {
                    wh_sink.wave_sync->direct_mr_cta_done = 0u;
                    (void)ds41::comm::ds41_ring_signal_ready_device(
                        wh_sink.ring_ctrl, wh_sink.direct_mr_op,
                        static_cast<uint64_t>(M) * static_cast<uint64_t>(c_row_stride),
                        static_cast<uint32_t>(sizeof(float)), wh_sink.direct_mr_flags,
                        wh_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
                }
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, mw = warp_id / N_WARPS, nw = warp_id % N_WARPS;
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_blocks = K >> 5;
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off   = w_col_off >> 5;
    const int w_byte_stride = w_cols_stride >> 1;
    const int w_byte_off    = w_col_off >> 1;
    const int g_w_row_off = w_row_off + gl * w_group_row_stride;
    const int g_a_col_off = gl * a_group_off;
    const int g_a_kb_off  = g_a_col_off >> 5;
    const int g_c_col_off = gl * c_group_off;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][K_U4];
            uint4 smB[STAGES][N_TILE][SM_B_STR];
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
    } sm;
    __shared__ uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__ uint8_t smSFB[STAGES][N_TILE][K_BLKS_STEP];

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * K_U4; u += THREADS) {
            const int r = m_valid + (u / K_U4), c = u - (r - m_valid) * K_U4;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.p.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_TILE - m_valid) * K_BLKS_STEP; u += THREADS) {
            const int r = m_valid + (u / K_BLKS_STEP), s = u - (r - m_valid) * K_BLKS_STEP;
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) smSFA[st][r][s] = 127u;
        }
    }

    const int tot_b_full = N_TILE * K_BLKS_STEP;
    auto issue_b = [&](int kb0, int st) {
        const int rem = min(K_BLKS_STEP, k_blocks - kb0);
        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int u = tid; u < tot_b_full; u += THREADS) {
                const int lr = (K_BLKS_STEP == 16) ? (u >> 4) : ((K_BLKS_STEP == 8) ? (u >> 3) : (u / K_BLKS_STEP));
                const int kb = (K_BLKS_STEP == 16) ? (u & 15) : ((K_BLKS_STEP == 8) ? (u & 7)  : (u - lr * K_BLKS_STEP));
                const int gr = g_w_row_off + n_cta + lr;
                detail::cp_async_16b_pol(
                    &sm.p.smB[st][lr][kb],
                    W_fp4 + static_cast<size_t>(gr) * w_byte_stride + w_byte_off + (kb0 + kb) * 16, ef);
                smSFB[st][lr][kb] = __ldg(W_scale + static_cast<size_t>(gr) * w_k_blocks + w_kb_off + kb0 + kb);
            }
        } else {
            for (int u = tid; u < N_TILE * rem; u += THREADS) {
                const int lr = u / rem;
                const int kb = u - lr * rem;
                const int gr = g_w_row_off + n_cta + lr;
                detail::cp_async_16b_pol(
                    &sm.p.smB[st][lr][kb],
                    W_fp4 + static_cast<size_t>(gr) * w_byte_stride + w_byte_off + (kb0 + kb) * 16, ef);
                smSFB[st][lr][kb] = __ldg(W_scale + static_cast<size_t>(gr) * w_k_blocks + w_kb_off + kb0 + kb);
            }
        }
    };
    auto issue_a = [&](int kb0, int st) {
        const int rem = min(K_BLKS_STEP, k_blocks - kb0), rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            for (int u = tid; u < m_valid * K_U4; u += THREADS) {
                const int r   = (K_U4 == 32) ? (u >> 5) : ((K_U4 == 16) ? (u >> 4) : (u / K_U4));
                const int c16 = (K_U4 == 32) ? (u & 31) : ((K_U4 == 16) ? (u & 15) : (u - r * K_U4));
                detail::cp_async_16b_pol(
                    &sm.p.smA[st][r][c16 ^ (r & SWZ_MASK)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16, el);
            }
        } else {
            for (int u = tid; u < m_valid * rem_u4; u += THREADS) {
                const int r = u / rem_u4, c16 = u - r * rem_u4;
                detail::cp_async_16b_pol(
                    &sm.p.smA[st][r][c16 ^ (r & SWZ_MASK)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16, el);
            }
        }
        for (int u = tid; u < m_valid * rem; u += THREADS) {
            const int r = u / rem, s = u - r * rem;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_k_blocks + g_a_kb_off + kb0 + s);
        }
    };
    auto issue_stage = [&](int kb0, int st) {
        issue_b(kb0, st);
        issue_a(kb0, st);
        detail::cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ar = (M_SMEM == 8) ? (lane & 7) : (mw * 16 + (lane & 15));
    const int a_lc = lane >> 4, r0_sc = mw * 16 + g;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (r0_sc + 8) : r0_sc);
    const int col_w = nw * 8 + g;
    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);

    if constexpr (USE_PDL) {
        if (preload > 0) {
            issue_b(0, 0);
            detail::cp_async_commit();
            detail::pdl_wait<true>();
            issue_a(0, 0);
            detail::cp_async_commit();
            for (int st = 1; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
        } else {
            detail::pdl_wait<true>();
        }
    } else {
        for (int st = 0; st < preload; ++st) issue_stage(st * K_BLKS_STEP, st);
    }

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step % STAGES, nxt_step = step + (STAGES - 1);
        const int kb0 = step * K_BLKS_STEP, rem = min(K_BLKS_STEP, k_blocks - kb0);
        if (nxt_step < n_steps) {
            issue_stage(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            if constexpr (STAGES == 3) detail::cp_async_wait_n<2>();
            else                       detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();

        auto mma_kb = [&](int kb_in) {
            uint32_t a0, a1, a2, a3;
            detail::ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & SWZ_MASK)]);
            if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.p.smB[cur][col_w][kb_in]);
            const uint32_t pk = __byte_perm(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
            uint32_t b0, b1;
            detail::expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
            detail::mma_m16n8k32_e4m3_e2m1_bid<0>(
                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                static_cast<uint32_t>(smSFA[cur][sfa_row][kb_in]),
                static_cast<uint32_t>(smSFB[cur][col_w][kb_in]));
        };

        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) mma_kb(kb_in);
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) mma_kb(kb_in);
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    const int lr0 = mw * 16 + g, lr1 = lr0 + 8;
    const int gr0 = m_cta + lr0, gr1 = m_cta + lr1;
    const int c0  = n_cta + nw * 8 + t * 2;

    if constexpr (EPILOGUE_MODE == 1) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(d0, d1);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(d2, d3);
        const int dim_in_head = c0 & (HEAD_DIM - 1);
        if (dim_in_head >= HEAD_DIM - 64) {
            const float fr = __ldg(freqs32 + ((dim_in_head - (HEAD_DIM - 64)) >> 1));
            if (gr0 < M) {
                float sn, cs;
                ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr0)) * fr, &sn, &cs);
                const float2 v = __bfloat1622float2(b0);
                b0 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                           __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
            }
            if constexpr (M_SMEM > 8) {
                if (gr1 < M) {
                    float sn, cs;
                    ds41::prim::sincosf_exact_nostack(static_cast<float>(__ldg(positions + gr1)) * fr, &sn, &cs);
                    const float2 v = __bfloat1622float2(b1);
                    b1 = __floats2bfloat162_rn(__fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                                               __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
                }
            }
        }
        if (gr0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0) = b0;
        }
        if constexpr (M_SMEM > 8) {
            if (gr1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(
                    static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0) = b1;
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if constexpr (EPILOGUE_MODE == 3) {
        __syncthreads();
        const int lc0 = nw * 8 + t * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0, d1);
        if constexpr (M_SMEM > 8) {
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2, d3);
        }
        __syncthreads();
        const int c_k_blocks = c_row_stride >> 5, g_c_kb_off = g_c_col_off >> 5;
        const int q_grp = tid >> 3, q_sub = tid & 7, num_q_grps = THREADS >> 3;
        const unsigned q_mask = 0xFFu << (tid & 24);
        for (int r = q_grp; r < m_valid; r += num_q_grps) {
            const int gm = m_cta + r;
            const uint2 bv = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][q_sub * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 4));
            const uint8_t s = detail::ue8m0_from_amax_fp8(amax);
            const float inv_s = detail::ue8m0_to_inv_float(s);
            const uint32_t q0 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
            const uint32_t q1 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
            const uint32_t q2 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
            const uint32_t q3 = detail::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
            *reinterpret_cast<uint32_t*>(
                C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + n_cta + q_sub * 4) =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (q_sub == 0) {
                C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (n_cta >> 5)] = s;
            }
        }
        detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if constexpr (!OUT_BF16) {
        if (wh_sink.direct_mr_1wave && wh_sink.ring_ctrl != nullptr &&
            wh_sink.ring_ds != nullptr && wh_sink.wave_sync != nullptr) {
            __shared__ int sm_dmr_ok;
            if (tid < 32) {
                const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
                const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                    wh_sink.ring_ctrl, wh_sink.ring_ds, next_seq);
                if (tid == 0) sm_dmr_ok = ok ? 1 : 0;
            }
            __syncthreads();
            if (sm_dmr_ok != 0) {
                const uint64_t next_seq = wh_sink.ring_ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, wh_sink.ring_ds->initial_seq);
                float* tx_dst = reinterpret_cast<float*>(wh_sink.ring_ds->tx_buf[sidx]);
                if (gr0 < M) {
                    const size_t off0 = static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0;
                    __stcg(tx_dst + off0,     d0);
                    __stcg(tx_dst + off0 + 1, d1);
                }
                if constexpr (M_SMEM > 8) {
                    if (gr1 < M) {
                        const size_t off1 = static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0;
                        __stcg(tx_dst + off1,     d2);
                        __stcg(tx_dst + off1 + 1, d3);
                    }
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) *
                                            static_cast<uint32_t>(gridDim.y) *
                                            static_cast<uint32_t>(gridDim.z);
                uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(&wh_sink.wave_sync->direct_mr_cta_done) : "memory");
#else
                prev = atomicAdd(&wh_sink.wave_sync->direct_mr_cta_done, 1u);
#endif
                if (prev + 1u == total_ctas) {
                    wh_sink.wave_sync->direct_mr_cta_done = 0u;
                    (void)ds41::comm::ds41_ring_signal_ready_device(
                        wh_sink.ring_ctrl, wh_sink.direct_mr_op,
                        static_cast<uint64_t>(M) * static_cast<uint64_t>(c_row_stride),
                        static_cast<uint32_t>(sizeof(float)), wh_sink.direct_mr_flags,
                        wh_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
                    detail::pdl_launch_dependents<USE_PDL>();
                }
            }
            return;
        }
        float* cf = static_cast<float*>(C_out);
        if (gr0 < M) {
            const size_t off0 = static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0;
            cf[off0] = d0; cf[off0 + 1] = d1;
        }
        if constexpr (M_SMEM > 8) {
            if (gr1 < M) {
                const size_t off1 = static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0;
                cf[off1] = d2; cf[off1 + 1] = d3;
            }
        }
    } else {
        __nv_bfloat16* cb = static_cast<__nv_bfloat16*>(C_out);
        if (gr0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                cb + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0) = __floats2bfloat162_rn(d0, d1);
        }
        if constexpr (M_SMEM > 8) {
            if (gr1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(
                    cb + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0) = __floats2bfloat162_rn(d2, d3);
            }
        }
    }
    detail::pdl_launch_dependents<USE_PDL>();
}

// Host launchers for MXFP4 dense operations (all M = 1..128)
inline void launch_linear_mxfp4_bf16_p20a(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const DsparkMxfp4WeightView& W,
    __nv_bfloat16* C_bf16,
    int M, int N, int K, int w_row_off, int w_col_off,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 8) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 2, 16, 2, 0, 512, false, 8>
            <<<dim3((N + 15) / 16, 1, 1), 64, 0, stream>>>(
                A_fp8, A_sc, W.weight, W.scale, C_bf16, M, N, K,
                w_row_off, w_col_off, W.cols, K, 0, N, 0, 0);
    } else if (M <= 16) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 2, 16, 2, 0, 512, false, 16>
            <<<dim3((N + 15) / 16, 1, 1), 64, 0, stream>>>(
                A_fp8, A_sc, W.weight, W.scale, C_bf16, M, N, K,
                w_row_off, w_col_off, W.cols, K, 0, N, 0, 0);
    } else if (M <= 32) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 2, 2, 16, 2, 0, 512, false>
            <<<dim3((N + 15) / 16, 1, 1), 128, 0, stream>>>(
                A_fp8, A_sc, W.weight, W.scale, C_bf16, M, N, K,
                w_row_off, w_col_off, W.cols, K, 0, N, 0, 0);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 4, 2, 8, 2, 0, 512, false>
            <<<dim3((N + 15) / 16, my, 1), 256, 0, stream>>>(
                A_fp8, A_sc, W.weight, W.scale, C_bf16, M, N, K,
                w_row_off, w_col_off, W.cols, K, 0, N, 0, 0);
    }
}

inline void launch_wq_b_rope_mxfp4_p20a(
    const uint8_t* qr_fp8, const uint8_t* qr_sc,
    const DsparkMxfp4WeightView& W,
    __nv_bfloat16* q_out,
    int M, int N, int K, int w_row_off,
    const int32_t* positions, const float* freqs32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 8) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 4, 8, 2, 1, 512, false, 8>
            <<<dim3((N + 31) / 32, 1, 1), 128, 0, stream>>>(
                qr_fp8, qr_sc, W.weight, W.scale, q_out, M, N, K,
                w_row_off, 0, W.cols, K, 0, N, 0, 0, positions, freqs32);
    } else if (M <= 16) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 4, 8, 2, 1, 512, false, 16>
            <<<dim3((N + 31) / 32, 1, 1), 128, 0, stream>>>(
                qr_fp8, qr_sc, W.weight, W.scale, q_out, M, N, K,
                w_row_off, 0, W.cols, K, 0, N, 0, 0, positions, freqs32);
    } else if (M <= 32) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 2, 4, 8, 2, 1, 512, false>
            <<<dim3((N + 31) / 32, 1, 1), 256, 0, stream>>>(
                qr_fp8, qr_sc, W.weight, W.scale, q_out, M, N, K,
                w_row_off, 0, W.cols, K, 0, N, 0, 0, positions, freqs32);
    } else {
        const int my = (M + 31) / 32;
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 2, 4, 8, 2, 1, 512, false>
            <<<dim3((N + 31) / 32, my, 1), 256, 0, stream>>>(
                qr_fp8, qr_sc, W.weight, W.scale, q_out, M, N, K,
                w_row_off, 0, W.cols, K, 0, N, 0, 0, positions, freqs32);
    }
}

inline void launch_wo_a_fp8_mxfp4_p20a(
    const uint8_t* O_fp8, const uint8_t* O_sc,
    const DsparkMxfp4WeightView& W,
    uint8_t* mid_fp8, uint8_t* mid_sc,
    int M, int o_rank, int k_per_grp, int o_grp, int w_row_off,
    cudaStream_t stream
) {
    if (M <= 0 || o_rank <= 0 || o_grp <= 0) return;
    if (M <= 8) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 4, 16, 2, 3, 512, false, 8>
            <<<dim3(o_rank / 32, 1, o_grp), 128, 0, stream>>>(
                O_fp8, O_sc, W.weight, W.scale, nullptr, M, o_rank, k_per_grp,
                w_row_off, 0, W.cols, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                nullptr, nullptr, mid_fp8, mid_sc);
    } else if (M <= 16) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 1, 4, 16, 2, 3, 512, false, 16>
            <<<dim3(o_rank / 32, 1, o_grp), 128, 0, stream>>>(
                O_fp8, O_sc, W.weight, W.scale, nullptr, M, o_rank, k_per_grp,
                w_row_off, 0, W.cols, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                nullptr, nullptr, mid_fp8, mid_sc);
    } else {
        const int my = (M + 31) / 32;
        rt_linear_mxfp4_tc_decode_p20a_kernel<true, 2, 4, 8, 2, 3, 512, false>
            <<<dim3(o_rank / 32, my, o_grp), 256, 0, stream>>>(
                O_fp8, O_sc, W.weight, W.scale, nullptr, M, o_rank, k_per_grp,
                w_row_off, 0, W.cols, o_grp * k_per_grp, k_per_grp, o_grp * o_rank, o_rank, o_rank,
                nullptr, nullptr, mid_fp8, mid_sc);
    }
}

inline void launch_wo_b_mxfp4_p20a(
    const uint8_t* mid_fp8, const uint8_t* mid_sc,
    const DsparkMxfp4WeightView& W,
    float* out_f32, int M, int H, int K, int w_col_off,
    cudaStream_t stream,
    ds41::wormhole::WormholeEpilogueSink wh_sink = {}
) {
    if (M <= 0 || H <= 0 || K <= 0) return;
    if (M <= 8) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 1, 2, 16, 2, 0, 512, false, 8>
            <<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                mid_fp8, mid_sc, W.weight, W.scale, out_f32, M, H, K,
                0, w_col_off, W.cols, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else if (M <= 16) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 1, 2, 16, 2, 0, 512, false, 16>
            <<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                mid_fp8, mid_sc, W.weight, W.scale, out_f32, M, H, K,
                0, w_col_off, W.cols, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else if (M <= 32) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 2, 2, 16, 2, 0, 512, false>
            <<<dim3(H / 16, 1, 1), 128, 0, stream>>>(
                mid_fp8, mid_sc, W.weight, W.scale, out_f32, M, H, K,
                0, w_col_off, W.cols, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, wh_sink);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 4, 2, 8, 2, 0, 512, false>
            <<<dim3(H / 16, my, 1), 256, 0, stream>>>(
                mid_fp8, mid_sc, W.weight, W.scale, out_f32, M, H, K,
                0, w_col_off, W.cols, K, 0, H, 0, 0,
                nullptr, nullptr, nullptr, nullptr, wh_sink);
    }
}

inline void launch_shared_w2_mxfp4_p20a(
    const uint8_t* sh_fp8, const uint8_t* sh_sc,
    const DsparkMxfp4WeightView& W,
    float* out_f32, int M, int H, int I_sh,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || I_sh <= 0) return;
    if (M <= 8) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 1, 2, 6, 2, 0, 512, false, 8>
            <<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                sh_fp8, sh_sc, W.weight, W.scale, out_f32, M, H, I_sh,
                0, 0, W.cols, I_sh, 0, H, 0, 0);
    } else if (M <= 16) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 1, 2, 6, 2, 0, 512, false, 16>
            <<<dim3(H / 16, 1, 1), 64, 0, stream>>>(
                sh_fp8, sh_sc, W.weight, W.scale, out_f32, M, H, I_sh,
                0, 0, W.cols, I_sh, 0, H, 0, 0);
    } else if (M <= 32) {
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 2, 2, 6, 2, 0, 512, false>
            <<<dim3(H / 16, 1, 1), 128, 0, stream>>>(
                sh_fp8, sh_sc, W.weight, W.scale, out_f32, M, H, I_sh,
                0, 0, W.cols, I_sh, 0, H, 0, 0);
    } else {
        const int my = (M + 63) / 64;
        rt_linear_mxfp4_tc_decode_p20a_kernel<false, 4, 2, 6, 2, 0, 512, false>
            <<<dim3(H / 16, my, 1), 256, 0, stream>>>(
                sh_fp8, sh_sc, W.weight, W.scale, out_f32, M, H, I_sh,
                0, 0, W.cols, I_sh, 0, H, 0, 0);
    }
}

// ============================================================================
// 4. Fused Blackwell MXFP4 Sharded QKV + Direct-MR QKV AllGather Kernel
// ============================================================================

// PADDED publishes `qkv_dmr.elem_count_override` elements instead of the rank's own count (three ranks,
// see sharded::RowShard).
template <int M_WARPS, int LOAD_WARPS = 4, int K_BLKS_STEP = 16, int STAGES = 2, int M_SMEM = M_WARPS * 16,
          bool PADDED = false>
__global__ __launch_bounds__(LOAD_WARPS * 32, 4)
void rt_fused_qkv_shard_mxfp4_p20a_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ Wq_fp4,
    const uint8_t* __restrict__ Wq_scale,
    const uint8_t* __restrict__ Wkv_fp4,
    const uint8_t* __restrict__ Wkv_scale,
    __nv_bfloat16* __restrict__ packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off,
    ds41::decode_fused::QkvDirectMrSink qkv_dmr = {}
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(STAGES == 2);
    static_assert(LOAD_WARPS >= M_WARPS);
    static_assert(M_SMEM == M_WARPS * 16 || (M_WARPS == 1 && M_SMEM == 8));
    constexpr int M_TILE   = M_SMEM;
    constexpr int N_TILE   = 8;
    constexpr int K_U4     = K_BLKS_STEP * 2;
    constexpr int SM_B_STR = K_BLKS_STEP + 1;
    constexpr int THREADS  = LOAD_WARPS * 32;

    const bool use_qkv_dmr =
        (qkv_dmr.ring_ctrl != nullptr) && (qkv_dmr.ring_ds != nullptr) && (qkv_dmr.wave_sync != nullptr);

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_glob  = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_glob >= (qr_local + kv_local)) {
        if (use_qkv_dmr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
                uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done) : "memory");
#else
                prev = atomicAdd(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done, 1u);
#endif
                if (prev + 1u == total_ctas) {
                    qkv_dmr.wave_sync->qkv_direct_mr_cta_done = 0u;
                    (void)ds41::comm::ds41_ring_signal_ready_device(
                        qkv_dmr.ring_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                        PADDED ? qkv_dmr.elem_count_override
                               : static_cast<uint64_t>(M) * static_cast<uint64_t>(qr_local + kv_local),
                        static_cast<uint32_t>(sizeof(uint16_t)), qkv_dmr.flags,
                        qkv_dmr.ring_ds, /*skip_ctrl_fault_check=*/true);
                }
            }
        }
        return;
    }

    const bool is_kv      = (n_glob >= qr_local);
    const uint8_t* W_fp4  = is_kv ? Wkv_fp4   : Wq_fp4;
    const uint8_t* W_sc   = is_kv ? Wkv_scale : Wq_scale;
    const int w_row_off   = is_kv ? kv_row_off : qr_row_off;
    const int n_cta       = is_kv ? (n_glob - qr_local) : n_glob;
    const int N_cur       = is_kv ? kv_local : qr_local;
    __nv_bfloat16* C_base = is_kv
        ? (packed_tx + static_cast<size_t>(M) * static_cast<size_t>(qr_local))
        : packed_tx;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int k_blocks = K >> 5;
    const int k_bytes  = K >> 1;
    const uint64_t ef  = detail::evict_first_pol();
    const uint64_t el  = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][N_TILE][SM_B_STR];
    __shared__               uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][N_TILE][K_BLKS_STEP];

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

    auto issue_stage = [&](int kb0, int st) {
        const int rem = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;
        for (int u = tid; u < N_TILE * rem; u += THREADS) {
            const int lr = (rem == K_BLKS_STEP && K_BLKS_STEP == 16) ? (u >> 4)
                         : ((rem == K_BLKS_STEP && K_BLKS_STEP == 8) ? (u >> 3) : (u / rem));
            const int kb = (rem == K_BLKS_STEP && K_BLKS_STEP == 16) ? (u & 15)
                         : ((rem == K_BLKS_STEP && K_BLKS_STEP == 8) ? (u & 7)  : (u - lr * rem));
            const int gr = w_row_off + n_cta + lr;
            detail::cp_async_16b_pol(&smB[st][lr][kb],
                                     W_fp4 + static_cast<size_t>(gr) * k_bytes + (kb0 + kb) * 16, ef);
            smSFB[st][lr][kb] = __ldg(W_sc + static_cast<size_t>(gr) * k_blocks + kb0 + kb);
        }
        for (int u = tid; u < m_valid * rem_u4; u += THREADS) {
            const int r = u / rem_u4, c16 = u - r * rem_u4;
            detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & 7)],
                                     A_fp8 + static_cast<size_t>(m_cta + r) * K + kb0 * 32 + c16 * 16, el);
        }
        detail::cp_async_commit();
        for (int u = tid; u < m_valid * rem; u += THREADS) {
            const int r = u / rem, s = u - r * rem;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * k_blocks + kb0 + s);
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    if (n_steps > 0) issue_stage(0, 0);

    const int ar = (M_SMEM == 8) ? (lane & 7) : (warp_id * 16 + (lane & 15));
    const int a_lc = lane >> 4;
    const int r0_sc = warp_id * 16 + g;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (r0_sc + 8) : r0_sc);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = step + 1;
        if (nxt < n_steps) {
            issue_stage(nxt * K_BLKS_STEP, nxt & 1);
            detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < M_WARPS) {
            const int rem = min(K_BLKS_STEP, k_blocks - step * K_BLKS_STEP);
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[cur][g][kb_in]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                uint32_t b0, b1;
                detail::expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                detail::mma_m16n8k32_e4m3_e2m1_bid<0>(
                    d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                    static_cast<uint32_t>(smSFA[cur][sfa_row][kb_in]),
                    static_cast<uint32_t>(smSFB[cur][g][kb_in]));
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (use_qkv_dmr) {
        __shared__ int sm_dmr_ok;
        if (tid < 32) {
            const uint64_t next_seq = qkv_dmr.ring_ds->gpu_seq_counter + 1ull;
            const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(
                qkv_dmr.ring_ctrl, qkv_dmr.ring_ds, next_seq);
            if (tid == 0) sm_dmr_ok = ok ? 1 : 0;
        }
        __syncthreads();
        if (sm_dmr_ok != 0 && warp_id < M_WARPS) {
            const uint64_t next_seq = qkv_dmr.ring_ds->gpu_seq_counter + 1ull;
            const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, qkv_dmr.ring_ds->initial_seq);
            __nv_bfloat16* tx_bf16 = reinterpret_cast<__nv_bfloat16*>(qkv_dmr.ring_ds->tx_buf[sidx]);
            __nv_bfloat16* tx_base = is_kv
                ? (tx_bf16 + static_cast<size_t>(M) * static_cast<size_t>(qr_local))
                : tx_bf16;
            const int c0  = n_cta + t * 2;
            const int gr0 = m_cta + warp_id * 16 + g;
            if (c0 + 1 < N_cur) {
                if (gr0 < M) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(d0, d1);
                    __stcg(reinterpret_cast<uint32_t*>(tx_base + static_cast<size_t>(gr0) * N_cur + c0),
                           *reinterpret_cast<const uint32_t*>(&b0));
                }
                if constexpr (M_SMEM > 8) {
                    const int gr1 = gr0 + 8;
                    if (gr1 < M) {
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(d2, d3);
                        __stcg(reinterpret_cast<uint32_t*>(tx_base + static_cast<size_t>(gr1) * N_cur + c0),
                               *reinterpret_cast<const uint32_t*>(&b1));
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
            uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done) : "memory");
#else
            prev = atomicAdd(&qkv_dmr.wave_sync->qkv_direct_mr_cta_done, 1u);
#endif
            if (prev + 1u == total_ctas) {
                qkv_dmr.wave_sync->qkv_direct_mr_cta_done = 0u;
                (void)ds41::comm::ds41_ring_signal_ready_device(
                    qkv_dmr.ring_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    PADDED ? qkv_dmr.elem_count_override
                           : static_cast<uint64_t>(M) * static_cast<uint64_t>(qr_local + kv_local),
                    static_cast<uint32_t>(sizeof(uint16_t)), qkv_dmr.flags,
                    qkv_dmr.ring_ds, /*skip_ctrl_fault_check=*/true);
            }
        }
        return;
    }

    if (warp_id < M_WARPS) {
        const int c0  = n_cta + t * 2;
        const int gr0 = m_cta + warp_id * 16 + g;
        if (c0 + 1 < N_cur) {
            if (gr0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr0) * N_cur + c0) =
                    __floats2bfloat162_rn(d0, d1);
            }
            if constexpr (M_SMEM > 8) {
                const int gr1 = gr0 + 8;
                if (gr1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(C_base + static_cast<size_t>(gr1) * N_cur + c0) =
                        __floats2bfloat162_rn(d2, d3);
                }
            }
        }
    }
}

inline void launch_fused_qkv_shard_mxfp4_p20a(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const DsparkMxfp4WeightView& Wq,
    const DsparkMxfp4WeightView& Wkv,
    __nv_bfloat16* packed_tx,
    int M, int qr_local, int kv_local, int K,
    int qr_row_off, int kv_row_off,
    cudaStream_t stream,
    ds41::decode_fused::QkvDirectMrSink qkv_dmr = {}
) {
    if (M <= 0) return;
    const int n_tiles = (qr_local + kv_local + 7) / 8;
    const auto run = [&](auto padded) {
        constexpr bool kPadded = decltype(padded)::value;
        if (M <= 8) {
            rt_fused_qkv_shard_mxfp4_p20a_kernel<1, 4, 16, 2, 8, kPadded><<<dim3(n_tiles, 1), 128, 0, stream>>>(
                A_fp8, A_sc, Wq.weight, Wq.scale, Wkv.weight, Wkv.scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        } else if (M <= 16) {
            rt_fused_qkv_shard_mxfp4_p20a_kernel<1, 4, 16, 2, 16, kPadded><<<dim3(n_tiles, 1), 128, 0, stream>>>(
                A_fp8, A_sc, Wq.weight, Wq.scale, Wkv.weight, Wkv.scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        } else {
            const int my = (M + 31) / 32;
            rt_fused_qkv_shard_mxfp4_p20a_kernel<2, 4, 8, 2, 32, kPadded><<<dim3(n_tiles, my), 128, 0, stream>>>(
                A_fp8, A_sc, Wq.weight, Wq.scale, Wkv.weight, Wkv.scale, packed_tx,
                M, qr_local, kv_local, K, qr_row_off, kv_row_off, qkv_dmr);
        }
    };
    if (qkv_dmr.elem_count_override != 0ull) run(std::true_type{});
    else run(std::false_type{});
}

// ============================================================================
// 5. Fused Blackwell MXFP4 Shared Expert `W1 + W3 + SwiGLU + MXFP8 Quant`
// ============================================================================

template <int M_WARPS, int K_BLKS_STEP = 16, int M_SMEM = M_WARPS * 16>
__global__ __launch_bounds__(128, 2)
void dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp4, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu,    // [2, M, N]
    uint32_t* __restrict__ blk_arrive, // [((M+M_TILE-1)/M_TILE) * (N/32)] self-resetting
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_scale,
    int M, int N, int K
) {
    static_assert(K_BLKS_STEP == 8 || K_BLKS_STEP == 16);
    static_assert(M_WARPS == 1 || M_WARPS == 2);
    static_assert(M_SMEM == M_WARPS * 16 || (M_WARPS == 1 && M_SMEM == 8));
    constexpr int M_TILE   = M_SMEM;
    constexpr int N_TILE   = 8;
    constexpr int K_U4     = K_BLKS_STEP * 2;
    constexpr int SM_B_STR = K_BLKS_STEP + 1;
    constexpr int STAGES   = 2;
    constexpr int THREADS  = 128;

    const int n_tiles8 = N >> 3;
    const int bid = static_cast<int>(blockIdx.x);
    const int mt  = static_cast<int>(blockIdx.y);
    const int m0  = mt * M_TILE;
    if (bid >= n_tiles8 * 2 || m0 >= M) return;

    const int m_valid = min(M_TILE, M - m0);
    const int is_w3   = (bid >= n_tiles8) ? 1 : 0;
    const int t8      = is_w3 ? (bid - n_tiles8) : bid;
    const int n_cta   = t8 * 8;
    const int nb      = n_cta >> 5;
    const uint8_t* W_fp4 = is_w3 ? W3_fp4   : W1_fp4;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;

    const int tid = static_cast<int>(threadIdx.x), warp_id = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int k_blocks = K >> 5, k_bytes = K >> 1, n_blocks = N >> 5;
    const uint64_t ef = detail::evict_first_pol(), el = detail::evict_last_pol();

    __shared__ __align__(16) uint4   smA[STAGES][M_TILE][K_U4];
    __shared__ __align__(16) uint4   smB[STAGES][N_TILE][SM_B_STR];
    __shared__               uint8_t smSFA[STAGES][M_TILE][K_BLKS_STEP];
    __shared__               uint8_t smSFB[STAGES][N_TILE][K_BLKS_STEP];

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

    auto issue_stage = [&](int kb0, int st) {
        for (int u = tid; u < N_TILE * K_BLKS_STEP; u += THREADS) {
            const int lr = (K_BLKS_STEP == 16) ? (u >> 4) : (u >> 3);
            const int kb = (K_BLKS_STEP == 16) ? (u & 15) : (u & 7);
            const int gr = n_cta + lr;
            detail::cp_async_16b_pol(&smB[st][lr][kb],
                                     W_fp4 + static_cast<size_t>(gr) * k_bytes + (kb0 + kb) * 16, ef);
            smSFB[st][lr][kb] = __ldg(W_sc + static_cast<size_t>(gr) * k_blocks + kb0 + kb);
        }
        for (int u = tid; u < m_valid * K_U4; u += THREADS) {
            const int r = u / K_U4, c16 = u - r * K_U4;
            detail::cp_async_16b_pol(&smA[st][r][c16 ^ (r & 7)],
                                     A_fp8 + static_cast<size_t>(m0 + r) * K + kb0 * 32 + c16 * 16, el);
        }
        detail::cp_async_commit();
        for (int u = tid; u < m_valid * K_BLKS_STEP; u += THREADS) {
            const int r = u / K_BLKS_STEP, s = u - r * K_BLKS_STEP;
            smSFA[st][r][s] = __ldg(A_scale + static_cast<size_t>(m0 + r) * k_blocks + kb0 + s);
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    if (n_steps > 0) issue_stage(0, 0);

    const int ar = (M_SMEM == 8) ? (lane & 7) : (warp_id * 16 + (lane & 15));
    const int a_lc = lane >> 4;
    const int sfa_row = (M_SMEM == 8) ? g : ((warp_id * 16) + ((t & 1) ? (g + 8) : g));

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = step + 1;
        if (nxt < n_steps) {
            issue_stage(nxt * K_BLKS_STEP, nxt & 1);
            detail::cp_async_wait_n<1>();
        } else {
            detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id < M_WARPS) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                detail::ldmatrix_x4(a0, a1, a2, a3, &smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB[cur][g][kb_in]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                uint32_t b0, b1;
                detail::expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                detail::mma_m16n8k32_e4m3_e2m1_bid<0>(
                    d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                    static_cast<uint32_t>(smSFA[cur][sfa_row][kb_in]),
                    static_cast<uint32_t>(smSFB[cur][g][kb_in]));
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id < M_WARPS) {
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * N;
        const int c0 = n_cta + t * 2;
        const int r0 = warp_id * 16 + g;
        if (r0 < m_valid) {
            dst_base[static_cast<size_t>(m0 + r0) * N + c0]     = d0;
            dst_base[static_cast<size_t>(m0 + r0) * N + c0 + 1] = d1;
        }
        if constexpr (M_SMEM > 8) {
            const int r1 = r0 + 8;
            if (r1 < m_valid) {
                dst_base[static_cast<size_t>(m0 + r1) * N + c0]     = d2;
                dst_base[static_cast<size_t>(m0 + r1) * N + c0 + 1] = d3;
            }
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

inline void launch_dspark_shared_w1w3_swiglu_quant_mxfp4_p20a(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const DsparkMxfp4WeightView& W1,
    const DsparkMxfp4WeightView& W3,
    float* scratch_gu, uint32_t* blk_arrive,
    uint8_t* out_fp8, uint8_t* out_sc,
    int M, int I_shared, int H,
    cudaStream_t stream
) {
    if (M <= 0 || I_shared <= 0) return;
    if (M <= 8) {
        dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel<1, 16, 8>
            <<<dim3((I_shared / 8) * 2, 1), 128, 0, stream>>>(
                A_fp8, A_sc, W1.weight, W1.scale, W3.weight, W3.scale,
                scratch_gu, blk_arrive, out_fp8, out_sc, M, I_shared, H);
    } else if (M <= 16) {
        dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel<1, 16, 16>
            <<<dim3((I_shared / 8) * 2, 1), 128, 0, stream>>>(
                A_fp8, A_sc, W1.weight, W1.scale, W3.weight, W3.scale,
                scratch_gu, blk_arrive, out_fp8, out_sc, M, I_shared, H);
    } else {
        const int m_tiles = (M + 31) / 32;
        dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel<2, 16, 32>
            <<<dim3((I_shared / 8) * 2, m_tiles), 128, 0, stream>>>(
                A_fp8, A_sc, W1.weight, W1.scale, W3.weight, W3.scale,
                scratch_gu, blk_arrive, out_fp8, out_sc, M, I_shared, H);
    }
}

// ============================================================================
// 6. 1-AllGather Top-128 Shortlist Extract + 0-Barrier K-Step GPU Rollout
//    Deletes 4 of 5 serial RoCE barriers in Gumbel-free (`GCOUPLE=0`) TP4 mode!
// ============================================================================

__device__ __forceinline__ bool sl_cand_better(float va, int32_t ida, float vb, int32_t idb) {
    return (va > vb) || (va == vb && ida < idb);
}

// Extracts Top-128 local candidates by `base_logits[j, v]` for ALL `j = 0..K-1`
// in 1 single launch (`grid = K`, `block = 256`), packing each candidate with its
// L2-resident INT8 Markov-256 weight row into `out_cands[j * S + 0..S-1]`.
__global__ __launch_bounds__(256, 2)
void dspark_shortlist_extract_top128_i8_kernel(
    const float* __restrict__ base_logits,   // [K, V_local]
    const int8_t* __restrict__ mk_head_i8,   // [V_local, 256]
    const float* __restrict__ mk_head_sc,    // [V_local]
    ShortlistCandI8* __restrict__ out_cands, // [K, kShortlistTopS]
    int K,
    int V_local,
    int vocab_off
) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= K) return;
    const int tid = static_cast<int>(threadIdx.x);

    const float* row_base = base_logits + static_cast<size_t>(j) * static_cast<size_t>(V_local);
    const float neg_inf = -3.402823466e+38f;

    // Step 1: Each of 256 threads keeps its Top-4 local candidates (1024 total in SMEM)
    float   lv[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
    int32_t li[4] = {-1, -1, -1, -1};
    for (int v = tid; v < V_local; v += 256) {
        const float val = __ldg(row_base + v);
        const int32_t gid = vocab_off + v;
        if (sl_cand_better(val, gid, lv[3], li[3])) {
            lv[3] = val; li[3] = gid;
            if (sl_cand_better(lv[3], li[3], lv[2], li[2])) {
                float tv = lv[2]; int32_t ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti;
            }
            if (sl_cand_better(lv[2], li[2], lv[1], li[1])) {
                float tv = lv[1]; int32_t ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti;
            }
            if (sl_cand_better(lv[1], li[1], lv[0], li[0])) {
                float tv = lv[0]; int32_t ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti;
            }
        }
    }

    __shared__ float   sm_v[1024];
    __shared__ int32_t sm_i[1024];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        sm_v[r * 256 + tid] = lv[r];
        sm_i[r * 256 + tid] = li[r];
    }
    __syncthreads();

    // Step 2: Bitonic sort 1024 candidates descending (with canonical smaller-id tie-break)
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int jj = k >> 1; jj > 0; jj >>= 1) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pair_idx = p * 256 + tid; // 0..511
                const int lo = (pair_idx & ~(jj - 1)) * 2 + (pair_idx & (jj - 1));
                const int hi = lo + jj;
                const bool desc = ((lo & k) == 0);
                const float va = sm_v[lo], vb = sm_v[hi];
                const int32_t ia = sm_i[lo], ib = sm_i[hi];
                const bool a_better = sl_cand_better(va, ia, vb, ib);
                if (desc ? (!a_better) : a_better) {
                    sm_v[lo] = vb; sm_i[lo] = ib;
                    sm_v[hi] = va; sm_i[hi] = ia;
                }
            }
            __syncthreads();
        }
    }

    // Step 3: Pack Top-128 candidates + their INT8 Markov rows into `out_cands[j * 128 + c]`
    ShortlistCandI8* dst_j = out_cands + static_cast<size_t>(j) * kShortlistTopS;
    for (int c = 0; c < kShortlistTopS; ++c) {
        const int32_t gid = sm_i[c];
        const int v_loc = gid - vocab_off;
        if (tid == 0) {
            dst_j[c].tok_id     = gid;
            dst_j[c].base_logit = sm_v[c];
            dst_j[c].mk_scale   = (v_loc >= 0 && v_loc < V_local) ? __ldg(mk_head_sc + v_loc) : 0.0f;
            dst_j[c]._pad       = 0.0f;
        }
        // 256 threads copy 1 int8_t each (coalesced 256 B burst!)
        dst_j[c].mk_w[tid] = (v_loc >= 0 && v_loc < V_local)
            ? __ldg(mk_head_i8 + static_cast<size_t>(v_loc) * kShortlistMaxDim + tid)
            : static_cast<int8_t>(0);
    }
}

// 0-Barrier K-Step GPU Rollout over gathered `[world_size, K, kShortlistTopS]` candidates!
// Runs ALL K steps inside 1 single CTA (`256` threads) with ZERO inter-step RoCE barriers!
__global__ __launch_bounds__(256, 1)
void dspark_shortlist_1ag_rollout_kernel(
    const ShortlistCandI8* __restrict__ gathered, // [world_size, K, S]
    const int32_t* __restrict__ init_prev_tok,    // [1]
    const __nv_bfloat16* __restrict__ mk_embed,   // [V_emb, 256]
    int mk_embed_rows,
    ds41::runtime::dspark_int8::DsparkStepOut* __restrict__ out_all, // [K]
    int world_size,
    int K,
    int S,
    float base_scale,
    float mk_scale,
    ds41::engram_dpf::DsparkStreamMailbox* __restrict__ stream_mb = nullptr
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   sm_emb[kShortlistMaxDim];
    __shared__ int32_t sm_prev;
    __shared__ double  sm_ws[8];
    __shared__ int32_t sm_wi[8];

    if (tid == 0) {
        sm_prev = init_prev_tok[0];
    }
    __syncthreads();

    const int n_cands = world_size * S;
    for (int j = 0; j < K; ++j) {
        const int32_t ptok = sm_prev;
        const bool emb_ok = (ptok >= 0 && ptok < mk_embed_rows);
        sm_emb[tid] = emb_ok
            ? __bfloat162float(__ldg(mk_embed + static_cast<size_t>(ptok) * kShortlistMaxDim + tid))
            : 0.0f;
        __syncthreads();

        double  best_s  = -1e300;
        int32_t best_id = 0;
        bool    have_any = false;

        for (int idx = tid; idx < n_cands; idx += 256) {
            const int r = idx / S;
            const int c = idx - r * S;
            const ShortlistCandI8* cand = gathered + (static_cast<size_t>(r) * K + j) * S + c;
            const int32_t cid = cand->tok_id;
            if (cid < 0) continue;
            float dot = 0.0f;
            if (emb_ok) {
                const uint4* w_u4 = reinterpret_cast<const uint4*>(cand->mk_w);
                #pragma unroll 4
                for (int u = 0; u < 16; ++u) {
                    const uint4 v = w_u4[u];
                    const int d0 = u * 16;
                    dot = fmaf(sm_emb[d0 +  0], static_cast<float>(static_cast<int8_t>(v.x & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  1], static_cast<float>(static_cast<int8_t>((v.x >> 8) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  2], static_cast<float>(static_cast<int8_t>((v.x >> 16) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  3], static_cast<float>(static_cast<int8_t>((v.x >> 24) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  4], static_cast<float>(static_cast<int8_t>(v.y & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  5], static_cast<float>(static_cast<int8_t>((v.y >> 8) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  6], static_cast<float>(static_cast<int8_t>((v.y >> 16) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  7], static_cast<float>(static_cast<int8_t>((v.y >> 24) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  8], static_cast<float>(static_cast<int8_t>(v.z & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 +  9], static_cast<float>(static_cast<int8_t>((v.z >> 8) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 10], static_cast<float>(static_cast<int8_t>((v.z >> 16) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 11], static_cast<float>(static_cast<int8_t>((v.z >> 24) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 12], static_cast<float>(static_cast<int8_t>(v.w & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 13], static_cast<float>(static_cast<int8_t>((v.w >> 8) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 14], static_cast<float>(static_cast<int8_t>((v.w >> 16) & 0xFFu)), dot);
                    dot = fmaf(sm_emb[d0 + 15], static_cast<float>(static_cast<int8_t>((v.w >> 24) & 0xFFu)), dot);
                }
                dot *= cand->mk_scale;
            }
            const double sc = static_cast<double>(base_scale * cand->base_logit + mk_scale * dot);
            if (!have_any || sc > best_s || (sc == best_s && cid < best_id)) {
                have_any = true;
                best_s   = sc;
                best_id  = cid;
            }
        }

        // Warp reduce
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (os > best_s || (os == best_s && oi < best_id)) {
                best_s = os; best_id = oi;
            }
        }
        if (lane == 0) {
            sm_ws[wid] = best_s;
            sm_wi[wid] = best_id;
        }
        __syncthreads();

        if (wid == 0) {
            double  ws = (lane < 8) ? sm_ws[lane] : -1e300;
            int32_t wi = (lane < 8) ? sm_wi[lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const double  os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (os > ws || (os == ws && oi < wi)) {
                    ws = os; wi = oi;
                }
            }
            if (lane == 0) {
                out_all[j].score    = ws;
                out_all[j].token_id = wi;
                out_all[j].conf     = -1.0f;
                sm_prev             = wi;
                if (stream_mb != nullptr) {
                    stream_mb->tokens[j] = wi;
                    stream_mb->alt_tokens[j] = -1;
                    stream_mb->alt2_tokens[j] = -1;
                    __threadfence_system();
                    const uint32_t pub = static_cast<uint32_t>(j + 1);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    asm volatile("st.release.sys.global.u32 [%0], %1;"
                                 :: "l"(&stream_mb->published_steps), "r"(pub) : "memory");
#else
                    atomicExch_system(&stream_mb->published_steps, pub);
#endif
                }
            }
        }
        __syncthreads();
    }
}

inline void launch_dspark_shortlist_extract_top128_i8(
    const float* d_base_logits,
    const int8_t* d_mk_head_i8,
    const float* d_mk_head_sc,
    ShortlistCandI8* d_out_cands,
    int K,
    int V_local,
    int vocab_off,
    cudaStream_t stream
) {
    if (K <= 0 || V_local <= 0) return;
    dspark_shortlist_extract_top128_i8_kernel<<<K, 256, 0, stream>>>(
        d_base_logits, d_mk_head_i8, d_mk_head_sc, d_out_cands, K, V_local, vocab_off);
}

inline void launch_dspark_shortlist_1ag_rollout(
    const ShortlistCandI8* d_gathered,
    const int32_t* d_init_prev_tok,
    const __nv_bfloat16* d_mk_embed,
    int mk_embed_rows,
    ds41::runtime::dspark_int8::DsparkStepOut* d_out_all,
    int world_size,
    int K,
    int S,
    float base_scale,
    float mk_scale,
    cudaStream_t stream,
    ds41::engram_dpf::DsparkStreamMailbox* d_stream_mb = nullptr
) {
    if (K <= 0 || world_size <= 0 || S <= 0) return;
    dspark_shortlist_1ag_rollout_kernel<<<1, 256, 0, stream>>>(
        d_gathered, d_init_prev_tok, d_mk_embed, mk_embed_rows, d_out_all,
        world_size, K, S, base_scale, mk_scale, d_stream_mb);
}

} // namespace ds41::dspark_diet_p20a::cuda
