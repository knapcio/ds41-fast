#pragma once

// ============================================================================
// include/ds41_cert_head_tc_cuda.cuh — Pass 17C Certified LM Head GPU Kernels
//
// 100% 0-ULP Bit-Exact (`BINV=1`, CUDA-Graph safe, 0 B extra RAM):
//   - Stage 17C-1 (TC-INT8 + Exact Integer-Philox Gumbel Upper-Bound Screen):
//       1. `p17c_cert_int8_m16_fused_pass1_kernel`:
//          Routes `M <= 16` onto Blackwell `m16n8k16` Tensor Core INT8->BF16
//          (`N_TILE=64`, `K_OUTER=128`, `STAGES=2`, 128B cache-line bursts)
//          with FUSED pure-FP32 directed-rounding + Integer-Philox LUT epilogue
//          (ZERO FP64 `log()`, ZERO `yhat` DRAM round-trip, 8x fewer atomics!).
//       2. `p17c_cert_int8_bounds_from_yhat_kernel`:
//          Upgrades `M in (16, 64]` bounds screen to ZERO-FP64 Integer-Philox LUT.
//       3. `p17c_cert_filter_f32_kernel` / `p17c_cert_filter_wide_f32_kernel`:
//          Fixed-capacity `surv_cap` CUDA-Graph-safe survivor filter (OOB-safe;
//          overflow triggers on-GPU full-vocab exact BF16 MMA fallback!).
//   - Stage 17C-2 (2-Plane Split-Nibble Certified INT8 — 0 B Extra RAM):
//       1. `p17c_cert_split_nibble_build_from_bf16_kernel`:
//          Packs `w_int8` (`165.5 MB`) IN-PLACE into `[hi4 (82.7 MB) | lo4 (82.7 MB)]`
//          and stores `row_bound_hi4` in `row_wnorm` (`0 B` extra RAM!).
//       2. `p17c_cert_split_hi4_m16_pass1_kernel`:
//          Pass 1 reads ONLY `hi4` (`82.7 MB`, `0.34 ms` GB10 floor!) via TC
//          `m16n8k16` (`hi4_q = 2*hi4 - 15` exact BF16 in 4 ALU ops!) with fused
//          Integer-Philox LUT bounds.
//       3. `p17c_cert_split_lo4_refine_kernel`:
//          Optional Stage-2 `lo4` (`2.5 KB/row`, 4x cheaper than BF16!) TC
//          refinement on `hi4` survivors using exact `8*dot_hi4 + dot_lo4` and
//          certified `row_bound_stage2` -> narrows flat/high-T survivors to
//          full-INT8 tightness before exact BF16 MMA rescore!
//       4. `p17c_cert_split_hi4_head_mma_kernel`:
//          Split-nibble DSpark / `M > 16` full-INT8 reconstructor if needed.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <mutex>
#include <new>
#include <unordered_map>

#include "ds41_cert_head_tc.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_dspark_int8_head.cuh"

namespace ds41::cert_p17c::cuda {

// A failed collective or launch may return while the pinned source is
// still in flight. Drain only on early exit, before the next step can repack.
class VerifyMetaTransfer {
    BlockVerifyMetaSlab* host_;
    BlockVerifyMetaSlab* dev_;
    cudaStream_t stream_;
    bool pending_ = false;

public:
    VerifyMetaTransfer(BlockVerifyMetaSlab* host, BlockVerifyMetaSlab* dev, cudaStream_t stream)
        : host_(host), dev_(dev), stream_(stream) {}
    VerifyMetaTransfer(const VerifyMetaTransfer&) = delete;
    VerifyMetaTransfer& operator=(const VerifyMetaTransfer&) = delete;
    ~VerifyMetaTransfer() {
        if (pending_) (void)cudaStreamSynchronize(stream_);
    }

    cudaError_t upload() {
        constexpr size_t off = BlockVerifyMetaSlab::upload_offset();
        const auto status = cudaMemcpyAsync(reinterpret_cast<char*>(dev_) + off,
                                            reinterpret_cast<const char*>(host_) + off,
                                            sizeof(*host_) - off, cudaMemcpyHostToDevice, stream_);
        pending_ = status == cudaSuccess;
        return status;
    }

    cudaError_t download(int n) {
        if (n <= 0 || n > BlockVerifyMetaSlab::rows) return cudaErrorInvalidValue;
        const size_t off = BlockVerifyMetaSlab::download_offset(n);
        return cudaMemcpyAsync(reinterpret_cast<char*>(host_) + off,
                               reinterpret_cast<const char*>(dev_) + off,
                               BlockVerifyMetaSlab::download_bytes(n), cudaMemcpyDeviceToHost, stream_);
    }

    cudaError_t finish() {
        pending_ = false;
        return cudaStreamSynchronize(stream_);
    }
};

__device__ __forceinline__ unsigned long long p17c_f64_to_ordered_u64(double d) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(d));
    return (bits & 0x8000000000000000ULL) ? (~bits) : (bits ^ 0x8000000000000000ULL);
}

__device__ __forceinline__ double p17c_ordered_u64_to_f64(unsigned long long o) {
    const unsigned long long bits = (o & 0x8000000000000000ULL) ? (o ^ 0x8000000000000000ULL) : (~o);
    return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ uint32_t p17c_f32_to_ordered_u32(float f) {
    const int i = __float_as_int(f);
    const int ord = (i >= 0) ? i : (i ^ 0x7FFFFFFF);
    return static_cast<uint32_t>(ord) ^ 0x80000000u;
}

// 4-instruction 0-ULP exact unpack of packed 2x4-bit `hi4` byte -> bf16x2 `(2*hi4 - 15)`
// `hi4 in [0..15]` -> `{-15, -13, -11, -9, -7, -5, -3, -1, +1, +3, +5, +7, +9, +11, +13, +15}`
__device__ __forceinline__ uint32_t hi4x2_byte_to_bf16x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t x = 0x43004300u
                     | ((byte_val & 0x0Fu) << 1)
                     | ((byte_val & 0xF0u) << 13);
    const uint32_t y = 0x430F430Fu;
    const __nv_bfloat162 r = __hsub2(
        *reinterpret_cast<const __nv_bfloat162*>(&x),
        *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    const float v0 = static_cast<float>(2 * static_cast<int>(byte_val & 0x0Fu) - 15);
    const float v1 = static_cast<float>(2 * static_cast<int>((byte_val >> 4) & 0x0Fu) - 15);
    const __nv_bfloat162 r = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ uint4 unpack_hi4x8_to_bf16_u4(uint32_t w) {
    uint4 o;
    o.x = hi4x2_byte_to_bf16x2(w);
    o.y = hi4x2_byte_to_bf16x2(w >> 8);
    o.z = hi4x2_byte_to_bf16x2(w >> 16);
    o.w = hi4x2_byte_to_bf16x2(w >> 24);
    return o;
}

// ============================================================================
// Stage 17C-1: Fused Blackwell TC-INT8 (`m16n8k16`) + Integer-Philox LUT Pass 1
//   - `M <= 16`, `N_TILE = 64`, `K_OUTER = 128`, `STAGES = 2`, 256 threads/CTA
//   - Reads `W_int8` (165.5 MB) ONCE in 128B cache-line bursts (`L2::evict_first`)
//   - ZERO `yhat` DRAM round-trip, ZERO FP64 `log()`, ZERO per-vocab FP64 math!
//   - Writes outward-rounded FP32 `coarse_ub_f32[M, V_local]` directly.
// ============================================================================
template <bool USE_PDL = false>
__global__ __launch_bounds__(256, 3)
void p17c_cert_int8_m16_fused_pass1_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const int8_t* __restrict__ W_int8,         // [V_local, K]
    const float* __restrict__ row_scale,       // [V_local]
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ coarse_ub_f32,         // [M, V_local]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int K, int vocab_offset
) {
    constexpr int M_TILE  = 16;
    constexpr int N_TILE  = 64;
    constexpr int THREADS = 256;

    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (n_cta >= V_local) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0..7 (each handles 8 vocab cols)
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7 (rows g and g+8)
    const int t       = lane & 3;  // 0..3 (cols wn + 2*t, wn + 2*t + 1)
    const int wn      = warp_id * 8;

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 8 contiguous threads per row => FULL 128-byte cache-line W_int8 burst!
    const int w_r0 = tid >> 3;         // 0..31
    const int w_c8 = tid & 7;          // 0..7
    const int w_r1 = w_r0 + 32;        // 32..63
    const int gn0  = n_cta + w_r0;
    const int gn1  = n_cta + w_r1;
    const uint4* w_row0 = (gn0 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn0) * K) : nullptr;
    const uint4* w_row1 = (gn1 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn1) * K) : nullptr;
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_outer = K >> 7; // K / 128
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const int ac = ks * 2 + a_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x4(a0, a1, a2, a3, &smA[st][a_lane_r][ac ^ (a_lane_r & 7)]);
            const int col = wn + b_lane_r;
            const int bc  = ks * 2 + b_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
            ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        if (tid < M_TILE * 8) {
            const int r = tid >> 3;
            const int c = tid & 7;
            const uint4 xv = (r < M)
                ? __ldg(x_u4 + static_cast<size_t>(r) * n8_row + k64_step * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[st][r][c ^ (r & 7)] = xv;
        }
    };

    auto unpack_smB_half = [&](int st, uint4 w0, uint4 w1, bool hi_half) {
        if (hi_half ? (w_c8 >= 4) : (w_c8 < 4)) {
            const int c4 = hi_half ? (w_c8 - 4) : w_c8;
            uint4 u0, u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w0, u0, u1);
            smB[st][w_r0][(c4 * 2 + 0) ^ (w_r0 & 7)] = u0;
            smB[st][w_r0][(c4 * 2 + 1) ^ (w_r0 & 7)] = u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w1, u0, u1);
            smB[st][w_r1][(c4 * 2 + 0) ^ (w_r1 & 7)] = u0;
            smB[st][w_r1][(c4 * 2 + 1) ^ (w_r1 & 7)] = u1;
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (n_outer > 0 && w_row1)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);

    // Preload first static W_int8 rows before waiting on predecessor x_norm/init writes.
    ds41::prim::pdl_wait<USE_PDL>();

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, w_cur0, w_cur1, false);
        __syncthreads();
    }
    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer && w_row0) {
            w_nxt0 = ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef);
        }
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, w_cur0, w_cur1, true);
        run_mma_k64(0);
        __syncthreads();

        uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer && w_row1) {
            w_nxt1 = ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef);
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

    if ((K & 64) != 0) {
        load_smA_k64(0, n_outer * 2);
        uint4 wt0 = (w_c8 < 4 && w_row0)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = (w_c8 < 4 && w_row1)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        unpack_smB_half(0, wt0, wt1, false);
        __syncthreads();
        run_mma_k64(0);
        __syncthreads();
    }

    // ---- Fused Epilogue: Pure-FP32 Directed Bounds + Integer-Philox LUT ----
    __shared__ float              sm_xn[16];
    __shared__ float              sm_inv_t_rd[16];
    __shared__ float              sm_inv_t_ru[16];
    __shared__ uint64_t           sm_seed[16];
    __shared__ uint64_t           sm_pos[16];
    __shared__ uint8_t            sm_greedy[16];
    __shared__ float              sm_blk_lb[8][16];
    __shared__ unsigned long long sm_blk_sv[8][16];

    if (tid < M) {
        sm_xn[tid] = __ldg(x_norms + tid);
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    const int c0 = n_cta + wn + t * 2;
    const int c1 = c0 + 1;
    const float sc0 = (c0 < V_local) ? __ldg(row_scale + c0) : 0.0f;
    const float bd0 = (c0 < V_local) ? __ldg(row_bound + c0) : 0.0f;
    const float sc1 = (c1 < V_local) ? __ldg(row_scale + c1) : 0.0f;
    const float bd1 = (c1 < V_local) ? __ldg(row_bound + c1) : 0.0f;

    auto eval_entry = [&](int r, int c, float acc_val, float sc, float bd,
                          float& my_lb, unsigned long long& my_sv) {
        if (r >= M || c >= V_local) return;
        const float yf = acc_val * sc;
        const bool gr = (sm_greedy[r] != 0u);
        float glb = 0.0f, gub = 0.0f;
        if (!gr) {
            const uint64_t b52 = philox_bits52(
                sm_seed[r], sm_pos[r], static_cast<uint32_t>(vocab_offset + c));
            gumbel_bounds_from_bits52(b52, glb, gub);
        }
        float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
        certified_score_bounds_f32(
            yf, bd, sm_xn[r], gr, sm_inv_t_rd[r], sm_inv_t_ru[r], glb, gub, lb_f, ub_f, mid_f);
        coarse_ub_f32[static_cast<size_t>(r) * V_local + c] = ub_f;
        if (isfinite(lb_f) && lb_f > my_lb) my_lb = lb_f;
        if (isfinite(mid_f)) {
            const uint32_t ord_u32 = p17c_f32_to_ordered_u32(mid_f);
            const unsigned long long sv =
                (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(c);
            if (sv > my_sv) my_sv = sv;
        }
    };

    float lb_r0 = -3.4e38f, lb_r1 = -3.4e38f;
    unsigned long long sv_r0 = 0ULL, sv_r1 = 0ULL;
    eval_entry(g,     c0, d0, sc0, bd0, lb_r0, sv_r0);
    eval_entry(g,     c1, d1, sc1, bd1, lb_r0, sv_r0);
    eval_entry(g + 8, c0, d2, sc0, bd0, lb_r1, sv_r1);
    eval_entry(g + 8, c1, d3, sc1, bd1, lb_r1, sv_r1);

    // 4-lane reduction across t = 0..3 (same g => same rows r0 = g, r1 = g + 8)
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float o_lb0 = __shfl_xor_sync(0xFFFFFFFFu, lb_r0, off);
        const float o_lb1 = __shfl_xor_sync(0xFFFFFFFFu, lb_r1, off);
        const unsigned long long o_sv0 = __shfl_xor_sync(0xFFFFFFFFu, sv_r0, off);
        const unsigned long long o_sv1 = __shfl_xor_sync(0xFFFFFFFFu, sv_r1, off);
        lb_r0 = fmaxf(lb_r0, o_lb0);
        lb_r1 = fmaxf(lb_r1, o_lb1);
        if (o_sv0 > sv_r0) sv_r0 = o_sv0;
        if (o_sv1 > sv_r1) sv_r1 = o_sv1;
    }
    if (t == 0) {
        sm_blk_lb[warp_id][g]     = lb_r0;
        sm_blk_sv[warp_id][g]     = sv_r0;
        sm_blk_lb[warp_id][g + 8] = lb_r1;
        sm_blk_sv[warp_id][g + 8] = sv_r1;
    }
    __syncthreads();

    if (tid < M) {
        float blk_lb = sm_blk_lb[0][tid];
        unsigned long long blk_sv = sm_blk_sv[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            blk_lb = fmaxf(blk_lb, sm_blk_lb[w][tid]);
            if (sm_blk_sv[w][tid] > blk_sv) blk_sv = sm_blk_sv[w][tid];
        }
        if (blk_lb > -1e37f) {
            atomicMax(best_lb + tid, p17c_f64_to_ordered_u64(static_cast<double>(blk_lb)));
        }
        if (blk_sv > 0ULL) {
            atomicMax(seed_v + tid, blk_sv);
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
    (void)THREADS;
}

// ============================================================================
// Pass 25A Stage 17C-1 Wide-Fused (`M in (16, 32]`):
//   Fused Blackwell TC-INT8 (`m16n8k16`, M_TILE=32, N_TILE=64, 2x4 warps) +
//   Integer-Philox LUT Pass 1 for C8 (`M=20`) & C16 (`M=32`)!
//   - Eliminates the 8.2 MB `yhat_f32` DRAM round-trip + second kernel launch
//     between `dspark_int8_head_mma_kernel` and `p17c_cert_int8_bounds_from_yhat_kernel`!
//   - 100% 0-ULP bit-identical MMA K-loop (`K_OUTER=128`, `STAGES=2`) and
//     directed-rounding FP32 bounds to the 2-kernel path (`BINV=1` exact!).
// ============================================================================
__global__ __launch_bounds__(256, 3)
void p17c_cert_int8_m32_fused_pass1_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] (17 <= M <= 32)
    const int8_t* __restrict__ W_int8,         // [V_local, K]
    const float* __restrict__ row_scale,       // [V_local]
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ coarse_ub_f32,         // [M, V_local]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int K, int vocab_offset
) {
    constexpr int M_TILE  = 32;
    constexpr int N_TILE  = 64;
    constexpr int THREADS = 256;

    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (n_cta >= V_local) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..7 arranged as 2(M) x 4(N)
    const int warp_m  = warp_id >> 2; // 0..1 -> rows [0..15] or [16..31]
    const int warp_n  = warp_id & 3;  // 0..3 -> 16 vocab cols each (2 x 8)
    const int wm      = warp_m * 16;
    const int wn      = warp_n * 16;
    const int lane    = tid & 31;
    const int g       = lane >> 2;  // 0..7 (rows wm+g and wm+g+8)
    const int t       = lane & 3;   // 0..3 (cols wn + ni*8 + 2*t, +1)

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0[2] = {0.0f, 0.0f};
    float d1[2] = {0.0f, 0.0f};
    float d2[2] = {0.0f, 0.0f};
    float d3[2] = {0.0f, 0.0f};

    // 8 contiguous threads per row => FULL 128-byte cache-line W_int8 burst!
    const int w_r0 = tid >> 3;         // 0..31
    const int w_c8 = tid & 7;          // 0..7
    const int w_r1 = w_r0 + 32;        // 32..63
    const int gn0  = n_cta + w_r0;
    const int gn1  = n_cta + w_r1;
    const uint4* w_row0 = (gn0 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn0) * K) : nullptr;
    const uint4* w_row1 = (gn1 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn1) * K) : nullptr;
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_outer = K >> 7; // K / 128
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        if (wm >= M) return;
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        const int ar = wm + a_lane_r;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            const int ac = ks * 2 + a_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x4(a0, a1, a2, a3, &smA[st][ar][ac ^ (ar & 7)]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                uint32_t b0, b1;
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                ds41::runtime::dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
                ds41::runtime::dspark_int8::mma_m16n8k16_bf16(
                    d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        // M_TILE * 8 == 256 == THREADS: 1 coalesced 16B load per thread!
        const int r = tid >> 3;
        const int c = tid & 7;
        const uint4 xv = (r < M)
            ? __ldg(x_u4 + static_cast<size_t>(r) * n8_row + k64_step * 8 + c)
            : make_uint4(0u, 0u, 0u, 0u);
        smA[st][r][c ^ (r & 7)] = xv;
    };

    auto unpack_smB_half = [&](int st, uint4 w0, uint4 w1, bool hi_half) {
        if (hi_half ? (w_c8 >= 4) : (w_c8 < 4)) {
            const int c4 = hi_half ? (w_c8 - 4) : w_c8;
            uint4 u0, u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w0, u0, u1);
            smB[st][w_r0][(c4 * 2 + 0) ^ (w_r0 & 7)] = u0;
            smB[st][w_r0][(c4 * 2 + 1) ^ (w_r0 & 7)] = u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w1, u0, u1);
            smB[st][w_r1][(c4 * 2 + 0) ^ (w_r1 & 7)] = u0;
            smB[st][w_r1][(c4 * 2 + 1) ^ (w_r1 & 7)] = u1;
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (n_outer > 0 && w_row1)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, w_cur0, w_cur1, false);
        __syncthreads();
    }
    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer && w_row0) {
            w_nxt0 = ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef);
        }
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, w_cur0, w_cur1, true);
        run_mma_k64(0);
        __syncthreads();

        uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer && w_row1) {
            w_nxt1 = ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef);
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

    if ((K & 64) != 0) {
        load_smA_k64(0, n_outer * 2);
        uint4 wt0 = (w_c8 < 4 && w_row0)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = (w_c8 < 4 && w_row1)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        unpack_smB_half(0, wt0, wt1, false);
        __syncthreads();
        run_mma_k64(0);
        __syncthreads();
    }

    // ---- Fused Epilogue: Pure-FP32 Directed Bounds + Integer-Philox LUT ----
    __shared__ float              sm_xn[32];
    __shared__ float              sm_inv_t_rd[32];
    __shared__ float              sm_inv_t_ru[32];
    __shared__ uint64_t           sm_seed[32];
    __shared__ uint64_t           sm_pos[32];
    __shared__ uint8_t            sm_greedy[32];
    __shared__ float              sm_blk_lb[4][32];
    __shared__ unsigned long long sm_blk_sv[4][32];

    if (tid < M) {
        sm_xn[tid] = __ldg(x_norms + tid);
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    auto eval_entry = [&](int r, int c, float acc_val, float sc, float bd,
                          float& my_lb, unsigned long long& my_sv) {
        if (r >= M || c >= V_local) return;
        const float yf = acc_val * sc;
        const bool gr = (sm_greedy[r] != 0u);
        float glb = 0.0f, gub = 0.0f;
        if (!gr && isfinite(yf)) {
            const uint64_t b52 = philox_bits52(
                sm_seed[r], sm_pos[r], static_cast<uint32_t>(vocab_offset + c));
            gumbel_bounds_from_bits52(b52, glb, gub);
        }
        float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
        certified_score_bounds_f32(
            yf, bd, sm_xn[r], gr, sm_inv_t_rd[r], sm_inv_t_ru[r], glb, gub, lb_f, ub_f, mid_f);
        coarse_ub_f32[static_cast<size_t>(r) * V_local + c] = ub_f;
        if (isfinite(lb_f) && lb_f > my_lb) my_lb = lb_f;
        if (isfinite(mid_f)) {
            const uint32_t ord_u32 = p17c_f32_to_ordered_u32(mid_f);
            const unsigned long long sv =
                (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(c);
            if (sv > my_sv) my_sv = sv;
        }
    };

    float lb_r0 = -3.4e38f, lb_r1 = -3.4e38f;
    unsigned long long sv_r0 = 0ULL, sv_r1 = 0ULL;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const int c1 = c0 + 1;
        const float sc0 = (c0 < V_local) ? __ldg(row_scale + c0) : 0.0f;
        const float bd0 = (c0 < V_local) ? __ldg(row_bound + c0) : 0.0f;
        const float sc1 = (c1 < V_local) ? __ldg(row_scale + c1) : 0.0f;
        const float bd1 = (c1 < V_local) ? __ldg(row_bound + c1) : 0.0f;
        eval_entry(wm + g,     c0, d0[ni], sc0, bd0, lb_r0, sv_r0);
        eval_entry(wm + g,     c1, d1[ni], sc1, bd1, lb_r0, sv_r0);
        eval_entry(wm + g + 8, c0, d2[ni], sc0, bd0, lb_r1, sv_r1);
        eval_entry(wm + g + 8, c1, d3[ni], sc1, bd1, lb_r1, sv_r1);
    }

    // 4-lane reduction across t = 0..3 (same g => same rows r0 = wm + g, r1 = wm + g + 8)
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float o_lb0 = __shfl_xor_sync(0xFFFFFFFFu, lb_r0, off);
        const float o_lb1 = __shfl_xor_sync(0xFFFFFFFFu, lb_r1, off);
        const unsigned long long o_sv0 = __shfl_xor_sync(0xFFFFFFFFu, sv_r0, off);
        const unsigned long long o_sv1 = __shfl_xor_sync(0xFFFFFFFFu, sv_r1, off);
        lb_r0 = fmaxf(lb_r0, o_lb0);
        lb_r1 = fmaxf(lb_r1, o_lb1);
        if (o_sv0 > sv_r0) sv_r0 = o_sv0;
        if (o_sv1 > sv_r1) sv_r1 = o_sv1;
    }
    if (t == 0) {
        sm_blk_lb[warp_n][wm + g]     = lb_r0;
        sm_blk_sv[warp_n][wm + g]     = sv_r0;
        sm_blk_lb[warp_n][wm + g + 8] = lb_r1;
        sm_blk_sv[warp_n][wm + g + 8] = sv_r1;
    }
    __syncthreads();

    if (tid < M) {
        float blk_lb = sm_blk_lb[0][tid];
        unsigned long long blk_sv = sm_blk_sv[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            blk_lb = fmaxf(blk_lb, sm_blk_lb[w][tid]);
            if (sm_blk_sv[w][tid] > blk_sv) blk_sv = sm_blk_sv[w][tid];
        }
        if (blk_lb > -1e37f) {
            atomicMax(best_lb + tid, p17c_f64_to_ordered_u64(static_cast<double>(blk_lb)));
        }
        if (blk_sv > 0ULL) {
            atomicMax(seed_v + tid, blk_sv);
        }
    }
    (void)THREADS;
}

// ============================================================================
// Concurrent Unification Wide-Fused Certified INT8 Pass 1 (`M in (32, 96]`):
//   Single-read Blackwell TC-INT8 (`m16n8k16`, N_TILE=64) + Integer-Philox LUT!
//   - Streams `W_int8` (`165.5 MB`) ONCE across ALL M rows (M_TILE in {48, 64, 96})
//     matching `dspark_int8_head_mma_kernel` — ZERO extra weight sweeps AND ZERO
//     `yhat_f32` DRAM round-trip (`8.3–12.4 MB` saved + 1 fewer launch)!
//   - Unioned MMA/epilogue SMEM -> 0 B extra SMEM:
//       <48, 3, 4, 2>: 384T, 28.0 KiB SMEM (M = 33..48)
//       <64, 4, 2, 2>: 256T, 32.0 KiB SMEM (M = 49..64)
//       <96, 6, 2, 1>: 384T, 20.0 KiB SMEM (M = 65..96)
//   - 100% 0-ULP bit-identical MMA K-loop (`K_OUTER=128`) & directed FP32 bounds
//     to `dspark_int8_head_mma_kernel` + `p17c_cert_int8_bounds_from_yhat_kernel`.
// ============================================================================
template <int M_TILE, int M_WARPS, int N_WARPS, int STAGES>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS * 32 <= 256 ? 3 : 2))
void p17c_cert_int8_wide_fused_pass1_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] (1 <= M <= M_TILE)
    const int8_t* __restrict__ W_int8,         // [V_local, K]
    const float* __restrict__ row_scale,       // [V_local]
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ coarse_ub_f32,         // [M, V_local]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int K, int vocab_offset
) {
    constexpr int N_TILE  = 64;
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    constexpr int WN_SUB  = (N_TILE / N_WARPS) / 8;
    static_assert(M_TILE == M_WARPS * 16, "Each M warp owns 16 rows");
    static_assert(N_TILE % (N_WARPS * 8) == 0, "N_TILE must divide cleanly across N warps");
    static_assert(STAGES == 1 || STAGES == 2, "STAGES must be 1 or 2");
    static_assert(THREADS >= 256 && M_TILE <= THREADS, "THREADS must cover W_int8 (256) and M_TILE");

    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (n_cta >= V_local) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_m  = warp_id / N_WARPS;
    const int warp_n  = warp_id % N_WARPS;
    const int wm      = warp_m * 16;
    const int wn      = warp_n * (N_TILE / N_WARPS);
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7 (rows wm+g and wm+g+8)
    const int t       = lane & 3;  // 0..3 (cols wn + ni*8 + 2*t, +1)

    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][8];
            uint4 smB[STAGES][N_TILE][8];
        } mma;
        struct {
            float              sm_xn[M_TILE];
            float              sm_inv_t_rd[M_TILE];
            float              sm_inv_t_ru[M_TILE];
            uint64_t           sm_seed[M_TILE];
            uint64_t           sm_pos[M_TILE];
            uint8_t            sm_greedy[M_TILE];
            float              sm_blk_lb[N_WARPS][M_TILE];
            unsigned long long sm_blk_sv[N_WARPS][M_TILE];
        } epi;
    } sm;

    float d0[WN_SUB], d1[WN_SUB], d2[WN_SUB], d3[WN_SUB];
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;
    }

    // 8 contiguous threads per row => FULL 128-byte cache-line W_int8 burst (tid < 256 only!).
    const bool w_ld0 = (tid < 256);
    const int  w_r0  = tid >> 3;        // 0..31 when w_ld0
    const int  w_c8  = tid & 7;         // 0..7
    const int  w_r1  = w_r0 + 32;       // 32..63 when w_ld0
    const int  gn0   = n_cta + w_r0;
    const int  gn1   = n_cta + w_r1;
    const uint4* w_row0 = (w_ld0 && gn0 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn0) * K) : nullptr;
    const uint4* w_row1 = (w_ld0 && gn1 < V_local)
        ? reinterpret_cast<const uint4*>(W_int8 + static_cast<size_t>(gn1) * K) : nullptr;
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_outer = K >> 7; // K / 128
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        if (wm >= M) return;
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        const int ar = wm + a_lane_r;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            const int ac = ks * 2 + a_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x4(a0, a1, a2, a3, &sm.mma.smA[st][ar][ac ^ (ar & 7)]);
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                uint32_t b0, b1;
                const int col = wn + ni * 8 + b_lane_r;
                const int bc  = ks * 2 + b_lane_c;
                ds41::runtime::dspark_int8::ldmatrix_x2(b0, b1, &sm.mma.smB[st][col][bc ^ (col & 7)]);
                ds41::runtime::dspark_int8::mma_m16n8k16_bf16(
                    d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r = u >> 3;
            const int c = u & 7;
            const uint4 xv = (r < M)
                ? __ldg(x_u4 + static_cast<size_t>(r) * n8_row + k64_step * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.mma.smA[st][r][c ^ (r & 7)] = xv;
        }
    };

    auto unpack_smB_half = [&](int st, uint4 w0, uint4 w1, bool hi_half) {
        if (w_ld0 && (hi_half ? (w_c8 >= 4) : (w_c8 < 4))) {
            const int c4 = hi_half ? (w_c8 - 4) : w_c8;
            uint4 u0, u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w0, u0, u1);
            sm.mma.smB[st][w_r0][(c4 * 2 + 0) ^ (w_r0 & 7)] = u0;
            sm.mma.smB[st][w_r0][(c4 * 2 + 1) ^ (w_r0 & 7)] = u1;
            ds41::runtime::dspark_int8::unpack_i8x16_to_bf16_u4x2(w1, u0, u1);
            sm.mma.smB[st][w_r1][(c4 * 2 + 0) ^ (w_r1 & 7)] = u0;
            sm.mma.smB[st][w_r1][(c4 * 2 + 1) ^ (w_r1 & 7)] = u1;
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (n_outer > 0 && w_row1)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);

    if constexpr (STAGES == 2) {
        if (n_outer > 0) {
            load_smA_k64(0, 0);
            unpack_smB_half(0, w_cur0, w_cur1, false);
            __syncthreads();
        }
        for (int os = 0; os < n_outer; ++os) {
            uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
            if (os + 1 < n_outer && w_row0) {
                w_nxt0 = ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef);
            }
            load_smA_k64(1, os * 2 + 1);
            unpack_smB_half(1, w_cur0, w_cur1, true);
            run_mma_k64(0);
            __syncthreads();

            uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);
            if (os + 1 < n_outer && w_row1) {
                w_nxt1 = ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef);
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
            uint4 w_nxt0 = (os + 1 < n_outer && w_row0)
                ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef)
                : make_uint4(0u, 0u, 0u, 0u);
            run_mma_k64(0);
            __syncthreads();

            load_smA_k64(0, os * 2 + 1);
            unpack_smB_half(0, w_cur0, w_cur1, true);
            __syncthreads();
            uint4 w_nxt1 = (os + 1 < n_outer && w_row1)
                ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef)
                : make_uint4(0u, 0u, 0u, 0u);
            run_mma_k64(0);
            __syncthreads();

            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
        }
    }

    if ((K & 64) != 0) {
        load_smA_k64(0, n_outer * 2);
        uint4 wt0 = (w_ld0 && w_c8 < 4 && w_row0)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row0 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = (w_ld0 && w_c8 < 4 && w_row1)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row1 + n_outer * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        unpack_smB_half(0, wt0, wt1, false);
        __syncthreads();
        run_mma_k64(0);
        __syncthreads();
    }

    // ---- Fused Epilogue (unioned over sm.mma, safe after __syncthreads() above) ----
    if (tid < M) {
        sm.epi.sm_xn[tid] = __ldg(x_norms + tid);
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm.epi.sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm.epi.sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm.epi.sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm.epi.sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm.epi.sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    auto eval_entry = [&](int r, int c, float acc_val, float sc, float bd,
                          float& my_lb, unsigned long long& my_sv) {
        if (r >= M || c >= V_local) return;
        const float yf = acc_val * sc;
        const bool gr = (sm.epi.sm_greedy[r] != 0u);
        float glb = 0.0f, gub = 0.0f;
        if (!gr && isfinite(yf)) {
            const uint64_t b52 = philox_bits52(
                sm.epi.sm_seed[r], sm.epi.sm_pos[r], static_cast<uint32_t>(vocab_offset + c));
            gumbel_bounds_from_bits52(b52, glb, gub);
        }
        float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
        certified_score_bounds_f32(
            yf, bd, sm.epi.sm_xn[r], gr, sm.epi.sm_inv_t_rd[r], sm.epi.sm_inv_t_ru[r],
            glb, gub, lb_f, ub_f, mid_f);
        coarse_ub_f32[static_cast<size_t>(r) * V_local + c] = ub_f;
        if (isfinite(lb_f) && lb_f > my_lb) my_lb = lb_f;
        if (isfinite(mid_f)) {
            const uint32_t ord_u32 = p17c_f32_to_ordered_u32(mid_f);
            const unsigned long long sv =
                (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(c);
            if (sv > my_sv) my_sv = sv;
        }
    };

    float lb_r0 = -3.4e38f, lb_r1 = -3.4e38f;
    unsigned long long sv_r0 = 0ULL, sv_r1 = 0ULL;
    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const int c1 = c0 + 1;
        const float sc0 = (c0 < V_local) ? __ldg(row_scale + c0) : 0.0f;
        const float bd0 = (c0 < V_local) ? __ldg(row_bound + c0) : 0.0f;
        const float sc1 = (c1 < V_local) ? __ldg(row_scale + c1) : 0.0f;
        const float bd1 = (c1 < V_local) ? __ldg(row_bound + c1) : 0.0f;
        eval_entry(wm + g,     c0, d0[ni], sc0, bd0, lb_r0, sv_r0);
        eval_entry(wm + g,     c1, d1[ni], sc1, bd1, lb_r0, sv_r0);
        eval_entry(wm + g + 8, c0, d2[ni], sc0, bd0, lb_r1, sv_r1);
        eval_entry(wm + g + 8, c1, d3[ni], sc1, bd1, lb_r1, sv_r1);
    }

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float o_lb0 = __shfl_xor_sync(0xFFFFFFFFu, lb_r0, off);
        const float o_lb1 = __shfl_xor_sync(0xFFFFFFFFu, lb_r1, off);
        const unsigned long long o_sv0 = __shfl_xor_sync(0xFFFFFFFFu, sv_r0, off);
        const unsigned long long o_sv1 = __shfl_xor_sync(0xFFFFFFFFu, sv_r1, off);
        lb_r0 = fmaxf(lb_r0, o_lb0);
        lb_r1 = fmaxf(lb_r1, o_lb1);
        if (o_sv0 > sv_r0) sv_r0 = o_sv0;
        if (o_sv1 > sv_r1) sv_r1 = o_sv1;
    }
    if (t == 0) {
        sm.epi.sm_blk_lb[warp_n][wm + g]     = lb_r0;
        sm.epi.sm_blk_sv[warp_n][wm + g]     = sv_r0;
        sm.epi.sm_blk_lb[warp_n][wm + g + 8] = lb_r1;
        sm.epi.sm_blk_sv[warp_n][wm + g + 8] = sv_r1;
    }
    __syncthreads();

    if (tid < M) {
        float blk_lb = sm.epi.sm_blk_lb[0][tid];
        unsigned long long blk_sv = sm.epi.sm_blk_sv[0][tid];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            blk_lb = fmaxf(blk_lb, sm.epi.sm_blk_lb[w][tid]);
            if (sm.epi.sm_blk_sv[w][tid] > blk_sv) blk_sv = sm.epi.sm_blk_sv[w][tid];
        }
        if (blk_lb > -1e37f) {
            atomicMax(best_lb + tid, p17c_f64_to_ordered_u64(static_cast<double>(blk_lb)));
        }
        if (blk_sv > 0ULL) {
            atomicMax(seed_v + tid, blk_sv);
        }
    }
}

// ============================================================================
// Stage 17C-1 Wide (`M in (16, 64]`): Zero-FP64 Integer-Philox Bounds Screen
// ============================================================================
template <bool USE_PDL = false>
__global__ void p17c_cert_int8_bounds_from_yhat_kernel(
    const float* __restrict__ yhat_all,        // [M, V_local] FP32
    const float* __restrict__ row_bound,       // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ coarse_ub_f32,         // [M, V_local] outward-rounded (+inf) FP32 UB
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int vocab_offset
) {
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int tid     = static_cast<int>(threadIdx.x); // 256 threads
    const int v0_base = static_cast<int>(blockIdx.x) * 256;

    const float temp   = temps ? __ldg(temps + m) : 0.0f;
    const bool greedy  = (!isfinite(temp) || temp <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const float inv_t_rd = greedy ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
    const float inv_t_ru = greedy ? 1.0f : __double2float_ru(inv_t);
    const uint64_t seed  = seeds ? __ldg(seeds + m) : 0ULL;
    const uint64_t pos   = seq_pos ? __ldg(seq_pos + m) : 0ULL;

    ds41::prim::pdl_wait<USE_PDL>();
    const float xn_f   = __ldg(x_norms + m);

    const float* yhat_row = yhat_all + static_cast<size_t>(m) * V_local;
    float* ub_row         = coarse_ub_f32 + static_cast<size_t>(m) * V_local;

    __shared__ float              sm_lb[256];
    __shared__ unsigned long long sm_sv[256];

    float my_lb = -3.4e38f;
    unsigned long long my_sv = 0ULL;
    const int stride = static_cast<int>(gridDim.x) * 256;

    for (int v = v0_base + tid; v < V_local; v += stride) {
        const float yf = yhat_row[v];
        const float bf = __ldg(row_bound + v);
        float glb = 0.0f, gub = 0.0f;
        if (!greedy && isfinite(yf)) {
            const uint64_t b52 = philox_bits52(seed, pos, static_cast<uint32_t>(vocab_offset + v));
            gumbel_bounds_from_bits52(b52, glb, gub);
        }
        float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
        certified_score_bounds_f32(
            yf, bf, xn_f, greedy, inv_t_rd, inv_t_ru, glb, gub, lb_f, ub_f, mid_f);
        ub_row[v] = ub_f;
        if (isfinite(lb_f) && lb_f > my_lb) my_lb = lb_f;
        if (isfinite(mid_f)) {
            const uint32_t ord_u32 = p17c_f32_to_ordered_u32(mid_f);
            const unsigned long long sv =
                (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(v);
            if (sv > my_sv) my_sv = sv;
        }
    }

    sm_lb[tid] = my_lb;
    sm_sv[tid] = my_sv;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_lb[tid] = fmaxf(sm_lb[tid], sm_lb[tid + st]);
            if (sm_sv[tid + st] > sm_sv[tid]) sm_sv[tid] = sm_sv[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (sm_lb[0] > -1e37f) {
            atomicMax(best_lb + m, p17c_f64_to_ordered_u64(static_cast<double>(sm_lb[0])));
        }
        if (sm_sv[0] > 0ULL) {
            atomicMax(seed_v + m, sm_sv[0]);
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// CUDA-Graph-Safe Fixed-Capacity FP32 Survivor Filter (`M <= 16` & `M <= 64`)
//   If `n_surv > surv_cap`, excess entries are NOT written (0 OOB writes!) and
//   downstream kernels detect `n_surv > surv_cap` and fall back on-GPU to full
//   exact BF16 MMA rescore — 100% CUDA-Graph safe & 0-ULP bit-exact!
// ============================================================================
template <bool USE_PDL = false>
__global__ void p17c_cert_filter_f32_m16_kernel(
    const float* __restrict__ coarse_ub_f32,       // [M, V_local]
    const unsigned long long* __restrict__ best_lb,// [M]
    int32_t* __restrict__ surv_ids,                // [surv_cap]
    int32_t* __restrict__ surv_masks,              // [surv_cap]
    int32_t* __restrict__ n_surv,                  // [1]
    int M, int V_local, int surv_cap
) {
    ds41::prim::pdl_wait<USE_PDL>();
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int v   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ float sm_thr[16];
    if (tid < M) {
        sm_thr[tid] = __double2float_rd(p17c_ordered_u64_to_f64(best_lb[tid]));
    }
    __syncthreads();

    uint32_t mask = 0u;
    if (v < V_local) {
        for (int m = 0; m < M; ++m) {
            if (coarse_ub_f32[static_cast<size_t>(m) * V_local + v] >= sm_thr[m]) {
                mask |= (1u << m);
            }
        }
    }
    const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0u);
    if (active != 0u) {
        const int lane = tid & 31;
        const int first_lane = __ffs(static_cast<int>(active)) - 1;
        int base_idx = 0;
        if (lane == first_lane) {
            base_idx = atomicAdd(n_surv, __popc(active));
        }
        base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, first_lane);
        if (mask != 0u) {
            const int rank_in_warp = __popc(active & ((1u << lane) - 1u));
            const int idx = base_idx + rank_in_warp;
            if (idx < surv_cap) {
                surv_ids[idx]   = v;
                surv_masks[idx] = static_cast<int32_t>(mask);
            }
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

__global__ void p17c_cert_filter_f32_wide_kernel(
    const float* __restrict__ coarse_ub_f32,       // [M, V_local]
    const unsigned long long* __restrict__ best_lb,// [M]
    int32_t* __restrict__ surv_ids,                // [surv_cap]
    uint64_t* __restrict__ surv_masks,             // [surv_cap]
    int32_t* __restrict__ n_surv,                  // [1]
    int M, int V_local, int surv_cap
) {
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int v   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ float sm_thr[64];
    if (tid < M) {
        sm_thr[tid] = __double2float_rd(p17c_ordered_u64_to_f64(best_lb[tid]));
    }
    __syncthreads();

    uint64_t mask = 0ULL;
    if (v < V_local) {
        for (int m = 0; m < M; ++m) {
            if (coarse_ub_f32[static_cast<size_t>(m) * V_local + v] >= sm_thr[m]) {
                mask |= (1ULL << m);
            }
        }
    }
    const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0ULL);
    if (active != 0u) {
        const int lane = tid & 31;
        const int first_lane = __ffs(static_cast<int>(active)) - 1;
        int base_idx = 0;
        if (lane == first_lane) {
            base_idx = atomicAdd(n_surv, __popc(active));
        }
        base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, first_lane);
        if (mask != 0ULL) {
            const int rank_in_warp = __popc(active & ((1u << lane) - 1u));
            const int idx = base_idx + rank_in_warp;
            if (idx < surv_cap) {
                surv_ids[idx]   = v;
                surv_masks[idx] = mask;
            }
        }
    }
}

// CUDA-Graph-safe fixed-capacity FP32 survivor filter for M in (64, 96].
// Stores 128-bit bitmasks (`surv_masks_2[idx*2 + 0]` = rows 0..63, `+ 1` = rows 64..95).
__global__ void p17c_cert_filter_f32_m96_kernel(
    const float* __restrict__ coarse_ub_f32,       // [M, V_local]
    const unsigned long long* __restrict__ best_lb,// [M]
    int32_t* __restrict__ surv_ids,                // [surv_cap]
    uint64_t* __restrict__ surv_masks_2,           // [surv_cap * 2]
    int32_t* __restrict__ n_surv,                  // [1]
    int M, int V_local, int surv_cap
) {
    if (M <= 0 || M > 96 || V_local <= 0) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const int v   = static_cast<int>(blockIdx.x) * 256 + tid;
    __shared__ float sm_thr[96];
    if (tid < M) {
        sm_thr[tid] = __double2float_rd(p17c_ordered_u64_to_f64(best_lb[tid]));
    }
    __syncthreads();

    uint64_t mask_lo = 0ULL;
    uint64_t mask_hi = 0ULL;
    if (v < V_local) {
        const int m_lo = (M < 64) ? M : 64;
        for (int m = 0; m < m_lo; ++m) {
            if (!(coarse_ub_f32[static_cast<size_t>(m) * V_local + v] < sm_thr[m])) {
                mask_lo |= (1ULL << m);
            }
        }
        for (int m = 64; m < M; ++m) {
            if (!(coarse_ub_f32[static_cast<size_t>(m) * V_local + v] < sm_thr[m])) {
                mask_hi |= (1ULL << (m - 64));
            }
        }
    }
    const bool any = (mask_lo != 0ULL) || (mask_hi != 0ULL);
    const unsigned active = __ballot_sync(0xFFFFFFFFu, any);
    if (active != 0u) {
        const int lane = tid & 31;
        const int first_lane = __ffs(static_cast<int>(active)) - 1;
        int base_idx = 0;
        if (lane == first_lane) {
            base_idx = atomicAdd(n_surv, __popc(active));
        }
        base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, first_lane);
        if (any) {
            const int rank_in_warp = __popc(active & ((1u << lane) - 1u));
            const int idx = base_idx + rank_in_warp;
            if (idx < surv_cap) {
                surv_ids[idx]                     = v;
                surv_masks_2[static_cast<size_t>(idx) * 2u + 0u] = mask_lo;
                surv_masks_2[static_cast<size_t>(idx) * 2u + 1u] = mask_hi;
            }
        }
    }
}

// ============================================================================
// Stage 17C-2: 2-Plane Split-Nibble Builder from BF16 (`0 B` Extra RAM!)
//   Writes `[hi4 (V_local * K/2) | lo4 (V_local * K/2)]` into `w_buf` (`V_local * K` B)
//   and stores `row_bound_hi4` in `row_bound_hi4_out` (`row_wnorm` slot, `0 B` extra!).
// ============================================================================
__global__ void p17c_cert_split_nibble_build_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, K]
    uint8_t* __restrict__ w_planes,              // [V_local * K] -> [hi4 | lo4]
    float* __restrict__ row_scale,               // [V_local]
    float* __restrict__ row_bound_hi4_out,       // [V_local] (stored in row_wnorm slot!)
    float* __restrict__ row_bound_i8_out,        // [V_local]
    int V_local, int K
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V_local) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const __nv_bfloat16* row = head_bf16 + static_cast<size_t>(v) * K;

    float local_amax = 0.0f;
    double local_wn2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        const float val = __bfloat162float(row[k]);
        local_amax = fmaxf(local_amax, fabsf(val));
        local_wn2 += static_cast<double>(val) * static_cast<double>(val);
    }

    __shared__ float  sm_max[256];
    __shared__ double sm_sum0[256];
    __shared__ double sm_sum1[256];
    sm_max[tid]  = local_amax;
    sm_sum0[tid] = local_wn2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_max[tid]   = fmaxf(sm_max[tid], sm_max[tid + st]);
            sm_sum0[tid] += sm_sum0[tid + st];
        }
        __syncthreads();
    }

    const float amax = sm_max[0];
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const double w_norm = sqrt(sm_sum0[0]);

    const int K2 = K >> 1;
    uint8_t* dst_hi4 = w_planes + static_cast<size_t>(v) * K2;
    uint8_t* dst_lo4 = w_planes + static_cast<size_t>(V_local) * K2 + static_cast<size_t>(v) * K2;

    double local_res_i8_2  = 0.0;
    double local_res_hi4_2 = 0.0;
    for (int p = tid; p < K2; p += 256) {
        const float v0 = __bfloat162float(row[2 * p]);
        const float v1 = __bfloat162float(row[2 * p + 1]);
        const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv_sc)));
        const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv_sc)));
        uint8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        split_nibble_encode_i8(static_cast<int8_t>(q0), h0, l0);
        split_nibble_encode_i8(static_cast<int8_t>(q1), h1, l1);
        dst_hi4[p] = static_cast<uint8_t>(h0 | (h1 << 4));
        dst_lo4[p] = static_cast<uint8_t>(l0 | (l1 << 4));

        const double d_i8_0  = static_cast<double>(v0) - static_cast<double>(static_cast<float>(q0) * sc);
        const double d_i8_1  = static_cast<double>(v1) - static_cast<double>(static_cast<float>(q1) * sc);
        const double d_hi4_0 = static_cast<double>(v0) - static_cast<double>(static_cast<float>(8 * split_nibble_hi4_val(h0)) * sc);
        const double d_hi4_1 = static_cast<double>(v1) - static_cast<double>(static_cast<float>(8 * split_nibble_hi4_val(h1)) * sc);
        local_res_i8_2  += d_i8_0 * d_i8_0 + d_i8_1 * d_i8_1;
        local_res_hi4_2 += d_hi4_0 * d_hi4_0 + d_hi4_1 * d_hi4_1;
    }

    sm_sum0[tid] = local_res_i8_2;
    sm_sum1[tid] = local_res_hi4_2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_sum0[tid] += sm_sum0[tid + st];
            sm_sum1[tid] += sm_sum1[tid + st];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double bnd_i8  = sqrt(sm_sum0[0]) * 1.001 + 6.5e-4 * w_norm + 1e-35;
        const double bnd_hi4 = sqrt(sm_sum1[0]) * 1.001 + 6.5e-4 * w_norm + 1e-35;
        row_scale[v]         = sc;
        row_bound_i8_out[v]  = nextafterf(static_cast<float>(bnd_i8), CUDART_INF_F);
        row_bound_hi4_out[v] = nextafterf(static_cast<float>(bnd_hi4), CUDART_INF_F);
    }
}

// ============================================================================
// Stage 17C-2 Pass 1: `hi4`-ONLY TC (`82.7 MB`!) + Fused Integer-Philox Screen
//   - Reads ONLY `hi4_plane` (`82.7 MB` -> 0.34 ms GB10 floor!)
//   - 4 contiguous threads/row (`64 B` = 2x 32B sectors = `K = 128` weights/load!)
//   - Optionally stores `dot_hi4_f32[m, v]` (when `STORE_DOT_HI4 == true`) so
//     Stage-2 `lo4` refinement can reconstruct full INT8 in 1 pass!
// ============================================================================
template <bool STORE_DOT_HI4>
__global__ __launch_bounds__(256, 3)
void p17c_cert_split_hi4_m16_pass1_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint8_t* __restrict__ hi4_plane,     // [V_local, K/2]
    const float* __restrict__ row_scale,       // [V_local]
    const float* __restrict__ row_bound_hi4,   // [V_local]
    const float* __restrict__ x_norms,         // [M]
    const uint64_t* __restrict__ seeds,        // [M]
    const uint64_t* __restrict__ seq_pos,      // [M]
    const float* __restrict__ temps,           // [M]
    float* __restrict__ dot_hi4_out,           // [M, V_local] (nullable if !STORE_DOT_HI4)
    float* __restrict__ coarse_ub_f32,         // [M, V_local]
    unsigned long long* __restrict__ best_lb,  // [M]
    unsigned long long* __restrict__ seed_v,   // [M]
    int M, int V_local, int K, int vocab_offset
) {
    constexpr int M_TILE = 16;
    constexpr int N_TILE = 64;

    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (n_cta >= V_local) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0..7
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7
    const int t       = lane & 3;  // 0..3
    const int wn      = warp_id * 8;

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // 4 threads per row => 64 rows loaded in parallel, 64 bytes/row = K=128 weights per outer step!
    const int w_r  = tid >> 2; // 0..63
    const int w_c4 = tid & 3;  // 0..3 (each uint4 = 16B = 32 weights)
    const int gn   = n_cta + w_r;
    const uint4* w_row = (gn < V_local)
        ? reinterpret_cast<const uint4*>(hi4_plane + static_cast<size_t>(gn) * (K >> 1)) : nullptr;
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_outer = K >> 7; // K / 128 (40 steps for K=5120)
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const int ac = ks * 2 + a_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x4(a0, a1, a2, a3, &smA[st][a_lane_r][ac ^ (a_lane_r & 7)]);
            const int col = wn + b_lane_r;
            const int bc  = ks * 2 + b_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
            ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        if (tid < M_TILE * 8) {
            const int r = tid >> 3;
            const int c = tid & 7;
            const uint4 xv = (r < M)
                ? __ldg(x_u4 + static_cast<size_t>(r) * n8_row + k64_step * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[st][r][c ^ (r & 7)] = xv;
        }
    };

    auto unpack_smB_half = [&](int st, uint4 wq, bool hi_half) {
        if (hi_half ? (w_c4 >= 2) : (w_c4 < 2)) {
            const int c2 = hi_half ? (w_c4 - 2) : w_c4; // 0 or 1 -> 4 uint4s (32 bf16)
            const int base = c2 * 4;
            smB[st][w_r][(base + 0) ^ (w_r & 7)] = unpack_hi4x8_to_bf16_u4(wq.x);
            smB[st][w_r][(base + 1) ^ (w_r & 7)] = unpack_hi4x8_to_bf16_u4(wq.y);
            smB[st][w_r][(base + 2) ^ (w_r & 7)] = unpack_hi4x8_to_bf16_u4(wq.z);
            smB[st][w_r][(base + 3) ^ (w_r & 7)] = unpack_hi4x8_to_bf16_u4(wq.w);
        }
    };

    uint4 w_cur = (n_outer > 0 && w_row)
        ? ds41::runtime::dspark_int8::ld_u4_evict(w_row + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, w_cur, false);
        __syncthreads();
    }
    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer && w_row) {
            w_nxt = ds41::runtime::dspark_int8::ld_u4_evict(w_row + (os + 1) * 4 + w_c4, ef);
        }
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, w_cur, true);
        run_mma_k64(0);
        __syncthreads();

        if (os + 1 < n_outer) {
            load_smA_k64(0, (os + 1) * 2);
            unpack_smB_half(0, w_nxt, false);
        }
        run_mma_k64(1);
        __syncthreads();

        w_cur = w_nxt;
    }

    if ((K & 64) != 0) {
        load_smA_k64(0, n_outer * 2);
        uint4 wt = (w_c4 < 2 && w_row)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_row + n_outer * 4 + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);
        unpack_smB_half(0, wt, false);
        __syncthreads();
        run_mma_k64(0);
        __syncthreads();
    }

    // ---- Fused Epilogue ----
    __shared__ float              sm_xn[16];
    __shared__ float              sm_inv_t_rd[16];
    __shared__ float              sm_inv_t_ru[16];
    __shared__ uint64_t           sm_seed[16];
    __shared__ uint64_t           sm_pos[16];
    __shared__ uint8_t            sm_greedy[16];
    __shared__ float              sm_blk_lb[8][16];
    __shared__ unsigned long long sm_blk_sv[8][16];

    if (tid < M) {
        sm_xn[tid] = __ldg(x_norms + tid);
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    const int c0 = n_cta + wn + t * 2;
    const int c1 = c0 + 1;
    const float sc0 = (c0 < V_local) ? __ldg(row_scale + c0) : 0.0f;
    const float bd0 = (c0 < V_local) ? __ldg(row_bound_hi4 + c0) : 0.0f;
    const float sc1 = (c1 < V_local) ? __ldg(row_scale + c1) : 0.0f;
    const float bd1 = (c1 < V_local) ? __ldg(row_bound_hi4 + c1) : 0.0f;

    auto eval_entry = [&](int r, int c, float dot_val, float sc, float bd,
                          float& my_lb, unsigned long long& my_sv) {
        if (r >= M || c >= V_local) return;
        if constexpr (STORE_DOT_HI4) {
            dot_hi4_out[static_cast<size_t>(r) * V_local + c] = dot_val;
        }
        const float yf = (8.0f * dot_val) * sc;
        const bool gr = (sm_greedy[r] != 0u);
        float glb = 0.0f, gub = 0.0f;
        if (!gr) {
            const uint64_t b52 = philox_bits52(
                sm_seed[r], sm_pos[r], static_cast<uint32_t>(vocab_offset + c));
            gumbel_bounds_from_bits52(b52, glb, gub);
        }
        float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
        certified_score_bounds_f32(
            yf, bd, sm_xn[r], gr, sm_inv_t_rd[r], sm_inv_t_ru[r], glb, gub, lb_f, ub_f, mid_f);
        coarse_ub_f32[static_cast<size_t>(r) * V_local + c] = ub_f;
        if (isfinite(lb_f) && lb_f > my_lb) my_lb = lb_f;
        if (isfinite(mid_f)) {
            const uint32_t ord_u32 = p17c_f32_to_ordered_u32(mid_f);
            const unsigned long long sv =
                (static_cast<unsigned long long>(ord_u32) << 32) | static_cast<unsigned int>(c);
            if (sv > my_sv) my_sv = sv;
        }
    };

    float lb_r0 = -3.4e38f, lb_r1 = -3.4e38f;
    unsigned long long sv_r0 = 0ULL, sv_r1 = 0ULL;
    eval_entry(g,     c0, d0, sc0, bd0, lb_r0, sv_r0);
    eval_entry(g,     c1, d1, sc1, bd1, lb_r0, sv_r0);
    eval_entry(g + 8, c0, d2, sc0, bd0, lb_r1, sv_r1);
    eval_entry(g + 8, c1, d3, sc1, bd1, lb_r1, sv_r1);

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float o_lb0 = __shfl_xor_sync(0xFFFFFFFFu, lb_r0, off);
        const float o_lb1 = __shfl_xor_sync(0xFFFFFFFFu, lb_r1, off);
        const unsigned long long o_sv0 = __shfl_xor_sync(0xFFFFFFFFu, sv_r0, off);
        const unsigned long long o_sv1 = __shfl_xor_sync(0xFFFFFFFFu, sv_r1, off);
        lb_r0 = fmaxf(lb_r0, o_lb0);
        lb_r1 = fmaxf(lb_r1, o_lb1);
        if (o_sv0 > sv_r0) sv_r0 = o_sv0;
        if (o_sv1 > sv_r1) sv_r1 = o_sv1;
    }
    if (t == 0) {
        sm_blk_lb[warp_id][g]     = lb_r0;
        sm_blk_sv[warp_id][g]     = sv_r0;
        sm_blk_lb[warp_id][g + 8] = lb_r1;
        sm_blk_sv[warp_id][g + 8] = sv_r1;
    }
    __syncthreads();

    if (tid < M) {
        float blk_lb = sm_blk_lb[0][tid];
        unsigned long long blk_sv = sm_blk_sv[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            blk_lb = fmaxf(blk_lb, sm_blk_lb[w][tid]);
            if (sm_blk_sv[w][tid] > blk_sv) blk_sv = sm_blk_sv[w][tid];
        }
        if (blk_lb > -1e37f) {
            atomicMax(best_lb + tid, p17c_f64_to_ordered_u64(static_cast<double>(blk_lb)));
        }
        if (blk_sv > 0ULL) {
            atomicMax(seed_v + tid, blk_sv);
        }
    }
}

// ============================================================================
// Stage 17C-2 Stage-2 `lo4` Refinement Kernel (1 warp / surviving vocab row!)
//   - Reads `lo4_plane[v]` (2.5 KB/row = 4x cheaper than BF16!) for `surv1` rows
//   - Combines `yf2 = (8.0f * dot_hi4[r, v] + dot_lo4) * row_scale[v]`
//   - Screens with certified `bd2 = row_bound_i8[v] + 3.5e-4 * row_bound_hi4[v]`
//     + Integer-Philox LUT -> writes `surv2_ids / surv2_masks / n_surv2`!
//   - 100% CUDA-Graph safe (fixed 48 CTAs, overflow propagates `surv_cap + 1`).
// ============================================================================
__global__ void p17c_cert_split_lo4_refine_m16_kernel(
    const __nv_bfloat16* __restrict__ X,           // [M, K]
    const uint8_t* __restrict__ lo4_plane,         // [V_local, K/2]
    const float* __restrict__ dot_hi4_all,         // [M, V_local]
    const float* __restrict__ row_scale,           // [V_local]
    const float* __restrict__ row_bound_i8,        // [V_local]
    const float* __restrict__ row_bound_hi4,       // [V_local]
    const float* __restrict__ x_norms,             // [M]
    const uint64_t* __restrict__ seeds,            // [M]
    const uint64_t* __restrict__ seq_pos,          // [M]
    const float* __restrict__ temps,               // [M]
    const unsigned long long* __restrict__ best_lb,// [M]
    const int32_t* __restrict__ surv1_ids,         // [surv_cap]
    const int32_t* __restrict__ surv1_masks,       // [surv_cap]
    const int32_t* __restrict__ n_surv1_ptr,       // [1]
    int32_t* __restrict__ surv2_ids,               // [surv_cap]
    int32_t* __restrict__ surv2_masks,             // [surv_cap]
    int32_t* __restrict__ n_surv2_ptr,             // [1]
    int M, int V_local, int K, int vocab_offset, int surv_cap, int num_ctas
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_ctas) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int ns1 = n_surv1_ptr[0];
    if (ns1 <= 0 || ns1 > surv_cap) {
        if (b == 0 && tid == 0) {
            n_surv2_ptr[0] = surv_cap + 1; // trigger graph-safe full BF16 fallback!
        }
        return;
    }

    __shared__ float    sm_xn[16];
    __shared__ float    sm_thr[16];
    __shared__ float    sm_inv_t_rd[16];
    __shared__ float    sm_inv_t_ru[16];
    __shared__ uint64_t sm_seed[16];
    __shared__ uint64_t sm_pos[16];
    __shared__ uint8_t  sm_greedy[16];

    if (tid < M) {
        sm_xn[tid]  = __ldg(x_norms + tid);
        sm_thr[tid] = __double2float_rd(p17c_ordered_u64_to_f64(best_lb[tid]));
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    const int g = lane >> 2; // 0..7 (rows g and g + 8)
    const int t = lane & 3;  // 0..3
    const int k64_total = K >> 6;
    const uint32_t* x_r0_u32 = (g < M)     ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g) * K)     : nullptr;
    const uint32_t* x_r1_u32 = (g + 8 < M) ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g + 8) * K) : nullptr;
    const int global_warp  = b * 8 + warp_id;
    const int stride_warps = num_ctas * 8;

    for (int s = global_warp; s < ns1; s += stride_warps) {
        const int v = surv1_ids[s];
        const uint32_t mask1 = static_cast<uint32_t>(surv1_masks[s]);
        const uint32_t* lo4_u32 = reinterpret_cast<const uint32_t*>(
            lo4_plane + static_cast<size_t>(v) * (K >> 1));

        const bool need_r0 = (x_r0_u32 != nullptr) && ((mask1 & (1u << g)) != 0u);
        const bool need_r1 = (x_r1_u32 != nullptr) && ((mask1 & (1u << (g + 8))) != 0u);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int k64 = 0; k64 < k64_total; ++k64) {
            // Coalesced 32-byte L2 sector load across lanes 0..7 (= 64 4-bit weights!)
            const uint32_t w4 = (lane < 8) ? __ldg(lo4_u32 + k64 * 8 + lane) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k16 = k64 * 4 + sub;
                const int off0 = k16 * 8 + t;
                const int off1 = off0 + 4;
                const uint32_t a0 = need_r0 ? __ldg(x_r0_u32 + off0) : 0u;
                const uint32_t a2 = need_r0 ? __ldg(x_r0_u32 + off1) : 0u;
                const uint32_t a1 = need_r1 ? __ldg(x_r1_u32 + off0) : 0u;
                const uint32_t a3 = need_r1 ? __ldg(x_r1_u32 + off1) : 0u;
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w4, sub * 2);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w4, sub * 2 + 1);
                const uint32_t b0 = (g == 0)
                    ? ds41::runtime::dspark_int8::u4x2_byte_to_bf16x2(w_lo >> (t * 8)) : 0u;
                const uint32_t b1 = (g == 0)
                    ? ds41::runtime::dspark_int8::u4x2_byte_to_bf16x2(w_hi >> (t * 8)) : 0u;
                ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }

        uint32_t my_bits = 0u;
        if (t == 0) {
            const float sc  = __ldg(row_scale + v);
            const float bd2 = compute_row_bound_stage2_f32(__ldg(row_bound_i8 + v), __ldg(row_bound_hi4 + v));
            auto check_row = [&](int r, float dot_lo4) -> bool {
                const float dot_hi4 = dot_hi4_all[static_cast<size_t>(r) * V_local + v];
                const float yf2 = (8.0f * dot_hi4 + dot_lo4) * sc;
                const bool gr = (sm_greedy[r] != 0u);
                float glb = 0.0f, gub = 0.0f;
                if (!gr && isfinite(yf2)) {
                    const uint64_t b52 = philox_bits52(
                        sm_seed[r], sm_pos[r], static_cast<uint32_t>(vocab_offset + v));
                    gumbel_bounds_from_bits52(b52, glb, gub);
                }
                float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
                certified_score_bounds_f32(
                    yf2, bd2, sm_xn[r], gr, sm_inv_t_rd[r], sm_inv_t_ru[r], glb, gub, lb_f, ub_f, mid_f);
                return (ub_f >= sm_thr[r]);
            };
            if (need_r0 && check_row(g,     d0)) my_bits |= (1u << g);
            if (need_r1 && check_row(g + 8, d2)) my_bits |= (1u << (g + 8));
        }

        // OR `my_bits` across all 32 lanes of the warp
        const uint32_t mask2 = __reduce_or_sync(0xFFFFFFFFu, my_bits);
        if (lane == 0 && mask2 != 0u) {
            const int idx = atomicAdd(n_surv2_ptr, 1);
            if (idx < surv_cap) {
                surv2_ids[idx]   = v;
                surv2_masks[idx] = static_cast<int32_t>(mask2);
            }
        }
    }
}

// ============================================================================
// Split-Nibble Full-INT8 Reconstructor for `M > 16` / DSpark (`w = 8*(2*hi4-15)+(lo4-8)`)
//   Ensures `M > 16` Certified Head also works seamlessly when `split_nibble=true`!
// ============================================================================
__global__ void p17c_cert_split_reconstruct_row_int8_kernel(
    const uint8_t* __restrict__ hi4_plane, // [V_local, K/2]
    const uint8_t* __restrict__ lo4_plane, // [V_local, K/2]
    int8_t* __restrict__ out_w_int8,       // [V_local, K]
    int V_local, int K
) {
    const size_t total_pairs = static_cast<size_t>(V_local) * static_cast<size_t>(K >> 1);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    const uint8_t hb = hi4_plane[idx];
    const uint8_t lb = lo4_plane[idx];
    out_w_int8[2 * idx]     = split_nibble_decode_i8(hb & 0x0Fu, lb & 0x0Fu);
    out_w_int8[2 * idx + 1] = split_nibble_decode_i8(hb >> 4,    lb >> 4);
}

// Reconstruct `Y[M, V_local] = X @ W_int8^T * row_scale` directly from `[hi4 | lo4]` planes
// for `M > 16` when `split_nibble == true` (zero extra RAM!).
__global__ __launch_bounds__(256, 2)
void p17c_cert_split_wide_yhat_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint8_t* __restrict__ hi4_plane,     // [V_local, K/2]
    const uint8_t* __restrict__ lo4_plane,     // [V_local, K/2]
    const float* __restrict__ row_scale,       // [V_local]
    float* __restrict__ Y,                     // [M, V_local]
    int M, int V_local, int K
) {
    constexpr int M_TILE = 16;
    constexpr int N_TILE = 64;
    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || n_cta >= V_local) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wn      = warp_id * 8;

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int w_r  = tid >> 2; // 0..63
    const int w_c4 = tid & 3;  // 0..3
    const int gn   = n_cta + w_r;
    const uint4* wh_row = (gn < V_local)
        ? reinterpret_cast<const uint4*>(hi4_plane + static_cast<size_t>(gn) * (K >> 1)) : nullptr;
    const uint4* wl_row = (gn < V_local)
        ? reinterpret_cast<const uint4*>(lo4_plane + static_cast<size_t>(gn) * (K >> 1)) : nullptr;
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_outer = K >> 7;
    const int n8_row  = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);

    auto run_mma_k64 = [&](int st) {
        const int a_lane_r = lane & 15;
        const int a_lane_c = lane >> 4;
        const int b_lane_r = lane & 7;
        const int b_lane_c = (lane >> 3) & 1;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const int ac = ks * 2 + a_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x4(a0, a1, a2, a3, &smA[st][a_lane_r][ac ^ (a_lane_r & 7)]);
            const int col = wn + b_lane_r;
            const int bc  = ks * 2 + b_lane_c;
            ds41::runtime::dspark_int8::ldmatrix_x2(b0, b1, &smB[st][col][bc ^ (col & 7)]);
            ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    };

    auto load_smA_k64 = [&](int st, int k64_step) {
        if (tid < M_TILE * 8) {
            const int r = tid >> 3;
            const int c = tid & 7;
            const int gm = m_cta + r;
            const uint4 xv = (gm < M)
                ? __ldg(x_u4 + static_cast<size_t>(gm) * n8_row + k64_step * 8 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smA[st][r][c ^ (r & 7)] = xv;
        }
    };

    auto combine_u32_to_bf16_u4 = [](uint32_t wh, uint32_t wl) -> uint4 {
        auto pair_to_bf16 = [](uint32_t hb, uint32_t lb) -> uint32_t {
            const uint32_t b0 = (((hb & 0x0Fu) << 4) | (lb & 0x0Fu)) ^ 0x80u;
            const uint32_t b1 = ((hb & 0xF0u) | ((lb >> 4) & 0x0Fu)) ^ 0x80u;
            return ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2(b0 | (b1 << 8));
        };
        uint4 o;
        o.x = pair_to_bf16(wh,       wl);
        o.y = pair_to_bf16(wh >> 8,  wl >> 8);
        o.z = pair_to_bf16(wh >> 16, wl >> 16);
        o.w = pair_to_bf16(wh >> 24, wl >> 24);
        return o;
    };

    auto unpack_smB_half = [&](int st, uint4 wh, uint4 wl, bool hi_half) {
        if (hi_half ? (w_c4 >= 2) : (w_c4 < 2)) {
            const int c2 = hi_half ? (w_c4 - 2) : w_c4;
            const int base = c2 * 4;
            smB[st][w_r][(base + 0) ^ (w_r & 7)] = combine_u32_to_bf16_u4(wh.x, wl.x);
            smB[st][w_r][(base + 1) ^ (w_r & 7)] = combine_u32_to_bf16_u4(wh.y, wl.y);
            smB[st][w_r][(base + 2) ^ (w_r & 7)] = combine_u32_to_bf16_u4(wh.z, wl.z);
            smB[st][w_r][(base + 3) ^ (w_r & 7)] = combine_u32_to_bf16_u4(wh.w, wl.w);
        }
    };

    uint4 wh_cur = (n_outer > 0 && wh_row) ? ds41::runtime::dspark_int8::ld_u4_evict(wh_row + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wl_cur = (n_outer > 0 && wl_row) ? ds41::runtime::dspark_int8::ld_u4_evict(wl_row + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, wh_cur, wl_cur, false);
        __syncthreads();
    }
    for (int os = 0; os < n_outer; ++os) {
        uint4 wh_nxt = (os + 1 < n_outer && wh_row) ? ds41::runtime::dspark_int8::ld_u4_evict(wh_row + (os + 1) * 4 + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wl_nxt = (os + 1 < n_outer && wl_row) ? ds41::runtime::dspark_int8::ld_u4_evict(wl_row + (os + 1) * 4 + w_c4, ef) : make_uint4(0u, 0u, 0u, 0u);
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, wh_cur, wl_cur, true);
        run_mma_k64(0);
        __syncthreads();

        if (os + 1 < n_outer) {
            load_smA_k64(0, (os + 1) * 2);
            unpack_smB_half(0, wh_nxt, wl_nxt, false);
        }
        run_mma_k64(1);
        __syncthreads();

        wh_cur = wh_nxt;
        wl_cur = wl_nxt;
    }

    const int c0 = n_cta + wn + t * 2;
    const float sc0 = (c0 < V_local) ? __ldg(row_scale + c0) : 0.0f;
    const float sc1 = (c0 + 1 < V_local) ? __ldg(row_scale + c0 + 1) : 0.0f;
    const int gr0 = m_cta + g;
    const int gr1 = gr0 + 8;
    if (gr0 < M) {
        if (c0 < V_local)     Y[static_cast<size_t>(gr0) * V_local + c0]     = d0 * sc0;
        if (c0 + 1 < V_local) Y[static_cast<size_t>(gr0) * V_local + c0 + 1] = d1 * sc1;
    }
    if (gr1 < M) {
        if (c0 < V_local)     Y[static_cast<size_t>(gr1) * V_local + c0]     = d2 * sc0;
        if (c0 + 1 < V_local) Y[static_cast<size_t>(gr1) * V_local + c0 + 1] = d3 * sc1;
    }
}

// ============================================================================
// Pass 17C: MLP=4 Coalesced 512B/step Exact Sequential-K BF16 MMA Row Dot
//   - 32 lanes load 512B (= 256 BF16 = 16 k16 steps) per burst with MLP=4 (2 KB
//     in flight!) into a 512B/warp smem staging buffer, then run exact sequential
//     `k16 = 0 .. K/16 - 1` `mma.sync.aligned.m16n8k16` -> 100% 0-ULP bit-exact!
//   - Cuts single-wave cold-W rescore latency on GB10 from 0.147 ms -> 0.063 ms!
// ============================================================================
__device__ __forceinline__ void p17c_mma_bf16_exact_row_mlp4(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_row,
    uint4* sm_w_warp, // [32] uint4 = 512B per warp
    int M, int K, uint32_t mask,
    float& out_d0, float& out_d2
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const bool need_r0 = (g < M) && ((mask & (1u << g)) != 0u);
    const bool need_r1 = (g + 8 < M) && ((mask & (1u << (g + 8))) != 0u);
    const uint32_t* x_r0 = need_r0 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g) * K) : nullptr;
    const uint32_t* x_r1 = need_r1 ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g + 8) * K) : nullptr;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const uint32_t* sm_u32 = reinterpret_cast<const uint32_t*>(sm_w_warp);
    const uint64_t ef = ds41::runtime::dspark_int8::evict_first_pol();

    const int n_steps = K >> 8; // K / 256 (20 steps for K = 5120)
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    uint4 pf0 = (0 < n_steps) ? ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + 0 * 32 + lane, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pf1 = (1 < n_steps) ? ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + 1 * 32 + lane, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pf2 = (2 < n_steps) ? ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + 2 * 32 + lane, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pf3 = (3 < n_steps) ? ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + 3 * 32 + lane, ef) : make_uint4(0u, 0u, 0u, 0u);

    for (int s = 0; s < n_steps; ++s) {
        sm_w_warp[lane] = pf0;
        __syncwarp();
        uint4 pf_new = (s + 4 < n_steps)
            ? ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + (s + 4) * 32 + lane, ef)
            : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int sub = 0; sub < 16; ++sub) {
            const int k16  = s * 16 + sub;
            const int off0 = k16 * 8 + t;
            const int off1 = off0 + 4;
            const uint32_t a0 = need_r0 ? __ldg(x_r0 + off0) : 0u;
            const uint32_t a2 = need_r0 ? __ldg(x_r0 + off1) : 0u;
            const uint32_t a1 = need_r1 ? __ldg(x_r1 + off0) : 0u;
            const uint32_t a3 = need_r1 ? __ldg(x_r1 + off1) : 0u;
            const uint32_t b0 = (g == 0) ? sm_u32[sub * 8 + t]     : 0u;
            const uint32_t b1 = (g == 0) ? sm_u32[sub * 8 + 4 + t] : 0u;
            ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
        pf0 = pf1; pf1 = pf2; pf2 = pf3; pf3 = pf_new;
    }

    // Remainder if K % 256 != 0
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);
    const int k16_total = K >> 4;
    for (int k16 = n_steps * 16; k16 < k16_total; ++k16) {
        const int off0 = k16 * 8 + t;
        const int off1 = off0 + 4;
        const uint32_t a0 = need_r0 ? __ldg(x_r0 + off0) : 0u;
        const uint32_t a2 = need_r0 ? __ldg(x_r0 + off1) : 0u;
        const uint32_t a1 = need_r1 ? __ldg(x_r1 + off0) : 0u;
        const uint32_t a3 = need_r1 ? __ldg(x_r1 + off1) : 0u;
        const uint32_t b0 = (g == 0) ? __ldg(w_u32 + off0) : 0u;
        const uint32_t b1 = (g == 0) ? __ldg(w_u32 + off1) : 0u;
        ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }

    out_d0 = d0;
    out_d2 = d2;
}

// ============================================================================
// Pass 27C: Decoupled Low-M Split-Nibble `hi4` Screening Plane (`82.7 MB/rank`)
//   - Keeps flat `w_int8` (`165.5 MB/rank`) 100% intact for Pass 25A Fused M32
//     (`M=17..32`), wide `M>32`, and DSpark INT8/SVD/Res16 heads!
//   - Adds ONLY `hi4_plane` (`V_local * K/2` = 82.7 MB) + `row_bound_hi4` (`129 KB`)
//     for low-M (`M <= max_m`) target Certified LM Head screening (0-ULP exact!).
// ============================================================================
__global__ void p17c_cert_build_decoupled_hi4_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, K]
    const float* __restrict__ row_scale,         // [V_local] (from flat w_int8)
    uint8_t* __restrict__ hi4_plane_out,         // [V_local, K/2]
    float* __restrict__ row_bound_hi4_out,       // [V_local]
    int V_local, int K
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V_local) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const __nv_bfloat16* row = head_bf16 + static_cast<size_t>(v) * K;
    const float sc = row_scale[v];
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const int K2 = K >> 1;
    uint8_t* dst_hi4 = hi4_plane_out + static_cast<size_t>(v) * K2;

    double local_wn2 = 0.0;
    double local_res_hi4_2 = 0.0;
    for (int p = tid; p < K2; p += 256) {
        const float v0 = __bfloat162float(row[2 * p]);
        const float v1 = __bfloat162float(row[2 * p + 1]);
        local_wn2 += static_cast<double>(v0) * static_cast<double>(v0) +
                     static_cast<double>(v1) * static_cast<double>(v1);
        const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * inv_sc)));
        const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * inv_sc)));
        uint8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        split_nibble_encode_i8(static_cast<int8_t>(q0), h0, l0);
        split_nibble_encode_i8(static_cast<int8_t>(q1), h1, l1);
        dst_hi4[p] = static_cast<uint8_t>(h0 | (h1 << 4));

        const double d_hi4_0 = static_cast<double>(v0) -
                               static_cast<double>(static_cast<float>(8 * split_nibble_hi4_val(h0)) * sc);
        const double d_hi4_1 = static_cast<double>(v1) -
                               static_cast<double>(static_cast<float>(8 * split_nibble_hi4_val(h1)) * sc);
        local_res_hi4_2 += d_hi4_0 * d_hi4_0 + d_hi4_1 * d_hi4_1;
    }

    __shared__ double sm_sum0[256];
    __shared__ double sm_sum1[256];
    sm_sum0[tid] = local_wn2;
    sm_sum1[tid] = local_res_hi4_2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_sum0[tid] += sm_sum0[tid + st];
            sm_sum1[tid] += sm_sum1[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double w_norm  = sqrt(sm_sum0[0]);
        const double bnd_hi4 = sqrt(sm_sum1[0]) * 1.001 + 6.5e-4 * w_norm + 1e-35;
        row_bound_hi4_out[v] = nextafterf(static_cast<float>(bnd_hi4), CUDART_INF_F);
    }
}

__global__ void p17c_cert_build_decoupled_hi4_from_int8_kernel(
    const int8_t* __restrict__ w_int8,     // [V_local, K]
    const float* __restrict__ row_scale,   // [V_local]
    const float* __restrict__ row_bound,   // [V_local]
    uint8_t* __restrict__ hi4_plane_out,   // [V_local, K/2]
    float* __restrict__ row_bound_hi4_out, // [V_local]
    int V_local, int K
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= V_local) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int8_t* src = w_int8 + static_cast<size_t>(v) * K;
    const int K2 = K >> 1;
    uint8_t* dst_hi4 = hi4_plane_out + static_cast<size_t>(v) * K2;

    double lo2 = 0.0;
    double hi2 = 0.0;
    for (int p = tid; p < K2; p += 256) {
        uint8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        split_nibble_encode_i8(src[2 * p],     h0, l0);
        split_nibble_encode_i8(src[2 * p + 1], h1, l1);
        dst_hi4[p] = static_cast<uint8_t>(h0 | (h1 << 4));
        const double lv0 = static_cast<double>(split_nibble_lo4_val(l0));
        const double lv1 = static_cast<double>(split_nibble_lo4_val(l1));
        const double hv0 = static_cast<double>(split_nibble_hi4_val(h0));
        const double hv1 = static_cast<double>(split_nibble_hi4_val(h1));
        lo2 += lv0 * lv0 + lv1 * lv1;
        hi2 += hv0 * hv0 + hv1 * hv1;
    }

    __shared__ double sm_lo[256];
    __shared__ double sm_hi[256];
    sm_lo[tid] = lo2;
    sm_hi[tid] = hi2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_lo[tid] += sm_lo[tid + st];
            sm_hi[tid] += sm_hi[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_bound_hi4_out[v] = compute_row_bound_hi4_from_int8(
            row_bound[v], row_scale[v], sqrt(sm_lo[0]), sqrt(sm_hi[0]));
    }
}

// Optional Stage-2 flat-INT8 refinement kernel for decoupled `hi4` survivors
// (`5 KB/row` = 2x cheaper than BF16, 1 warp/row, certified `row_bound_i8`!)
__global__ void p17c_cert_flat_i8_refine_m16_kernel(
    const __nv_bfloat16* __restrict__ X,           // [M, K]
    const int8_t* __restrict__ w_int8,             // [V_local, K]
    const float* __restrict__ row_scale,           // [V_local]
    const float* __restrict__ row_bound_i8,        // [V_local]
    const float* __restrict__ x_norms,             // [M]
    const uint64_t* __restrict__ seeds,            // [M]
    const uint64_t* __restrict__ seq_pos,          // [M]
    const float* __restrict__ temps,               // [M]
    const unsigned long long* __restrict__ best_lb,// [M]
    const int32_t* __restrict__ surv1_ids,         // [surv_cap]
    const int32_t* __restrict__ surv1_masks,       // [surv_cap]
    const int32_t* __restrict__ n_surv1_ptr,       // [1]
    int32_t* __restrict__ surv2_ids,               // [surv_cap]
    int32_t* __restrict__ surv2_masks,             // [surv_cap]
    int32_t* __restrict__ n_surv2_ptr,             // [1]
    int M, int V_local, int K, int vocab_offset, int surv_cap, int num_ctas
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_ctas) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int ns1 = n_surv1_ptr[0];
    if (ns1 <= 0 || ns1 > surv_cap) {
        if (b == 0 && tid == 0) {
            n_surv2_ptr[0] = surv_cap + 1;
        }
        return;
    }

    __shared__ float    sm_xn[16];
    __shared__ float    sm_thr[16];
    __shared__ float    sm_inv_t_rd[16];
    __shared__ float    sm_inv_t_ru[16];
    __shared__ uint64_t sm_seed[16];
    __shared__ uint64_t sm_pos[16];
    __shared__ uint8_t  sm_greedy[16];

    if (tid < M) {
        sm_xn[tid]  = __ldg(x_norms + tid);
        sm_thr[tid] = __double2float_rd(p17c_ordered_u64_to_f64(best_lb[tid]));
        const float temp = temps ? __ldg(temps + tid) : 0.0f;
        const bool gr = (!isfinite(temp) || temp <= 0.0f);
        sm_greedy[tid] = gr ? 1u : 0u;
        const double inv_t = gr ? 1.0 : (1.0 / static_cast<double>(temp));
        sm_inv_t_rd[tid] = gr ? 1.0f : fmaxf(0.0f, __double2float_rd(inv_t));
        sm_inv_t_ru[tid] = gr ? 1.0f : __double2float_ru(inv_t);
        sm_seed[tid] = seeds ? __ldg(seeds + tid) : 0ULL;
        sm_pos[tid]  = seq_pos ? __ldg(seq_pos + tid) : 0ULL;
    }
    __syncthreads();

    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int k64_total = K >> 6;
    const uint32_t* x_r0_u32 = (g < M)     ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g) * K)     : nullptr;
    const uint32_t* x_r1_u32 = (g + 8 < M) ? reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(g + 8) * K) : nullptr;
    const int global_warp  = b * 8 + warp_id;
    const int stride_warps = num_ctas * 8;

    for (int s = global_warp; s < ns1; s += stride_warps) {
        const int v = surv1_ids[s];
        const uint32_t mask1 = static_cast<uint32_t>(surv1_masks[s]);
        const uint32_t* wi8_u32 = reinterpret_cast<const uint32_t*>(
            w_int8 + static_cast<size_t>(v) * K);

        const bool need_r0 = (x_r0_u32 != nullptr) && ((mask1 & (1u << g)) != 0u);
        const bool need_r1 = (x_r1_u32 != nullptr) && ((mask1 & (1u << (g + 8))) != 0u);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int k64 = 0; k64 < k64_total; ++k64) {
            // Coalesced 64-byte load across lanes 0..15 (= 64 INT8 weights!)
            const uint32_t w4 = (lane < 16) ? __ldg(wi8_u32 + k64 * 16 + lane) : 0u;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k16  = k64 * 4 + sub;
                const int off0 = k16 * 8 + t;
                const int off1 = off0 + 4;
                const uint32_t a0 = need_r0 ? __ldg(x_r0_u32 + off0) : 0u;
                const uint32_t a2 = need_r0 ? __ldg(x_r0_u32 + off1) : 0u;
                const uint32_t a1 = need_r1 ? __ldg(x_r1_u32 + off0) : 0u;
                const uint32_t a3 = need_r1 ? __ldg(x_r1_u32 + off1) : 0u;
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w4, sub * 4 + (t >> 1));
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w4, sub * 4 + 2 + (t >> 1));
                const uint32_t sh   = (t & 1) ? 16u : 0u;
                const uint32_t b0   = (g == 0)
                    ? ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2((w_lo >> sh) & 0xFFFFu) : 0u;
                const uint32_t b1   = (g == 0)
                    ? ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2((w_hi >> sh) & 0xFFFFu) : 0u;
                ds41::runtime::dspark_int8::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }

        uint32_t my_bits = 0u;
        if (t == 0) {
            const float sc  = __ldg(row_scale + v);
            const float bd  = __ldg(row_bound_i8 + v);
            auto check_row = [&](int r, float dot_i8) -> bool {
                const float yf = dot_i8 * sc;
                const bool gr = (sm_greedy[r] != 0u);
                float glb = 0.0f, gub = 0.0f;
                if (!gr && isfinite(yf)) {
                    const uint64_t b52 = philox_bits52(
                        sm_seed[r], sm_pos[r], static_cast<uint32_t>(vocab_offset + v));
                    gumbel_bounds_from_bits52(b52, glb, gub);
                }
                float lb_f = -3.4e38f, ub_f = CUDART_INF_F, mid_f = -3.4e38f;
                certified_score_bounds_f32(
                    yf, bd, sm_xn[r], gr, sm_inv_t_rd[r], sm_inv_t_ru[r], glb, gub, lb_f, ub_f, mid_f);
                return (ub_f >= sm_thr[r]);
            };
            if (need_r0 && check_row(g,     d0)) my_bits |= (1u << g);
            if (need_r1 && check_row(g + 8, d2)) my_bits |= (1u << (g + 8));
        }

        const uint32_t mask2 = __reduce_or_sync(0xFFFFFFFFu, my_bits);
        if (lane == 0 && mask2 != 0u) {
            const int idx = atomicAdd(n_surv2_ptr, 1);
            if (idx < surv_cap) {
                surv2_ids[idx]   = v;
                surv2_masks[idx] = static_cast<int32_t>(mask2);
            }
        }
    }
}

struct DecoupledHi4Plane {
    const uint8_t* hi4_plane     = nullptr; // [V_local, K/2]
    const float*   row_bound_hi4 = nullptr; // [V_local]
    int            vocab_local   = 0;
    int            hidden_size   = 0;

    bool valid_for(int v_local, int k_dim) const noexcept {
        return hi4_plane != nullptr && row_bound_hi4 != nullptr &&
               vocab_local == v_local && hidden_size == k_dim;
    }
};

inline std::mutex& decoupled_hi4_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const int8_t*, DecoupledHi4Plane>& decoupled_hi4_map() {
    static std::unordered_map<const int8_t*, DecoupledHi4Plane> reg;
    return reg;
}

inline void register_decoupled_hi4_plane(const int8_t* w_int8_key, const DecoupledHi4Plane& entry) {
    if (!w_int8_key || !entry.hi4_plane || !entry.row_bound_hi4) return;
    std::lock_guard<std::mutex> lk(decoupled_hi4_mutex());
    decoupled_hi4_map()[w_int8_key] = entry;
}

inline bool lookup_decoupled_hi4_plane(const int8_t* w_int8_key, int v_local, int k_dim, DecoupledHi4Plane& out) {
    if (!w_int8_key) return false;
    std::lock_guard<std::mutex> lk(decoupled_hi4_mutex());
    auto& m = decoupled_hi4_map();
    auto it = m.find(w_int8_key);
    if (it == m.end() || !it->second.valid_for(v_local, k_dim)) return false;
    out = it->second;
    return true;
}

inline void unregister_decoupled_hi4_plane(const int8_t* w_int8_key) {
    if (!w_int8_key) return;
    std::lock_guard<std::mutex> lk(decoupled_hi4_mutex());
    decoupled_hi4_map().erase(w_int8_key);
}

} // namespace ds41::cert_p17c::cuda
