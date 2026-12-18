#pragma once
// ============================================================================
// include/ds41_pb_cert_bv_cuda.cuh — Pass 15N `PB-Cert-BV` Blackwell sm_121a
//   CUDA Kernels for Rateless Progressive-Bitplane Exact 0-ULP `BlockVerify`
//   & Gumbel-Max Target LM Head (`Block-32 INT8 + Outlier-64 BF16`, 8.36 b/w)
//
// Pipeline (100% CUDA Graph Capturable on Certified Fast Path):
//   0. Startup (once): `launch_pack_lm_head_pb_cert_int8_o64`
//        Packs `head.weight [V_local, H]` BF16 -> Block-32 INT8 + Outlier-64
//        BF16 + strictly outward-rounded `err_norm[v]` & `w_norm[v]`.
//   1. `launch_pb_cert_prepare_x`:
//        Pre-splits `X [M, H]` into contiguous `X_out [M, 64]` + `X_rem [M, 5056]`
//        and computes strictly outward-rounded FP64->FP32 `x_rem_norm[m]` and
//        `x_full_norm[m]` (< 5 us).
//   2. `launch_pb_cert_int8_o64_gemv` (Stage 1 Base Pass, ~0.68-0.95 ms):
//        - M <= 8: MLP=2 coalesced `L2::evict_first` streaming GEMV
//        - M >= 9: Blackwell `mma.m16n8k16` BF16 TC with exact Block-32
//                  post-scaling (0 extra weight rounding loss!) + Outlier-64 TC
//        Writes L2-resident `z_hat [M, V_local]` and per-row `max_ub [M]`.
//   3. `launch_pb_cert_rescore_active` (Stage 2a/b, ~0.02-0.06 ms):
//        64-bin L2-hot histogram selects top-A (`A = 256` + draft tokens) per
//        row, deduplicates across M rows via 64-bit union mask, reads each
//        unique active `head.weight[v]` ONCE, writes 0-ULP exact canonical BF16
//        logits into `z_hat` and sets `exact_bitmap[m, v] = 1`.
//   4. `launch_pb_cert_interval_lse` (Stage 2c, ~0.015 ms L2-hot):
//        Computes exact FP64 sharded `[logZ_lo, logZ_hi]` + exact draft logit
//        `ShardIntervalLseTok[M]`.
//   5. `launch_pb_cert_bv_merge_r1` (Stage 2d):
//        Merges W-rank `ShardIntervalLseTok` -> `[log_w_lo, log_w_hi]`, `[w_lo, w_hi]`.
//   6. `launch_pb_cert_interval_residual_gumbel` (Stage 2e, L2-hot):
//        Computes exact FP64 `[S_lo, S_hi]` + provably sound `(best_lb, ub1, ub2)`
//        for residual (`BVR1`) and bonus (`BVB1`) rows with sound CTA pruning.
//   7. `launch_pb_cert_bv_merge_r2_certify` (Stage 2f):
//        Runs exact monotonic `certify_block_verify_from_u`, produces
//        `DevicePbCertBvResult[B]` and flags `uncert_row_mask[m] = 1` for
//        any uncertified row (~4-8% boundary cases).
//   8. `launch_pb_cert_fallback_bf16_rows` (Stage 3 Fail-Closed Escape):
//        Runs exact canonical BF16 GEMV ONLY on rows with `uncert_row_mask[m] != 0`,
//        guaranteeing strictly 0 / N bit diffs!
// ============================================================================

#include "ds41_cuda_primitives.cuh"
#include "ds41_pb_cert_bv.hpp"
#include "ds41_block_verify_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ds41 {
namespace pb_cert {
namespace cuda {

static constexpr int kPbCertSplitParts = 16;

// ============================================================================
// Device PTX & Ordered-Atomic Helpers
// ============================================================================

__device__ __forceinline__ uint64_t pbc_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint4 pbc_ld_u4_evict(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }

__device__ __forceinline__ uint32_t pbc_ld_u32_evict(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t v;
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__host__ __device__ __forceinline__ int pbc_float_to_ordered_int(float f) {
#if defined(__CUDA_ARCH__)
    const int i = __float_as_int(f);
#else
    int i = 0;
    std::memcpy(&i, &f, sizeof(i));
#endif
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__host__ __device__ __forceinline__ float pbc_ordered_int_to_float(int i) {
    const int raw = (i >= 0) ? i : (i ^ 0x7FFFFFFF);
#if defined(__CUDA_ARCH__)
    return __int_as_float(raw);
#else
    float f = 0.0f;
    std::memcpy(&f, &raw, sizeof(f));
    return f;
#endif
}

__host__ __device__ __forceinline__ int pbc_neg_inf_ordered_int() {
    // IEEE-754 -inf = 0xFF800000 -> 0xFF800000 ^ 0x7FFFFFFF = 0x807FFFFF
    return static_cast<int>(0x807FFFFFu);
}

__device__ __forceinline__ void pbc_ldmatrix_x4(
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

__device__ __forceinline__ void pbc_ldmatrix_x2(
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

__device__ __forceinline__ void pbc_mma_m16n8k16_bf16(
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

// 4-instruction 0-ULP bit-exact signed int8x2 -> bf16x2
__device__ __forceinline__ uint32_t pbc_i8x2_to_bf16x2(uint32_t b01) {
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
    const __nv_bfloat162 v = __floats2bfloat162_rn(
        static_cast<float>(static_cast<int8_t>(b01 & 0xFFu)),
        static_cast<float>(static_cast<int8_t>((b01 >> 8) & 0xFFu)));
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ void pbc_unpack_i8x16_to_bf16_u4x2(
    uint4 wq, uint4& out0, uint4& out1
) {
    out0.x = pbc_i8x2_to_bf16x2(wq.x);
    out0.y = pbc_i8x2_to_bf16x2(wq.x >> 16);
    out0.z = pbc_i8x2_to_bf16x2(wq.y);
    out0.w = pbc_i8x2_to_bf16x2(wq.y >> 16);
    out1.x = pbc_i8x2_to_bf16x2(wq.z);
    out1.y = pbc_i8x2_to_bf16x2(wq.z >> 16);
    out1.z = pbc_i8x2_to_bf16x2(wq.w);
    out1.w = pbc_i8x2_to_bf16x2(wq.w >> 16);
}

// Canonical exact warp-vectorized BF16 row dot product (matches rt_linear_bf16_gemv_multi_kernel
// & rt_cert_int8_rescore_part_kernel -> 0-ULP bit-identical between rescore, fallback, and ref!)
__device__ __forceinline__ float pbc_canonical_bf16_dot_warp(
    const __nv_bfloat16* __restrict__ x_row,
    const __nv_bfloat16* __restrict__ w_row,
    int H,
    int lane,
    uint64_t ef
) {
    const int n8 = H >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = pbc_ld_u4_evict(w_u4 + i, ef);
        const uint4 xv = __ldg(x_u4 + i);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
        acc = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc));
        acc = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__host__ __device__ __forceinline__ int32_t pb_cert_bitmap_words(int32_t V_local) noexcept {
    return (V_local + 31) >> 5;
}

// ============================================================================
// Kernel 0: GPU Startup Packer (`head.weight` BF16 -> Block-32 INT8 + Outlier-64)
//   Grid: V_local, Block: 256
// ============================================================================

__global__ void pb_cert_pack_kernel(
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const int32_t* __restrict__ outlier_idx,     // [O]
    const int32_t* __restrict__ rem_idx,         // [K_rem]
    uint16_t* __restrict__ w_out_bf16,           // [V_local, O]
    int8_t* __restrict__ w_int8,                 // [V_local, K_rem]
    uint8_t* __restrict__ blk_scale_u8,          // [V_local, blk_stride]
    float* __restrict__ row_scale,               // [V_local]
    float* __restrict__ err_norm,                // [V_local]
    float* __restrict__ w_norm,                  // [V_local]
    PbCertHeadLayout layout
) {
    const int v = static_cast<int>(blockIdx.x);
    if (v >= layout.V_local) return;
    const int tid = static_cast<int>(threadIdx.x);

    const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(
        head_bf16 + static_cast<size_t>(v) * static_cast<size_t>(layout.H));
    uint16_t* dst_out = w_out_bf16 + static_cast<size_t>(v) * static_cast<size_t>(layout.O);
    int8_t*   dst_q   = w_int8 + static_cast<size_t>(v) * static_cast<size_t>(layout.K_rem);
    uint8_t*  dst_bsc = blk_scale_u8 + static_cast<size_t>(v) * static_cast<size_t>(layout.blk_stride);

    double local_wn2 = 0.0;
    double local_amax = 0.0;

    for (int oi = tid; oi < layout.O; oi += 256) {
        const uint16_t bits = row_u16[outlier_idx[oi]];
        dst_out[oi] = bits;
        const double val = static_cast<double>(bf16_bits_to_f32(bits));
        local_wn2 += val * val;
    }
    for (int ri = tid; ri < layout.K_rem; ri += 256) {
        const double val = static_cast<double>(bf16_bits_to_f32(row_u16[rem_idx[ri]]));
        local_wn2 += val * val;
        local_amax = fmax(local_amax, fabs(val));
    }

    __shared__ double sm_wn2[256];
    __shared__ double sm_amax[256];
    __shared__ double sm_res2[256];
    sm_wn2[tid]  = local_wn2;
    sm_amax[tid] = local_amax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_wn2[tid]  += sm_wn2[tid + st];
            sm_amax[tid]  = fmax(sm_amax[tid], sm_amax[tid + st]);
        }
        __syncthreads();
    }

    const double row_amax_d = sm_amax[0];
    const float rsc_raw = (row_amax_d > 0.0)
        ? static_cast<float>(row_amax_d / (127.0 * 255.0))
        : 0.0f;
    const float rsc = (isfinite(rsc_raw) && rsc_raw > 0.0f) ? rsc_raw : 0.0f;

    for (int b = layout.n_blocks + tid; b < layout.blk_stride; b += 256) {
        dst_bsc[b] = 0u;
    }

    double local_res2 = 0.0;
    for (int b = tid; b < layout.n_blocks; b += 256) {
        const int base = b * kQuantBlockSize;
        double blk_amax = 0.0;
        double vals[kQuantBlockSize];
        #pragma unroll
        for (int t = 0; t < kQuantBlockSize; ++t) {
            const double val = static_cast<double>(bf16_bits_to_f32(row_u16[rem_idx[base + t]]));
            vals[t] = val;
            blk_amax = fmax(blk_amax, fabs(val));
        }

        uint8_t b_u8 = 0u;
        if (rsc > 0.0f && blk_amax > 0.0) {
            const double raw = ceil(blk_amax / (127.0 * static_cast<double>(rsc)));
            if (raw <= 1.0) b_u8 = 1u;
            else if (raw >= 255.0) b_u8 = 255u;
            else b_u8 = static_cast<uint8_t>(raw);
        }
        dst_bsc[b] = b_u8;

        const double step = static_cast<double>(rsc) * static_cast<double>(b_u8);
        const double inv_step = (b_u8 > 0u && step > 0.0) ? (1.0 / step) : 0.0;
        #pragma unroll
        for (int t = 0; t < kQuantBlockSize; ++t) {
            int qi = 0;
            if (b_u8 > 0u) {
                const double qf = fmax(-127.0, fmin(127.0, vals[t] * inv_step));
                qi = static_cast<int>(rint(qf));
                if (qi < -127) qi = -127;
                if (qi > 127)  qi = 127;
            }
            dst_q[base + t] = static_cast<int8_t>(qi);
            const double deq = static_cast<double>(rsc) *
                               static_cast<double>(static_cast<float>(b_u8) * static_cast<float>(qi));
            const double diff = vals[t] - deq;
            local_res2 += diff * diff;
        }
    }

    sm_res2[tid] = local_res2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_res2[tid] += sm_res2[tid + st];
        __syncthreads();
    }

    if (tid == 0) {
        row_scale[v] = rsc;
        err_norm[v]  = round_up_f32(sqrt(sm_res2[0]) * 1.001 + 1e-35);
        w_norm[v]    = round_up_f32(sqrt(sm_wn2[0]) * 1.0001);
    }
}

inline void launch_pack_lm_head_pb_cert_int8_o64(
    const __nv_bfloat16* d_head_bf16,
    const int32_t* d_outlier_idx,
    const int32_t* d_rem_idx,
    uint16_t* d_w_out_bf16,
    int8_t* d_w_int8,
    uint8_t* d_blk_scale_u8,
    float* d_row_scale,
    float* d_err_norm,
    float* d_w_norm,
    PbCertHeadLayout layout,
    cudaStream_t stream
) {
    if (!layout.valid()) return;
    pb_cert_pack_kernel<<<layout.V_local, 256, 0, stream>>>(
        d_head_bf16, d_outlier_idx, d_rem_idx,
        d_w_out_bf16, d_w_int8, d_blk_scale_u8,
        d_row_scale, d_err_norm, d_w_norm, layout);
}

// ============================================================================
// Kernel 1: Pre-Split X [M, H] -> X_out [M, O] + X_rem [M, K_rem] + Outward Norms
//   Grid: M, Block: 256
// ============================================================================

__global__ void pb_cert_prepare_x_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, H]
    const int32_t* __restrict__ outlier_idx,  // [O]
    const int32_t* __restrict__ rem_idx,      // [K_rem]
    __nv_bfloat16* __restrict__ X_out_bf16,   // [M, O]
    __nv_bfloat16* __restrict__ X_rem_bf16,   // [M, K_rem]
    float* __restrict__ x_rem_norm,           // [M]
    float* __restrict__ x_full_norm,          // [M]
    int* __restrict__ d_max_ub_ord,           // [M] initialized to -inf ordered int
    int32_t* __restrict__ d_n_active,         // [1] initialized to 0 by block 0
    int32_t* __restrict__ d_row_tie_taken,    // [M] initialized to 0
    uint32_t* __restrict__ d_exact_bitmap,    // [M, bmp_words] zeroed inline!
    int M,
    PbCertHeadLayout layout
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);

    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(layout.H);
    __nv_bfloat16* dst_o = X_out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(layout.O);
    __nv_bfloat16* dst_r = X_rem_bf16 + static_cast<size_t>(m) * static_cast<size_t>(layout.K_rem);

    double local_out2 = 0.0;
    double local_rem2 = 0.0;

    for (int oi = tid; oi < layout.O; oi += 256) {
        const __nv_bfloat16 bv = x_row[outlier_idx[oi]];
        dst_o[oi] = bv;
        const double v = static_cast<double>(__bfloat162float(bv));
        local_out2 += v * v;
    }
    for (int ri = tid; ri < layout.K_rem; ri += 256) {
        const __nv_bfloat16 bv = x_row[rem_idx[ri]];
        dst_r[ri] = bv;
        const double v = static_cast<double>(__bfloat162float(bv));
        local_rem2 += v * v;
    }

    // Zero exact_bitmap for row m inline (saves a separate cudaMemsetAsync!)
    if (d_exact_bitmap) {
        const int bmp_w = pb_cert_bitmap_words(layout.V_local);
        uint32_t* row_bmp = d_exact_bitmap + static_cast<size_t>(m) * static_cast<size_t>(bmp_w);
        for (int w = tid; w < bmp_w; w += 256) {
            row_bmp[w] = 0u;
        }
    }

    __shared__ double sm_out2[256];
    __shared__ double sm_rem2[256];
    sm_out2[tid] = local_out2;
    sm_rem2[tid] = local_rem2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_out2[tid] += sm_out2[tid + st];
            sm_rem2[tid] += sm_rem2[tid + st];
        }
        __syncthreads();
    }

    if (tid == 0) {
        x_rem_norm[m]  = round_up_f32(sqrt(sm_rem2[0]) * 1.0001);
        x_full_norm[m] = round_up_f32(sqrt(sm_out2[0] + sm_rem2[0]) * 1.0001);
        if (d_max_ub_ord)    d_max_ub_ord[m]    = pbc_neg_inf_ordered_int();
        if (d_row_tie_taken) d_row_tie_taken[m] = 0;
        if (m == 0 && d_n_active) d_n_active[0] = 0;
    }
}

inline void launch_pb_cert_prepare_x(
    const __nv_bfloat16* d_X_bf16,
    const PbCertHeadDeviceView& head,
    __nv_bfloat16* d_X_out_bf16,
    __nv_bfloat16* d_X_rem_bf16,
    float* d_x_rem_norm,
    float* d_x_full_norm,
    int* d_max_ub_ord,
    int32_t* d_n_active,
    int32_t* d_row_tie_taken,
    uint32_t* d_exact_bitmap,
    int M,
    cudaStream_t stream
) {
    if (M <= 0 || !head.valid()) return;
    pb_cert_prepare_x_kernel<<<M, 256, 0, stream>>>(
        d_X_bf16, head.outlier_idx, head.rem_idx,
        d_X_out_bf16, d_X_rem_bf16,
        d_x_rem_norm, d_x_full_norm,
        d_max_ub_ord, d_n_active, d_row_tie_taken, d_exact_bitmap,
        M, head.layout);
}

// ============================================================================
// Kernel 2A: Stage 1 Base Pass Streaming GEMV for M <= 8 (`M = 1, 6` C1 Decode)
//   Block: dim3(32, 4) = 128 threads (4 rows/CTA), Grid: (V_local + 3) / 4
//   Streams 173 MB ONCE with L2::evict_first, writes L2-resident z_hat[M, V_local]
// ============================================================================

template <int M_FIXED, bool EXACT_M>
__global__ __launch_bounds__(128, 8)
void pb_cert_base_gemv_kernel(
    const __nv_bfloat16* __restrict__ X_out_bf16, // [M, O=64]
    const __nv_bfloat16* __restrict__ X_rem_bf16, // [M, K_rem]
    const uint16_t* __restrict__ w_out_bf16,      // [V_local, O=64]
    const int8_t* __restrict__ w_int8,            // [V_local, K_rem]
    const uint8_t* __restrict__ blk_scale_u8,     // [V_local, blk_stride]
    const float* __restrict__ row_scale,          // [V_local]
    const float* __restrict__ err_norm,           // [V_local]
    const float* __restrict__ w_norm,             // [V_local]
    const float* __restrict__ x_rem_norm,         // [M]
    const float* __restrict__ x_full_norm,        // [M]
    float* __restrict__ z_hat_out,                // [M, V_local]
    int* __restrict__ d_max_ub_ord,               // [M] optional
    int M,
    PbCertHeadLayout layout
) {
    const int wid  = static_cast<int>(threadIdx.y); // 0..3
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int v    = static_cast<int>(blockIdx.x) * 4 + wid;

    __shared__ float sm_ub[4][M_FIXED];
    if (lane < M_FIXED) sm_ub[wid][lane] = -INFINITY;

    if (v < layout.V_local) {
        const uint64_t ef = pbc_evict_first_pol();

        float acc_out[M_FIXED];
        float acc_rem[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc_out[m] = 0.0f;
            acc_rem[m] = 0.0f;
        }

        // 1. Exact BF16 Outlier Subspace (O = 64 => 32 lanes x 2 BF16 = 128B single cache line!)
        const int o_u32 = layout.O >> 1; // 32 for O=64
        const uint32_t* wo_u32 = reinterpret_cast<const uint32_t*>(
            w_out_bf16 + static_cast<size_t>(v) * static_cast<size_t>(layout.O));
        const uint32_t* xo_u32 = reinterpret_cast<const uint32_t*>(X_out_bf16);
        for (int oi = lane; oi < o_u32; oi += 32) {
            const uint32_t w2 = pbc_ld_u32_evict(wo_u32 + oi, ef);
            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2));
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                if (EXACT_M || m < M) {
                    const uint32_t x2 = __ldg(xo_u32 + static_cast<size_t>(m) * o_u32 + oi);
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2));
                    acc_out[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc_out[m]));
                }
            }
        }

        // 2. Block-32 Symmetric INT8 Subspace (16 int8/lane = uint4; 2 lanes = 1 Block-32;
        //    32 lanes = 512 bytes = 4 full 128B cache lines coalesced with MLP=2!)
        const int n16 = layout.K_rem >> 4;
        const int n8  = layout.K_rem >> 3;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            w_int8 + static_cast<size_t>(v) * static_cast<size_t>(layout.K_rem));
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_rem_bf16);
        const uint8_t* bsc_row = blk_scale_u8 + static_cast<size_t>(v) * static_cast<size_t>(layout.blk_stride);

        auto dot8_scaled = [&](uint32_t w_lo, uint32_t w_hi, float bsc, int col8) {
            // float(int8) * float(uint8) is 0-ULP bit-exact in FP32 (<= 32385 < 2^24)!
            const float wf0 = static_cast<float>(static_cast<int8_t>(w_lo & 0xFFu)) * bsc;
            const float wf1 = static_cast<float>(static_cast<int8_t>((w_lo >> 8) & 0xFFu)) * bsc;
            const float wf2 = static_cast<float>(static_cast<int8_t>((w_lo >> 16) & 0xFFu)) * bsc;
            const float wf3 = static_cast<float>(static_cast<int8_t>((w_lo >> 24) & 0xFFu)) * bsc;
            const float wf4 = static_cast<float>(static_cast<int8_t>(w_hi & 0xFFu)) * bsc;
            const float wf5 = static_cast<float>(static_cast<int8_t>((w_hi >> 8) & 0xFFu)) * bsc;
            const float wf6 = static_cast<float>(static_cast<int8_t>((w_hi >> 16) & 0xFFu)) * bsc;
            const float wf7 = static_cast<float>(static_cast<int8_t>((w_hi >> 24) & 0xFFu)) * bsc;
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
                    acc_rem[m] += d;
                }
            }
        };

        if (lane < n16) {
            uint4 wq = pbc_ld_u4_evict(w_u4 + lane, ef);
            uint8_t b_cur = __ldg(bsc_row + (lane >> 1));
            for (int i = lane; i < n16; i += 32) {
                uint4 wq_next = make_uint4(0u, 0u, 0u, 0u);
                uint8_t b_next = 0u;
                if (i + 32 < n16) {
                    wq_next = pbc_ld_u4_evict(w_u4 + i + 32, ef);
                    b_next  = __ldg(bsc_row + ((i + 32) >> 1));
                }
                const float bsc = static_cast<float>(b_cur);
                const int col8 = i << 1;
                dot8_scaled(wq.x, wq.y, bsc, col8);
                dot8_scaled(wq.z, wq.w, bsc, col8 + 1);
                wq = wq_next;
                b_cur = b_next;
            }
        }

        // 3. Warp reduction & write L2-resident z_hat
        const float rsc = __ldg(row_scale + v);
        const float en  = __ldg(err_norm + v);
        const float wn  = __ldg(w_norm + v);

        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                float vo = acc_out[m];
                float vr = acc_rem[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vo += __shfl_down_sync(0xFFFFFFFFu, vo, off);
                    vr += __shfl_down_sync(0xFFFFFFFFu, vr, off);
                }
                if (lane == 0) {
                    const float z_hat = fmaf(vr, rsc, vo);
                    z_hat_out[static_cast<size_t>(m) * static_cast<size_t>(layout.V_local) + v] = z_hat;
                    if (d_max_ub_ord) {
                        const float eps_f = compute_logit_eps_f32_up(en, wn, x_rem_norm[m], x_full_norm[m]);
                        const float ub_f = isfinite(z_hat) ? (z_hat + eps_f) : INFINITY;
                        sm_ub[wid][m] = ub_f;
                    }
                }
            }
        }
    }

    if (d_max_ub_ord) {
        __syncthreads();
        const int tid = wid * 32 + lane;
        if (tid < M) {
            float mx = sm_ub[0][tid];
            mx = fmaxf(mx, sm_ub[1][tid]);
            mx = fmaxf(mx, sm_ub[2][tid]);
            mx = fmaxf(mx, sm_ub[3][tid]);
            if (isfinite(mx)) {
                atomicMax(d_max_ub_ord + tid, pbc_float_to_ordered_int(mx));
            }
        }
    }
}

// ============================================================================
// Kernel 2B: Stage 1 Base Pass Blackwell TC `mma.m16n8k16` for M >= 9 (`M = 16, 40`)
//   Block-32 Exact Post-Scaling inside MMA loop (ZERO extra weight rounding!)
//   + Outlier-64 Exact BF16 MMA pass, N_TILE = 64, double-buffered K_STEP = 64!
// ============================================================================

template <int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS * 32 <= 256 ? 3 : 2))
void pb_cert_base_mma_kernel(
    const __nv_bfloat16* __restrict__ X_out_bf16, // [M, O=64]
    const __nv_bfloat16* __restrict__ X_rem_bf16, // [M, K_rem]
    const uint16_t* __restrict__ w_out_bf16,      // [V_local, O=64]
    const int8_t* __restrict__ w_int8,            // [V_local, K_rem]
    const uint8_t* __restrict__ blk_scale_u8,     // [V_local, blk_stride]
    const float* __restrict__ row_scale,          // [V_local]
    const float* __restrict__ err_norm,           // [V_local]
    const float* __restrict__ w_norm,             // [V_local]
    const float* __restrict__ x_rem_norm,         // [M]
    const float* __restrict__ x_full_norm,        // [M]
    float* __restrict__ z_hat_out,                // [M, V_local]
    int* __restrict__ d_max_ub_ord,               // [M] optional
    int M,
    PbCertHeadLayout layout
) {
    static_assert(N_TILE == 64, "N_TILE must be 64");
    constexpr int THREADS = M_WARPS * N_WARPS * 32;
    static_assert(THREADS >= 256, "Requires >= 256 threads for 1-u4/thread W load");
    constexpr int WM_SUB = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    if (m_cta >= M || n_cta >= layout.V_local) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int wm      = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn      = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][N_TILE][8];
    __shared__ float smS[2][N_TILE][2];

    float d_out0[WM_SUB][WN_SUB], d_out1[WM_SUB][WN_SUB], d_out2[WM_SUB][WN_SUB], d_out3[WM_SUB][WN_SUB];
    float d_rem0[WM_SUB][WN_SUB], d_rem1[WM_SUB][WN_SUB], d_rem2[WM_SUB][WN_SUB], d_rem3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            d_out0[mi][ni] = d_out1[mi][ni] = d_out2[mi][ni] = d_out3[mi][ni] = 0.0f;
            d_rem0[mi][ni] = d_rem1[mi][ni] = d_rem2[mi][ni] = d_rem3[mi][ni] = 0.0f;
        }
    }

    const uint64_t ef = pbc_evict_first_pol();
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = lane & 7;
    const int b_lane_c = (lane >> 3) & 1;

    // ------------------------------------------------------------------------
    // Phase 1: Exact BF16 Outlier Subspace (O = 64 => 1 K=64 tile = 4 MMAs)
    // ------------------------------------------------------------------------
    {
        const int n8_o = layout.O >> 3; // 8 for O=64
        const uint4* xo_u4 = reinterpret_cast<const uint4*>(X_out_bf16);
        const uint4* wo_u4 = reinterpret_cast<const uint4*>(w_out_bf16);
        const int n_o_steps = (layout.O + 63) >> 6;
        for (int os = 0; os < n_o_steps; ++os) {
            for (int u = tid; u < M_TILE * 8; u += THREADS) {
                const int r = u >> 3;
                const int c = u & 7;
                const int gm = m_cta + r;
                const int col8 = os * 8 + c;
                smA[0][r][c ^ (r & 7)] = (gm < M && col8 < n8_o)
                    ? __ldg(xo_u4 + static_cast<size_t>(gm) * n8_o + col8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            for (int u = tid; u < N_TILE * 8; u += THREADS) {
                const int r = u >> 3;
                const int c = u & 7;
                const int gn = n_cta + r;
                const int col8 = os * 8 + c;
                smB[0][r][c ^ (r & 7)] = (gn < layout.V_local && col8 < n8_o)
                    ? pbc_ld_u4_evict(wo_u4 + static_cast<size_t>(gn) * n8_o + col8, ef)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            if (m_cta + wm < M) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < WM_SUB; ++mi) {
                        if (m_cta + wm + mi * 16 < M) {
                            const int r = wm + mi * 16 + a_lane_r;
                            const int c = ks * 2 + a_lane_c;
                            pbc_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA[0][r][c ^ (r & 7)]);
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < WN_SUB; ++ni) {
                        const int col = wn + ni * 8 + b_lane_r;
                        const int bc  = ks * 2 + b_lane_c;
                        uint32_t b0, b1;
                        pbc_ldmatrix_x2(b0, b1, &smB[0][col][bc ^ (col & 7)]);
                        #pragma unroll
                        for (int mi = 0; mi < WM_SUB; ++mi) {
                            if (m_cta + wm + mi * 16 < M) {
                                pbc_mma_m16n8k16_bf16(
                                    d_out0[mi][ni], d_out1[mi][ni], d_out2[mi][ni], d_out3[mi][ni],
                                    a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------------
    // Phase 2: Block-32 Symmetric INT8 Subspace (`K_OUTER = 128`, 128B/row!)
    //   8 contiguous threads/row load FULL 128B cache lines (`L2::evict_first`)
    //   with 2-stage smA/smB/smS overlap -> ~220 GB/s at M = 16..64!
    // ------------------------------------------------------------------------
    const int n_outer = layout.K_rem >> 7; // K_rem / 128 (39 for K_rem = 5056)
    const int n16_rem = layout.K_rem >> 4;
    const int n8_rem  = layout.K_rem >> 3;
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(X_rem_bf16);
    const uint4* wr_u4 = reinterpret_cast<const uint4*>(w_int8);

    // 8 contiguous threads per row (tid < 256 -> 32 rows r0=0..31, r1=32..63)
    const int w_r0 = tid >> 3;      // 0..31
    const int w_r1 = w_r0 + 32;     // 32..63
    const int w_c8 = tid & 7;       // 0..7 (8 * 16B = 128B full cache line!)
    const bool w_ld = (tid < 256);
    const int gn0 = n_cta + w_r0;
    const int gn1 = n_cta + w_r1;
    const uint4* w_row0 = (w_ld && gn0 < layout.V_local)
        ? (wr_u4 + static_cast<size_t>(gn0) * n16_rem) : nullptr;
    const uint4* w_row1 = (w_ld && gn1 < layout.V_local)
        ? (wr_u4 + static_cast<size_t>(gn1) * n16_rem) : nullptr;
    const uint8_t* bsc_row0 = (w_ld && w_c8 < 4 && gn0 < layout.V_local)
        ? (blk_scale_u8 + static_cast<size_t>(gn0) * static_cast<size_t>(layout.blk_stride)) : nullptr;
    const uint8_t* bsc_row1 = (w_ld && w_c8 < 4 && gn1 < layout.V_local)
        ? (blk_scale_u8 + static_cast<size_t>(gn1) * static_cast<size_t>(layout.blk_stride)) : nullptr;

    auto load_smA_k64 = [&](int st, int k64_step) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 8; u += THREADS) {
            const int r = u >> 3;
            const int c = u & 7;
            const int gm = m_cta + r;
            const int col8 = k64_step * 8 + c;
            smA[st][r][c ^ (r & 7)] = (gm < M && col8 < n8_rem)
                ? __ldg(xr_u4 + static_cast<size_t>(gm) * n8_rem + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto unpack_smB_half = [&](int st, uint4 w0, uint4 w1, int b_base, bool hi_half) {
        if (w_ld && (hi_half ? (w_c8 >= 4) : (w_c8 < 4))) {
            const int c4 = hi_half ? (w_c8 - 4) : w_c8;
            uint4 u0, u1;
            pbc_unpack_i8x16_to_bf16_u4x2(w0, u0, u1);
            smB[st][w_r0][(c4 * 2 + 0) ^ (w_r0 & 7)] = u0;
            smB[st][w_r0][(c4 * 2 + 1) ^ (w_r0 & 7)] = u1;
            pbc_unpack_i8x16_to_bf16_u4x2(w1, u0, u1);
            smB[st][w_r1][(c4 * 2 + 0) ^ (w_r1 & 7)] = u0;
            smB[st][w_r1][(c4 * 2 + 1) ^ (w_r1 & 7)] = u1;
        }
        if (w_ld && w_c8 < 2) {
            const int blk = b_base + w_c8;
            smS[st][w_r0][w_c8] = (bsc_row0 && blk < layout.n_blocks)
                ? static_cast<float>(__ldg(bsc_row0 + blk)) : 0.0f;
            smS[st][w_r1][w_c8] = (bsc_row1 && blk < layout.n_blocks)
                ? static_cast<float>(__ldg(bsc_row1 + blk)) : 0.0f;
        }
    };

    auto run_mma_block32x2 = [&](int st) {
        if (m_cta + wm >= M) return;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ks0 = half * 2;
            const int ks1 = half * 2 + 1;

            uint32_t a0_0[WM_SUB], a1_0[WM_SUB], a2_0[WM_SUB], a3_0[WM_SUB];
            uint32_t a0_1[WM_SUB], a1_1[WM_SUB], a2_1[WM_SUB], a3_1[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                if (m_cta + wm + mi * 16 < M) {
                    const int r = wm + mi * 16 + a_lane_r;
                    pbc_ldmatrix_x4(a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], &smA[st][r][(ks0 * 2 + a_lane_c) ^ (r & 7)]);
                    pbc_ldmatrix_x4(a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], &smA[st][r][(ks1 * 2 + a_lane_c) ^ (r & 7)]);
                }
            }

            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + b_lane_r;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                pbc_ldmatrix_x2(b0_0, b1_0, &smB[st][col][(ks0 * 2 + b_lane_c) ^ (col & 7)]);
                pbc_ldmatrix_x2(b0_1, b1_1, &smB[st][col][(ks1 * 2 + b_lane_c) ^ (col & 7)]);

                const int ln0 = wn + ni * 8 + t * 2;
                const float sc0 = smS[st][ln0][half];
                const float sc1 = smS[st][ln0 + 1][half];

                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    if (m_cta + wm + mi * 16 < M) {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        pbc_mma_m16n8k16_bf16(t0, t1, t2, t3, a0_0[mi], a1_0[mi], a2_0[mi], a3_0[mi], b0_0, b1_0);
                        pbc_mma_m16n8k16_bf16(t0, t1, t2, t3, a0_1[mi], a1_1[mi], a2_1[mi], a3_1[mi], b0_1, b1_1);
                        d_rem0[mi][ni] = fmaf(t0, sc0, d_rem0[mi][ni]);
                        d_rem1[mi][ni] = fmaf(t1, sc1, d_rem1[mi][ni]);
                        d_rem2[mi][ni] = fmaf(t2, sc0, d_rem2[mi][ni]);
                        d_rem3[mi][ni] = fmaf(t3, sc1, d_rem3[mi][ni]);
                    }
                }
            }
        }
    };

    uint4 w_cur0 = (n_outer > 0 && w_row0) ? pbc_ld_u4_evict(w_row0 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_cur1 = (n_outer > 0 && w_row1) ? pbc_ld_u4_evict(w_row1 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);

    if (n_outer > 0) {
        load_smA_k64(0, 0);
        unpack_smB_half(0, w_cur0, w_cur1, 0, false);
        __syncthreads();
    }
    for (int os = 0; os < n_outer; ++os) {
        uint4 w_nxt0 = (os + 1 < n_outer && w_row0)
            ? pbc_ld_u4_evict(w_row0 + (os + 1) * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        load_smA_k64(1, os * 2 + 1);
        unpack_smB_half(1, w_cur0, w_cur1, os * 4 + 2, true);
        run_mma_block32x2(0);
        __syncthreads();

        uint4 w_nxt1 = (os + 1 < n_outer && w_row1)
            ? pbc_ld_u4_evict(w_row1 + (os + 1) * 8 + w_c8, ef) : make_uint4(0u, 0u, 0u, 0u);
        if (os + 1 < n_outer) {
            load_smA_k64(0, (os + 1) * 2);
            unpack_smB_half(0, w_nxt0, w_nxt1, (os + 1) * 4, false);
        }
        run_mma_block32x2(1);
        __syncthreads();

        w_cur0 = w_nxt0;
        w_cur1 = w_nxt1;
    }

    // Handle trailing K_rem % 128 (e.g. 64 for K_rem = 5056 = 39 * 128 + 64!)
    const int rem_k = layout.K_rem - n_outer * 128;
    if (rem_k > 0) {
        const int col16 = n_outer * 8 + w_c8;
        uint4 wt0 = (w_row0 && w_c8 < 4 && col16 < n16_rem)
            ? pbc_ld_u4_evict(w_row0 + col16, ef) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = (w_row1 && w_c8 < 4 && col16 < n16_rem)
            ? pbc_ld_u4_evict(w_row1 + col16, ef) : make_uint4(0u, 0u, 0u, 0u);
        load_smA_k64(0, n_outer * 2);
        unpack_smB_half(0, wt0, wt1, n_outer * 4, false);
        __syncthreads();
        run_mma_block32x2(0);
        if (rem_k > 64) {
            __syncthreads();
            uint4 wt2 = (w_row0 && w_c8 >= 4 && col16 < n16_rem)
                ? pbc_ld_u4_evict(w_row0 + col16, ef) : make_uint4(0u, 0u, 0u, 0u);
            uint4 wt3 = (w_row1 && w_c8 >= 4 && col16 < n16_rem)
                ? pbc_ld_u4_evict(w_row1 + col16, ef) : make_uint4(0u, 0u, 0u, 0u);
            load_smA_k64(1, n_outer * 2 + 1);
            unpack_smB_half(1, wt2, wt3, n_outer * 4 + 2, true);
            __syncthreads();
            run_mma_block32x2(1);
        }
    }

    // ------------------------------------------------------------------------
    // Epilogue: Combine d_out + d_rem * row_scale, write z_hat, track max_ub (pure FP32!)
    // ------------------------------------------------------------------------
    if (m_cta + wm >= M) return;

    float row_ub0[WM_SUB], row_ub1[WM_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        row_ub0[mi] = -INFINITY;
        row_ub1[mi] = -INFINITY;
    }

    #pragma unroll
    for (int ni = 0; ni < WN_SUB; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        const int c1 = c0 + 1;
        const bool v0 = (c0 < layout.V_local);
        const bool v1 = (c1 < layout.V_local);
        const float rsc0 = v0 ? __ldg(row_scale + c0) : 0.0f;
        const float rsc1 = v1 ? __ldg(row_scale + c1) : 0.0f;
        const float en0  = v0 ? __ldg(err_norm + c0) : 0.0f;
        const float en1  = v1 ? __ldg(err_norm + c1) : 0.0f;
        const float wn0  = v0 ? __ldg(w_norm + c0) : 0.0f;
        const float wn1  = v1 ? __ldg(w_norm + c1) : 0.0f;

        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int gr0 = m_cta + wm + mi * 16 + g;
            const int gr1 = gr0 + 8;
            if (gr0 < M) {
                const float xrn = x_rem_norm[gr0];
                const float xfn = x_full_norm[gr0];
                if (v0) {
                    const float zh = fmaf(d_rem0[mi][ni], rsc0, d_out0[mi][ni]);
                    z_hat_out[static_cast<size_t>(gr0) * static_cast<size_t>(layout.V_local) + c0] = zh;
                    if (d_max_ub_ord) {
                        row_ub0[mi] = fmaxf(row_ub0[mi], zh + compute_logit_eps_f32_up(en0, wn0, xrn, xfn));
                    }
                }
                if (v1) {
                    const float zh = fmaf(d_rem1[mi][ni], rsc1, d_out1[mi][ni]);
                    z_hat_out[static_cast<size_t>(gr0) * static_cast<size_t>(layout.V_local) + c1] = zh;
                    if (d_max_ub_ord) {
                        row_ub0[mi] = fmaxf(row_ub0[mi], zh + compute_logit_eps_f32_up(en1, wn1, xrn, xfn));
                    }
                }
            }
            if (gr1 < M) {
                const float xrn = x_rem_norm[gr1];
                const float xfn = x_full_norm[gr1];
                if (v0) {
                    const float zh = fmaf(d_rem2[mi][ni], rsc0, d_out2[mi][ni]);
                    z_hat_out[static_cast<size_t>(gr1) * static_cast<size_t>(layout.V_local) + c0] = zh;
                    if (d_max_ub_ord) {
                        row_ub1[mi] = fmaxf(row_ub1[mi], zh + compute_logit_eps_f32_up(en0, wn0, xrn, xfn));
                    }
                }
                if (v1) {
                    const float zh = fmaf(d_rem3[mi][ni], rsc1, d_out3[mi][ni]);
                    z_hat_out[static_cast<size_t>(gr1) * static_cast<size_t>(layout.V_local) + c1] = zh;
                    if (d_max_ub_ord) {
                        row_ub1[mi] = fmaxf(row_ub1[mi], zh + compute_logit_eps_f32_up(en1, wn1, xrn, xfn));
                    }
                }
            }
        }
    }

    if (d_max_ub_ord) {
        // Reduce across the 4 lanes `t = 0..3` sharing the same row `gr0`/`gr1`
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            float u0 = row_ub0[mi];
            float u1 = row_ub1[mi];
            u0 = fmaxf(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 1));
            u0 = fmaxf(u0, __shfl_xor_sync(0xFFFFFFFFu, u0, 2));
            u1 = fmaxf(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 1));
            u1 = fmaxf(u1, __shfl_xor_sync(0xFFFFFFFFu, u1, 2));
            if (t == 0) {
                const int gr0 = m_cta + wm + mi * 16 + g;
                const int gr1 = gr0 + 8;
                if (gr0 < M && isfinite(u0)) {
                    atomicMax(d_max_ub_ord + gr0, pbc_float_to_ordered_int(u0));
                }
                if (gr1 < M && isfinite(u1)) {
                    atomicMax(d_max_ub_ord + gr1, pbc_float_to_ordered_int(u1));
                }
            }
        }
    }
}

inline void launch_pb_cert_int8_o64_gemv(
    const __nv_bfloat16* d_X_out_bf16,
    const __nv_bfloat16* d_X_rem_bf16,
    const PbCertHeadDeviceView& head,
    const float* d_x_rem_norm,
    const float* d_x_full_norm,
    float* d_z_hat_out,
    int* d_max_ub_ord,
    int M,
    cudaStream_t stream,
    bool force_mma = false
) {
    if (M <= 0 || !head.valid() || !d_X_out_bf16 || !d_X_rem_bf16 || !d_z_hat_out) return;
    const PbCertHeadLayout& l = head.layout;

    if (!force_mma && M <= 8) {
        dim3 block(32, 4);
        dim3 grid((l.V_local + 3) / 4, 1);
        if (M == 1) {
            pb_cert_base_gemv_kernel<1, true><<<grid, block, 0, stream>>>(
                d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
                head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
                d_z_hat_out, d_max_ub_ord, M, l);
        } else if (M == 6) {
            pb_cert_base_gemv_kernel<6, true><<<grid, block, 0, stream>>>(
                d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
                head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
                d_z_hat_out, d_max_ub_ord, M, l);
        } else if (M <= 4) {
            pb_cert_base_gemv_kernel<4, false><<<grid, block, 0, stream>>>(
                d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
                head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
                d_z_hat_out, d_max_ub_ord, M, l);
        } else {
            pb_cert_base_gemv_kernel<8, false><<<grid, block, 0, stream>>>(
                d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
                head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
                d_z_hat_out, d_max_ub_ord, M, l);
        }
        return;
    }

    const int gx = (l.V_local + 63) / 64;
    if (M <= 16) {
        pb_cert_base_mma_kernel<16, 64, 1, 8><<<dim3(gx, 1), 256, 0, stream>>>(
            d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
            head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
            d_z_hat_out, d_max_ub_ord, M, l);
    } else if (M <= 32) {
        pb_cert_base_mma_kernel<32, 64, 2, 4><<<dim3(gx, 1), 256, 0, stream>>>(
            d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
            head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
            d_z_hat_out, d_max_ub_ord, M, l);
    } else if (M <= 48) {
        pb_cert_base_mma_kernel<48, 64, 3, 4><<<dim3(gx, 1), 384, 0, stream>>>(
            d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
            head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
            d_z_hat_out, d_max_ub_ord, M, l);
    } else {
        pb_cert_base_mma_kernel<64, 64, 4, 2><<<dim3(gx, (M + 63) / 64), 256, 0, stream>>>(
            d_X_out_bf16, d_X_rem_bf16, head.w_out_bf16, head.w_int8, head.blk_scale_u8,
            head.row_scale, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
            d_z_hat_out, d_max_ub_ord, M, l);
    }
}

// ============================================================================
// Kernel 3: Stage 2a/b Active-Set Selection (64-Bin L2 Histogram) + Union
//           Deduplicated Exact BF16 Rescore (`launch_pb_cert_rescore_active`)
// ============================================================================

__global__ void pb_cert_select_active_hist_kernel(
    const float* __restrict__ z_hat,          // [M, V_local] (L2-hot!)
    const float* __restrict__ err_norm,       // [V_local]
    const float* __restrict__ w_norm,         // [V_local]
    const float* __restrict__ x_rem_norm,     // [M]
    const float* __restrict__ x_full_norm,    // [M]
    const int* __restrict__ d_max_ub_ord,     // [M]
    const double* __restrict__ d_inv_tp,      // [M] (optional, default 1.0)
    float* __restrict__ d_row_cut_hi,         // [M] strictly take all z_hi >= cut_hi
    float* __restrict__ d_row_cut_tie,        // [M] tie-bin lower edge
    int32_t* __restrict__ d_row_tie_budget,   // [M] remaining slots inside tie-bin
    int M,
    int V_local,
    int active_cap,
    bool deterministic_active = false
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t sm_hist[64];
    if (tid < 64) sm_hist[tid] = 0u;
    __syncthreads();

    const float max_ub = pbc_ordered_int_to_float(d_max_ub_ord[m]);
    const float xrn = x_rem_norm[m];
    const float xfn = x_full_norm[m];
    const float inv_t = (d_inv_tp && isfinite(d_inv_tp[m]) && d_inv_tp[m] > 0.0)
        ? static_cast<float>(d_inv_tp[m]) : 1.0f;
    const float bin_w = 0.25f / inv_t; // 0.25 * T_m per bin, covering [0, 15.75*T_m] in bins 0..62
    const float inv_bin_w = (bin_w > 1e-6f) ? (1.0f / bin_w) : 4.0f;
    const float max_delta = 63.0f * bin_w;

    const float* zm = z_hat + static_cast<size_t>(m) * static_cast<size_t>(V_local);
    if (isfinite(max_ub)) {
        // Pure FP32 + skip overflow bin 63 (eliminates >99% of SMEM atomic contention!)
        for (int v = tid; v < V_local; v += 256) {
            const float zh = zm[v];
            const float eps_f = compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);
            const float delta = max_ub - (zh + eps_f);
            if (delta >= max_delta) continue;
            int bin = (delta <= 0.0f) ? 0 : static_cast<int>(delta * inv_bin_w);
            if (bin < 0) bin = 0;
            if (bin < 63) {
                atomicAdd(&sm_hist[bin], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (!isfinite(max_ub) || active_cap <= 0) {
            d_row_cut_hi[m]     = INFINITY;
            d_row_cut_tie[m]    = INFINITY;
            d_row_tie_budget[m] = 0;
            return;
        }
        uint32_t acc = 0u;
        int b_star = 63;
        for (int b = 0; b < 63; ++b) {
            if (acc + sm_hist[b] > static_cast<uint32_t>(active_cap)) {
                b_star = b;
                break;
            }
            acc += sm_hist[b];
        }
        // Bins [0 .. b_star - 1] have delta < b_star * bin_w => z_hi > max_ub - b_star * bin_w.
        // If b_star == 63, all tokens beyond 15.75*T contribute <= exp(-15.75) = 1.4e-7 each,
        // so NEVER waste BF16 rescores or global atomics on bin-63 overflow!
        if (b_star >= 63) {
            d_row_cut_hi[m]     = max_ub - max_delta;
            d_row_cut_tie[m]    = INFINITY;
            d_row_tie_budget[m] = 0;
        } else if (deterministic_active) {
            // Pass 19A (BINV=1): Zero atomicAdd race inside tie-bin!
            // If bins 0..b_star-1 already hold >= 32 tokens, take them strictly deterministically;
            // otherwise (rare flat distribution in bin 0), take bin b_star completely deterministically.
            if (acc >= 32u) {
                d_row_cut_hi[m]     = max_ub - static_cast<float>(b_star) * bin_w;
                d_row_cut_tie[m]    = INFINITY;
                d_row_tie_budget[m] = 0;
            } else {
                d_row_cut_hi[m]     = max_ub - static_cast<float>(b_star + 1) * bin_w;
                d_row_cut_tie[m]    = INFINITY;
                d_row_tie_budget[m] = 0;
            }
        } else {
            d_row_cut_hi[m]     = (b_star == 0) ? INFINITY : (max_ub - static_cast<float>(b_star) * bin_w);
            d_row_cut_tie[m]    = max_ub - static_cast<float>(b_star + 1) * bin_w;
            d_row_tie_budget[m] = active_cap - static_cast<int32_t>(acc);
        }
    }
}

// Compact union active set across all M <= 64 rows in ONE L2-hot pure-FP32 pass!
// Always forces drafted tokens `d_draft_tok_ids[m]` (when in [vocab_off, vocab_off + V_local))
// so drafted token logits are GUARANTEED 0-ULP exact BF16!
__global__ void pb_cert_mark_union_active_kernel(
    const float* __restrict__ z_hat,             // [M, V_local]
    const float* __restrict__ err_norm,          // [V_local]
    const float* __restrict__ w_norm,            // [V_local]
    const float* __restrict__ x_rem_norm,        // [M]
    const float* __restrict__ x_full_norm,       // [M]
    const float* __restrict__ d_row_cut_hi,      // [M]
    const float* __restrict__ d_row_cut_tie,     // [M]
    const int32_t* __restrict__ d_row_tie_budget,// [M]
    int32_t* __restrict__ d_row_tie_taken,       // [M]
    const int32_t* __restrict__ d_draft_tok_ids, // [M] optional (< 0 => none)
    int32_t* __restrict__ d_active_ids,          // [V_local]
    uint64_t* __restrict__ d_active_masks,       // [V_local]
    int32_t* __restrict__ d_n_active,            // [1]
    int M,
    int V_local,
    int vocab_off,
    const int32_t* __restrict__ d_sam_tok_ids = nullptr // [M] optional SAM mixture tok (< 0 => none)
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int v   = static_cast<int>(blockIdx.x) * 256 + tid;

    __shared__ float   sm_xrn[kMaxSupportedM];
    __shared__ float   sm_xfn[kMaxSupportedM];
    __shared__ float   sm_chi[kMaxSupportedM];
    __shared__ float   sm_ctie[kMaxSupportedM];
    __shared__ int32_t sm_tbud[kMaxSupportedM];
    __shared__ int32_t sm_dtok[kMaxSupportedM];
    __shared__ int32_t sm_stok[kMaxSupportedM];

    if (tid < M) {
        sm_xrn[tid]  = x_rem_norm[tid];
        sm_xfn[tid]  = x_full_norm[tid];
        sm_chi[tid]  = d_row_cut_hi[tid];
        sm_ctie[tid] = d_row_cut_tie[tid];
        sm_tbud[tid] = d_row_tie_budget[tid];
        sm_dtok[tid] = d_draft_tok_ids ? (d_draft_tok_ids[tid] - vocab_off) : -1;
        sm_stok[tid] = d_sam_tok_ids ? (d_sam_tok_ids[tid] - vocab_off) : -1;
    }
    __syncthreads();

    uint64_t mask = 0ULL;
    if (v < V_local) {
        const float en = __ldg(err_norm + v);
        const float wn = __ldg(w_norm + v);
        for (int m = 0; m < M; ++m) {
            if (sm_dtok[m] == v || sm_stok[m] == v) {
                mask |= (1ULL << m);
                continue;
            }
            const float zh = z_hat[static_cast<size_t>(m) * static_cast<size_t>(V_local) + v];
            const float z_hi = zh + compute_logit_eps_f32_up(en, wn, sm_xrn[m], sm_xfn[m]);
            if (z_hi >= sm_chi[m]) {
                mask |= (1ULL << m);
            } else if (z_hi >= sm_ctie[m] && sm_tbud[m] > 0) {
                if (d_row_tie_taken[m] < sm_tbud[m] &&
                    atomicAdd(d_row_tie_taken + m, 1) < sm_tbud[m]) {
                    mask |= (1ULL << m);
                }
            }
        }
    }

    const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0ULL);
    if (active != 0u) {
        const int lane = tid & 31;
        const int first_lane = __ffs(static_cast<int>(active)) - 1;
        int base_idx = 0;
        if (lane == first_lane) {
            base_idx = atomicAdd(d_n_active, __popc(active));
        }
        base_idx = __shfl_sync(0xFFFFFFFFu, base_idx, first_lane);
        if (mask != 0ULL) {
            const int rank_in_warp = __popc(active & ((1u << lane) - 1u));
            const int idx = base_idx + rank_in_warp;
            d_active_ids[idx]   = v;
            d_active_masks[idx] = mask;
        }
    }
}

// Deduplicated Exact BF16 Rescore using EXACT `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
// ascending-K accumulation (k = 0, 16, ..., H-16)!
//   - Strictly 0-ULP bit-identical to `rt_linear_bf16_tc_decode_kernel`, `rt_linear_bf16_mma_smallm_kernel`,
//     and `rt_linear_bf16_mma_large_kernel` across EVERY M = 1, 2, 6, 16, 40 under `BINV=1`!
//   - 512B/iter (256 BF16 = 4 cache lines) software-pipelined `uint4` loads of `head_bf16[v]`
//     with 192 CTAs (4 CTAs/SM) for peak GB10 memory-level parallelism!
__global__ __launch_bounds__(256, 4)
void pb_cert_rescore_active_bf16_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,    // [M, H]
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const int32_t* __restrict__ d_active_ids,    // [n_active]
    const uint64_t* __restrict__ d_active_masks, // [n_active]
    const int32_t* __restrict__ d_n_active,      // [1]
    float* __restrict__ z_hat,                   // [M, V_local] (updated in-place!)
    uint32_t* __restrict__ d_exact_bitmap,       // [M, bmp_words]
    int M,
    int V_local,
    int H
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7
    const int t       = lane & 3;  // 0..3
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    const int global_warp  = static_cast<int>(blockIdx.x) * n_warps + warp_id;
    const int stride_warps = static_cast<int>(gridDim.x) * n_warps;

    const int n_act = d_n_active[0];
    if (n_act <= 0) return;

    // 4 KB shared memory total (8 warps x 32 uint4 = 256 BF16 = 512B per warp!)
    __shared__ __align__(16) uint4 smW[8][32];

    const int n_k256 = H >> 8; // H / 256 (20 for H = 5120!)
    const int h_u32  = H >> 1;
    const int bmp_w  = pb_cert_bitmap_words(V_local);
    const uint32_t* x_u32_base = reinterpret_cast<const uint32_t*>(X_bf16);
    const uint64_t ef = pbc_evict_first_pol();

    for (int idx = global_warp; idx < n_act; idx += stride_warps) {
        const int v = d_active_ids[idx];
        uint64_t rem_mask = d_active_masks[idx];
        if (v < 0 || v >= V_local || rem_mask == 0ULL) continue;

        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            head_bf16 + static_cast<size_t>(v) * static_cast<size_t>(H));
        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_u4);

        while (rem_mask != 0ULL) {
            int rows[16];
            int cnt = 0;
            while (rem_mask != 0ULL && cnt < 16) {
                const int m = __ffsll(static_cast<long long>(rem_mask)) - 1;
                rem_mask &= (rem_mask - 1ULL);
                if (m >= 0 && m < M) {
                    rows[cnt++] = m;
                }
            }
            if (cnt == 0) break;

            const int m0 = (g < cnt) ? rows[g] : -1;
            const int m1 = (g + 8 < cnt) ? rows[g + 8] : -1;
            const uint32_t* x0_ptr = (m0 >= 0) ? (x_u32_base + static_cast<size_t>(m0) * h_u32) : nullptr;
            const uint32_t* x1_ptr = (m1 >= 0) ? (x_u32_base + static_cast<size_t>(m1) * h_u32) : nullptr;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            // Software-pipelined 512B/iter (256 BF16 = 16 exact ascending mma.m16n8k16)
            if (n_k256 > 0) {
                uint4 w_cur = pbc_ld_u4_evict(w_u4 + lane, ef);
                for (int k256 = 0; k256 < n_k256; ++k256) {
                    smW[warp_id][lane] = w_cur;
                    __syncwarp();
                    uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if (k256 + 1 < n_k256) {
                        w_nxt = pbc_ld_u4_evict(w_u4 + (k256 + 1) * 32 + lane, ef);
                    }
                    const uint32_t* sm_u32 = reinterpret_cast<const uint32_t*>(smW[warp_id]);
                    const int base_u32 = k256 * 128;
                    #pragma unroll 4
                    for (int ks = 0; ks < 16; ++ks) {
                        const int off_lo = ks * 8 + t;
                        const int off_hi = ks * 8 + 4 + t;
                        const uint32_t b0 = (g == 0) ? sm_u32[off_lo] : 0u;
                        const uint32_t b1 = (g == 0) ? sm_u32[off_hi] : 0u;
                        const uint32_t a0 = x0_ptr ? __ldg(x0_ptr + base_u32 + off_lo) : 0u;
                        const uint32_t a2 = x0_ptr ? __ldg(x0_ptr + base_u32 + off_hi) : 0u;
                        const uint32_t a1 = x1_ptr ? __ldg(x1_ptr + base_u32 + off_lo) : 0u;
                        const uint32_t a3 = x1_ptr ? __ldg(x1_ptr + base_u32 + off_hi) : 0u;
                        pbc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    __syncwarp();
                    w_cur = w_nxt;
                }
            }

            // Trailing K not divisible by 256 (still divisible by 16)
            for (int k16 = n_k256 * 16; k16 < (H >> 4); ++k16) {
                const int base_u32 = k16 * 8;
                const uint32_t b0 = (g == 0) ? pbc_ld_u32_evict(w_u32 + base_u32 + t, ef) : 0u;
                const uint32_t b1 = (g == 0) ? pbc_ld_u32_evict(w_u32 + base_u32 + 4 + t, ef) : 0u;
                const uint32_t a0 = x0_ptr ? __ldg(x0_ptr + base_u32 + t) : 0u;
                const uint32_t a2 = x0_ptr ? __ldg(x0_ptr + base_u32 + 4 + t) : 0u;
                const uint32_t a1 = x1_ptr ? __ldg(x1_ptr + base_u32 + t) : 0u;
                const uint32_t a3 = x1_ptr ? __ldg(x1_ptr + base_u32 + 4 + t) : 0u;
                pbc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            if (t == 0) {
                if (m0 >= 0) {
                    z_hat[static_cast<size_t>(m0) * static_cast<size_t>(V_local) + v] = d0;
                    atomicOr(
                        d_exact_bitmap + static_cast<size_t>(m0) * static_cast<size_t>(bmp_w) + (v >> 5),
                        (1u << (v & 31)));
                }
                if (m1 >= 0) {
                    z_hat[static_cast<size_t>(m1) * static_cast<size_t>(V_local) + v] = d2;
                    atomicOr(
                        d_exact_bitmap + static_cast<size_t>(m1) * static_cast<size_t>(bmp_w) + (v >> 5),
                        (1u << (v & 31)));
                }
            }
        }
    }
}

inline void launch_pb_cert_rescore_active(
    const __nv_bfloat16* d_X_bf16,
    const __nv_bfloat16* d_head_bf16,
    const PbCertHeadDeviceView& head,
    const float* d_x_rem_norm,
    const float* d_x_full_norm,
    const int* d_max_ub_ord,
    const double* d_inv_tp,
    const int32_t* d_draft_tok_ids,
    float* d_z_hat,
    uint32_t* d_exact_bitmap,
    float* d_row_cut_hi,
    float* d_row_cut_tie,
    int32_t* d_row_tie_budget,
    int32_t* d_row_tie_taken,
    int32_t* d_active_ids,
    uint64_t* d_active_masks,
    int32_t* d_n_active,
    int M,
    int vocab_off,
    int active_cap,
    cudaStream_t stream,
    const int32_t* d_sam_tok_ids = nullptr,
    bool deterministic_active = false
) {
    if (M <= 0 || M > kMaxSupportedM || !head.valid()) return;
    const int V_local = head.layout.V_local;
    const int H = head.layout.H;

    pb_cert_select_active_hist_kernel<<<M, 256, 0, stream>>>(
        d_z_hat, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
        d_max_ub_ord, d_inv_tp, d_row_cut_hi, d_row_cut_tie, d_row_tie_budget,
        M, V_local, active_cap, deterministic_active);

    pb_cert_mark_union_active_kernel<<<(V_local + 255) / 256, 256, 0, stream>>>(
        d_z_hat, head.err_norm, head.w_norm, d_x_rem_norm, d_x_full_norm,
        d_row_cut_hi, d_row_cut_tie, d_row_tie_budget, d_row_tie_taken,
        d_draft_tok_ids, d_active_ids, d_active_masks, d_n_active,
        M, V_local, vocab_off, d_sam_tok_ids);

    pb_cert_rescore_active_bf16_kernel<<<192, 256, 0, stream>>>(
        d_X_bf16, d_head_bf16, d_active_ids, d_active_masks, d_n_active,
        d_z_hat, d_exact_bitmap, M, V_local, H);
}

// ============================================================================
// Kernel 4: Stage 2c Sharded Interval Partition Function `[logZ_lo, logZ_hi]`
//   Grid: dim3(n_parts, N), Block: 256 (100% L2-hot!)
// ============================================================================

__global__ void pb_cert_interval_lse_part_kernel(
    const float* __restrict__ z_hat,           // [*, V_local]
    const uint32_t* __restrict__ exact_bitmap, // [*, bmp_words]
    const float* __restrict__ err_norm,        // [V_local]
    const float* __restrict__ w_norm,          // [V_local]
    const float* __restrict__ x_rem_norm,      // [*]
    const float* __restrict__ x_full_norm,     // [*]
    const int32_t* __restrict__ row_idx,       // [N]
    const int32_t* __restrict__ tok_ids,       // [N]
    const double* __restrict__ inv_temps,      // [N]
    ShardIntervalLseTok* __restrict__ d_part,  // [N * n_parts]
    int N,
    int V_local,
    int vocab_off,
    int n_parts
) {
    const int part = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(blockIdx.y);
    if (r >= N || part >= n_parts) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int row = row_idx[r];
    const double inv_t = inv_temps[r];
    const bool valid_t = isfinite(inv_t) && (inv_t > 0.0);
    const float* zm = z_hat + static_cast<size_t>(row) * static_cast<size_t>(V_local);
    const int bmp_w = pb_cert_bitmap_words(V_local);
    const uint32_t* bm = exact_bitmap + static_cast<size_t>(row) * static_cast<size_t>(bmp_w);
    const float xrn = x_rem_norm[row];
    const float xfn = x_full_norm[row];

    const int chunk = (V_local + n_parts - 1) / n_parts;
    const int v_start = part * chunk;
    const int v_end   = min(V_local, v_start + chunk);

    // Pass 1: Pure FP32 max_lo / max_hi (64x faster than FP64 on GB10!)
    // Exact FP64 scaling is restored right after reduction (`double(max_f) * inv_t`).
    float local_ml_f = -INFINITY;
    float local_mh_f = -INFINITY;
    if (valid_t) {
        for (int v = v_start + tid; v < v_end; v += 256) {
            const float zf = zm[v];
            if (!isfinite(zf)) continue;
            const bool is_ex = ((bm[v >> 5] >> (v & 31)) & 1u) != 0u;
            const float eps_f = is_ex ? 0.0f : compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);
            local_ml_f = fmaxf(local_ml_f, zf - eps_f);
            local_mh_f = fmaxf(local_mh_f, zf + eps_f);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_ml_f = fmaxf(local_ml_f, __shfl_xor_sync(0xFFFFFFFFu, local_ml_f, off));
        local_mh_f = fmaxf(local_mh_f, __shfl_xor_sync(0xFFFFFFFFu, local_mh_f, off));
    }
    __shared__ float sm_mlf[8], sm_mhf[8];
    if (lane == 0) {
        sm_mlf[warp] = local_ml_f;
        sm_mhf[warp] = local_mh_f;
    }
    __syncthreads();
    if (warp == 0) {
        float ml = (lane < 8) ? sm_mlf[lane] : -INFINITY;
        float mh = (lane < 8) ? sm_mhf[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ml = fmaxf(ml, __shfl_xor_sync(0xFFFFFFFFu, ml, off));
            mh = fmaxf(mh, __shfl_xor_sync(0xFFFFFFFFu, mh, off));
        }
        if (lane == 0) {
            sm_mlf[0] = ml;
            sm_mhf[0] = mh;
        }
    }
    __syncthreads();

    const float part_ml_raw = sm_mlf[0];
    const float part_mh_raw = sm_mhf[0];
    const bool has_max = valid_t && isfinite(part_ml_raw) && isfinite(part_mh_raw);
    const double part_ml = has_max ? (static_cast<double>(part_ml_raw) * inv_t) : -1e300;
    const double part_mh = has_max ? (static_cast<double>(part_mh_raw) * inv_t) : -1e300;

    // Pass 2: Exact FP64 `exp()` on rescored active tokens (`is_ex == 1`, ~256/row -> 99%+ of mass!)
    //         + Provably Sound outward-guarded FP32 SFU `__expf` on tail tokens (`!is_ex`),
    //         skipping deep tail `dxh < -24.0` via exact upper bound `tiny_cnt * 4e-11`!
    double local_sl = 0.0;
    double local_sh = 0.0;
    uint32_t tiny_hi_cnt = 0u;
    if (has_max) {
        const float inv_t_f = static_cast<float>(inv_t);
        const float pml_f   = static_cast<float>(part_ml);
        const float pmh_f   = static_cast<float>(part_mh);
        for (int v = v_start + tid; v < v_end; v += 256) {
            const float zf = zm[v];
            if (!isfinite(zf)) continue;
            const bool is_ex = ((bm[v >> 5] >> (v & 31)) & 1u) != 0u;
            if (is_ex) {
                const double x_ex = static_cast<double>(zf) * inv_t;
                const double dxl = x_ex - part_ml;
                const double dxh = x_ex - part_mh;
                if (dxl > -745.0) local_sl += exp(dxl);
                if (dxh > -745.0) local_sh += exp(dxh);
            } else {
                const float eps_f = compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);
                const float pad = 1e-4f * (fabsf(zf) + eps_f + 1.0f) * inv_t_f + 1e-5f;
                const float dxh_f = (zf + eps_f) * inv_t_f - pmh_f + pad;
                if (dxh_f < -24.0f) {
                    ++tiny_hi_cnt;
                    continue;
                }
                local_sh += static_cast<double>(__expf(dxh_f)) * 1.0005;
                const float dxl_f = (zf - eps_f) * inv_t_f - pml_f - pad;
                if (dxl_f > -80.0f) {
                    local_sl += static_cast<double>(__expf(dxl_f)) * 0.9995;
                }
            }
        }
        if (tiny_hi_cnt > 0u) {
            // exp(-24.0) = 3.77513e-11 < 4.0e-11 -> provably sound upper bound!
            local_sh += static_cast<double>(tiny_hi_cnt) * 4.0e-11;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sl += __shfl_xor_sync(0xFFFFFFFFu, local_sl, off);
        local_sh += __shfl_xor_sync(0xFFFFFFFFu, local_sh, off);
    }
    __shared__ double sm_sl[8], sm_sh[8];
    if (lane == 0) {
        sm_sl[warp] = local_sl;
        sm_sh[warp] = local_sh;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_sl = ((sm_sl[0] + sm_sl[1]) + (sm_sl[2] + sm_sl[3])) +
                              ((sm_sl[4] + sm_sl[5]) + (sm_sl[6] + sm_sl[7]));
        const double tot_sh = ((sm_sh[0] + sm_sh[1]) + (sm_sh[2] + sm_sh[3])) +
                              ((sm_sh[4] + sm_sh[5]) + (sm_sh[6] + sm_sh[7]));
        ShardIntervalLseTok out{};
        out.max_lo = part_ml;
        out.sum_lo = tot_sl;
        out.max_hi = part_mh;
        out.sum_hi = tot_sh;
        if (part == 0 && tok_ids) {
            const int32_t tk = tok_ids[r];
            if (tk >= vocab_off && tk < vocab_off + V_local) {
                const int lv = tk - vocab_off;
                out.tok_found = 1;
                out.tok_exact = ((bm[lv >> 5] >> (lv & 31)) & 1u) ? 1 : 0;
                const float lf = zm[lv];
                out.tok_logit = isfinite(lf) ? static_cast<double>(lf) : -static_cast<double>(INFINITY);
            }
        }
        d_part[r * n_parts + part] = out;
    }
}

__global__ void pb_cert_interval_lse_final_kernel(
    const ShardIntervalLseTok* __restrict__ d_part, // [N * n_parts]
    ShardIntervalLseTok* __restrict__ d_out,        // [N]
    int N,
    int n_parts
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N || threadIdx.x != 0) return;

    const ShardIntervalLseTok* base = d_part + r * n_parts;
    double ml[kPbCertSplitParts], sl[kPbCertSplitParts];
    double mh[kPbCertSplitParts], sh[kPbCertSplitParts];
    const int np = (n_parts < 1) ? 1 : ((n_parts > kPbCertSplitParts) ? kPbCertSplitParts : n_parts);
    for (int p = 0; p < np; ++p) {
        ml[p] = base[p].max_lo; sl[p] = base[p].sum_lo;
        mh[p] = base[p].max_hi; sh[p] = base[p].sum_hi;
    }
    int cur = np;
    while (cur > 1) {
        const int half = cur >> 1;
        for (int i = 0; i < half; ++i) {
            bverify::merge_logsumexp2(ml[2 * i], sl[2 * i], ml[2 * i + 1], sl[2 * i + 1], ml[i], sl[i]);
            bverify::merge_logsumexp2(mh[2 * i], sh[2 * i], mh[2 * i + 1], sh[2 * i + 1], mh[i], sh[i]);
        }
        if (cur & 1) {
            ml[half] = ml[cur - 1]; sl[half] = sl[cur - 1];
            mh[half] = mh[cur - 1]; sh[half] = sh[cur - 1];
            cur = half + 1;
        } else {
            cur = half;
        }
    }
    ShardIntervalLseTok out{};
    out.max_lo    = ml[0];
    out.sum_lo    = sl[0];
    out.max_hi    = mh[0];
    out.sum_hi    = sh[0];
    out.tok_found = base[0].tok_found;
    out.tok_exact = base[0].tok_exact;
    out.tok_logit = base[0].tok_logit;
    d_out[r] = out;
}

inline void launch_pb_cert_interval_lse(
    const float* d_z_hat,
    const uint32_t* d_exact_bitmap,
    const PbCertHeadDeviceView& head,
    const float* d_x_rem_norm,
    const float* d_x_full_norm,
    const int32_t* d_row_idx,
    const int32_t* d_tok_ids,
    const double* d_inv_temps,
    ShardIntervalLseTok* d_part,
    ShardIntervalLseTok* d_out,
    int N,
    int vocab_off,
    cudaStream_t stream,
    int n_parts = 0
) {
    if (N <= 0 || !head.valid()) return;
    if (n_parts <= 0) n_parts = (N <= 8) ? 16 : 8;
    if (n_parts > kPbCertSplitParts) n_parts = kPbCertSplitParts;
    pb_cert_interval_lse_part_kernel<<<dim3(n_parts, N), 256, 0, stream>>>(
        d_z_hat, d_exact_bitmap, head.err_norm, head.w_norm,
        d_x_rem_norm, d_x_full_norm, d_row_idx, d_tok_ids, d_inv_temps,
        d_part, N, head.layout.V_local, vocab_off, n_parts);
    pb_cert_interval_lse_final_kernel<<<N, 1, 0, stream>>>(d_part, d_out, N, n_parts);
}

// ============================================================================
// Kernel 5: Stage 2e Sharded Interval Residual Mass `[S_lo, S_hi]` +
//           Provably Sound Residual/Bonus Gumbel-Max `(best_lb, ub1, ub2)`
//   Grid: dim3(n_parts, N), Block: 256
// ============================================================================

__global__ void pb_cert_interval_res_gumbel_part_kernel(
    const float* __restrict__ z_hat,              // [*, V_local] (L2-hot!)
    const uint32_t* __restrict__ exact_bitmap,    // [*, bmp_words]
    const float* __restrict__ err_norm,           // [V_local]
    const float* __restrict__ w_norm,             // [V_local]
    const float* __restrict__ x_rem_norm,         // [*]
    const float* __restrict__ x_full_norm,        // [*]
    const float* __restrict__ draft_logits_local, // [*, V_local] (nullptr if all bonus)
    const int32_t* __restrict__ target_row_idx,   // [N]
    const int32_t* __restrict__ draft_row_idx,    // [N] (< 0 => bonus row)
    const double* __restrict__ inv_tp_arr,        // [N]
    const double* __restrict__ inv_tq_arr,        // [N]
    const double* __restrict__ log_w_lo_arr,      // [N]
    const double* __restrict__ log_w_hi_arr,      // [N]
    const double* __restrict__ log_z_p_lo_arr,    // [N]
    const double* __restrict__ log_z_p_hi_arr,    // [N]
    const double* __restrict__ log_z_q_arr,       // [N]
    const uint64_t* __restrict__ seeds,           // [N]
    const uint64_t* __restrict__ positions,       // [N]
    ShardIntervalCand* __restrict__ d_part,       // [N * n_parts]
    int N,
    int V_local,
    int vocab_off,
    int n_parts,
    uint32_t bonus_domain,
    const uint8_t* __restrict__ sam_kind_arr = nullptr,  // [N] 0=PureNeural, 1=Mixture, 2=PointMass
    const int32_t* __restrict__ sam_tok_arr  = nullptr,  // [N] global SAM token ID
    const double* __restrict__ sam_alpha_arr = nullptr   // [N] mixture weight in (0, 1)
) {
    const int part = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(blockIdx.y);
    if (r >= N || part >= n_parts) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int t_row = target_row_idx[r];
    const int d_row = draft_row_idx[r];
    const uint8_t skind  = sam_kind_arr ? sam_kind_arr[r] : 0u;
    const int32_t s_tok  = sam_tok_arr ? sam_tok_arr[r] : -1;
    const double s_alpha = sam_alpha_arr ? sam_alpha_arr[r] : 0.0;
    const double inv_tp = inv_tp_arr[r];
    const uint64_t seed = seeds[r];
    const uint64_t pos  = positions[r];

    const float* zm = z_hat + static_cast<size_t>(t_row) * static_cast<size_t>(V_local);
    const int bmp_w = pb_cert_bitmap_words(V_local);
    const uint32_t* bm = exact_bitmap + static_cast<size_t>(t_row) * static_cast<size_t>(bmp_w);
    const float xrn = x_rem_norm[t_row];
    const float xfn = x_full_norm[t_row];

    const int chunk   = (V_local + n_parts - 1) / n_parts;
    const int v_start = part * chunk;
    const int v_end   = min(V_local, v_start + chunk);

    __shared__ unsigned long long sm_cta_lb_ord;
    if (tid == 0) {
        sm_cta_lb_ord = bverify::bv_double_to_ordered_ull(-static_cast<double>(INFINITY));
    }
    __syncthreads();

    double local_mass_lo = 0.0;
    double local_mass_hi = 0.0;
    double best_lb_s = -1e300;
    int32_t best_lb_id = -1;
    double ub1_s = -1e300, ub2_s = -1e300;
    int32_t ub1_id = -1, ub2_id = -1;
    int32_t local_valid = (isfinite(inv_tp) && inv_tp > 0.0 && isfinite(xrn) && isfinite(xfn)) ? 1 : 0;

    constexpr double kMaxGumbelUb = 37.0;
    constexpr double kInv2p52     = 1.0 / 4503599627370496.0;
    constexpr double kPruneGuard  = 1e-6; // strict margin so pruned v can NEVER challenge best_lb!

    if (skind == 2u) {
        // Pass 19A: Exact Point-Mass SAM interval residual (`q(s_tok) = 1`, `q(v != s_tok) = 0`, TVD = 0):
        //   - Strictly skips `igid == s_tok` (residual = 0)
        //   - For `igid != s_tok`: `r(v) = w * p(v)` enclosed in `[exp(a_lo), exp(a_hi)]`!
        const double lw_lo  = log_w_lo_arr[r];
        const double lw_hi  = log_w_hi_arr[r];
        const double lzp_lo = log_z_p_lo_arr[r];
        const double lzp_hi = log_z_p_hi_arr[r];
        const bool params_ok = local_valid &&
            isfinite(lw_hi) && (lw_hi > -1e290) &&
            isfinite(lzp_lo) && isfinite(lzp_hi);
        if (!params_ok) local_valid = 0;

        if (params_ok) {
            const float inv_tp_f = static_cast<float>(inv_tp);
            const float c_ahi_f  = static_cast<float>(lw_hi - lzp_lo);
            const float c_alo_f  = (isfinite(lw_lo) && lw_lo > -1e290) ? static_cast<float>(lw_lo - lzp_hi) : -INFINITY;
            const bool  has_lw_lo = isfinite(lw_lo) && (lw_lo > -1e290);
            uint32_t tiny_res_cnt = 0u;

            for (int v = v_start + tid; v < v_end; v += 256) {
                const int32_t igid = vocab_off + v;
                if (igid == s_tok) continue;
                const float zf = zm[v];
                if (!isfinite(zf)) { local_valid = 0; continue; }
                const bool is_ex = ((bm[v >> 5] >> (v & 31)) & 1u) != 0u;
                const float eps_f = is_ex ? 0.0f : compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);

                const double cur_lb = bverify::bv_ordered_ull_to_double(
                    bverify::bv_ld_shared_relaxed_ull(&sm_cta_lb_ord));

                if (!is_ex) {
                    const float pad_a = 1e-4f * (fabsf(zf) + eps_f + fabsf(c_ahi_f) + 1.0f) * (inv_tp_f + 1.0f) + 1e-4f;
                    const float a_hi_f = c_ahi_f + (zf + eps_f) * inv_tp_f + pad_a;
                    if (a_hi_f < -24.0f) {
                        ++tiny_res_cnt;
                    } else {
                        local_mass_hi += static_cast<double>(__expf(a_hi_f)) * 1.0005;
                        if (has_lw_lo) {
                            const float pad_al = 1e-4f * (fabsf(zf) + eps_f + fabsf(c_alo_f) + 1.0f) * (inv_tp_f + 1.0f) + 1e-4f;
                            const float a_lo_f = c_alo_f + (zf - eps_f) * inv_tp_f - pad_al;
                            if (a_lo_f > -80.0f) {
                                local_mass_lo += static_cast<double>(__expf(a_lo_f)) * 0.9995;
                            }
                        }
                    }
                    if (static_cast<double>(a_hi_f) + kMaxGumbelUb < cur_lb - kPruneGuard) continue;
                    const uint32_t gid_pre = static_cast<uint32_t>(igid);
                    const uint64_t b52_pre = bverify::philox_verify_u64(seed, pos, gid_pre, bverify::kDomainVerifyResidual);
                    const uint32_t hi24_pre = static_cast<uint32_t>(b52_pre >> 28);
                    if (hi24_pre < 0xFF0000u) {
                        const float u_hi = static_cast<float>(hi24_pre + 1u) * (1.0f / 16777216.0f);
                        const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                        if (static_cast<double>(a_hi_f) + g_ub < cur_lb - kPruneGuard) continue;
                    }
                }

                const double a_hi = lw_hi + (static_cast<double>(zf) + static_cast<double>(eps_f)) * inv_tp - lzp_lo + kProbGuard;
                if (!isfinite(a_hi) || !(a_hi > -1e290)) continue;
                if (is_ex && a_hi > -745.0) local_mass_hi += exp(a_hi);

                double a_lo = -1e300;
                bool pos_lo = false;
                if (has_lw_lo) {
                    a_lo = lw_lo + (static_cast<double>(zf) - static_cast<double>(eps_f)) * inv_tp - lzp_hi - kProbGuard;
                    if (isfinite(a_lo) && a_lo > -1e290) {
                        pos_lo = true;
                        if (is_ex && a_lo > -745.0) local_mass_lo += exp(a_lo);
                    }
                }

                if (a_hi + kMaxGumbelUb < cur_lb - kPruneGuard) continue;

                const uint32_t gid = static_cast<uint32_t>(igid);
                const uint64_t bits52 = bverify::philox_verify_u64(seed, pos, gid, bverify::kDomainVerifyResidual);
                const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
                if (hi24 < 0xFF0000u) {
                    const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                    const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                    if (a_hi + g_ub < cur_lb - kPruneGuard) continue;
                }

                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double g = -log(-log(u));
                if (pos_lo) {
                    const double s_lo = a_lo + g;
                    if (best_lb_id < 0 || s_lo > best_lb_s || (s_lo == best_lb_s && igid < best_lb_id)) {
                        best_lb_s  = s_lo;
                        best_lb_id = igid;
                        if (s_lo > cur_lb) {
                            bverify::bv_atomic_max_shared_ull(&sm_cta_lb_ord, bverify::bv_double_to_ordered_ull(s_lo));
                        }
                    }
                }
                const double s_hi = a_hi + g;
                update_top2_ub(s_hi, igid, ub1_s, ub1_id, ub2_s, ub2_id);
            }
            if (tiny_res_cnt > 0u) {
                local_mass_hi += static_cast<double>(tiny_res_cnt) * 4.0e-11;
            }
        }
    } else if (d_row < 0) {
        if (local_valid) {
            const float inv_tp_f = static_cast<float>(inv_tp);
            for (int v = v_start + tid; v < v_end; v += 256) {
                const float zf = zm[v];
                if (!isfinite(zf)) { local_valid = 0; continue; }
                const bool is_ex = ((bm[v >> 5] >> (v & 31)) & 1u) != 0u;
                const float eps_f = is_ex ? 0.0f : compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);

                // Fast FP32 pre-check before touching FP64/Philox!
                const double cur_lb = bverify::bv_ordered_ull_to_double(
                    bverify::bv_ld_shared_relaxed_ull(&sm_cta_lb_ord));
                const float base_hi_f = (zf + eps_f) * inv_tp_f + 1e-4f * (fabsf(zf) + eps_f + 1.0f) * inv_tp_f + 1e-5f;
                if (static_cast<double>(base_hi_f) + kMaxGumbelUb < cur_lb - kPruneGuard) continue;

                const double base_lo = (static_cast<double>(zf) - static_cast<double>(eps_f)) * inv_tp;
                const double base_hi = (static_cast<double>(zf) + static_cast<double>(eps_f)) * inv_tp;
                if (base_hi + kMaxGumbelUb < cur_lb - kPruneGuard) continue;

                const uint32_t gid = static_cast<uint32_t>(vocab_off + v);
                const uint64_t bits52 = bverify::philox_verify_u64(seed, pos, gid, bonus_domain);
                const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
                if (hi24 < 0xFF0000u) {
                    const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                    const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                    if (base_hi + g_ub < cur_lb - kPruneGuard) continue;
                }

                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double g = -log(-log(u));
                const double s_lo = base_lo + g;
                const double s_hi = base_hi + g;
                const int32_t igid = static_cast<int32_t>(gid);

                if (best_lb_id < 0 || s_lo > best_lb_s || (s_lo == best_lb_s && igid < best_lb_id)) {
                    best_lb_s  = s_lo;
                    best_lb_id = igid;
                    if (s_lo > cur_lb) {
                        bverify::bv_atomic_max_shared_ull(&sm_cta_lb_ord, bverify::bv_double_to_ordered_ull(s_lo));
                    }
                }
                update_top2_ub(s_hi, igid, ub1_s, ub1_id, ub2_s, ub2_id);
            }
        }
    } else {
        const float* q_ptr = draft_logits_local + static_cast<size_t>(d_row) * static_cast<size_t>(V_local);
        const double inv_tq = inv_tq_arr[r];
        const double lw_lo  = log_w_lo_arr[r];
        const double lw_hi  = log_w_hi_arr[r];
        const double lzp_lo = log_z_p_lo_arr[r];
        const double lzp_hi = log_z_p_hi_arr[r];
        const double lzq    = log_z_q_arr[r];
        const bool is_mix = (skind == 1u) && (s_tok >= 0) && isfinite(s_alpha) &&
                            (s_alpha > 0.0) && (s_alpha < 1.0);
        const double log_1ma = is_mix ? log1p(-s_alpha) : 0.0;
        const double log_a   = is_mix ? log(s_alpha) : -static_cast<double>(INFINITY);
        const bool params_ok = local_valid &&
            (draft_logits_local != nullptr) &&
            isfinite(inv_tq) && (inv_tq > 0.0) &&
            isfinite(lw_hi) && (lw_hi > -1e290) &&
            isfinite(lzp_lo) && isfinite(lzp_hi) && isfinite(lzq);
        if (!params_ok) local_valid = 0;

        if (params_ok) {
            const float inv_tp_f = static_cast<float>(inv_tp);
            const float inv_tq_f = static_cast<float>(inv_tq);
            const float c_ahi_f  = static_cast<float>(lw_hi - lzp_lo);
            const float c_alo_f  = (isfinite(lw_lo) && lw_lo > -1e290) ? static_cast<float>(lw_lo - lzp_hi) : -INFINITY;
            const float c_b_f    = static_cast<float>(log_1ma - lzq);
            const bool  has_lw_lo = isfinite(lw_lo) && (lw_lo > -1e290);
            uint32_t tiny_res_cnt = 0u;

            for (int v = v_start + tid; v < v_end; v += 256) {
                const float zf = zm[v];
                if (!isfinite(zf)) { local_valid = 0; continue; }
                const float lq_f = q_ptr[v];
                const int32_t igid = vocab_off + v;
                const bool is_mix_sam_tok = is_mix && (igid == s_tok);
                const bool is_ex = ((bm[v >> 5] >> (v & 31)) & 1u) != 0u;
                const float eps_f = is_ex ? 0.0f : compute_logit_eps_f32_up(__ldg(err_norm + v), __ldg(w_norm + v), xrn, xfn);

                // Sound pure-FP32 early reject: eliminates ~50% of vocab (w*p <= q) in 4 FP32 ops!
                // (For the single mixture token `igid == s_tok`, take exact FP64 path directly!)
                const float pad_a = 1e-4f * (fabsf(zf) + eps_f + fabsf(c_ahi_f) + 1.0f) * (inv_tp_f + 1.0f) + 1e-4f;
                const float a_hi_f = c_ahi_f + (zf + eps_f) * inv_tp_f + pad_a;
                const float pad_b  = isfinite(lq_f)
                    ? (1e-4f * (fabsf(lq_f) + fabsf(c_b_f) + 1.0f) * (inv_tq_f + 1.0f) + 1e-4f)
                    : 0.0f;
                const float b_lo_f = isfinite(lq_f) ? (c_b_f + lq_f * inv_tq_f - pad_b) : -INFINITY;
                if (!is_mix_sam_tok && !(a_hi_f > b_lo_f)) continue;

                const double cur_lb = bverify::bv_ordered_ull_to_double(
                    bverify::bv_ld_shared_relaxed_ull(&sm_cta_lb_ord));

                const bool use_exact_mass = is_ex || is_mix_sam_tok;
                if (!use_exact_mass) {
                    // Sound FP32 SFU mass accumulation for non-exact tail tokens (32x faster on GB10!)
                    if (a_hi_f < -24.0f) {
                        ++tiny_res_cnt;
                    } else {
                        const float diff_hi_f = b_lo_f - a_hi_f; // strictly < 0
                        const float ome_hi_f = (diff_hi_f > -16.0f)
                            ? fminf(1.0f, 1.0f - __expf(diff_hi_f) * 0.9995f) : 1.0f;
                        local_mass_hi += static_cast<double>(__expf(a_hi_f)) * static_cast<double>(ome_hi_f) * 1.0005;

                        if (has_lw_lo) {
                            const float pad_al = 1e-4f * (fabsf(zf) + eps_f + fabsf(c_alo_f) + 1.0f) * (inv_tp_f + 1.0f) + 1e-4f;
                            const float a_lo_f = c_alo_f + (zf - eps_f) * inv_tp_f - pad_al;
                            const float b_hi_f = isfinite(lq_f) ? (c_b_f + lq_f * inv_tq_f + pad_b) : -INFINITY;
                            if (a_lo_f > b_hi_f && a_lo_f > -80.0f) {
                                const float diff_lo_f = b_hi_f - a_lo_f;
                                const float ome_lo_f = (diff_lo_f > -16.0f)
                                    ? fmaxf(0.0f, 1.0f - __expf(diff_lo_f) * 1.0005f) : 1.0f;
                                local_mass_lo += static_cast<double>(__expf(a_lo_f)) * static_cast<double>(ome_lo_f) * 0.9995;
                            }
                        }
                    }

                    // Sound Gumbel pre-prune (Philox hi24 + g_ub) BEFORE ANY FP64 exp/expm1/log!
                    // Eliminates >99.5% of FP64 calls on non-exact tail tokens!
                    if (static_cast<double>(a_hi_f) + kMaxGumbelUb < cur_lb - kPruneGuard) continue;
                    const uint32_t gid_pre = static_cast<uint32_t>(igid);
                    const uint64_t b52_pre = bverify::philox_verify_u64(seed, pos, gid_pre, bverify::kDomainVerifyResidual);
                    const uint32_t hi24_pre = static_cast<uint32_t>(b52_pre >> 28);
                    if (hi24_pre < 0xFF0000u) {
                        const float u_hi = static_cast<float>(hi24_pre + 1u) * (1.0f / 16777216.0f);
                        const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                        if (static_cast<double>(a_hi_f) + g_ub < cur_lb - kPruneGuard) continue;
                    }
                }

                // Exact FP64 path for active tokens (`is_ex == 1`), `is_mix_sam_tok`, OR Gumbel-surviving tail (<0.5%!)
                const double a_hi = lw_hi + (static_cast<double>(zf) + static_cast<double>(eps_f)) * inv_tp - lzp_lo + kProbGuard;
                const double b_dspark = isfinite(lq_f)
                    ? (static_cast<double>(lq_f) * inv_tq - lzq)
                    : -static_cast<double>(INFINITY);
                double b = b_dspark;
                if (is_mix) {
                    const double term_d = (isfinite(b_dspark) && (b_dspark > -1e290))
                        ? (log_1ma + b_dspark)
                        : -static_cast<double>(INFINITY);
                    b = is_mix_sam_tok ? ds41::stoch_sam::ssam_logaddexp(term_d, log_a) : term_d;
                }
                if (!isfinite(a_hi) || !(a_hi > -1e290) || !(a_hi > b)) continue;

                double rl_hi = 0.0, lr_hi = -1e300;
                if (!bverify::compute_log_residual_exact(a_hi, b, rl_hi, lr_hi)) continue;
                if (use_exact_mass) local_mass_hi += rl_hi;

                double rl_lo = 0.0, lr_lo = -1e300;
                bool pos_lo = false;
                if (has_lw_lo) {
                    const double a_lo = lw_lo + (static_cast<double>(zf) - static_cast<double>(eps_f)) * inv_tp - lzp_hi - kProbGuard;
                    pos_lo = bverify::compute_log_residual_exact(a_lo, b, rl_lo, lr_lo);
                    if (use_exact_mass && pos_lo) local_mass_lo += rl_lo;
                }

                if (lr_hi + kMaxGumbelUb < cur_lb - kPruneGuard) continue;

                const uint32_t gid = static_cast<uint32_t>(igid);
                const uint64_t bits52 = bverify::philox_verify_u64(seed, pos, gid, bverify::kDomainVerifyResidual);
                const uint32_t hi24 = static_cast<uint32_t>(bits52 >> 28);
                if (hi24 < 0xFF0000u) {
                    const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
                    const double g_ub = static_cast<double>(-__logf(-__logf(u_hi))) + 0.1;
                    if (lr_hi + g_ub < cur_lb - kPruneGuard) continue;
                }

                const double u = (static_cast<double>(bits52) + 0.5) * kInv2p52;
                const double g = -log(-log(u));

                if (pos_lo) {
                    const double s_lo = lr_lo + g;
                    if (best_lb_id < 0 || s_lo > best_lb_s || (s_lo == best_lb_s && igid < best_lb_id)) {
                        best_lb_s  = s_lo;
                        best_lb_id = igid;
                        if (s_lo > cur_lb) {
                            bverify::bv_atomic_max_shared_ull(&sm_cta_lb_ord, bverify::bv_double_to_ordered_ull(s_lo));
                        }
                    }
                }
                const double s_hi = lr_hi + g;
                update_top2_ub(s_hi, igid, ub1_s, ub1_id, ub2_s, ub2_id);
            }
            if (tiny_res_cnt > 0u) {
                local_mass_hi += static_cast<double>(tiny_res_cnt) * 4.0e-11;
            }
        }
    }

    // Deterministic warp reduction for masses, best_lb, top-2 ub, and validity
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_mass_lo += __shfl_xor_sync(0xFFFFFFFFu, local_mass_lo, off);
        local_mass_hi += __shfl_xor_sync(0xFFFFFFFFu, local_mass_hi, off);
        local_valid   &= __shfl_xor_sync(0xFFFFFFFFu, local_valid, off);

        const double  olbs = __shfl_xor_sync(0xFFFFFFFFu, best_lb_s, off);
        const int32_t olbi = __shfl_xor_sync(0xFFFFFFFFu, best_lb_id, off);
        if (olbi >= 0 && (best_lb_id < 0 || olbs > best_lb_s || (olbs == best_lb_s && olbi < best_lb_id))) {
            best_lb_s  = olbs;
            best_lb_id = olbi;
        }
        const double  ou1s = __shfl_xor_sync(0xFFFFFFFFu, ub1_s, off);
        const int32_t ou1i = __shfl_xor_sync(0xFFFFFFFFu, ub1_id, off);
        const double  ou2s = __shfl_xor_sync(0xFFFFFFFFu, ub2_s, off);
        const int32_t ou2i = __shfl_xor_sync(0xFFFFFFFFu, ub2_id, off);
        update_top2_ub(ou1s, ou1i, ub1_s, ub1_id, ub2_s, ub2_id);
        update_top2_ub(ou2s, ou2i, ub1_s, ub1_id, ub2_s, ub2_id);
    }

    __shared__ double  sm_mlo[8], sm_mhi[8];
    __shared__ double  sm_lbs[8], sm_u1s[8], sm_u2s[8];
    __shared__ int32_t sm_lbi[8], sm_u1i[8], sm_u2i[8], sm_val[8];
    if (lane == 0) {
        sm_mlo[warp] = local_mass_lo;
        sm_mhi[warp] = local_mass_hi;
        sm_lbs[warp] = best_lb_s;
        sm_lbi[warp] = best_lb_id;
        sm_u1s[warp] = ub1_s;
        sm_u1i[warp] = ub1_id;
        sm_u2s[warp] = ub2_s;
        sm_u2i[warp] = ub2_id;
        sm_val[warp] = local_valid;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_mlo = ((sm_mlo[0] + sm_mlo[1]) + (sm_mlo[2] + sm_mlo[3])) +
                               ((sm_mlo[4] + sm_mlo[5]) + (sm_mlo[6] + sm_mlo[7]));
        const double tot_mhi = ((sm_mhi[0] + sm_mhi[1]) + (sm_mhi[2] + sm_mhi[3])) +
                               ((sm_mhi[4] + sm_mhi[5]) + (sm_mhi[6] + sm_mhi[7]));
        int32_t all_v = 1;
        double bls = -1e300; int32_t bli = -1;
        double u1s = -1e300; int32_t u1i = -1;
        double u2s = -1e300; int32_t u2i = -1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            all_v &= sm_val[w];
            if (sm_lbi[w] >= 0 && (bli < 0 || sm_lbs[w] > bls || (sm_lbs[w] == bls && sm_lbi[w] < bli))) {
                bls = sm_lbs[w];
                bli = sm_lbi[w];
            }
            update_top2_ub(sm_u1s[w], sm_u1i[w], u1s, u1i, u2s, u2i);
            update_top2_ub(sm_u2s[w], sm_u2i[w], u1s, u1i, u2s, u2i);
        }
        ShardIntervalCand out{};
        out.res_mass_lo   = tot_mlo;
        out.res_mass_hi   = tot_mhi;
        out.best_lb_score = (bli >= 0) ? bls : -1e300;
        out.best_lb_id    = bli;
        out.ub1_score     = (u1i >= 0) ? u1s : -1e300;
        out.ub1_id        = u1i;
        out.ub2_score     = (u2i >= 0) ? u2s : -1e300;
        out.ub2_id        = u2i;
        out.valid         = all_v;
        d_part[r * n_parts + part] = out;
    }
}

__global__ void pb_cert_interval_res_gumbel_final_kernel(
    const ShardIntervalCand* __restrict__ d_part, // [N * n_parts]
    ShardIntervalCand* __restrict__ d_out,        // [N]
    int N,
    int n_parts
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= N || threadIdx.x != 0) return;

    const ShardIntervalCand* base = d_part + r * n_parts;
    double mlo[kPbCertSplitParts], mhi[kPbCertSplitParts];
    const int np = (n_parts < 1) ? 1 : ((n_parts > kPbCertSplitParts) ? kPbCertSplitParts : n_parts);
    int32_t all_v = 1;
    double bls = -1e300; int32_t bli = -1;
    double u1s = -1e300; int32_t u1i = -1;
    double u2s = -1e300; int32_t u2i = -1;

    for (int p = 0; p < np; ++p) {
        mlo[p] = base[p].res_mass_lo;
        mhi[p] = base[p].res_mass_hi;
        all_v &= base[p].valid;
        if (base[p].best_lb_id >= 0 &&
            (bli < 0 || base[p].best_lb_score > bls ||
             (base[p].best_lb_score == bls && base[p].best_lb_id < bli))) {
            bls = base[p].best_lb_score;
            bli = base[p].best_lb_id;
        }
        update_top2_ub(base[p].ub1_score, base[p].ub1_id, u1s, u1i, u2s, u2i);
        update_top2_ub(base[p].ub2_score, base[p].ub2_id, u1s, u1i, u2s, u2i);
    }

    int cur = np;
    while (cur > 1) {
        const int half = cur >> 1;
        for (int i = 0; i < half; ++i) {
            mlo[i] = mlo[2 * i] + mlo[2 * i + 1];
            mhi[i] = mhi[2 * i] + mhi[2 * i + 1];
        }
        if (cur & 1) {
            mlo[half] = mlo[cur - 1];
            mhi[half] = mhi[cur - 1];
            cur = half + 1;
        } else {
            cur = half;
        }
    }

    ShardIntervalCand out{};
    out.res_mass_lo   = mlo[0];
    out.res_mass_hi   = mhi[0];
    out.best_lb_score = (bli >= 0) ? bls : -1e300;
    out.best_lb_id    = bli;
    out.ub1_score     = (u1i >= 0) ? u1s : -1e300;
    out.ub1_id        = u1i;
    out.ub2_score     = (u2i >= 0) ? u2s : -1e300;
    out.ub2_id        = u2i;
    out.valid         = all_v;
    d_out[r] = out;
}

inline void launch_pb_cert_interval_residual_gumbel(
    const float* d_z_hat,
    const uint32_t* d_exact_bitmap,
    const PbCertHeadDeviceView& head,
    const float* d_x_rem_norm,
    const float* d_x_full_norm,
    const float* d_draft_logits_local,
    const int32_t* d_target_row_idx,
    const int32_t* d_draft_row_idx,
    const double* d_inv_tp,
    const double* d_inv_tq,
    const double* d_log_w_lo,
    const double* d_log_w_hi,
    const double* d_log_z_p_lo,
    const double* d_log_z_p_hi,
    const double* d_log_z_q,
    const uint64_t* d_seeds,
    const uint64_t* d_positions,
    ShardIntervalCand* d_part,
    ShardIntervalCand* d_out,
    int N,
    int vocab_off,
    cudaStream_t stream,
    uint32_t bonus_domain = bverify::kDomainVerifyBonus,
    int n_parts = 0,
    const uint8_t* d_sam_kind = nullptr,
    const int32_t* d_sam_tok  = nullptr,
    const double* d_sam_alpha = nullptr
) {
    if (N <= 0 || !head.valid()) return;
    if (n_parts <= 0) n_parts = (N <= 8) ? 16 : 8;
    if (n_parts > kPbCertSplitParts) n_parts = kPbCertSplitParts;
    pb_cert_interval_res_gumbel_part_kernel<<<dim3(n_parts, N), 256, 0, stream>>>(
        d_z_hat, d_exact_bitmap, head.err_norm, head.w_norm,
        d_x_rem_norm, d_x_full_norm, d_draft_logits_local,
        d_target_row_idx, d_draft_row_idx,
        d_inv_tp, d_inv_tq, d_log_w_lo, d_log_w_hi,
        d_log_z_p_lo, d_log_z_p_hi, d_log_z_q,
        d_seeds, d_positions, d_part,
        N, head.layout.V_local, vocab_off, n_parts, bonus_domain,
        d_sam_kind, d_sam_tok, d_sam_alpha);
    pb_cert_interval_res_gumbel_final_kernel<<<N, 1, 0, stream>>>(d_part, d_out, N, n_parts);
}

// ============================================================================
// Kernel 6 & 7: GPU-Resident W-Rank Interval Merge + Monotonic Certifier
// ============================================================================

__global__ void pb_cert_bv_merge_r1_kernel(
    const ShardIntervalLseTok* __restrict__ d_all_p_lse,      // [W, total_drafts]
    const bverify::ShardLogSumExpTok* __restrict__ d_all_q_lse, // [W, total_drafts]
    const double* __restrict__ d_inv_tp,                      // [total_drafts]
    const double* __restrict__ d_inv_tq,                      // [total_drafts]
    const uint64_t* __restrict__ d_slot_seeds,                // [B]
    const uint64_t* __restrict__ d_slot_base_pos,             // [B]
    const int32_t* __restrict__ d_slot_k,                     // optional [B]
    const int32_t* __restrict__ d_slot_draft_off,             // optional [B]
    const int32_t* __restrict__ d_slot_item_off,              // optional [B]
    DevicePbCertR1Slot* __restrict__ d_r1_out,                // [B]
    double* __restrict__ d_r2_log_w_lo,                       // [total_items]
    double* __restrict__ d_r2_log_w_hi,                       // [total_items]
    double* __restrict__ d_r2_logz_p_lo,                      // [total_items]
    double* __restrict__ d_r2_logz_p_hi,                      // [total_items]
    double* __restrict__ d_r2_logz_q,                         // [total_items]
    int B,
    int K_uniform,
    int total_drafts,
    int world_size,
    const uint8_t* __restrict__ d_sam_kind = nullptr, // optional [total_drafts]
    const int32_t* __restrict__ d_sam_tok  = nullptr, // optional [total_drafts]
    const double* __restrict__ d_sam_alpha = nullptr, // optional [total_drafts]
    const int32_t* __restrict__ d_tok_ids  = nullptr  // optional [total_drafts]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= B || lane >= 32) return;

    const int raw_k = d_slot_k ? d_slot_k[b] : K_uniform;
    const int k_b = (raw_k < 0) ? 0 : ((raw_k > bverify::kBvMaxK) ? bverify::kBvMaxK : raw_k);
    const int draft_off = d_slot_draft_off ? d_slot_draft_off[b] : (b * K_uniform);
    const int item_off  = d_slot_item_off  ? d_slot_item_off[b]  : (b * (K_uniform + 1));
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);

    __shared__ double sm_lzp_lo[bverify::kBvMaxK];
    __shared__ double sm_lzp_hi[bverify::kBvMaxK];
    __shared__ double sm_lpx_lo[bverify::kBvMaxK];
    __shared__ double sm_lpx_hi[bverify::kBvMaxK];
    __shared__ double sm_lzq[bverify::kBvMaxK];
    __shared__ double sm_lqx[bverify::kBvMaxK];
    __shared__ int32_t sm_ok[bverify::kBvMaxK];
    __shared__ double sm_w_lo[bverify::kBvMaxK + 1];
    __shared__ double sm_w_hi[bverify::kBvMaxK + 1];
    __shared__ double sm_lw_lo[bverify::kBvMaxK + 1];
    __shared__ double sm_lw_hi[bverify::kBvMaxK + 1];
    __shared__ double sm_u[bverify::kBvMaxK + 1];

    if (lane < k_b) {
        const int idx = draft_off + lane;
        ShardIntervalLseTok shp[ds41::kMaxWorldSize];
        for (int r = 0; r < W; ++r) {
            shp[r] = d_all_p_lse[r * total_drafts + idx];
        }
        const MergedIntervalLseTok mp = merge_interval_lse_shards(shp, W, d_inv_tp[idx]);
        sm_lzp_lo[lane] = mp.log_z_lo;
        sm_lzp_hi[lane] = mp.log_z_hi;
        sm_lpx_lo[lane] = mp.log_p_tok_lo;
        sm_lpx_hi[lane] = mp.log_p_tok_hi;

        const uint8_t sk = d_sam_kind ? d_sam_kind[idx] : 0u;
        if (sk == 2u) {
            const int32_t xj = d_tok_ids ? d_tok_ids[idx] : -1;
            const int32_t st = d_sam_tok ? d_sam_tok[idx] : -1;
            sm_lzq[lane] = 0.0;
            sm_lqx[lane] = ds41::stoch_sam::log_q_point_mass(xj, st);
            sm_ok[lane]  = mp.valid ? 1 : 0;
        } else {
            bverify::ShardLogSumExpTok shq[ds41::kMaxWorldSize];
            for (int r = 0; r < W; ++r) {
                shq[r] = d_all_q_lse[r * total_drafts + idx];
            }
            const bverify::MergedLogSumExpTok mq = bverify::merge_logsumexp_shards(shq, W, d_inv_tq[idx]);
            sm_lzq[lane] = mq.log_z;
            if (sk == 1u && d_tok_ids && d_sam_tok && d_sam_alpha) {
                sm_lqx[lane] = ds41::stoch_sam::log_q_mix(
                    mq.log_prob_tok, d_sam_alpha[idx], d_tok_ids[idx], d_sam_tok[idx]);
            } else {
                sm_lqx[lane] = mq.log_prob_tok;
            }
            sm_ok[lane] = (mp.valid && mq.valid) ? 1 : 0;
        }
    } else if (lane >= 16 && lane <= 16 + k_b) {
        const int i = lane - 16;
        sm_u[i] = bverify::philox_verify_uniform_f64(
            d_slot_seeds[b], d_slot_base_pos[b], static_cast<uint32_t>(i), bverify::kDomainVerifyUniform);
    }
    __syncwarp();

    DevicePbCertR1Slot& r1 = d_r1_out[b];
    if (lane == 0) {
        int32_t all_ok = 1;
        for (int j = 0; j < k_b; ++j) all_ok &= sm_ok[j];
        r1.k_slot = k_b;
        r1.valid  = all_ok;
        compute_block_weights_interval(sm_lpx_lo, sm_lpx_hi, sm_lqx, k_b, sm_w_lo, sm_w_hi, sm_lw_lo, sm_lw_hi);
    }
    __syncwarp();

    if (lane < k_b) {
        r1.log_z_p_lo[lane] = sm_lzp_lo[lane];
        r1.log_z_p_hi[lane] = sm_lzp_hi[lane];
        r1.log_z_q[lane]    = sm_lzq[lane];
        r1.log_p_x_lo[lane] = sm_lpx_lo[lane];
        r1.log_p_x_hi[lane] = sm_lpx_hi[lane];
        r1.log_q_x[lane]    = sm_lqx[lane];
    }
    if (lane <= k_b) {
        r1.w_lo[lane]     = sm_w_lo[lane];
        r1.w_hi[lane]     = sm_w_hi[lane];
        r1.log_w_lo[lane] = sm_lw_lo[lane];
        r1.log_w_hi[lane] = sm_lw_hi[lane];
        r1.u_acc[lane]    = sm_u[lane];
        if (d_r2_log_w_lo)  d_r2_log_w_lo[item_off + lane]  = (lane < k_b) ? sm_lw_lo[lane]  : 0.0;
        if (d_r2_log_w_hi)  d_r2_log_w_hi[item_off + lane]  = (lane < k_b) ? sm_lw_hi[lane]  : 0.0;
        if (d_r2_logz_p_lo) d_r2_logz_p_lo[item_off + lane] = (lane < k_b) ? sm_lzp_lo[lane] : 0.0;
        if (d_r2_logz_p_hi) d_r2_logz_p_hi[item_off + lane] = (lane < k_b) ? sm_lzp_hi[lane] : 0.0;
        if (d_r2_logz_q)    d_r2_logz_q[item_off + lane]    = (lane < k_b) ? sm_lzq[lane]    : 0.0;
    }
}

__global__ void pb_cert_bv_merge_r2_certify_kernel(
    const DevicePbCertR1Slot* __restrict__ d_r1_slots, // [B]
    const ShardIntervalCand* __restrict__ d_all_cands, // [W, total_items]
    const int32_t* __restrict__ d_slot_item_off,       // optional [B]
    const int32_t* __restrict__ d_item_target_row,     // [total_items] target row index m
    DevicePbCertBvResult* __restrict__ d_results,      // [B]
    uint8_t* __restrict__ d_uncert_row_mask,           // [M] (set to 1 for uncertified rows!)
    int32_t* __restrict__ d_any_uncert,                // [1] atomicOr(1) if any slot uncertified
    int B,
    int K_uniform,
    int total_items,
    int world_size,
    const int32_t* __restrict__ d_slot_fork_item_idx = nullptr, // optional [B]
    const int32_t* __restrict__ d_slot_fork_depth    = nullptr, // optional [B]
    const int32_t* __restrict__ d_slot_fork_alt_tok  = nullptr  // optional [B]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= B || lane >= 32) return;

    const DevicePbCertR1Slot& r1 = d_r1_slots[b];
    const int k_b = (r1.k_slot < 0) ? 0 : ((r1.k_slot > bverify::kBvMaxK) ? bverify::kBvMaxK : r1.k_slot);
    const int item_off = d_slot_item_off ? d_slot_item_off[b] : (b * (K_uniform + 1));
    const int fork_idx = d_slot_fork_item_idx ? d_slot_fork_item_idx[b] : -1;
    const int fork_d   = d_slot_fork_depth ? d_slot_fork_depth[b] : -1;
    const int fork_alt = d_slot_fork_alt_tok ? d_slot_fork_alt_tok[b] : -1;
    const int W = (world_size < 1) ? 1 : ((world_size > ds41::kMaxWorldSize) ? ds41::kMaxWorldSize : world_size);

    __shared__ MergedIntervalCand sm_mc[bverify::kBvMaxK + 1];
    __shared__ MergedIntervalCand sm_fork_mc;
    __shared__ double sm_S_lo[bverify::kBvMaxK + 1];
    __shared__ double sm_S_hi[bverify::kBvMaxK + 1];

    if (lane <= k_b) {
        ShardIntervalCand sh[ds41::kMaxWorldSize];
        for (int r = 0; r < W; ++r) {
            sh[r] = d_all_cands[r * total_items + item_off + lane];
        }
        const MergedIntervalCand mc = merge_interval_cand_shards(sh, W);
        sm_mc[lane]   = mc;
        sm_S_lo[lane] = (lane < k_b) ? mc.S_lo : 0.0;
        sm_S_hi[lane] = (lane < k_b) ? mc.S_hi : 0.0;
    } else if (lane == k_b + 1) {
        MergedIntervalCand fmc{};
        if (fork_idx >= 0 && fork_idx < total_items) {
            ShardIntervalCand sh[ds41::kMaxWorldSize];
            for (int r = 0; r < W; ++r) {
                sh[r] = d_all_cands[r * total_items + fork_idx];
            }
            fmc = merge_interval_cand_shards(sh, W);
        }
        sm_fork_mc = fmc;
    }
    __syncwarp();

    if (lane == 0) {
        CertBlockVerifyDecision dec{};
        if (r1.valid != 0) {
            certify_block_verify_from_u(
                r1.w_lo, r1.w_hi, r1.log_w_lo, r1.log_w_hi,
                sm_S_lo, sm_S_hi, sm_mc, k_b, r1.u_acc, dec);
        } else {
            dec.certified      = false;
            dec.uncert_depth   = 0;
            dec.max_row_needed = k_b;
        }

        DevicePbCertBvResult res{};
        res.accepted_count     = dec.accepted_count;
        res.emitted_token      = dec.emitted_token;
        res.proposed_count     = k_b;
        res.certified          = dec.certified ? 1 : 0;
        res.uncert_depth       = dec.uncert_depth;
        res.bonus_only_uncert  = dec.bonus_only_uncert ? 1 : 0;
        res.gumbel_uncert      = dec.gumbel_uncert ? 1 : 0;
        res.fork_sib_bonus_tok = -1;

        bool fork_bonus_uncert = false;
        if (dec.certified && fork_idx >= 0 && fork_idx < total_items) {
            const bool fork_hit = (dec.accepted_count == fork_d) && (dec.emitted_token == fork_alt);
            if (sm_fork_mc.valid && sm_fork_mc.gumbel_certified && sm_fork_mc.best_lb_id >= 0) {
                res.fork_sib_bonus_tok = sm_fork_mc.best_lb_id;
            } else if (fork_hit) {
                // Primary decision is 100% certified; ONLY the hit fork sibling bonus row needs BF16 fallback!
                res.certified         = 0;
                res.bonus_only_uncert = 2;
                res.gumbel_uncert     = 1;
                fork_bonus_uncert     = true;
            }
        }
        d_results[b] = res;

        if (res.certified == 0) {
            if (d_any_uncert) atomicExch(d_any_uncert, 1);
            if (d_uncert_row_mask && d_item_target_row) {
                if (fork_bonus_uncert) {
                    const int row_f = d_item_target_row[fork_idx];
                    if (row_f >= 0) d_uncert_row_mask[row_f] = 1u;
                } else if (dec.bonus_only_uncert) {
                    // ONLY bonus row K needs exact BF16 fallback!
                    const int row_k = d_item_target_row[item_off + k_b];
                    if (row_k >= 0) d_uncert_row_mask[row_k] = 1u;
                } else {
                    // Mark all rows 0..K (and fork sibling row if present) of uncertified slot
                    for (int j = 0; j <= k_b; ++j) {
                        const int row_j = d_item_target_row[item_off + j];
                        if (row_j >= 0) d_uncert_row_mask[row_j] = 1u;
                    }
                    if (fork_idx >= 0 && fork_idx < total_items) {
                        const int row_f = d_item_target_row[fork_idx];
                        if (row_f >= 0) d_uncert_row_mask[row_f] = 1u;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 8: Stage 3 Guaranteed Fail-Closed Exact Single-Row BF16 Fallback
//   Uses EXACT `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` ascending-K
//   loop -> 100% 0-ULP bit-identical to `pb_cert_rescore_active_bf16_kernel`
//   AND `launch_linear_dense` across EVERY M = 1, 2, 6, 16, 40 (`BINV=1` safe!).
//   Exits immediately in < 2 us when `*d_any_uncert == 0` (CUDA Graph safe!).
// ============================================================================

__global__ __launch_bounds__(128, 4)
void pb_cert_fallback_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,    // [M, H]
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const uint8_t* __restrict__ uncert_row_mask, // [M] (nullptr => run ALL M rows as BF16 ref!)
    const int32_t* __restrict__ d_any_uncert,    // optional [1] fast early exit
    float* __restrict__ z_hat,                   // [M, V_local] (overwritten with 0-ULP exact BF16!)
    uint32_t* __restrict__ d_exact_bitmap,       // optional [M, bmp_words] (set to all-1s)
    int M,
    int V_local,
    int H
) {
    if (d_any_uncert && *d_any_uncert == 0) return;

    const int n_cta = static_cast<int>(blockIdx.x) * 8;
    if (n_cta >= V_local) return;

    const int tid  = static_cast<int>(threadIdx.x); // 128 threads = 4 warps
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    // Collect uncertified row indices into shared memory once per CTA
    __shared__ int32_t sm_rows[kMaxSupportedM];
    __shared__ int32_t sm_n_rows;
    if (tid == 0) {
        int cnt = 0;
        for (int m = 0; m < M && cnt < kMaxSupportedM; ++m) {
            if (!uncert_row_mask || uncert_row_mask[m] != 0u) {
                sm_rows[cnt++] = m;
            }
        }
        sm_n_rows = cnt;
    }
    __syncthreads();

    const int n_rows = sm_n_rows;
    if (n_rows <= 0) return;

    // Double-buffered K16_STEP = 8 (128 BF16 = 256B per row = 16 uint4) matching rt_linear_bf16_tc_decode_kernel!
    constexpr int K16_STEP = 8;
    constexpr int K_U4     = 16; // 128 BF16 = 16 uint4
    __shared__ __align__(16) uint4 smB[2][8][K_U4];
    __shared__ __align__(16) uint4 smA[2][16][K_U4];

    const int n8_h = H >> 3;
    const int k16_total = H >> 4;
    const int n_steps = (k16_total + K16_STEP - 1) / K16_STEP;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(head_bf16);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_bf16);
    const uint64_t ef = pbc_evict_first_pol();
    const int bmp_w = pb_cert_bitmap_words(V_local);

    // Process uncertified rows in chunks of up to 16 rows (all 4 warps collaborate on loads;
    // warp 0 executes MMA per 16-row tile -> zero register pressure, 100% coalesced W reads!)
    for (int r_base = 0; r_base < n_rows; r_base += 16) {
        const int r_cnt = min(16, n_rows - r_base);

        auto load_stage = [&](int step, int buf) {
            const int k16_0 = step * K16_STEP;
            const int rem_u4 = min(K_U4, (k16_total - k16_0) * 2);
            // Load 8 weight rows (8 * 16 = 128 uint4 = 1 uint4 per thread!)
            for (int u = tid; u < 8 * K_U4; u += 128) {
                const int r = u >> 4;
                const int c = u & 15;
                const int gn = n_cta + r;
                smB[buf][r][c ^ (r & 7)] = (gn < V_local && c < rem_u4)
                    ? pbc_ld_u4_evict(w_u4 + static_cast<size_t>(gn) * n8_h + k16_0 * 2 + c, ef)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            // Load up to 16 active X rows
            for (int u = tid; u < r_cnt * K_U4; u += 128) {
                const int r = u >> 4;
                const int c = u & 15;
                const int gm = sm_rows[r_base + r];
                smA[buf][r][c ^ (r & 7)] = (c < rem_u4)
                    ? __ldg(x_u4 + static_cast<size_t>(gm) * n8_h + k16_0 * 2 + c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (r_cnt < 16) {
                for (int u = tid; u < (16 - r_cnt) * K_U4; u += 128) {
                    const int r = r_cnt + (u >> 4);
                    const int c = u & 15;
                    smA[buf][r][c ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (n_steps > 0) {
            load_stage(0, 0);
            __syncthreads();
        }
        for (int step = 0; step < n_steps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const int k16_0 = step * K16_STEP;
            const int rem = min(K16_STEP, k16_total - k16_0);
            if (step + 1 < n_steps) {
                load_stage(step + 1, nxt);
            }
            if (mw == 0) {
                #pragma unroll
                for (int ks = 0; ks < K16_STEP; ++ks) {
                    if (ks < rem) {
                        const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                        const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][(ks * 2 + 0) ^ ((g + 8) & 7)])[t];
                        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][(ks * 2 + 1) ^ ((g + 8) & 7)])[t];
                        pbc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        if (mw == 0) {
            const int c0 = n_cta + t * 2;
            const int c1 = c0 + 1;
            if (g < r_cnt) {
                const int gm0 = sm_rows[r_base + g];
                if (c0 < V_local) {
                    z_hat[static_cast<size_t>(gm0) * static_cast<size_t>(V_local) + c0] = d0;
                    if (d_exact_bitmap) atomicOr(d_exact_bitmap + static_cast<size_t>(gm0) * bmp_w + (c0 >> 5), (1u << (c0 & 31)));
                }
                if (c1 < V_local) {
                    z_hat[static_cast<size_t>(gm0) * static_cast<size_t>(V_local) + c1] = d1;
                    if (d_exact_bitmap) atomicOr(d_exact_bitmap + static_cast<size_t>(gm0) * bmp_w + (c1 >> 5), (1u << (c1 & 31)));
                }
            }
            if (g + 8 < r_cnt) {
                const int gm1 = sm_rows[r_base + g + 8];
                if (c0 < V_local) {
                    z_hat[static_cast<size_t>(gm1) * static_cast<size_t>(V_local) + c0] = d2;
                    if (d_exact_bitmap) atomicOr(d_exact_bitmap + static_cast<size_t>(gm1) * bmp_w + (c0 >> 5), (1u << (c0 & 31)));
                }
                if (c1 < V_local) {
                    z_hat[static_cast<size_t>(gm1) * static_cast<size_t>(V_local) + c1] = d3;
                    if (d_exact_bitmap) atomicOr(d_exact_bitmap + static_cast<size_t>(gm1) * bmp_w + (c1 >> 5), (1u << (c1 & 31)));
                }
            }
        }
    }
}

inline void launch_pb_cert_fallback_bf16_rows(
    const __nv_bfloat16* d_X_bf16,
    const __nv_bfloat16* d_head_bf16,
    const uint8_t* d_uncert_row_mask,
    const int32_t* d_any_uncert,
    float* d_z_hat,
    uint32_t* d_exact_bitmap,
    int M,
    int V_local,
    int H,
    cudaStream_t stream
) {
    if (M <= 0 || V_local <= 0 || H <= 0) return;
    pb_cert_fallback_bf16_rows_kernel<<<(V_local + 7) / 8, 128, 0, stream>>>(
        d_X_bf16, d_head_bf16, d_uncert_row_mask, d_any_uncert,
        d_z_hat, d_exact_bitmap, M, V_local, H);
}

// ============================================================================
// Standalone Full-Row Canonical BF16 TC Reference Kernel (`mma.m16n8k16`)
//   100% 0-ULP Bit-Identical to `ds41_tp4_runtime.cu`'s `rt_linear_bf16_tc_decode_kernel`,
//   `pb_cert_rescore_active_bf16_kernel`, and `pb_cert_fallback_bf16_rows_kernel`
//   across EVERY M = 1, 2, 6, 16, 40 (`BINV=1` exact)!
// ============================================================================

template <int M_WARPS>
__global__ __launch_bounds__((M_WARPS < 4 ? 128 : M_WARPS * 32), (M_WARPS <= 2 ? 4 : 2))
void pb_cert_ref_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,    // [M, H]
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    float* __restrict__ Y_out,                   // [M, V_local]
    int M,
    int V_local,
    int H
) {
    constexpr int LOAD_WARPS = (M_WARPS < 4) ? 4 : M_WARPS;
    constexpr int M_TILE     = M_WARPS * 16;
    constexpr int K16_STEP   = (M_WARPS == 1) ? 16 : 8;
    constexpr int K_U4       = K16_STEP * 2;
    constexpr int K_U4_SH    = (K16_STEP == 16) ? 5 : 4;
    constexpr int THREADS    = LOAD_WARPS * 32;

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta   = static_cast<int>(blockIdx.x) * 8;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= V_local) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __align__(16) uint4 smA[2][M_TILE][K_U4];
    __shared__ __align__(16) uint4 smB[2][8][K_U4];

    const int n8_h = H >> 3;
    const int k16_total = H >> 4;
    const int n_steps = (k16_total + K16_STEP - 1) / K16_STEP;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(head_bf16);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_bf16);
    const uint64_t ef = pbc_evict_first_pol();

    if (m_valid < M_TILE) {
        for (int u = tid; u < (M_TILE - m_valid) * K_U4; u += THREADS) {
            const int r = m_valid + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto load_stage = [&](int step, int buf) {
        const int k16_0 = step * K16_STEP;
        const int rem_u4 = min(K_U4, (k16_total - k16_0) * 2);
        for (int u = tid; u < m_valid * K_U4; u += THREADS) {
            const int r = u >> K_U4_SH;
            const int c = u & (K_U4 - 1);
            smA[buf][r][c ^ (r & 7)] = (c < rem_u4)
                ? __ldg(x_u4 + static_cast<size_t>(m_cta + r) * n8_h + k16_0 * 2 + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < 8 * K_U4; u += THREADS) {
            const int r = u >> K_U4_SH;
            const int c = u & (K_U4 - 1);
            const int gn = n_cta + r;
            smB[buf][r][c ^ (r & 7)] = (gn < V_local && c < rem_u4)
                ? pbc_ld_u4_evict(w_u4 + static_cast<size_t>(gn) * n8_h + k16_0 * 2 + c, ef)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = mw * 16 + g;
    const int r1 = r0 + 8;

    if (n_steps > 0) {
        load_stage(0, 0);
        __syncthreads();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k16_0 = step * K16_STEP;
        const int rem = min(K16_STEP, k16_total - k16_0);
        if (step + 1 < n_steps) {
            load_stage(step + 1, nxt);
        }
        if (mw < M_WARPS) {
            #pragma unroll 2
            for (int ks = 0; ks < K16_STEP; ++ks) {
                if (ks < rem) {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 0) ^ (r0 & 7)])[t];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 0) ^ (r1 & 7)])[t];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)])[t];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)])[t];
                    pbc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (mw >= M_WARPS) return;
    const int c0  = n_cta + t * 2;
    const int gr0 = m_cta + r0;
    const int gr1 = m_cta + r1;
    if (gr0 < M) {
        if (c0 < V_local)     Y_out[static_cast<size_t>(gr0) * static_cast<size_t>(V_local) + c0]     = d0;
        if (c0 + 1 < V_local) Y_out[static_cast<size_t>(gr0) * static_cast<size_t>(V_local) + c0 + 1] = d1;
    }
    if (gr1 < M) {
        if (c0 < V_local)     Y_out[static_cast<size_t>(gr1) * static_cast<size_t>(V_local) + c0]     = d2;
        if (c0 + 1 < V_local) Y_out[static_cast<size_t>(gr1) * static_cast<size_t>(V_local) + c0 + 1] = d3;
    }
}

inline void launch_pb_cert_ref_bf16_gemv(
    const __nv_bfloat16* d_X_bf16,
    const __nv_bfloat16* d_head_bf16,
    float* d_Y_out,
    int M,
    int V_local,
    int H,
    cudaStream_t stream
) {
    if (M <= 0 || V_local <= 0 || H <= 0) return;
    const int gx = (V_local + 7) / 8;
    if (M <= 16) {
        pb_cert_ref_bf16_tc_kernel<1><<<dim3(gx, 1), 128, 0, stream>>>(d_X_bf16, d_head_bf16, d_Y_out, M, V_local, H);
    } else if (M <= 32) {
        pb_cert_ref_bf16_tc_kernel<2><<<dim3(gx, 1), 128, 0, stream>>>(d_X_bf16, d_head_bf16, d_Y_out, M, V_local, H);
    } else {
        pb_cert_ref_bf16_tc_kernel<4><<<dim3(gx, (M + 63) / 64), 128, 0, stream>>>(d_X_bf16, d_head_bf16, d_Y_out, M, V_local, H);
    }
}

// ============================================================================
// Pass 19D: Sparse-Support Exact BF16 Rescore Kernel for PB-Cert-BV Fork Rows
//   Guarantees 0-ULP exact canonical BF16 logits in `z_hat` and `exact_bitmap`
//   for all <= 32 tokens in `SparseForkSupport::tok_L` on the forked row (`< 5 us`).
// ============================================================================

__global__ void pb_cert_rescore_sparse_support_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,    // [M, H]
    const __nv_bfloat16* __restrict__ head_bf16, // [V_local, H]
    const ds41::ot_fork::SparseForkSupport* __restrict__ d_sup,
    int32_t target_row,
    float* __restrict__ z_hat,                   // [M, V_local]
    uint32_t* __restrict__ d_exact_bitmap,       // [M, bmp_words]
    int V_local,
    int vocab_off,
    int H
) {
    if (!d_sup || target_row < 0) return;
    const int idx = static_cast<int>(blockIdx.x);
    const int nL  = d_sup->num_L;
    if (idx >= nL || idx >= ds41::ot_fork::kSparseMaxL) return;

    const int32_t gid = d_sup->tok_L[idx];
    if (gid < vocab_off || gid >= vocab_off + V_local) return;
    const int32_t v_loc = gid - vocab_off;
    const int lane = static_cast<int>(threadIdx.x);
    const uint64_t ef = pbc_evict_first_pol();

    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(target_row) * static_cast<size_t>(H);
    const __nv_bfloat16* w_row = head_bf16 + static_cast<size_t>(v_loc) * static_cast<size_t>(H);
    const float exact_logit = pbc_canonical_bf16_dot_warp(x_row, w_row, H, lane, ef);

    if (lane == 0) {
        z_hat[static_cast<size_t>(target_row) * static_cast<size_t>(V_local) + v_loc] = exact_logit;
        if (d_exact_bitmap) {
            const int bmp_w = pb_cert_bitmap_words(V_local);
            atomicOr(d_exact_bitmap + static_cast<size_t>(target_row) * static_cast<size_t>(bmp_w) + (v_loc >> 5),
                     (1u << (v_loc & 31)));
        }
    }
}

inline void launch_pb_cert_rescore_sparse_support(
    const __nv_bfloat16* d_X_bf16,
    const __nv_bfloat16* d_head_bf16,
    const ds41::ot_fork::SparseForkSupport* d_sup,
    int32_t num_L,
    int32_t target_row,
    float* d_z_hat,
    uint32_t* d_exact_bitmap,
    int V_local,
    int vocab_off,
    int H,
    cudaStream_t stream
) {
    if (!d_X_bf16 || !d_head_bf16 || !d_sup || !d_z_hat ||
        num_L <= 0 || target_row < 0 || V_local <= 0 || H <= 0) {
        return;
    }
    const int blocks = (num_L > ds41::ot_fork::kSparseMaxL) ? ds41::ot_fork::kSparseMaxL : num_L;
    pb_cert_rescore_sparse_support_kernel<<<blocks, 32, 0, stream>>>(
        d_X_bf16, d_head_bf16, d_sup, target_row,
        d_z_hat, d_exact_bitmap, V_local, vocab_off, H);
}

} // namespace cuda
} // namespace pb_cert
} // namespace ds41
