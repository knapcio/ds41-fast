#ifndef DS41_GLP_KERNEL_CU
#define DS41_GLP_KERNEL_CU

#include "ds41_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ds41::cuda {

// ============================================================================
// kernels/ds41_glp.cu — Opt-in Weightless GLP Rank-1 Row Projection (sm_121a)
//
// Invariants:
//  - alpha == 0.0f: immediate early exit (zero memory writes, 0-ULP no-op).
//  - blockIdx.x >= active_m: immediate early exit (padded graph rows untouched).
//  - Block-wide warp-shuffle FP32 reduction for dot = sum(x[h] * dir[h]),
//    followed by x[h] = fmaf(-alpha * dot, dir[h], x[h]).
// ============================================================================

__device__ __forceinline__ void ds41_glp_project_row_impl(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    if (blockDim.x == 0u || blockDim.x > 1024u) return;
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= active_m) return;
    if (!x || !dir || H <= 0) return;

    float* row = x + static_cast<size_t>(row_idx) * static_cast<size_t>(H);

    float local_sum = 0.0f;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        local_sum = fmaf(row[h], dir[h], local_sum);
    }

    __shared__ float warp_sums[32];
    __shared__ float partial_warp_buf[32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int num_warps = static_cast<int>((blockDim.x + 31u) >> 5);
    const int warp_lanes = min(32, static_cast<int>(blockDim.x) - warp * 32);

    if (warp_lanes == 32) {
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_down_sync(kFullMask, local_sum, offset);
        }
        if (lane == 0) {
            warp_sums[warp] = local_sum;
        }
    } else {
        // Safe partial final warp reduction (avoids out-of-mask shuffle UB when blockDim.x % 32 != 0).
        const unsigned active_mask = __activemask();
        partial_warp_buf[lane] = local_sum;
        __syncwarp(active_mask);
        if (lane == 0) {
            float sum = 0.0f;
            for (int i = 0; i < warp_lanes; ++i) {
                sum += partial_warp_buf[i];
            }
            warp_sums[warp] = sum;
        }
    }
    __syncthreads();

    if (num_warps > 1 && warp == 0) {
        // num_warps > 1 guarantees blockDim.x >= 33, so warp 0 has all 32 lanes active.
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(kFullMask, val, offset);
        }
        if (lane == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();

    const float dot = warp_sums[0];
    const float neg_alpha_dot = -alpha * dot;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        row[h] = fmaf(neg_alpha_dot, dir[h], row[h]);
    }
}

__global__ void ds41_glp_project_rows_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    ds41_glp_project_row_impl(x, dir, active_m, H, alpha);
}

// Device-side active_m variant for canonicalized CUDA Graph buckets
// where *d_active_m is updated via cudaMemcpyAsync before cudaGraphLaunch.
__global__ void ds41_glp_project_rows_devm_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    const int32_t* __restrict__ d_active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    const int active_m = d_active_m ? static_cast<int>(*d_active_m) : 0;
    ds41_glp_project_row_impl(x, dir, active_m, H, alpha);
}

// Clean 256-thread (8 full warps) host launch wrapper for rank-1 GLP projection.
inline cudaError_t launch_ds41_glp_project_rows(
    float* x,
    const float* dir,
    int active_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || active_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_kernel<<<static_cast<unsigned int>(active_m), kBlockThreads, 0, stream>>>(
        x, dir, active_m, H, alpha);
    return cudaGetLastError();
}

// Clean 256-thread host launch wrapper for device-active-M CUDA Graph bucket variant.
inline cudaError_t launch_ds41_glp_project_rows_devm(
    float* x,
    const float* dir,
    const int32_t* d_active_m,
    int bucket_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || bucket_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir || !d_active_m) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_devm_kernel<<<static_cast<unsigned int>(bucket_m), kBlockThreads, 0, stream>>>(
        x, dir, d_active_m, H, alpha);
    return cudaGetLastError();
}

// ============================================================================
// BF16 Rank-1 Row Projection (residual_stream_post_layer & SP Attention o_proj)
//
// Operates in-place on BF16 rows `[active_m, H]` (for 4-stream mHC `[M, 4, H]`,
// launch with `active_m = 4 * M` so every stream is projected independently).
// Invariants:
//  - alpha == 0.0f: immediate early exit (zero kernel launch, 0-ULP no-op).
//  - Deterministic FP32 warp-shuffle dot + __fmaf_rn + __float2bfloat16_rn.
// ============================================================================

__device__ __forceinline__ float ds41_glp_block_reduce_f32(float local_sum) {
    __shared__ float warp_sums[32];
    __shared__ float partial_warp_buf[32];
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int num_warps = static_cast<int>((blockDim.x + 31u) >> 5);
    const int warp_lanes = min(32, static_cast<int>(blockDim.x) - warp * 32);

    if (warp_lanes == 32) {
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_down_sync(kFullMask, local_sum, offset);
        }
        if (lane == 0) {
            warp_sums[warp] = local_sum;
        }
    } else {
        const unsigned active_mask = __activemask();
        partial_warp_buf[lane] = local_sum;
        __syncwarp(active_mask);
        if (lane == 0) {
            float sum = 0.0f;
            for (int i = 0; i < warp_lanes; ++i) {
                sum += partial_warp_buf[i];
            }
            warp_sums[warp] = sum;
        }
    }
    __syncthreads();

    if (num_warps > 1 && warp == 0) {
        constexpr unsigned kFullMask = 0xFFFFFFFFu;
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(kFullMask, val, offset);
        }
        if (lane == 0) {
            warp_sums[0] = val;
        }
    }
    __syncthreads();
    return warp_sums[0];
}

__device__ __forceinline__ void ds41_glp_project_row_bf16_impl(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    if (blockDim.x == 0u || blockDim.x > 1024u) return;
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= active_m) return;
    if (!x || !dir || H <= 0) return;

    __nv_bfloat16* row = x + static_cast<size_t>(row_idx) * static_cast<size_t>(H);

    float local_sum = 0.0f;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        local_sum = __fmaf_rn(__bfloat162float(row[h]), dir[h], local_sum);
    }

    const float dot = ds41_glp_block_reduce_f32(local_sum);
    const float neg_alpha_dot = -alpha * dot;
    if (neg_alpha_dot == 0.0f) return;

    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        row[h] = __float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, dir[h], __bfloat162float(row[h])));
    }
}

// ============================================================================
// BF16-Canonicalized FP32 Rank-1 Row Projection (`hc_fold_pre_engram` o_proj)
//
// Operates in-place on FP32 `d_sub_out_` `[active_m, H]` after Attention AllReduce.
// Canonicalizes input elements via `__bfloat162float(__float2bfloat16_rn(row[h]))`
// before BOTH the dot product and the update, then rounds the output to BF16
// (stored back as exact FP32 of that BF16 value).
// Guarantees 0-ULP bit-exact identity across M<=8 (unrounded FP32), M>=9
// (pre-rounded BF16-in-FP32), SP BF16 path, and all 4 TP4 ranks under BINV=1.
//  - alpha == 0.0f: immediate early exit (zero memory writes, 0-ULP no-op).
// ============================================================================

__device__ __forceinline__ void ds41_glp_project_row_f32_bf16canon_impl(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    if (blockDim.x == 0u || blockDim.x > 1024u) return;
    const int row_idx = static_cast<int>(blockIdx.x);
    if (row_idx >= active_m) return;
    if (!x || !dir || H <= 0) return;

    float* row = x + static_cast<size_t>(row_idx) * static_cast<size_t>(H);

    float local_sum = 0.0f;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        const float x_bf16 = __bfloat162float(__float2bfloat16_rn(row[h]));
        local_sum = __fmaf_rn(x_bf16, dir[h], local_sum);
    }

    const float dot = ds41_glp_block_reduce_f32(local_sum);
    const float neg_alpha_dot = -alpha * dot;

    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        const float x_bf16 = __bfloat162float(__float2bfloat16_rn(row[h]));
        const float updated = (neg_alpha_dot == 0.0f)
            ? x_bf16
            : __bfloat162float(__float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, dir[h], x_bf16)));
        row[h] = updated;
    }
}

__global__ void ds41_glp_project_rows_f32_bf16canon_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    ds41_glp_project_row_f32_bf16canon_impl(x, dir, active_m, H, alpha);
}

__global__ void ds41_glp_project_rows_f32_bf16canon_devm_kernel(
    float* __restrict__ x,
    const float* __restrict__ dir,
    const int32_t* __restrict__ d_active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    const int active_m = d_active_m ? static_cast<int>(*d_active_m) : 0;
    ds41_glp_project_row_f32_bf16canon_impl(x, dir, active_m, H, alpha);
}

// Small batches have too few rows to hide dependent loads. Each thread keeps its
// strided slice across the reduction, preserving the original 256-lane order.
template<int H>
__global__ void ds41_glp_fold_cached(__nv_bfloat16* __restrict__ h4, const float* __restrict__ dir,
                                float alpha) {
    if (alpha == 0.0f) return;
    constexpr int stride = 256;
    static_assert(H % stride == 0);
    constexpr int n = H / stride;
    auto* row = h4 + static_cast<size_t>(blockIdx.x) * (4 * H) + threadIdx.x;
    float x[4][n], d[n], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        d[i] = dir[threadIdx.x + i * stride];
        #pragma unroll
        for (int s = 0; s < 4; ++s) x[s][i] = __bfloat162float(row[s * H + i * stride]);
        const float mean = 0.25f * (x[0][i] + x[1][i] + x[2][i] + x[3][i]);
        sum = __fmaf_rn(mean, d[i], sum);
    }
    const float scale = -alpha * ds41_glp_block_reduce_f32(sum);
    if (scale == 0.0f) return;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            row[s * H + i * stride] = __float2bfloat16_rn(__fmaf_rn(scale, d[i], x[s][i]));
    }
}

template<int H>
__global__ void ds41_glp_oproj_cached(float* __restrict__ x, const float* __restrict__ dir, float alpha) {
    if (alpha == 0.0f) return;
    constexpr int stride = 256;
    static_assert(H % stride == 0);
    constexpr int n = H / stride;
    float* row = x + static_cast<size_t>(blockIdx.x) * H + threadIdx.x;
    float val[n], d[n], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        val[i] = __bfloat162float(__float2bfloat16_rn(row[i * stride]));
        d[i] = dir[threadIdx.x + i * stride];
        sum = __fmaf_rn(val[i], d[i], sum);
    }
    const float scale = -alpha * ds41_glp_block_reduce_f32(sum);
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        row[i * stride] = scale == 0.0f ? val[i] :
            __bfloat162float(__float2bfloat16_rn(__fmaf_rn(scale, d[i], val[i])));
    }
}

inline cudaError_t launch_ds41_glp_project_rows_f32_bf16canon(
    float* x,
    const float* dir,
    int active_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || active_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    if (H == ds41::kHiddenSize && active_m <= 256) {
        ds41_glp_oproj_cached<ds41::kHiddenSize><<<active_m, kBlockThreads, 0, stream>>>(x, dir, alpha);
        return cudaGetLastError();
    }
    ds41_glp_project_rows_f32_bf16canon_kernel<<<static_cast<unsigned int>(active_m), kBlockThreads, 0, stream>>>(
        x, dir, active_m, H, alpha);
    return cudaGetLastError();
}

inline cudaError_t launch_ds41_glp_project_rows_f32_bf16canon_devm(
    float* x,
    const float* dir,
    const int32_t* d_active_m,
    int bucket_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || bucket_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir || !d_active_m) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_f32_bf16canon_devm_kernel<<<static_cast<unsigned int>(bucket_m), kBlockThreads, 0, stream>>>(
        x, dir, d_active_m, H, alpha);
    return cudaGetLastError();
}

// First half of `ds41_glp_project_rows_bf16_kernel`: stores -alpha * dot per row instead of writing the
// projected row. The consumer applies `ds41_glp_apply_bf16` while it loads the row. Same 256 strided
// FMA chains and reduction tree, so the result has the bits of the in-place projection.
template<int H>
__global__ void ds41_glp_row_scale_bf16(const __nv_bfloat16* __restrict__ x, const float* __restrict__ dir,
                                        float alpha, float* __restrict__ out) {
    constexpr int stride = 256;
    static_assert(H % stride == 0);
    const __nv_bfloat16* row = x + static_cast<size_t>(blockIdx.x) * H + threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < H / stride; ++i)
        sum = __fmaf_rn(__bfloat162float(row[i * stride]), __ldg(dir + threadIdx.x + i * stride), sum);
    const float scale = -alpha * ds41_glp_block_reduce_f32(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = scale;
}

__global__ void ds41_glp_project_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dir,
    int active_m,
    int H,
    float alpha
) {
    ds41_glp_project_row_bf16_impl(x, dir, active_m, H, alpha);
}

__global__ void ds41_glp_project_rows_bf16_devm_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ dir,
    const int32_t* __restrict__ d_active_m,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    const int active_m = d_active_m ? static_cast<int>(*d_active_m) : 0;
    ds41_glp_project_row_bf16_impl(x, dir, active_m, H, alpha);
}

// ============================================================================
// BF16 4-Stream mHC Mean-Broadcast Projection (`hc_fold_pre_engram`, GLP v3)
//
// Operates in-place on 4-stream mHC state `[active_tokens, 4, H]` BF16:
//   h_mean[h] = 0.25 * (h4[t,0,h] + h4[t,1,h] + h4[t,2,h] + h4[t,3,h])
//   dot       = sum_h (h_mean[h] * dir[h])
//   h4[t,s,h] = bf16_rn(h4[t,s,h] - alpha * dot * dir[h])  for s in {0,1,2,3}
// ============================================================================

__device__ __forceinline__ void ds41_glp_project_mhc4_mean_bf16_impl(
    __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ dir,
    int active_tokens,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    if (blockDim.x == 0u || blockDim.x > 1024u) return;
    const int tok_idx = static_cast<int>(blockIdx.x);
    if (tok_idx >= active_tokens) return;
    if (!h4 || !dir || H <= 0) return;

    __nv_bfloat16* s0 = h4 + (static_cast<size_t>(tok_idx) * 4u + 0u) * static_cast<size_t>(H);
    __nv_bfloat16* s1 = h4 + (static_cast<size_t>(tok_idx) * 4u + 1u) * static_cast<size_t>(H);
    __nv_bfloat16* s2 = h4 + (static_cast<size_t>(tok_idx) * 4u + 2u) * static_cast<size_t>(H);
    __nv_bfloat16* s3 = h4 + (static_cast<size_t>(tok_idx) * 4u + 3u) * static_cast<size_t>(H);

    float local_sum = 0.0f;
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        const float mean_h = 0.25f * (
            __bfloat162float(s0[h]) + __bfloat162float(s1[h]) +
            __bfloat162float(s2[h]) + __bfloat162float(s3[h]));
        local_sum = __fmaf_rn(mean_h, dir[h], local_sum);
    }

    const float dot = ds41_glp_block_reduce_f32(local_sum);
    const float neg_alpha_dot = -alpha * dot;
    if (neg_alpha_dot == 0.0f) return;

    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        const float d = dir[h];
        s0[h] = __float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, d, __bfloat162float(s0[h])));
        s1[h] = __float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, d, __bfloat162float(s1[h])));
        s2[h] = __float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, d, __bfloat162float(s2[h])));
        s3[h] = __float2bfloat16_rn(__fmaf_rn(neg_alpha_dot, d, __bfloat162float(s3[h])));
    }
}

__global__ void ds41_glp_project_mhc4_mean_bf16_kernel(
    __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ dir,
    int active_tokens,
    int H,
    float alpha
) {
    ds41_glp_project_mhc4_mean_bf16_impl(h4, dir, active_tokens, H, alpha);
}

__global__ void ds41_glp_project_mhc4_mean_bf16_devm_kernel(
    __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ dir,
    const int32_t* __restrict__ d_active_tokens,
    int H,
    float alpha
) {
    if (alpha == 0.0f) return;
    const int active_tokens = d_active_tokens ? static_cast<int>(*d_active_tokens) : 0;
    ds41_glp_project_mhc4_mean_bf16_impl(h4, dir, active_tokens, H, alpha);
}

inline cudaError_t launch_ds41_glp_project_rows_bf16(
    __nv_bfloat16* x,
    const float* dir,
    int active_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || active_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_bf16_kernel<<<static_cast<unsigned int>(active_m), kBlockThreads, 0, stream>>>(
        x, dir, active_m, H, alpha);
    return cudaGetLastError();
}

inline cudaError_t launch_ds41_glp_project_rows_bf16_devm(
    __nv_bfloat16* x,
    const float* dir,
    const int32_t* d_active_m,
    int bucket_m,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || bucket_m <= 0 || H <= 0) return cudaSuccess;
    if (!x || !dir || !d_active_m) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_rows_bf16_devm_kernel<<<static_cast<unsigned int>(bucket_m), kBlockThreads, 0, stream>>>(
        x, dir, d_active_m, H, alpha);
    return cudaGetLastError();
}

inline cudaError_t launch_ds41_glp_project_mhc4_mean_bf16(
    __nv_bfloat16* h4,
    const float* dir,
    int active_tokens,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || active_tokens <= 0 || H <= 0) return cudaSuccess;
    if (!h4 || !dir) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    if (H == ds41::kHiddenSize && active_tokens <= 256) {
        ds41_glp_fold_cached<ds41::kHiddenSize><<<active_tokens, kBlockThreads, 0, stream>>>(h4, dir, alpha);
        return cudaGetLastError();
    }
    ds41_glp_project_mhc4_mean_bf16_kernel<<<static_cast<unsigned int>(active_tokens), kBlockThreads, 0, stream>>>(
        h4, dir, active_tokens, H, alpha);
    return cudaGetLastError();
}

inline cudaError_t launch_ds41_glp_project_mhc4_mean_bf16_devm(
    __nv_bfloat16* h4,
    const float* dir,
    const int32_t* d_active_tokens,
    int bucket_tokens,
    int H,
    float alpha,
    cudaStream_t stream = nullptr
) {
    if (alpha == 0.0f || bucket_tokens <= 0 || H <= 0) return cudaSuccess;
    if (!h4 || !dir || !d_active_tokens) return cudaErrorInvalidValue;
    constexpr int kBlockThreads = 256;
    ds41_glp_project_mhc4_mean_bf16_devm_kernel<<<static_cast<unsigned int>(bucket_tokens), kBlockThreads, 0, stream>>>(
        h4, dir, d_active_tokens, H, alpha);
    return cudaGetLastError();
}

} // namespace ds41::cuda

#endif // DS41_GLP_KERNEL_CU
