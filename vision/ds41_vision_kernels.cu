// ============================================================================
// vision/ds41_vision_kernels.cu — Clean-Room Blackwell (sm_121a) BF16 CUDA
//                                 Runtime for DeepSeek-V4.1-Flash-1214 Vision
//                                 (32-Layer ViT + 3x3 Aligner + Span Builder)
//
// Matches `deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/vision.py` equation
// for equation:
//   - Linear patch_embed [588 -> 1024] + bias (no learned pos_emb)
//   - Split-half 2D RoPE (rope_dim=32, theta=10000, [h_freqs(16) | w_freqs(16)])
//   - 32 pre-norm blocks: RMSNorm(1e-6), QKV+bias, 16x64 bidirectional FA2
//     (scalar, or on the tensor cores with DS41_VISION_VIT_MMA=1),
//     Wo+bias, RMSNorm(1e-6), SwiGLU MLP (w1 [5632,1024], w2 [1024,2816])
//   - Final RMSNorm(1e-6) + 3x3 zero-padded unfold (c, dr, dc) -> [N, 9216]
//   - 2-layer GELU(erf) Aligner [9216 -> 5120 -> 5120] + bias
//   - Span assembly: [image_start] + ([img]*w + [image_newline])*h + [image_end]
// ============================================================================

#include "ds41_vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace ds41::vision {

namespace {

inline bool fail_msg(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    else std::fprintf(stderr, "[ds41_vision] %s\n", msg.c_str());
    return false;
}

inline size_t a256(size_t v) noexcept { return (v + 255u) & ~size_t(255u); }

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// 1. Cast FP32 -> BF16 (round-to-nearest-even)
__global__ void cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t n
) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// 2. Add 1D bias [cols] to [rows, cols] BF16 in-place
__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows, uint32_t cols
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const size_t idx = size_t(r) * cols + c;
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
}

// 3. Residual add with optional bias: dst[r,c] += x[r,c] + (bias ? bias[c] : 0)
__global__ void add_bias_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows, uint32_t cols
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const size_t idx = size_t(r) * cols + c;
    float v = __bfloat162float(x[idx]);
    if (bias) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(bias[c])));
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + v);
}

// 3b. Fused FP32-branch BF16-round + optional bias + residual add + RMSNorm (saves 128 HBM passes/image in TP4!)
__global__ __launch_bounds__(256)
void add_f32_bias_residual_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ x_inout,       // [rows, width] residual stream (updated in-place)
    const float* __restrict__ branch_f32,      // [rows, width] AllReduced FP32 partial sum
    const __nv_bfloat16* __restrict__ bias,    // [width] optional bias
    const __nv_bfloat16* __restrict__ norm_w,  // [width] next RMSNorm weight
    __nv_bfloat16* __restrict__ norm_out,      // [rows, width] normalized output
    uint32_t rows, uint32_t width, float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __nv_bfloat16* xr       = x_inout + size_t(row) * width;
    const float*   br       = branch_f32 + size_t(row) * width;
    __nv_bfloat16* yr       = norm_out + size_t(row) * width;

    float sq = 0.0f;
    for (uint32_t i = tid; i < width; i += blockDim.x) {
        // Match exact bias-after-BF16-round semantics of add_bias_residual_bf16_kernel
        float bv = __bfloat162float(__float2bfloat16_rn(br[i]));
        if (bias) bv = __bfloat162float(__float2bfloat16_rn(bv + __bfloat162float(bias[i])));
        const __nv_bfloat16 sum_bf = __float2bfloat16_rn(__bfloat162float(xr[i]) + bv);
        xr[i] = sum_bf;
        const float xf = __bfloat162float(sum_bf);
        sq = fmaf(xf, xf, sq);
    }
    sq = warp_sum_f32(sq);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm[0] = rsqrtf(t / float(width) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    for (uint32_t i = tid; i < width; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn((__bfloat162float(xr[i]) * inv_rms) * __bfloat162float(norm_w[i]));
    }
}

// 3c. FP32 -> BF16 round + optional 1D bias add (used after aligner.w2 AllReduce)
__global__ void cast_f32_add_bias_bf16_kernel(
    const float* __restrict__ src_f32,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst,
    uint32_t rows, uint32_t cols
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const size_t idx = size_t(r) * cols + c;
    float v = __bfloat162float(__float2bfloat16_rn(src_f32[idx]));
    if (bias) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(bias[c])));
    dst[idx] = __float2bfloat16_rn(v);
}

// 4. Split-half 2D RoPE cos/sin table [n_h * n_w, 32] FP32
//    j in [0..15]: r * inv_freq[j]; j in [16..31]: c * inv_freq[j - 16]
//    inv_freq[k] = 1 / theta^(2k / 32)
__global__ void rope_cos_sin_2d_1214_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    uint32_t n_h, uint32_t n_w, float theta
) {
    constexpr uint32_t ROPE_DIM = VisionConfig1214::kRopeDim; // 32
    constexpr uint32_t HALF = ROPE_DIM / 2u;                  // 16
    const uint32_t L = n_h * n_w;
    const uint32_t patch = blockIdx.x * 8u + (threadIdx.x >> 5u);
    const uint32_t j     = threadIdx.x & 31u; // 0..31
    if (patch >= L) return;

    const uint32_t r = patch / n_w;
    const uint32_t c = patch - r * n_w;
    const uint32_t k = (j < HALF) ? j : (j - HALF);
    const float inv_freq = static_cast<float>(1.0 / pow(double(theta), double(2u * k) / double(ROPE_DIM)));
    const float pos = (j < HALF) ? float(r) : float(c);
    float s_v = 0.0f, c_v = 0.0f;
    sincosf(pos * inv_freq, &s_v, &c_v);
    cos_out[size_t(patch) * ROPE_DIM + j] = c_v;
    sin_out[size_t(patch) * ROPE_DIM + j] = s_v;
}

// 5. FP32-accumulating RMSNorm [rows, width] BF16 (width multiple of 8, e.g. 1024)
__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows, uint32_t width, float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* xr = x + size_t(row) * width;
    __nv_bfloat16* yr = out + size_t(row) * width;

    float sq = 0.0f;
    for (uint32_t i = tid; i < width; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f32(sq);
    __shared__ float sm[8];
    if (lane == 0u) sm[warp] = sq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm[0] = rsqrtf(t / float(width) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    for (uint32_t i = tid; i < width; i += blockDim.x) {
        yr[i] = __float2bfloat16_rn((__bfloat162float(xr[i]) * inv_rms) * __bfloat162float(w[i]));
    }
}

// 6. QKV bias + split [L, 3072] -> Q,K,V [16, L, 64] + split-half 2D RoPE on Q,K
__global__ __launch_bounds__(256)
void qkv_bias_split_rope_1214_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [L, 3072]
    const __nv_bfloat16* __restrict__ qkv_bias, // [3072] (nullable)
    const float* __restrict__ cos_tbl,          // [L, 32]
    const float* __restrict__ sin_tbl,          // [L, 32]
    __nv_bfloat16* __restrict__ q_h,            // [16, L, 64]
    __nv_bfloat16* __restrict__ k_h,            // [16, L, 64]
    __nv_bfloat16* __restrict__ v_h,            // [16, L, 64]
    uint32_t L
) {
    constexpr uint32_t NH = VisionConfig1214::kNumHeads; // 16
    constexpr uint32_t HD = VisionConfig1214::kHeadDim;  // 64
    constexpr uint32_t HALF = HD / 2u;                   // 32
    constexpr uint32_t H = NH * HD;                      // 1024
    constexpr uint32_t QKV_STRIDE = 3u * H;              // 3072

    const uint32_t patch = blockIdx.x;
    if (patch >= L) return;

    const __nv_bfloat16* row = qkv + size_t(patch) * QKV_STRIDE;
    const float* cp = cos_tbl + size_t(patch) * HALF;
    const float* sp = sin_tbl + size_t(patch) * HALF;

    // 16 heads * 32 pairs = 512 pairs per patch (2 iterations for 256 threads)
    constexpr uint32_t TOTAL_PAIRS = NH * HALF;
    for (uint32_t idx = threadIdx.x; idx < TOTAL_PAIRS; idx += blockDim.x) {
        const uint32_t h = idx >> 5u;   // 0..15
        const uint32_t j = idx & 31u;   // 0..31
        const uint32_t o1 = h * HD + j;
        const uint32_t o2 = o1 + HALF;
        const float c = cp[j];
        const float s = sp[j];

        auto load_b = [&](uint32_t base_off, uint32_t col) -> float {
            const uint32_t k = base_off + col;
            float v = __bfloat162float(row[k]);
            if (qkv_bias) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(qkv_bias[k])));
            return v;
        };

        const float q1 = load_b(0u, o1), q2 = load_b(0u, o2);
        const float k1 = load_b(H,  o1), k2 = load_b(H,  o2);
        const float v1 = load_b(2u * H, o1), v2 = load_b(2u * H, o2);

        const size_t dst_base = (size_t(h) * L + patch) * HD;
        q_h[dst_base + j]        = __float2bfloat16_rn(q1 * c - q2 * s);
        q_h[dst_base + j + HALF] = __float2bfloat16_rn(q2 * c + q1 * s);
        k_h[dst_base + j]        = __float2bfloat16_rn(k1 * c - k2 * s);
        k_h[dst_base + j + HALF] = __float2bfloat16_rn(k2 * c + k1 * s);
        v_h[dst_base + j]        = __float2bfloat16_rn(v1);
        v_h[dst_base + j + HALF] = __float2bfloat16_rn(v2);
    }
}

// 6b. Sharded QKV bias + split [L, 3 * local_qkv_dim] -> Q,K,V [local_heads, L, 64] + split-half 2D RoPE
__global__ __launch_bounds__(256)
void qkv_bias_split_rope_sharded_kernel(
    const __nv_bfloat16* __restrict__ qkv,      // [L, 3 * local_heads * 64]
    const __nv_bfloat16* __restrict__ qkv_bias, // [3 * local_heads * 64] (nullable)
    const float* __restrict__ cos_tbl,          // [L, 32]
    const float* __restrict__ sin_tbl,          // [L, 32]
    __nv_bfloat16* __restrict__ q_h,            // [local_heads, L, 64]
    __nv_bfloat16* __restrict__ k_h,            // [local_heads, L, 64]
    __nv_bfloat16* __restrict__ v_h,            // [local_heads, L, 64]
    uint32_t L, uint32_t local_heads
) {
    constexpr uint32_t HD   = VisionConfig1214::kHeadDim; // 64
    constexpr uint32_t HALF = HD / 2u;                    // 32
    const uint32_t H          = local_heads * HD;
    const uint32_t QKV_STRIDE = 3u * H;

    const uint32_t patch = blockIdx.x;
    if (patch >= L) return;

    const __nv_bfloat16* row = qkv + size_t(patch) * QKV_STRIDE;
    const float* cp = cos_tbl + size_t(patch) * HALF;
    const float* sp = sin_tbl + size_t(patch) * HALF;

    const uint32_t total_pairs = local_heads * HALF;
    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const uint32_t h  = idx >> 5u;
        const uint32_t j  = idx & 31u;
        const uint32_t o1 = h * HD + j;
        const uint32_t o2 = o1 + HALF;
        const float c = cp[j];
        const float s = sp[j];

        auto load_b = [&](uint32_t base_off, uint32_t col) -> float {
            const uint32_t k = base_off + col;
            float v = __bfloat162float(row[k]);
            if (qkv_bias) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(qkv_bias[k])));
            return v;
        };

        const float q1 = load_b(0u, o1),     q2 = load_b(0u, o2);
        const float k1 = load_b(H, o1),      k2 = load_b(H, o2);
        const float v1 = load_b(2u * H, o1), v2 = load_b(2u * H, o2);

        const size_t dst_base = (size_t(h) * L + patch) * HD;
        q_h[dst_base + j]        = __float2bfloat16_rn(q1 * c - q2 * s);
        q_h[dst_base + j + HALF] = __float2bfloat16_rn(q2 * c + q1 * s);
        k_h[dst_base + j]        = __float2bfloat16_rn(k1 * c - k2 * s);
        k_h[dst_base + j + HALF] = __float2bfloat16_rn(k2 * c + k1 * s);
        v_h[dst_base + j]        = __float2bfloat16_rn(v1);
        v_h[dst_base + j + HALF] = __float2bfloat16_rn(v2);
    }
}

// 6c. Sharded Q/K/V separate buffers [L, local_qkv_dim] each -> Q,K,V [local_heads, L, 64] + 2D RoPE
//     Used when binding TP4 slices zero-copy from replicated packs (no extra weight copy).
__global__ __launch_bounds__(256)
void qkv_bias_split_rope_parts_sharded_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ v_bias,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_h,
    __nv_bfloat16* __restrict__ k_h,
    __nv_bfloat16* __restrict__ v_h,
    uint32_t L, uint32_t local_heads
) {
    constexpr uint32_t HD   = VisionConfig1214::kHeadDim; // 64
    constexpr uint32_t HALF = HD / 2u;                    // 32
    const uint32_t H = local_heads * HD;

    const uint32_t patch = blockIdx.x;
    if (patch >= L) return;

    const __nv_bfloat16* qr = q_in + size_t(patch) * H;
    const __nv_bfloat16* kr = k_in + size_t(patch) * H;
    const __nv_bfloat16* vr = v_in + size_t(patch) * H;
    const float* cp = cos_tbl + size_t(patch) * HALF;
    const float* sp = sin_tbl + size_t(patch) * HALF;

    const uint32_t total_pairs = local_heads * HALF;
    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const uint32_t h  = idx >> 5u;
        const uint32_t j  = idx & 31u;
        const uint32_t o1 = h * HD + j;
        const uint32_t o2 = o1 + HALF;
        const float c = cp[j];
        const float s = sp[j];

        auto load_p = [](const __nv_bfloat16* src, const __nv_bfloat16* b, uint32_t col) -> float {
            float v = __bfloat162float(src[col]);
            if (b) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(b[col])));
            return v;
        };

        const float q1 = load_p(qr, q_bias, o1), q2 = load_p(qr, q_bias, o2);
        const float k1 = load_p(kr, k_bias, o1), k2 = load_p(kr, k_bias, o2);
        const float v1 = load_p(vr, v_bias, o1), v2 = load_p(vr, v_bias, o2);

        const size_t dst_base = (size_t(h) * L + patch) * HD;
        q_h[dst_base + j]        = __float2bfloat16_rn(q1 * c - q2 * s);
        q_h[dst_base + j + HALF] = __float2bfloat16_rn(q2 * c + q1 * s);
        k_h[dst_base + j]        = __float2bfloat16_rn(k1 * c - k2 * s);
        k_h[dst_base + j + HALF] = __float2bfloat16_rn(k2 * c + k1 * s);
        v_h[dst_base + j]        = __float2bfloat16_rn(v1);
        v_h[dst_base + j + HALF] = __float2bfloat16_rn(v2);
    }
}

// 7. Bidirectional Non-Causal FlashAttention-2 for head_dim = 64, n_heads = 16
//    One warp per query token (4 warps = 128 threads per CTA = 4 queries per CTA),
//    32 lanes hold 2 dims each (d0 = lane, d1 = lane + 32), shared-memory tiled K/V (TILE_K = 32).
__global__ __launch_bounds__(128)
void flash_attn_noncausal_d64_kernel(
    const __nv_bfloat16* __restrict__ q_h, // [16, L, 64]
    const __nv_bfloat16* __restrict__ k_h, // [16, L, 64]
    const __nv_bfloat16* __restrict__ v_h, // [16, L, 64]
    __nv_bfloat16* __restrict__ out,       // [L, 1024]
    uint32_t L,
    uint32_t q_begin,                      // query rows [q_begin, q_end); keys and values are always all L rows
    uint32_t q_end
) {
    constexpr uint32_t NH = VisionConfig1214::kNumHeads; // 16
    constexpr uint32_t HD = VisionConfig1214::kHeadDim;  // 64
    constexpr uint32_t TILE_K = 32u;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)

    const uint32_t head = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u; // 0..3
    const uint32_t lane = threadIdx.x & 31u; // 0..31
    const uint32_t qi   = q_begin + blockIdx.x * 4u + warp;

    const __nv_bfloat16* q_head = q_h + size_t(head) * L * HD;
    const __nv_bfloat16* k_head = k_h + size_t(head) * L * HD;
    const __nv_bfloat16* v_head = v_h + size_t(head) * L * HD;

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < q_end) {
        q0 = __bfloat162float(q_head[size_t(qi) * HD + lane]);
        q1 = __bfloat162float(q_head[size_t(qi) * HD + lane + 32u]);
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    __shared__ __nv_bfloat16 sm_k[TILE_K][HD];
    __shared__ __nv_bfloat16 sm_v[TILE_K][HD];

    for (uint32_t kb = 0u; kb < L; kb += TILE_K) {
        const uint32_t tile_n = (kb + TILE_K <= L) ? TILE_K : (L - kb);
        // Cooperative load of K and V tile (128 threads load 32 * 64 = 2048 elems -> 16 elems/thread)
        for (uint32_t idx = threadIdx.x; idx < tile_n * HD; idx += 128u) {
            const uint32_t r = idx >> 6u;
            const uint32_t c = idx & 63u;
            sm_k[r][c] = k_head[size_t(kb + r) * HD + c];
            sm_v[r][c] = v_head[size_t(kb + r) * HD + c];
        }
        __syncthreads();

        if (qi < q_end) {
            for (uint32_t j = 0u; j < tile_n; ++j) {
                const float k0 = __bfloat162float(sm_k[j][lane]);
                const float k1 = __bfloat162float(sm_k[j][lane + 32u]);
                const float dot = warp_sum_f32(fmaf(q0, k0, q1 * k1)) * SCALE;
                const float m_new = fmaxf(m_i, dot);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                const float v0 = __bfloat162float(sm_v[j][lane]);
                const float v1 = __bfloat162float(sm_v[j][lane + 32u]);
                o0 = fmaf(o0, alpha, p * v0);
                o1 = fmaf(o1, alpha, p * v1);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < q_end) {
        // `out` is reused scratch. A NaN or Inf score leaves l_i NaN: write zeros instead of skipping the row.
        const bool  has_sum = l_i > 0.0f;
        const float inv_l   = has_sum ? 1.0f / l_i : 0.0f;
        __nv_bfloat16* dst = out + size_t(qi) * (NH * HD) + size_t(head) * HD;
        dst[lane]       = __float2bfloat16_rn(has_sum ? o0 * inv_l : 0.0f);
        dst[lane + 32u] = __float2bfloat16_rn(has_sum ? o1 * inv_l : 0.0f);
    }
}

// 7b. Sharded Bidirectional Non-Causal FlashAttention-2 for head_dim = 64, local_heads in {4, 16}
__global__ __launch_bounds__(128)
void flash_attn_noncausal_d64_sharded_kernel(
    const __nv_bfloat16* __restrict__ q_h, // [local_heads, L, 64]
    const __nv_bfloat16* __restrict__ k_h, // [local_heads, L, 64]
    const __nv_bfloat16* __restrict__ v_h, // [local_heads, L, 64]
    __nv_bfloat16* __restrict__ out,       // [L, local_heads * 64]
    uint32_t L, uint32_t local_heads
) {
    constexpr uint32_t HD = VisionConfig1214::kHeadDim; // 64
    constexpr uint32_t TILE_K = 32u;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)

    const uint32_t head = blockIdx.y;
    if (head >= local_heads) return;
    const uint32_t warp = threadIdx.x >> 5u; // 0..3
    const uint32_t lane = threadIdx.x & 31u; // 0..31
    const uint32_t qi   = blockIdx.x * 4u + warp;

    const __nv_bfloat16* q_head = q_h + size_t(head) * L * HD;
    const __nv_bfloat16* k_head = k_h + size_t(head) * L * HD;
    const __nv_bfloat16* v_head = v_h + size_t(head) * L * HD;

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < L) {
        q0 = __bfloat162float(q_head[size_t(qi) * HD + lane]);
        q1 = __bfloat162float(q_head[size_t(qi) * HD + lane + 32u]);
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    __shared__ __nv_bfloat16 sm_k[TILE_K][HD];
    __shared__ __nv_bfloat16 sm_v[TILE_K][HD];

    for (uint32_t kb = 0u; kb < L; kb += TILE_K) {
        const uint32_t tile_n = (kb + TILE_K <= L) ? TILE_K : (L - kb);
        for (uint32_t idx = threadIdx.x; idx < tile_n * HD; idx += 128u) {
            const uint32_t r = idx >> 6u;
            const uint32_t c = idx & 63u;
            sm_k[r][c] = k_head[size_t(kb + r) * HD + c];
            sm_v[r][c] = v_head[size_t(kb + r) * HD + c];
        }
        __syncthreads();

        if (qi < L) {
            for (uint32_t j = 0u; j < tile_n; ++j) {
                const float k0 = __bfloat162float(sm_k[j][lane]);
                const float k1 = __bfloat162float(sm_k[j][lane + 32u]);
                const float dot = warp_sum_f32(fmaf(q0, k0, q1 * k1)) * SCALE;
                const float m_new = fmaxf(m_i, dot);
                const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                const float v0 = __bfloat162float(sm_v[j][lane]);
                const float v1 = __bfloat162float(sm_v[j][lane + 32u]);
                o0 = fmaf(o0, alpha, p * v0);
                o1 = fmaf(o1, alpha, p * v1);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        // `out` is reused scratch. A NaN or Inf score leaves l_i NaN: write zeros instead of skipping the row.
        const bool  has_sum = l_i > 0.0f;
        const float inv_l   = has_sum ? 1.0f / l_i : 0.0f;
        __nv_bfloat16* dst = out + size_t(qi) * (local_heads * HD) + size_t(head) * HD;
        dst[lane]       = __float2bfloat16_rn(has_sum ? o0 * inv_l : 0.0f);
        dst[lane + 32u] = __float2bfloat16_rn(has_sum ? o1 * inv_l : 0.0f);
    }
}

// 7c. Tensor-core ViT attention for head_dim = 64 (DS41_VISION_VIT_MMA=1): the softmax of 7 and 7b, 16x8 dot
//     products per instruction instead of one per warp. 16 or 4 heads, any L, query rows [q_begin, q_end).
//
//     One block = 128 query rows of one head: 4 warps x 32 rows. Q, the scores and the output stay in registers;
//     K and V pass through shared memory in tiles of 64 keys, two buffers of 16 KiB, so that the next tile loads
//     while this one is computed. No other workspace.
//
//     Q x K^T is BF16 x BF16 -> FP32. P x V is FP16 x FP16 -> FP32 at the same rate, because rounding P to the
//     8 bits of BF16 moves the output by up to 7e-3 when a few keys dominate. FP16 has 11 bits, and every BF16 value
//     of V from 2^-14 to 65504 is exact in it. P is scaled by 2^15 (at most 32768) and the scale cancels in the final
//     division: PTX leaves subnormal MMA inputs unspecified, and without the scale a long tail of p < 2^-14 would be
//     at risk. A |V| above 65504 becomes Inf and shows up in the output; it is not clamped.
constexpr uint32_t kVitRowBytes   = VisionConfig1214::kHeadDim * 2u;                    // 128
constexpr uint32_t kVitRowLines   = kVitRowBytes / 16u;                                 // 8 lines of 16 bytes
constexpr uint32_t kVitTileLines  = ds41::vision_vit_mma::kKeyTile * kVitRowLines;      // 512: K or V of one tile
constexpr uint32_t kVitStageLines = 2u * kVitTileLines;                                 // K, then V
constexpr uint32_t kVitThreads    = 128u;
static_assert(kVitStageLines == ds41::vision_vit_mma::kQueryTile * kVitRowLines, "Q starts out in a K/V buffer");

__device__ __forceinline__ void vit_cp_async_16(uint32_t dst_shared, const uint4* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_shared), "l"(src) : "memory");
}
__device__ __forceinline__ void vit_cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void vit_cp_async_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Four 8x8 blocks of 16-bit elements. Lanes 8b..8b+7 give the row addresses of block b.
__device__ __forceinline__ void vit_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void vit_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void vit_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void vit_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float vit_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t vit_pack_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ uint32_t vit_bf16x2_to_f16x2(uint32_t v) {
    return vit_pack_f16x2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
}

__global__ __launch_bounds__(kVitThreads)
void vit_attn_mma_d64_kernel(
    const __nv_bfloat16* __restrict__ q_h, // [local_heads, L, 64]
    const __nv_bfloat16* __restrict__ k_h, // [local_heads, L, 64]
    const __nv_bfloat16* __restrict__ v_h, // [local_heads, L, 64]
    __nv_bfloat16* __restrict__ out,       // [L, local_heads * 64]
    uint32_t L, uint32_t local_heads, uint32_t q_begin, uint32_t q_end
) {
    constexpr uint32_t HD = VisionConfig1214::kHeadDim; // 64
    constexpr uint32_t NK = ds41::vision_vit_mma::kKeyTile;
    constexpr float kExp2Scale = 0.125f * 1.44269504088896340736f; // log2(e) / sqrt(64)
    constexpr float kLog2PScale = 15.0f;                           // P is stored as p * 2^15

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2u; // row of the MMA fragments
    const uint32_t t    = lane & 3u;  // column pair of the MMA fragments
    const uint32_t head = blockIdx.y;
    const uint32_t q0   = q_begin + blockIdx.x * ds41::vision_vit_mma::kQueryTile;

    const size_t head_off = size_t(head) * L * HD;
    const uint4* q_lines = reinterpret_cast<const uint4*>(q_h + head_off) + size_t(q0) * kVitRowLines;
    const uint4* k_lines = reinterpret_cast<const uint4*>(k_h + head_off);
    const uint4* v_lines = reinterpret_cast<const uint4*>(v_h + head_off);

    __shared__ __align__(16) uint4 sm[2][kVitStageLines];
    const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[0][0]));

    // Starts the copy of keys [kb, kb + 64) and their values. Rows past the end are zero.
    auto load_kv = [&](uint32_t stage, uint32_t kb) {
        const uint32_t lines = (L - kb < NK ? L - kb : NK) * kVitRowLines;
        const uint32_t dst = sm_addr + stage * (kVitStageLines * 16u);
        #pragma unroll
        for (uint32_t i = tid; i < kVitTileLines; i += kVitThreads) {
            if (i < lines) {
                vit_cp_async_16(dst + i * 16u, k_lines + size_t(kb) * kVitRowLines + i);
                vit_cp_async_16(dst + (kVitTileLines + i) * 16u, v_lines + size_t(kb) * kVitRowLines + i);
            } else {
                sm[stage][i] = make_uint4(0u, 0u, 0u, 0u);
                sm[stage][kVitTileLines + i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        vit_cp_async_commit();
    };
    // Waits for this thread's own copies and turns its V lines into FP16. The next __syncthreads() publishes them.
    auto finish_kv = [&](uint32_t stage) {
        vit_cp_async_wait();
        #pragma unroll
        for (uint32_t i = kVitTileLines + tid; i < kVitStageLines; i += kVitThreads) {
            const uint4 x = sm[stage][i];
            sm[stage][i] = make_uint4(vit_bf16x2_to_f16x2(x.x), vit_bf16x2_to_f16x2(x.y),
                                      vit_bf16x2_to_f16x2(x.z), vit_bf16x2_to_f16x2(x.w));
        }
    };

    // Q goes through the second buffer while the first tile loads into the first.
    load_kv(0u, 0u);
    const uint32_t q_line_count = (q_end - q0 < ds41::vision_vit_mma::kQueryTile
                                       ? q_end - q0 : ds41::vision_vit_mma::kQueryTile) * kVitRowLines;
    #pragma unroll
    for (uint32_t i = tid; i < kVitStageLines; i += kVitThreads) {
        if (i < q_line_count) vit_cp_async_16(sm_addr + (kVitStageLines + i) * 16u, q_lines + i);
        else sm[1][i] = make_uint4(0u, 0u, 0u, 0u);
    }
    vit_cp_async_commit();
    finish_kv(0u);
    __syncthreads();

    // Row addresses of the four 8x8 blocks. A fragments (Q) and transposed B fragments (V): rows 0-7 and 8-15 of
    // columns 0-7, then of columns 8-15. B fragments of K: columns 0-7 and 8-15 of keys 0-7, then of keys 8-15.
    const uint32_t qv_off = (lane & 15u) * kVitRowBytes + (lane >> 4u) * 16u;
    const uint32_t k_off  = ((lane & 7u) + (lane >> 4u) * 8u) * kVitRowBytes + ((lane >> 3u) & 1u) * 16u;

    uint32_t q[2][4][4]; // [16-row block][16 dims]
    #pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
            vit_ldmatrix_x4(q[i][d], sm_addr + kVitStageLines * 16u + qv_off +
                                         (warp * 32u + i * 16u) * kVitRowBytes + d * 32u);
        }
    }
    __syncthreads(); // the second buffer is free now

    float m[2][2], l[2][2];  // running maximum score and sum of p * 2^15 of rows g and g + 8
    float o[2][8][4];        // sum of p * 2^15 * V: [16-row block][8 dims]
    #pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        m[i][0] = m[i][1] = -FLT_MAX;
        l[i][0] = l[i][1] = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[i][j][0] = o[i][j][1] = o[i][j][2] = o[i][j][3] = 0.0f;
    }

    uint32_t stage = 0u;
    for (uint32_t kb = 0u; kb < L; kb += NK) {
        const bool more = L - kb > NK;
        if (more) load_kv(stage ^ 1u, kb + NK);
        const uint32_t cur = sm_addr + stage * (kVitStageLines * 16u);

        // Scores of 32 rows x 64 keys. Each accumulator is touched once per 16 dims.
        float s[2][8][4]; // [16-row block][8 keys]
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) s[i][n][0] = s[i][n][1] = s[i][n][2] = s[i][n][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
            #pragma unroll
            for (uint32_t n = 0u; n < 8u; n += 2u) {
                uint32_t b[4];
                vit_ldmatrix_x4(b, cur + k_off + n * 8u * kVitRowBytes + d * 32u);
                #pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    vit_mma_bf16(s[i][n], q[i][d], b[0], b[1]);
                    vit_mma_bf16(s[i][n + 1u], q[i][d], b[2], b[3]);
                }
            }
        }
        if (L - kb < NK) { // keys past the end get p = 0
            const uint32_t keys = L - kb;
            #pragma unroll
            for (uint32_t n = 0u; n < 8u; ++n) {
                const uint32_t c = n * 8u + t * 2u;
                if (c >= keys)      s[0][n][0] = s[0][n][2] = s[1][n][0] = s[1][n][2] = -FLT_MAX;
                if (c + 1u >= keys) s[0][n][1] = s[0][n][3] = s[1][n][1] = s[1][n][3] = -FLT_MAX;
            }
        }

        // Online softmax per row. The four lanes of a group hold the row's keys, so they agree on the maximum;
        // the sum stays split over them until the end.
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                float mx = m[i][h];
                #pragma unroll
                for (uint32_t n = 0u; n < 8u; ++n) mx = fmaxf(mx, fmaxf(s[i][n][2u * h], s[i][n][2u * h + 1u]));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                const float alpha = vit_exp2((m[i][h] - mx) * kExp2Scale);
                const float shift = fmaf(-mx, kExp2Scale, kLog2PScale);
                float sum = l[i][h] * alpha;
                #pragma unroll
                for (uint32_t n = 0u; n < 8u; ++n) {
                    float& p0 = s[i][n][2u * h];
                    float& p1 = s[i][n][2u * h + 1u];
                    p0 = vit_exp2(fmaf(p0, kExp2Scale, shift));
                    p1 = vit_exp2(fmaf(p1, kExp2Scale, shift));
                    sum += p0;
                    sum += p1;
                }
                m[i][h] = mx;
                l[i][h] = sum;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    o[i][j][2u * h] *= alpha;
                    o[i][j][2u * h + 1u] *= alpha;
                }
            }
        }

        // The score fragments of keys 16k..16k+7 and 16k+8..16k+15 are the A fragment of P for the same 16 keys.
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t p[2][4];
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                p[i][0] = vit_pack_f16x2(s[i][2u * k][0], s[i][2u * k][1]);
                p[i][1] = vit_pack_f16x2(s[i][2u * k][2], s[i][2u * k][3]);
                p[i][2] = vit_pack_f16x2(s[i][2u * k + 1u][0], s[i][2u * k + 1u][1]);
                p[i][3] = vit_pack_f16x2(s[i][2u * k + 1u][2], s[i][2u * k + 1u][3]);
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; j += 2u) {
                uint32_t b[4];
                vit_ldmatrix_x4_trans(b, cur + kVitTileLines * 16u + qv_off + k * 16u * kVitRowBytes + j * 16u);
                #pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    vit_mma_f16(o[i][j], p[i], b[0], b[1]);
                    vit_mma_f16(o[i][j + 1u], p[i], b[2], b[3]);
                }
            }
        }

        if (more) {
            stage ^= 1u;
            finish_kv(stage);
            __syncthreads(); // publishes the next tile and frees the buffer of this one
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            float sum = l[i][h];
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            const uint32_t row = q0 + warp * 32u + i * 16u + h * 8u + g;
            if (row >= q_end) continue;
            // As in 7b: a NaN or Inf score leaves a NaN sum, and `out` is reused scratch, so write zeros.
            const bool  has_sum = sum > 0.0f;
            const float inv = has_sum ? 1.0f / sum : 0.0f;
            __nv_bfloat16* dst = out + size_t(row) * (size_t(local_heads) * HD) + size_t(head) * HD + t * 2u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                *reinterpret_cast<__nv_bfloat162*>(dst + j * 8u) = __floats2bfloat162_rn(
                    has_sum ? o[i][j][2u * h] * inv : 0.0f, has_sum ? o[i][j][2u * h + 1u] * inv : 0.0f);
            }
        }
    }
}

// 8. SwiGLU: gate, up = chunk(2, dim=-1); out = silu(gate) * up
__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 2 * inter]
    __nv_bfloat16* __restrict__ out,           // [rows, inter]
    uint32_t rows, uint32_t inter
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t base = size_t(r) * (2u * inter);
    const float g = __bfloat162float(gate_up[base + c]);
    const float u = __bfloat162float(gate_up[base + inter + c]);
    const float silu = g / (1.0f + expf(-g));
    out[size_t(r) * inter + c] = __float2bfloat16_rn(silu * u);
}

// 8b. Split-buffer SwiGLU: gate [rows, inter], up [rows, inter] -> out [rows, inter]
__global__ void swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows, uint32_t inter
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t idx = size_t(r) * inter + c;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// 9. 3x3 Aligner Unfold: [n_h, n_w, 1024] -> right/bottom zero-padded [n_llm_h * n_llm_w, 9216]
//    Output column index = c * 9 + dr * 3 + dc (matches PyTorch F.unfold(x.permute(2,0,1), 3, stride=3)).
__global__ void aligner_unfold_3x3_kernel(
    const __nv_bfloat16* __restrict__ x,   // [n_h * n_w, 1024]
    __nv_bfloat16* __restrict__ out,       // [n_llm_h * n_llm_w, 9216]
    uint32_t n_h, uint32_t n_w, uint32_t n_llm_h, uint32_t n_llm_w
) {
    constexpr uint32_t C = VisionConfig1214::kHidden; // 1024
    constexpr uint32_t R = VisionConfig1214::kDownsampleRatio; // 3
    constexpr uint32_t OUT_DIM = C * R * R; // 9216

    const uint32_t tile_idx = blockIdx.x;
    const uint32_t n_tiles = n_llm_h * n_llm_w;
    if (tile_idx >= n_tiles) return;

    const uint32_t tr = tile_idx / n_llm_w;
    const uint32_t tc = tile_idx - tr * n_llm_w;
    __nv_bfloat16* dst = out + size_t(tile_idx) * OUT_DIM;

    for (uint32_t col = threadIdx.x; col < OUT_DIM; col += blockDim.x) {
        const uint32_t c  = col / 9u;
        const uint32_t rem = col - c * 9u;
        const uint32_t dr = rem / 3u;
        const uint32_t dc = rem - dr * 3u;
        const uint32_t sr = tr * R + dr;
        const uint32_t sc = tc * R + dc;
        if (sr < n_h && sc < n_w) {
            dst[col] = x[(size_t(sr) * n_w + sc) * C + c];
        } else {
            dst[col] = __float2bfloat16_rn(0.0f);
        }
    }
}

// 10. Exact GELU(erf) + optional bias in-place
__global__ void gelu_erf_bias_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows, uint32_t cols
) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const size_t idx = size_t(r) * cols + c;
    float v = __bfloat162float(x[idx]);
    if (bias) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(bias[c])));
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
}

// 11. Assemble full image span [S, 5120] BF16:
//     [image_start] + ([aligner_row] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
__global__ void assemble_image_span_kernel(
    const __nv_bfloat16* __restrict__ aligner_rows, // [n_llm_h * n_llm_w, 5120]
    const __nv_bfloat16* __restrict__ image_start,  // [5120]
    const __nv_bfloat16* __restrict__ image_newline,// [5120]
    const __nv_bfloat16* __restrict__ image_end,    // [5120]
    __nv_bfloat16* __restrict__ span_out,           // [S, 5120]
    uint32_t n_llm_h, uint32_t n_llm_w
) {
    constexpr uint32_t H = VisionConfig1214::kTextHidden; // 5120
    const uint32_t S = n_llm_h * (n_llm_w + 1u) + 2u;
    const uint32_t row = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= S || col >= H) return;

    const __nv_bfloat16* src = nullptr;
    if (row == 0u) {
        src = image_start;
    } else if (row + 1u == S) {
        src = image_end;
    } else {
        const uint32_t inner = row - 1u;
        const uint32_t stride = n_llm_w + 1u;
        const uint32_t gr = inner / stride;
        const uint32_t gc = inner - gr * stride;
        if (gc == n_llm_w) {
            src = image_newline;
        } else {
            src = aligner_rows + size_t(gr * n_llm_w + gc) * H;
        }
    }
    span_out[size_t(row) * H + col] = src[col];
}

// The file that the code at this address was loaded from, also if a link was changed since; "" if unknown.
inline std::string mapped_file(const void* address) {
    std::ifstream maps("/proc/self/maps");
    const auto at = reinterpret_cast<unsigned long>(address);
    for (std::string line; std::getline(maps, line);) {
        unsigned long begin = 0u, end = 0u;
        if (std::sscanf(line.c_str(), "%lx-%lx", &begin, &end) != 2 || at < begin || at >= end) continue;
        const size_t path = line.find('/');
        return path == std::string::npos ? std::string() : line.substr(path);
    }
    return {};
}

// Lazy dlopen wrapper for libcublas so text-only servers have ZERO DT_NEEDED
// dependency on libcublas.so and never load cuBLAS unless --vision is enabled.
struct LazyCublasApi {
    using FnCreate    = cublasStatus_t (*)(cublasHandle_t*);
    using FnDestroy   = cublasStatus_t (*)(cublasHandle_t);
    using FnSetStream = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
    using FnGemmEx    = cublasStatus_t (*)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const void*,
        const void*, cudaDataType_t, int,
        const void*, cudaDataType_t, int,
        const void*,
        void*, cudaDataType_t, int,
        cublasComputeType_t, cublasGemmAlgo_t);

    void*       lib        = nullptr;
    FnCreate    create     = nullptr;
    FnDestroy   destroy    = nullptr;
    FnSetStream set_stream = nullptr;
    FnGemmEx    gemm_ex    = nullptr;

    bool bind(void* from) {
        create     = from ? reinterpret_cast<FnCreate>(::dlsym(from, "cublasCreate_v2")) : nullptr;
        destroy    = from ? reinterpret_cast<FnDestroy>(::dlsym(from, "cublasDestroy_v2")) : nullptr;
        set_stream = from ? reinterpret_cast<FnSetStream>(::dlsym(from, "cublasSetStream_v2")) : nullptr;
        gemm_ex    = from ? reinterpret_cast<FnGemmEx>(::dlsym(from, "cublasGemmEx")) : nullptr;
        return create && destroy && set_stream && gemm_ex;
    }

    bool load(std::string* err_out) {
        if (lib) return true;
        std::string why, warning;
        bool incomplete = false;
        lib = choose_cublas(std::getenv("DS41_CUDA_LIB_DIR"), [&](const std::string& path, std::string* w) -> void* {
            void* const l = ::dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!l) {
                const char* dl = ::dlerror();
                why = dl ? dl : "not found";
                return nullptr;
            }
            if (!bind(l)) {
                incomplete = true;
                ::dlclose(l);
                return nullptr;
            }
            // The libcublasLt that this libcublas uses.
            if (void* const lt = ::dlsym(l, "cublasLtGetVersion"))
                *w = cublas_pair_warning(mapped_file(reinterpret_cast<void*>(create)), mapped_file(lt),
                                         reinterpret_cast<size_t (*)()>(lt)());
            return l;
        }, [](void* l) { ::dlclose(l); }, &warning);
        if (!lib) {
            bind(nullptr);
            return fail_msg(err_out, incomplete
                ? std::string("libcublas.so missing required v2 symbols (cublasCreate_v2/cublasGemmEx)")
                : "lazy dlopen(libcublas.so) failed: " + why);
        }
        // Such a pair can work for a while, so it only gets a line in the log, once.
        static std::atomic<bool> warned{false};
        if (!warning.empty() && !warned.exchange(true)) std::fprintf(stderr, "[ds41_vision] %s\n", warning.c_str());
        return true;
    }

    ~LazyCublasApi() noexcept {
        if (lib) {
            ::dlclose(lib);
            lib = nullptr;
        }
    }
};

inline bool gemm_bf16_rowmajor_ld(
    const LazyCublasApi& api,
    cublasHandle_t handle,
    const __nv_bfloat16* A, // [M, K], row stride K
    const __nv_bfloat16* B, // [N, K], row stride ldB (>= K)
    __nv_bfloat16* C,       // [M, N], row stride N
    uint32_t M, uint32_t N, uint32_t K, uint32_t ldB,
    float beta,
    std::string* err_out
) {
    const float alpha = 1.0f;
    const cublasStatus_t st = api.gemm_ex(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        int(N), int(M), int(K),
        &alpha,
        B, CUDA_R_16BF, int(ldB),
        A, CUDA_R_16BF, int(K),
        &beta,
        C, CUDA_R_16BF, int(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasGemmEx failed with status " + std::to_string(int(st)));
    }
    return true;
}

inline bool gemm_bf16_to_f32_rowmajor_ld(
    const LazyCublasApi& api,
    cublasHandle_t handle,
    const __nv_bfloat16* A, // [M, K], row stride K
    const __nv_bfloat16* B, // [N, K], row stride ldB (>= K)
    float* C,               // [M, N] FP32, row stride N
    uint32_t M, uint32_t N, uint32_t K, uint32_t ldB,
    float beta,
    std::string* err_out
) {
    const float alpha = 1.0f;
    const cublasStatus_t st = api.gemm_ex(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        int(N), int(M), int(K),
        &alpha,
        B, CUDA_R_16BF, int(ldB),
        A, CUDA_R_16BF, int(K),
        &beta,
        C, CUDA_R_32F, int(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasGemmEx(F32) failed with status " + std::to_string(int(st)));
    }
    return true;
}

inline bool gemm_bf16_rowmajor(
    const LazyCublasApi& api,
    cublasHandle_t handle,
    const __nv_bfloat16* A, // [M, K]
    const __nv_bfloat16* B, // [N, K]
    __nv_bfloat16* C,       // [M, N]
    uint32_t M, uint32_t N, uint32_t K,
    float beta,
    std::string* err_out
) {
    return gemm_bf16_rowmajor_ld(api, handle, A, B, C, M, N, K, K, beta, err_out);
}

} // namespace

namespace kernels {

void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n, cudaStream_t stream) {
    if (n == 0u) return;
    const uint32_t blk = 256u;
    const uint32_t grd = static_cast<uint32_t>(std::min<uint64_t>((n + blk - 1u) / blk, 65535u));
    cast_f32_to_bf16_kernel<<<grd, blk, 0, stream>>>(src, dst, n);
}

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (!bias || rows == 0u || cols == 0u) return;
    dim3 grd((cols + 255u) / 256u, rows);
    add_bias_bf16_kernel<<<grd, 256, 0, stream>>>(x, bias, rows, cols);
}

void launch_add_bias_residual_bf16(__nv_bfloat16* dst, const __nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (rows == 0u || cols == 0u) return;
    dim3 grd((cols + 255u) / 256u, rows);
    add_bias_residual_bf16_kernel<<<grd, 256, 0, stream>>>(dst, x, bias, rows, cols);
}

void launch_add_f32_bias_residual_rmsnorm_bf16(
    __nv_bfloat16* x_inout, const float* branch_f32, const __nv_bfloat16* bias,
    const __nv_bfloat16* norm_w, __nv_bfloat16* norm_out,
    uint32_t rows, uint32_t width, float eps, cudaStream_t stream
) {
    if (rows == 0u || width == 0u) return;
    add_f32_bias_residual_rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(
        x_inout, branch_f32, bias, norm_w, norm_out, rows, width, eps);
}

void launch_cast_f32_add_bias_bf16(
    const float* src_f32, const __nv_bfloat16* bias, __nv_bfloat16* dst,
    uint32_t rows, uint32_t cols, cudaStream_t stream
) {
    if (rows == 0u || cols == 0u) return;
    dim3 grd((cols + 255u) / 256u, rows);
    cast_f32_add_bias_bf16_kernel<<<grd, 256, 0, stream>>>(src_f32, bias, dst, rows, cols);
}

void launch_rope_cos_sin_2d_1214(float* cos_out, float* sin_out, uint32_t n_h, uint32_t n_w, float theta, cudaStream_t stream) {
    const uint32_t L = n_h * n_w;
    if (L == 0u) return;
    const uint32_t grd = (L + 7u) / 8u;
    rope_cos_sin_2d_1214_kernel<<<grd, 256, 0, stream>>>(cos_out, sin_out, n_h, n_w, theta);
}

void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, uint32_t rows, uint32_t width, float eps, cudaStream_t stream) {
    if (rows == 0u || width == 0u) return;
    rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(x, w, out, rows, width, eps);
}

void launch_qkv_bias_split_rope_1214(
    const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, cudaStream_t stream
) {
    if (L == 0u) return;
    qkv_bias_split_rope_1214_kernel<<<L, 256, 0, stream>>>(qkv, qkv_bias, cos_tbl, sin_tbl, q_h, k_h, v_h, L);
}

void launch_qkv_bias_split_rope_sharded(
    const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, uint32_t local_heads, cudaStream_t stream
) {
    if (L == 0u || local_heads == 0u) return;
    qkv_bias_split_rope_sharded_kernel<<<L, 256, 0, stream>>>(
        qkv, qkv_bias, cos_tbl, sin_tbl, q_h, k_h, v_h, L, local_heads);
}

void launch_qkv_bias_split_rope_parts_sharded(
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_bias, const __nv_bfloat16* k_bias, const __nv_bfloat16* v_bias,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_h, __nv_bfloat16* k_h, __nv_bfloat16* v_h,
    uint32_t L, uint32_t local_heads, cudaStream_t stream
) {
    if (L == 0u || local_heads == 0u) return;
    qkv_bias_split_rope_parts_sharded_kernel<<<L, 256, 0, stream>>>(
        q_in, k_in, v_in, q_bias, k_bias, v_bias, cos_tbl, sin_tbl, q_h, k_h, v_h, L, local_heads);
}

void launch_flash_attn_noncausal_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t q_begin, uint32_t q_end, cudaStream_t stream
) {
    q_end = std::min(q_end, L);
    if (q_begin >= q_end) return;
    dim3 grd((q_end - q_begin + 3u) / 4u, VisionConfig1214::kNumHeads);
    flash_attn_noncausal_d64_kernel<<<grd, 128, 0, stream>>>(q_h, k_h, v_h, out_row_major, L, q_begin, q_end);
}

void launch_flash_attn_noncausal_d64_sharded(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t local_heads, cudaStream_t stream
) {
    if (L == 0u || local_heads == 0u) return;
    dim3 grd((L + 3u) / 4u, local_heads);
    flash_attn_noncausal_d64_sharded_kernel<<<grd, 128, 0, stream>>>(q_h, k_h, v_h, out_row_major, L, local_heads);
}

bool launch_vit_attn_mma_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, uint32_t local_heads,
    ds41::vision_vit_mma::QueryRange queries, cudaStream_t stream
) {
    ds41::vision_vit_mma::Tiling tl{};
    if (!ds41::vision_vit_mma::make_tiling(L, local_heads, queries, tl)) return false;
    vit_attn_mma_d64_kernel<<<dim3(tl.query_blocks, tl.heads), kVitThreads, 0, stream>>>(
        q_h, k_h, v_h, out_row_major, L, local_heads, queries.begin, queries.end);
    return true;
}

void launch_swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, uint32_t rows, uint32_t inter_dim, cudaStream_t stream) {
    if (rows == 0u || inter_dim == 0u) return;
    dim3 grd((inter_dim + 255u) / 256u, rows);
    swiglu_bf16_kernel<<<grd, 256, 0, stream>>>(gate_up, out, rows, inter_dim);
}

void launch_swiglu_split_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    uint32_t rows, uint32_t inter_dim, cudaStream_t stream
) {
    if (rows == 0u || inter_dim == 0u) return;
    dim3 grd((inter_dim + 255u) / 256u, rows);
    swiglu_split_bf16_kernel<<<grd, 256, 0, stream>>>(gate, up, out, rows, inter_dim);
}

void launch_aligner_unfold_3x3(const __nv_bfloat16* x, __nv_bfloat16* out, uint32_t n_h, uint32_t n_w, cudaStream_t stream) {
    const uint32_t lh = ceil_div_u32(n_h, VisionConfig1214::kDownsampleRatio);
    const uint32_t lw = ceil_div_u32(n_w, VisionConfig1214::kDownsampleRatio);
    if (lh == 0u || lw == 0u) return;
    aligner_unfold_3x3_kernel<<<lh * lw, 256, 0, stream>>>(x, out, n_h, n_w, lh, lw);
}

void launch_gelu_erf_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias, uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (rows == 0u || cols == 0u) return;
    dim3 grd((cols + 255u) / 256u, rows);
    gelu_erf_bias_inplace_kernel<<<grd, 256, 0, stream>>>(x, bias, rows, cols);
}

void launch_assemble_image_span(
    const __nv_bfloat16* aligner_rows,
    const __nv_bfloat16* image_start,
    const __nv_bfloat16* image_newline,
    const __nv_bfloat16* image_end,
    __nv_bfloat16* span_out,
    uint32_t n_llm_h, uint32_t n_llm_w, cudaStream_t stream
) {
    const uint32_t S = num_image_tokens(n_llm_h, n_llm_w);
    if (S == 0u) return;
    dim3 grd((VisionConfig1214::kTextHidden + 255u) / 256u, S);
    assemble_image_span_kernel<<<grd, 256, 0, stream>>>(
        aligner_rows, image_start, image_newline, image_end, span_out, n_llm_h, n_llm_w);
}

} // namespace kernels

struct VisionEncoder1214::Impl {
    LazyCublasApi  cublas_api;
    cublasHandle_t cublas = nullptr;
    void*  d_ws           = nullptr;
    size_t ws_cap         = 0u;
    float* d_patch_stage  = nullptr;
    size_t patch_cap      = 0u;
    void*  d2h_stage      = nullptr;
    size_t d2h_cap        = 0u;
    ds41::vision_job::Cursor units{}; // DS41_VISION_ASYNC: the paused encode that owns the two buffers above

    ~Impl() {
        if (d2h_stage) cudaFreeHost(d2h_stage);
        if (d_patch_stage) cudaFree(d_patch_stage);
        if (d_ws) cudaFree(d_ws);
        if (cublas && cublas_api.destroy) cublas_api.destroy(cublas);
    }
};

namespace {

constexpr const char* kUnitsOpen = "a sliced vision job is paused in the encoder workspace";

// The buffers of one image in the workspace, in the order and with the sizes of workspace_bytes().
struct EncodeBufs {
    __nv_bfloat16 *x_buf, *h_buf, *big_buf;
    __nv_bfloat16 *q_h, *k_h, *v_h;            // these four groups share one region: only one is live at a time
    __nv_bfloat16 *swiglu_buf;
    __nv_bfloat16 *align1_buf, *aligner_tmp;   // side by side
    float *cos_tbl, *sin_tbl;

    EncodeBufs(void* d_ws, VisionGrid1214 grid) {
        using C = VisionConfig1214;
        const size_t L = grid.num_patches(), N = grid.num_aligner_tokens();
        const size_t x_bytes    = a256(L * C::kHidden * 2u);
        const size_t h_bytes    = a256(std::max<size_t>(L * C::kHidden, L * C::kPatchDim) * 2u);
        const size_t big_elems  = std::max<size_t>({L * (2u * C::kMlpInter), L * (3u * C::kHidden), N * C::kAlignerInDim});
        const size_t big_bytes  = a256(big_elems * 2u);
        const size_t qkv_one    = a256(L * C::kHidden * 2u);
        const size_t align_slot = a256(N * C::kTextHidden * 2u);
        const size_t aux_bytes  = a256(std::max<size_t>({3u * qkv_one, L * C::kMlpInter * 2u, N * C::kTextHidden * 2u * 2u}));
        const size_t rope_bytes = a256(L * C::kRopeDim * sizeof(float));
        auto* base = static_cast<uint8_t*>(d_ws);
        const auto bf16 = [](uint8_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };
        x_buf   = bf16(base); base += x_bytes;
        h_buf   = bf16(base); base += h_bytes;
        big_buf = bf16(base); base += big_bytes;
        q_h = swiglu_buf = align1_buf = bf16(base);
        k_h = bf16(base + qkv_one);
        v_h = bf16(base + 2u * qkv_one);
        aligner_tmp = bf16(base + align_slot);
        base += aux_bytes;
        cos_tbl = reinterpret_cast<float*>(base); base += rope_bytes;
        sin_tbl = reinterpret_cast<float*>(base);
    }
};

} // namespace

VisionEncoder1214::VisionEncoder1214() = default;
VisionEncoder1214::~VisionEncoder1214() { release(); }

void VisionEncoder1214::release() noexcept {
    delete impl_;
    impl_ = nullptr;
    if (owns_weights_) {
        free_vision_weights(weights_);
        owns_weights_ = false;
    } else {
        weights_ = VisionWeights1214{};
    }
}

bool VisionEncoder1214::ensure_impl(std::string* err_out) {
    if (impl_) return true;
    impl_ = new Impl();
    if (!impl_->cublas_api.load(err_out)) {
        delete impl_;
        impl_ = nullptr;
        return false;
    }
    const cublasStatus_t st = impl_->cublas_api.create(&impl_->cublas);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete impl_;
        impl_ = nullptr;
        return fail_msg(err_out, "cublasCreate failed: " + std::to_string(int(st)));
    }
    return true;
}

size_t VisionEncoder1214::workspace_bytes(VisionGrid1214 grid) noexcept {
    using C = VisionConfig1214;
    const size_t L = grid.num_patches();
    const size_t N = grid.num_aligner_tokens();
    const size_t x_bytes    = a256(L * C::kHidden * 2u);
    const size_t h_bytes    = a256(std::max<size_t>(L * C::kHidden, L * C::kPatchDim) * 2u);
    const size_t big_elems  = std::max<size_t>({L * (2u * C::kMlpInter), L * (3u * C::kHidden), N * C::kAlignerInDim});
    const size_t big_bytes  = a256(big_elems * 2u);
    const size_t qkv_one    = a256(L * C::kHidden * 2u);
    const size_t aux_bytes  = a256(std::max<size_t>({3u * qkv_one, L * C::kMlpInter * 2u, N * C::kTextHidden * 2u * 2u}));
    const size_t rope_bytes = a256(L * C::kRopeDim * sizeof(float));
    return x_bytes + h_bytes + big_bytes + aux_bytes + 2u * rope_bytes;
}

size_t VisionEncoder1214::workspace_bytes_tp(VisionGrid1214 grid, uint32_t tp_size) noexcept {
    if (tp_size <= 1u) return workspace_bytes(grid);
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp_geometry(0u, tp_size, geom)) return workspace_bytes(grid);
    return ds41::vision_tp::compute_tp_workspace_layout(grid.n_vit_h, grid.n_vit_w, geom).total_bytes;
}

size_t VisionEncoder1214::max_workspace_bytes() noexcept {
    // Worst-case valid grid over all num_span_tokens <= 1024: (n_vit_h=3, n_vit_w=3063) -> L=9189, N=1021 (~190.69 MiB)
    return workspace_bytes(VisionGrid1214{3u, 3063u});
}

size_t VisionEncoder1214::max_workspace_bytes_tp(uint32_t tp_size) noexcept {
    return workspace_bytes_tp(VisionGrid1214{3u, 3063u}, tp_size);
}

size_t VisionEncoder1214::max_patch_stage_bytes() noexcept {
    // Worst-case FP32 patch staging: L=9189 * 588 * 4 B (~20.61 MiB)
    return size_t(3u) * size_t(3063u) * VisionConfig1214::kPatchDim * sizeof(float);
}

size_t VisionEncoder1214::max_patch_stage_bf16_bytes() noexcept {
    return ds41::vision_tp::max_patch_stage_bf16_bytes();
}

size_t VisionEncoder1214::reserved_workspace_bytes() const noexcept {
    return impl_ ? (impl_->ws_cap + impl_->patch_cap) : 0u;
}

size_t VisionEncoder1214::growth_bytes(size_t workspace, size_t patch_stage) const noexcept {
    const size_t ws = impl_ ? impl_->ws_cap : 0u, patch = impl_ ? impl_->patch_cap : 0u;
    return (workspace > ws ? workspace - ws : 0u) + (patch_stage > patch ? patch_stage - patch : 0u);
}

bool VisionEncoder1214::reserve_max_workspace(std::string* err_out) {
    if (!ensure_impl(err_out)) return false;
    const VisionGrid1214 max_grid{3u, 3063u};
    if (!ensure_workspace(max_grid, err_out)) return false;
    const size_t pbytes = is_tp_sharded() ? max_patch_stage_bf16_bytes() : max_patch_stage_bytes();
    if (impl_->patch_cap < pbytes) {
        if (impl_->d_patch_stage) {
            cudaFree(impl_->d_patch_stage);
            impl_->d_patch_stage = nullptr;
            impl_->patch_cap = 0u;
        }
        const cudaError_t cerr = cudaMalloc(&impl_->d_patch_stage, pbytes);
        if (cerr != cudaSuccess) {
            return fail_msg(err_out, std::string("cudaMalloc max vision patch stage failed: ") + cudaGetErrorString(cerr));
        }
        impl_->patch_cap = pbytes;
    }
    return true;
}

bool VisionEncoder1214::ensure_workspace(VisionGrid1214 grid, std::string* err_out) {
    if (!ensure_impl(err_out)) return false;
    if (open_job() != 0u) return fail_msg(err_out, kUnitsOpen);
    const size_t need = is_tp_sharded() ? workspace_bytes_tp(grid, weights_.tp_size) : workspace_bytes(grid);
    if (impl_->ws_cap >= need) return true;
    if (impl_->d_ws) {
        cudaFree(impl_->d_ws);
        impl_->d_ws = nullptr;
        impl_->ws_cap = 0u;
    }
    const cudaError_t cerr = cudaMalloc(&impl_->d_ws, need);
    if (cerr != cudaSuccess) {
        if (cerr == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            last_alloc_oom_ = true;
        }
        return fail_msg(err_out, std::string("cudaMalloc vision workspace failed: ") + cudaGetErrorString(cerr));
    }
    impl_->ws_cap = need;
    return true;
}

__nv_bfloat16* VisionEncoder1214::ensure_bf16_patch_stage(VisionGrid1214 grid, std::string* err_out) {
    last_alloc_oom_ = false;
    if (!grid.valid()) {
        (void)fail_msg(err_out, "invalid VisionGrid1214 for BF16 patch stage");
        return nullptr;
    }
    if (!ensure_impl(err_out)) return nullptr;
    const size_t nbytes = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(uint16_t);
    if (!grow_patch_stage(nbytes, err_out)) return nullptr;
    return reinterpret_cast<__nv_bfloat16*>(impl_->d_patch_stage);
}

bool VisionEncoder1214::ensure_bf16_patch_and_span_stage(
    VisionGrid1214 grid,
    __nv_bfloat16*& d_patches,
    __nv_bfloat16*& d_span,
    std::string* err_out
) {
    d_patches = d_span = nullptr;
    last_alloc_oom_ = false;
    if (!grid.valid()) return fail_msg(err_out, "invalid VisionGrid1214 for BF16 patch and span stage");
    if (!ensure_impl(err_out) ||
        !grow_patch_stage(ds41::vision_dp::stage_bytes(grid.n_vit_h, grid.n_vit_w), err_out)) {
        return false;
    }
    auto* base = reinterpret_cast<uint8_t*>(impl_->d_patch_stage);
    d_patches = reinterpret_cast<__nv_bfloat16*>(base);
    d_span    = reinterpret_cast<__nv_bfloat16*>(base + ds41::vision_dp::span_offset_in_stage(grid.n_vit_h, grid.n_vit_w));
    return true;
}

bool VisionEncoder1214::grow_patch_stage(size_t nbytes, std::string* err_out) {
    if (open_job() != 0u) return fail_msg(err_out, kUnitsOpen);
    if (impl_->patch_cap >= nbytes) return true;
    if (impl_->d_patch_stage) {
        cudaFree(impl_->d_patch_stage);
        impl_->d_patch_stage = nullptr;
        impl_->patch_cap = 0u;
    }
    const cudaError_t cerr = cudaMalloc(&impl_->d_patch_stage, nbytes);
    if (cerr != cudaSuccess) {
        if (cerr == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            last_alloc_oom_ = true;
        }
        return fail_msg(err_out, std::string("cudaMalloc patch stage failed: ") + cudaGetErrorString(cerr));
    }
    impl_->patch_cap = nbytes;
    return true;
}

bool VisionEncoder1214::init(
    const char* pack_path,
    cudaStream_t stream,
    std::string* err_out,
    const uint8_t* expected_checkpoint_sha256,
    bool allow_synthetic,
    uint32_t tp_rank,
    uint32_t tp_size
) {
    release();
    VisionWeights1214 w{};
    if (!load_vision_pack_cuda(pack_path, w, stream, err_out, expected_checkpoint_sha256, allow_synthetic, tp_rank, tp_size)) {
        return false;
    }
    weights_ = w;
    owns_weights_ = true;
    if (!ensure_impl(err_out)) {
        release();
        return false;
    }
    return true;
}

bool VisionEncoder1214::init_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out,
    uint32_t tp_rank,
    uint32_t tp_size
) {
    release();
    VisionWeights1214 w{};
    if (!bind_vision_weights_from_pack(loader, w, err_out, tp_rank, tp_size)) return false;
    weights_ = w;
    owns_weights_ = false;
    if (!ensure_impl(err_out)) {
        release();
        return false;
    }
    return true;
}

bool VisionEncoder1214::init_from_offload_manager(
    ds41::vision_offload::VisionNvmeOffloadManager& mgr,
    cudaStream_t stream,
    std::string* err_out,
    uint32_t tp_rank,
    uint32_t tp_size
) {
    release();
    last_alloc_oom_ = false;
    VisionWeights1214 w{};
    bool oom = false;
    if (!load_vision_weights_from_offload_manager(mgr, w, stream, err_out, tp_rank, tp_size, &oom)) {
        last_alloc_oom_ = oom;
        return false;
    }
    weights_ = w;
    owns_weights_ = true;
    if (!ensure_impl(err_out)) {
        release();
        return false;
    }
    return true;
}

bool VisionEncoder1214::init_with_weights(const VisionWeights1214& w, std::string* err_out) {
    release();
    VisionWeights1214 copy = w;
    copy.populate_part_views();
    if (!copy.valid()) return fail_msg(err_out, "invalid externally-owned vision weights");
    weights_ = copy;
    owns_weights_ = false;
    return ensure_impl(err_out);
}

bool VisionEncoder1214::encode_image(
    const float* d_patches_f32,
    VisionGrid1214 grid,
    __nv_bfloat16* d_aligner_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    return encode_image_any(d_patches_f32, nullptr, grid, d_aligner_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder1214::encode_image_any(
    const float* d_patches_f32,
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_aligner_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    using C = VisionConfig1214;
    if (!weights_.valid()) return fail_msg(err_out, "vision weights not initialized");
    if (is_tp_sharded()) return fail_msg(err_out, "single-rank encode called with TP4-sliced vision weights");
    if (!grid.valid()) return fail_msg(err_out, "invalid VisionGrid1214");
    if ((!d_patches_f32 && !d_patches_bf16) || !d_aligner_out_bf16) return fail_msg(err_out, "null patch/output pointer");
    if (!ensure_workspace(grid, err_out)) return false;

    const cublasStatus_t ss = impl_->cublas_api.set_stream(impl_->cublas, stream);
    if (ss != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasSetStream failed: " + std::to_string(int(ss)));
    }

    // The units of a sliced encode (DS41_VISION_ASYNC) back to back, with one attention call per layer.
    const auto plan = ds41::vision_job::whole_plan(grid.n_vit_h, grid.n_vit_w);
    for (uint32_t i = 0u; i < plan.count(); ++i) {
        if (!encode_unit(plan.at(i), d_patches_f32, d_patches_bf16, grid, d_aligner_out_bf16, stream, cfg, err_out)) return false;
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return fail_msg(err_out, std::string("CUDA vision forward error: ") + cudaGetErrorString(err));
    }
    return true;
}

// Queues one unit. Everything a later unit needs is in the workspace: x_buf always, Q/K/V from AttnPre to the last
// AttnRows, and the attention output, which AttnRows writes row by row, until AttnPost.
bool VisionEncoder1214::encode_unit(
    const ds41::vision_job::Unit& unit,
    const float* d_patches_f32,
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_aligner_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    using C = VisionConfig1214;
    using Kind = ds41::vision_job::UnitKind;
    const uint32_t L = grid.num_patches();
    const uint32_t N = grid.num_aligner_tokens();
    const EncodeBufs w(impl_->d_ws, grid);
    const auto gemm = [&](const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out, uint32_t m, uint32_t n, uint32_t k) {
        return gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, x, weight, out, m, n, k, 0.0f, err_out);
    };
    switch (unit.kind) {
    case Kind::Embed: // [L, 588] -> BF16 -> Linear(588->1024) + bias
        if (!d_patches_bf16) {
            kernels::launch_cast_f32_to_bf16(d_patches_f32, w.h_buf, uint64_t(L) * C::kPatchDim, stream);
            d_patches_bf16 = w.h_buf;
        }
        if (!gemm(d_patches_bf16, weights_.patch_proj_w, w.x_buf, L, C::kHidden, C::kPatchDim)) return false;
        kernels::launch_add_bias_bf16(w.x_buf, weights_.patch_proj_b, L, C::kHidden, stream);
        kernels::launch_rope_cos_sin_2d_1214(w.cos_tbl, w.sin_tbl, grid.n_vit_h, grid.n_vit_w, C::kRopeTheta, stream);
        return true;
    case Kind::AttnPre: {
        const auto& B = weights_.blocks[unit.layer];
        kernels::launch_rmsnorm_bf16(w.x_buf, B.norm1_w, w.h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
        if (!gemm(w.h_buf, B.wqkv_w, w.big_buf, L, 3u * C::kHidden, C::kHidden)) return false;
        kernels::launch_qkv_bias_split_rope_1214(w.big_buf, B.wqkv_b, w.cos_tbl, w.sin_tbl, w.q_h, w.k_h, w.v_h, L, stream);
        return true;
    }
    case Kind::AttnRows:
        if (!vit_mma_) {
            kernels::launch_flash_attn_noncausal_d64(w.q_h, w.k_h, w.v_h, w.big_buf, L, unit.q_begin, unit.q_end, stream);
        } else if (!kernels::launch_vit_attn_mma_d64(w.q_h, w.k_h, w.v_h, w.big_buf, L, C::kNumHeads, {unit.q_begin, unit.q_end}, stream)) {
            return fail_msg(err_out, "ViT attention launch refused its query range");
        }
        return true;
    case Kind::AttnPost: {
        const auto& B = weights_.blocks[unit.layer];
        if (!gemm(w.big_buf, B.wo_w, w.h_buf, L, C::kHidden, C::kHidden)) return false;
        kernels::launch_add_bias_residual_bf16(w.x_buf, w.h_buf, B.wo_b, L, C::kHidden, stream);
        return true;
    }
    case Kind::Mlp: {
        const auto& B = weights_.blocks[unit.layer];
        kernels::launch_rmsnorm_bf16(w.x_buf, B.norm2_w, w.h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
        if (!gemm(w.h_buf, B.mlp_w1, w.big_buf, L, 2u * C::kMlpInter, C::kHidden)) return false;
        kernels::launch_swiglu_bf16(w.big_buf, w.swiglu_buf, L, C::kMlpInter, stream);
        if (!gemm(w.swiglu_buf, B.mlp_w2, w.h_buf, L, C::kHidden, C::kMlpInter)) return false;
        kernels::launch_add_bias_residual_bf16(w.x_buf, w.h_buf, nullptr, L, C::kHidden, stream);
        return true;
    }
    case Kind::Final: // RMSNorm -> 3x3 unfold [N, 9216] -> aligner W1+bias -> GELU(erf) -> W2+bias
        kernels::launch_rmsnorm_bf16(w.x_buf, weights_.final_norm_w, w.h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
        kernels::launch_aligner_unfold_3x3(w.h_buf, w.big_buf, grid.n_vit_h, grid.n_vit_w, stream);
        if (!gemm(w.big_buf, weights_.aligner_w1_w, w.align1_buf, N, C::kTextHidden, C::kAlignerInDim)) return false;
        kernels::launch_gelu_erf_bias_inplace(w.align1_buf, weights_.aligner_w1_b, N, C::kTextHidden, stream);
        if (!gemm(w.align1_buf, weights_.aligner_w2_w, d_aligner_out_bf16, N, C::kTextHidden, C::kTextHidden)) return false;
        kernels::launch_add_bias_bf16(d_aligner_out_bf16, weights_.aligner_w2_b, N, C::kTextHidden, stream);
        return true;
    }
    return fail_msg(err_out, "unknown vision unit");
}

uint64_t VisionEncoder1214::open_job() const noexcept { return impl_ ? impl_->units.job : 0u; }

void VisionEncoder1214::drop_units() noexcept {
    if (impl_) impl_->units.reset();
}

bool VisionEncoder1214::begin_units(uint64_t job, const ds41::vision_job::UnitPlan& plan, std::string* err_out) {
    last_alloc_oom_ = false;
    const VisionGrid1214 grid{plan.n_vit_h, plan.n_vit_w};
    if (!weights_.valid()) return fail_msg(err_out, "vision weights not initialized");
    if (is_tp_sharded()) return fail_msg(err_out, "sliced encode called with TP4-sliced vision weights");
    if (!grid.valid() || !plan.valid()) return fail_msg(err_out, "invalid grid or unit plan");
    // Both are no-ops after reserve_max_workspace(), and both refuse while another job is open.
    __nv_bfloat16 *d_patches = nullptr, *d_span = nullptr;
    if (!ensure_workspace(grid, err_out) || !ensure_bf16_patch_and_span_stage(grid, d_patches, d_span, err_out)) return false;
    return impl_->units.begin(job, plan) || fail_msg(err_out, "invalid vision job");
}

bool VisionEncoder1214::run_unit(
    const ds41::vision_job::Ticket& ticket,
    const uint16_t* h_patches_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    using Kind = ds41::vision_job::UnitKind;
    const char* why = impl_ ? impl_->units.reject_reason(ticket) : "vision encoder not initialized";
    if (why) return fail_msg(err_out, why);
    auto& cur = impl_->units;
    const VisionGrid1214 grid{cur.plan.n_vit_h, cur.plan.n_vit_w};
    const ds41::vision_job::Unit unit = cur.plan.at(cur.next);
    const cublasStatus_t ss = impl_->cublas_api.set_stream(impl_->cublas, stream);
    if (ss != CUBLAS_STATUS_SUCCESS) return fail_msg(err_out, "cublasSetStream failed: " + std::to_string(int(ss)));
    auto* d_patches = reinterpret_cast<__nv_bfloat16*>(impl_->d_patch_stage);
    if (unit.kind == Kind::Embed) {
        if (!h_patches_bf16) return fail_msg(err_out, "null host patches");
        const cudaError_t mc = cudaMemcpyAsync(
            d_patches, h_patches_bf16, ds41::vision_job::patch_elems(grid.n_vit_h, grid.n_vit_w) * sizeof(uint16_t),
            cudaMemcpyHostToDevice, stream);
        if (mc != cudaSuccess) return fail_msg(err_out, std::string("H2D patch copy failed: ") + cudaGetErrorString(mc));
    }
    __nv_bfloat16* d_aligner_tmp = EncodeBufs(impl_->d_ws, grid).aligner_tmp;
    if (!encode_unit(unit, nullptr, d_patches, grid, d_aligner_tmp, stream, cfg, err_out)) return false;
    if (unit.kind == Kind::Final) {
        kernels::launch_assemble_image_span(
            d_aligner_tmp, weights_.image_start, weights_.image_newline, weights_.image_end,
            unit_rows(), grid.n_llm_h(), grid.n_llm_w(), stream);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return fail_msg(err_out, std::string("CUDA vision unit error: ") + cudaGetErrorString(err));
    ++cur.next;
    return true;
}

// Behind the patches in the patch stage.
__nv_bfloat16* VisionEncoder1214::unit_rows() const noexcept {
    const auto& plan = impl_->units.plan;
    return reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(impl_->d_patch_stage) +
                                            ds41::vision_dp::span_offset_in_stage(plan.n_vit_h, plan.n_vit_w));
}

bool VisionEncoder1214::finish_units(uint64_t job, uint16_t* h_span_out, cudaStream_t stream, std::string* err_out) {
    if (!impl_ || !impl_->units.complete() || impl_->units.job != job || !h_span_out) {
        return fail_msg(err_out, "vision job is not complete");
    }
    const auto& plan = impl_->units.plan;
    // h_span_out is pageable host memory and run_quantum synchronizes this stream immediately
    // after copy_rows().  A pageable D2H copy has been observed to spin forever in the CUDA
    // driver (cuMemcpyDtoHAsync_v2 / cuMemcpyDtoH_v2 on GB10/CUDA 13.5.79).  Use a reusable
    // pinned staging buffer and a stream-ordered async copy instead, then copy to h_span_out.
    const size_t bytes = ds41::vision_dp::span_bytes(plan.n_vit_h, plan.n_vit_w);
    if (impl_->d2h_cap < bytes) {
        void* stage = nullptr;
        const cudaError_t he = cudaHostAlloc(&stage, bytes, cudaHostAllocDefault);
        if (he != cudaSuccess) {
            return fail_msg(err_out, std::string("D2H span stage allocation failed: ") + cudaGetErrorString(he));
        }
        if (impl_->d2h_stage) (void)cudaFreeHost(impl_->d2h_stage);
        impl_->d2h_stage = stage;
        impl_->d2h_cap = bytes;
    }
    const cudaError_t mc = cudaMemcpyAsync(
        impl_->d2h_stage, unit_rows(), bytes, cudaMemcpyDeviceToHost, stream);
    if (mc != cudaSuccess) {
        return fail_msg(err_out, std::string("D2H span copy failed: ") + cudaGetErrorString(mc));
    }
    const cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
        return fail_msg(err_out, std::string("D2H span stream sync failed: ") + cudaGetErrorString(se));
    }
    std::memcpy(h_span_out, impl_->d2h_stage, bytes);
    return true;
}

bool VisionEncoder1214::encode_and_assemble_span(
    const float* d_patches_f32,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    return encode_and_assemble_span_any(d_patches_f32, nullptr, grid, d_span_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder1214::encode_and_assemble_span_bf16(
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    return encode_and_assemble_span_any(nullptr, d_patches_bf16, grid, d_span_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder1214::encode_and_assemble_span_any(
    const float* d_patches_f32,
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    if (!grid.valid() || !d_span_out_bf16) return fail_msg(err_out, "invalid grid or span output pointer");
    if (is_tp_sharded()) return fail_msg(err_out, "single-rank encode called with TP4-sliced vision weights");
    if (!ensure_workspace(grid, err_out)) return false;

    // Aligner output in the second half of the aux region (not overlapping align1_buf).
    __nv_bfloat16* d_aligner_tmp = EncodeBufs(impl_->d_ws, grid).aligner_tmp;

    if (!encode_image_any(d_patches_f32, d_patches_bf16, grid, d_aligner_tmp, stream, cfg, err_out)) return false;
    kernels::launch_assemble_image_span(
        d_aligner_tmp, weights_.image_start, weights_.image_newline, weights_.image_end,
        d_span_out_bf16, grid.n_llm_h(), grid.n_llm_w(), stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return fail_msg(err_out, std::string("assemble_image_span error: ") + cudaGetErrorString(err));
    }
    return true;
}

bool VisionEncoder1214::encode_span_from_host_patches(
    const float* h_patches_f32,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    last_alloc_oom_ = false;
    if (!h_patches_f32 || !grid.valid()) return fail_msg(err_out, "invalid host patches or grid");
    if (is_tp_sharded()) return fail_msg(err_out, "single-rank encode called with TP4-sliced vision weights");
    if (!ensure_impl(err_out)) return false;
    // Allocate workspace BEFORE queuing any async H2D from caller host memory so OOM is 100% clean!
    if (!ensure_workspace(grid, err_out)) return false;
    const size_t nbytes = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(float);
    if (!grow_patch_stage(nbytes, err_out)) return false;
    const cudaError_t mc = cudaMemcpyAsync(impl_->d_patch_stage, h_patches_f32, nbytes, cudaMemcpyHostToDevice, stream);
    if (mc != cudaSuccess) {
        return fail_msg(err_out, std::string("H2D patch copy failed: ") + cudaGetErrorString(mc));
    }
    return encode_and_assemble_span(impl_->d_patch_stage, grid, d_span_out_bf16, stream, cfg, err_out);
}

bool VisionEncoder1214::encode_image_tp(
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_aligner_out_bf16,
    const VisionAllReduceF32Fn& allreduce_f32,
    uint32_t seq_base,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    using C = VisionConfig1214;
    if (!weights_.valid()) return fail_msg(err_out, "vision weights not initialized");
    if (!grid.valid()) return fail_msg(err_out, "invalid VisionGrid1214");
    if (!d_patches_bf16 || !d_aligner_out_bf16) return fail_msg(err_out, "null patch/output pointer");
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp4_encode_geometry(weights_.tp_rank, weights_.tp_size, geom, err_out)) {
        return false;
    }
    if (geom.is_sharded() && !allreduce_f32) {
        return fail_msg(err_out, "TP-sharded vision encode requires allreduce_f32 callback");
    }
    if (!ensure_workspace(grid, err_out)) return false;

    const cublasStatus_t ss = impl_->cublas_api.set_stream(impl_->cublas, stream);
    if (ss != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasSetStream failed: " + std::to_string(int(ss)));
    }

    const uint32_t L = grid.num_patches();
    const uint32_t N = grid.num_aligner_tokens();
    const auto lo = ds41::vision_tp::compute_tp_workspace_layout(grid.n_vit_h, grid.n_vit_w, geom);

    uint8_t* base = static_cast<uint8_t*>(impl_->d_ws);
    auto* x_buf        = reinterpret_cast<__nv_bfloat16*>(base); base += lo.x_bytes;
    auto* h_buf        = reinterpret_cast<__nv_bfloat16*>(base); base += lo.h_bytes;
    uint8_t* scratch   = base;                                   base += lo.scratch_bytes;
    auto* cos_tbl      = reinterpret_cast<float*>(base);         base += lo.rope_bytes;
    auto* sin_tbl      = reinterpret_cast<float*>(base);

    // Lifetime-aliased scratch: big_buf + aux_base are dead during every row-parallel GEMM + AllReduce!
    auto* big_buf  = reinterpret_cast<__nv_bfloat16*>(scratch);
    auto* aux_base = scratch + lo.big_bytes;
    auto* ar_f32   = reinterpret_cast<float*>(scratch);

    auto* q_h = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* k_h = reinterpret_cast<__nv_bfloat16*>(aux_base + lo.qkv_one_bytes);
    auto* v_h = reinterpret_cast<__nv_bfloat16*>(aux_base + 2u * lo.qkv_one_bytes);

    // 1. Replicated Patch Embedding: [L, 588] BF16 -> [L, 1024] + bias + 2D RoPE + Block 0 RMSNorm
    if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, d_patches_bf16, weights_.patch_proj_w,
                            x_buf, L, C::kHidden, C::kPatchDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_add_bias_bf16(x_buf, weights_.patch_proj_b, L, C::kHidden, stream);
    kernels::launch_rope_cos_sin_2d_1214(cos_tbl, sin_tbl, grid.n_vit_h, grid.n_vit_w, C::kRopeTheta, stream);
    kernels::launch_rmsnorm_bf16(x_buf, weights_.blocks[0].norm1_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);

    // 2. 32 Pre-Norm ViT Encoder Blocks (TP-sharded QKV/Attn/Wo and MLP W1/SwiGLU/W2)
    for (uint32_t l = 0u; l < C::kNumLayers; ++l) {
        const auto& B = weights_.blocks[l];
        if (B.wqkv_contiguous) {
            if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.wqkv_w,
                                    big_buf, L, 3u * geom.local_qkv_dim, C::kHidden, 0.0f, err_out)) {
                return false;
            }
            kernels::launch_qkv_bias_split_rope_sharded(
                big_buf, B.wqkv_b, cos_tbl, sin_tbl, q_h, k_h, v_h, L, geom.local_heads, stream);
        } else {
            const size_t part_elems = size_t(L) * geom.local_qkv_dim;
            auto* q_raw = big_buf;
            auto* k_raw = big_buf + part_elems;
            auto* v_raw = big_buf + 2u * part_elems;
            if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.wqkv_q_w,
                                    q_raw, L, geom.local_qkv_dim, C::kHidden, 0.0f, err_out) ||
                !gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.wqkv_k_w,
                                    k_raw, L, geom.local_qkv_dim, C::kHidden, 0.0f, err_out) ||
                !gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.wqkv_v_w,
                                    v_raw, L, geom.local_qkv_dim, C::kHidden, 0.0f, err_out)) {
                return false;
            }
            kernels::launch_qkv_bias_split_rope_parts_sharded(
                q_raw, k_raw, v_raw, B.wqkv_q_b, B.wqkv_k_b, B.wqkv_v_b,
                cos_tbl, sin_tbl, q_h, k_h, v_h, L, geom.local_heads, stream);
        }

        // Local 4-head non-causal FlashAttention-2 -> h_buf [L, local_qkv_dim]
        if (!vit_mma_) {
            kernels::launch_flash_attn_noncausal_d64_sharded(q_h, k_h, v_h, h_buf, L, geom.local_heads, stream);
        } else if (!kernels::launch_vit_attn_mma_d64(q_h, k_h, v_h, h_buf, L, geom.local_heads, {0u, L}, stream)) {
            return fail_msg(err_out, "ViT attention launch refused its query range");
        }

        // Row-parallel Wo -> FP32 partial [L, 1024] -> canonical 4-rank FP32 AllReduce
        if (!gemm_bf16_to_f32_rowmajor_ld(impl_->cublas_api, impl_->cublas, h_buf, B.wo_w,
                                          ar_f32, L, C::kHidden, geom.local_qkv_dim, B.wo_ld, 0.0f, err_out)) {
            return false;
        }
        if (geom.is_sharded()) {
            if (!allreduce_f32(ar_f32, size_t(L) * C::kHidden, stream, seq_base + 2u * l)) {
                return fail_msg(err_out, "TP4 vision attention Wo AllReduce failed at block " + std::to_string(l));
            }
        }

        // Fused BF16-round + Wo bias + residual add + Norm2 -> h_buf [L, 1024]
        kernels::launch_add_f32_bias_residual_rmsnorm_bf16(
            x_buf, ar_f32, B.wo_b, B.norm2_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);

        // Column-parallel MLP W1 + local SwiGLU -> h_buf [L, local_mlp_inter]
        if (B.mlp_w1_contiguous) {
            if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.mlp_w1,
                                    big_buf, L, 2u * geom.local_mlp_inter, C::kHidden, 0.0f, err_out)) {
                return false;
            }
            kernels::launch_swiglu_bf16(big_buf, h_buf, L, geom.local_mlp_inter, stream);
        } else {
            const size_t part_elems = size_t(L) * geom.local_mlp_inter;
            auto* gate_raw = big_buf;
            auto* up_raw   = big_buf + part_elems;
            if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.mlp_w1_gate,
                                    gate_raw, L, geom.local_mlp_inter, C::kHidden, 0.0f, err_out) ||
                !gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.mlp_w1_up,
                                    up_raw, L, geom.local_mlp_inter, C::kHidden, 0.0f, err_out)) {
                return false;
            }
            kernels::launch_swiglu_split_bf16(gate_raw, up_raw, h_buf, L, geom.local_mlp_inter, stream);
        }

        // Row-parallel MLP W2 -> FP32 partial [L, 1024] -> canonical 4-rank FP32 AllReduce
        if (!gemm_bf16_to_f32_rowmajor_ld(impl_->cublas_api, impl_->cublas, h_buf, B.mlp_w2,
                                          ar_f32, L, C::kHidden, geom.local_mlp_inter, B.mlp_w2_ld, 0.0f, err_out)) {
            return false;
        }
        if (geom.is_sharded()) {
            if (!allreduce_f32(ar_f32, size_t(L) * C::kHidden, stream, seq_base + 2u * l + 1u)) {
                return fail_msg(err_out, "TP4 vision MLP W2 AllReduce failed at block " + std::to_string(l));
            }
        }

        // Fused BF16-round + residual add + next block Norm1 (or final vision.norm on last block)
        const __nv_bfloat16* next_norm_w = (l + 1u < C::kNumLayers)
            ? weights_.blocks[l + 1u].norm1_w
            : weights_.final_norm_w;
        kernels::launch_add_f32_bias_residual_rmsnorm_bf16(
            x_buf, ar_f32, nullptr, next_norm_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
    }

    // 3. 3x3 Unfold [N, 9216] -> Column-parallel Aligner W1+GELU(erf) -> Row-parallel Aligner W2 -> AllReduce -> Bias
    kernels::launch_aligner_unfold_3x3(h_buf, big_buf, grid.n_vit_h, grid.n_vit_w, stream);
    if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, big_buf, weights_.aligner_w1_w,
                            h_buf, N, geom.local_aligner_dim, C::kAlignerInDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_gelu_erf_bias_inplace(h_buf, weights_.aligner_w1_b, N, geom.local_aligner_dim, stream);
    if (!gemm_bf16_to_f32_rowmajor_ld(impl_->cublas_api, impl_->cublas, h_buf, weights_.aligner_w2_w,
                                      ar_f32, N, C::kTextHidden, geom.local_aligner_dim, weights_.aligner_w2_ld, 0.0f, err_out)) {
        return false;
    }
    if (geom.is_sharded()) {
        if (!allreduce_f32(ar_f32, size_t(N) * C::kTextHidden, stream, seq_base + 2u * C::kNumLayers)) {
            return fail_msg(err_out, "TP4 vision aligner W2 AllReduce failed");
        }
    }
    kernels::launch_cast_f32_add_bias_bf16(ar_f32, weights_.aligner_w2_b, d_aligner_out_bf16, N, C::kTextHidden, stream);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return fail_msg(err_out, std::string("CUDA TP vision forward error: ") + cudaGetErrorString(err));
    }
    return true;
}

bool VisionEncoder1214::encode_and_assemble_span_tp(
    const __nv_bfloat16* d_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    const VisionAllReduceF32Fn& allreduce_f32,
    uint32_t seq_base,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    if (!grid.valid()) return fail_msg(err_out, "invalid grid for TP span encode");
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp4_encode_geometry(weights_.tp_rank, weights_.tp_size, geom, err_out)) {
        return false;
    }
    if (!ensure_workspace(grid, err_out)) return false;
    const auto lo = ds41::vision_tp::compute_tp_workspace_layout(grid.n_vit_h, grid.n_vit_w, geom);
    // h_buf is sized >= N * kTextHidden * 2 and is disjoint from ar_f32 (which lives in scratch).
    auto* d_aligner_tmp = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(impl_->d_ws) + lo.x_bytes);
    if (!encode_image_tp(d_patches_bf16, grid, d_aligner_tmp, allreduce_f32, seq_base, stream, cfg, err_out)) {
        return false;
    }
    if (d_span_out_bf16 != nullptr) {
        kernels::launch_assemble_image_span(
            d_aligner_tmp, weights_.image_start, weights_.image_newline, weights_.image_end,
            d_span_out_bf16, grid.n_llm_h(), grid.n_llm_w(), stream);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return fail_msg(err_out, std::string("assemble_image_span(TP) error: ") + cudaGetErrorString(err));
        }
    }
    return true;
}

bool VisionEncoder1214::encode_span_from_host_bf16_patches_tp(
    const uint16_t* h_patches_bf16,
    VisionGrid1214 grid,
    __nv_bfloat16* d_span_out_bf16,
    const VisionAllReduceF32Fn& allreduce_f32,
    uint32_t seq_base,
    cudaStream_t stream,
    const VisionConfig1214& cfg,
    std::string* err_out
) {
    last_alloc_oom_ = false;
    if (!h_patches_bf16 || !grid.valid()) return fail_msg(err_out, "invalid host BF16 patches or grid");
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp4_encode_geometry(weights_.tp_rank, weights_.tp_size, geom, err_out)) {
        return false;
    }
    if (!ensure_workspace(grid, err_out)) return false;
    __nv_bfloat16* d_stage = ensure_bf16_patch_stage(grid, err_out);
    if (!d_stage) return false;
    const size_t nbytes = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(uint16_t);
    const cudaError_t mc = cudaMemcpyAsync(d_stage, h_patches_bf16, nbytes, cudaMemcpyHostToDevice, stream);
    if (mc != cudaSuccess) {
        return fail_msg(err_out, std::string("H2D BF16 patch copy failed: ") + cudaGetErrorString(mc));
    }
    return encode_and_assemble_span_tp(d_stage, grid, d_span_out_bf16, allreduce_f32, seq_base, stream, cfg, err_out);
}

} // namespace ds41::vision
