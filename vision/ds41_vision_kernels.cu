// ============================================================================
// vision/ds41_vision_kernels.cu — Clean-Room Blackwell (sm_121a) BF16 CUDA
//                                 Runtime for DeepSeek-V4.1-Flash-1214 Vision
//                                 (32-Layer ViT + 3x3 Aligner + Span Builder)
//
// Matches `deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/vision.py` equation
// for equation:
//   - Linear patch_embed [588 -> 1024] + bias (no learned pos_emb)
//   - Split-half 2D RoPE (rope_dim=32, theta=10000, [h_freqs(16) | w_freqs(16)])
//   - 32 pre-norm blocks: RMSNorm(1e-6), QKV+bias, 16x64 bidirectional FA2,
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
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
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

// 7. Bidirectional Non-Causal FlashAttention-2 for head_dim = 64, n_heads = 16
//    One warp per query token (4 warps = 128 threads per CTA = 4 queries per CTA),
//    32 lanes hold 2 dims each (d0 = lane, d1 = lane + 32), shared-memory tiled K/V (TILE_K = 32).
__global__ __launch_bounds__(128)
void flash_attn_noncausal_d64_kernel(
    const __nv_bfloat16* __restrict__ q_h, // [16, L, 64]
    const __nv_bfloat16* __restrict__ k_h, // [16, L, 64]
    const __nv_bfloat16* __restrict__ v_h, // [16, L, 64]
    __nv_bfloat16* __restrict__ out,       // [L, 1024]
    uint32_t L
) {
    constexpr uint32_t NH = VisionConfig1214::kNumHeads; // 16
    constexpr uint32_t HD = VisionConfig1214::kHeadDim;  // 64
    constexpr uint32_t TILE_K = 32u;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)

    const uint32_t head = blockIdx.y;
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
        // Cooperative load of K and V tile (128 threads load 32 * 64 = 2048 elems -> 16 elems/thread)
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

    if (qi < L && l_i > 0.0f) {
        const float inv_l = 1.0f / l_i;
        __nv_bfloat16* dst = out + size_t(qi) * (NH * HD) + size_t(head) * HD;
        dst[lane]       = __float2bfloat16_rn(o0 * inv_l);
        dst[lane + 32u] = __float2bfloat16_rn(o1 * inv_l);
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

    bool load(std::string* err_out) {
        if (lib) return true;
        static constexpr const char* kCandidates[] = {
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so",
            "/usr/local/cuda/lib64/libcublas.so.13",
            "/usr/local/cuda/lib64/libcublas.so.12",
            "/usr/local/cuda/lib64/libcublas.so",
        };
        for (const char* path : kCandidates) {
            lib = ::dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) {
            const char* dl = ::dlerror();
            return fail_msg(err_out, std::string("lazy dlopen(libcublas.so) failed: ") + (dl ? dl : "not found"));
        }
        create     = reinterpret_cast<FnCreate>(::dlsym(lib, "cublasCreate_v2"));
        destroy    = reinterpret_cast<FnDestroy>(::dlsym(lib, "cublasDestroy_v2"));
        set_stream = reinterpret_cast<FnSetStream>(::dlsym(lib, "cublasSetStream_v2"));
        gemm_ex    = reinterpret_cast<FnGemmEx>(::dlsym(lib, "cublasGemmEx"));
        if (!create || !destroy || !set_stream || !gemm_ex) {
            ::dlclose(lib);
            lib = nullptr;
            create = nullptr;
            destroy = nullptr;
            set_stream = nullptr;
            gemm_ex = nullptr;
            return fail_msg(err_out, "libcublas.so missing required v2 symbols (cublasCreate_v2/cublasGemmEx)");
        }
        return true;
    }

    ~LazyCublasApi() noexcept {
        if (lib) {
            ::dlclose(lib);
            lib = nullptr;
        }
    }
};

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
    const float alpha = 1.0f;
    const cublasStatus_t st = api.gemm_ex(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        int(N), int(M), int(K),
        &alpha,
        B, CUDA_R_16BF, int(K),
        A, CUDA_R_16BF, int(K),
        &beta,
        C, CUDA_R_16BF, int(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasGemmEx failed with status " + std::to_string(int(st)));
    }
    return true;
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

void launch_flash_attn_noncausal_d64(
    const __nv_bfloat16* q_h, const __nv_bfloat16* k_h, const __nv_bfloat16* v_h,
    __nv_bfloat16* out_row_major, uint32_t L, cudaStream_t stream
) {
    if (L == 0u) return;
    dim3 grd((L + 3u) / 4u, VisionConfig1214::kNumHeads);
    flash_attn_noncausal_d64_kernel<<<grd, 128, 0, stream>>>(q_h, k_h, v_h, out_row_major, L);
}

void launch_swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, uint32_t rows, uint32_t inter_dim, cudaStream_t stream) {
    if (rows == 0u || inter_dim == 0u) return;
    dim3 grd((inter_dim + 255u) / 256u, rows);
    swiglu_bf16_kernel<<<grd, 256, 0, stream>>>(gate_up, out, rows, inter_dim);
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

    ~Impl() {
        if (d_patch_stage) cudaFree(d_patch_stage);
        if (d_ws) cudaFree(d_ws);
        if (cublas && cublas_api.destroy) cublas_api.destroy(cublas);
    }
};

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

size_t VisionEncoder1214::max_workspace_bytes() noexcept {
    // Worst-case valid grid over all num_span_tokens <= 1024: (n_vit_h=3, n_vit_w=3063) -> L=9189, N=1021 (~190.69 MiB)
    return workspace_bytes(VisionGrid1214{3u, 3063u});
}

size_t VisionEncoder1214::max_patch_stage_bytes() noexcept {
    // Worst-case FP32 patch staging: L=9189 * 588 * 4 B (~20.61 MiB)
    return size_t(3u) * size_t(3063u) * VisionConfig1214::kPatchDim * sizeof(float);
}

size_t VisionEncoder1214::reserved_workspace_bytes() const noexcept {
    return impl_ ? (impl_->ws_cap + impl_->patch_cap) : 0u;
}

bool VisionEncoder1214::reserve_max_workspace(std::string* err_out) {
    if (!ensure_impl(err_out)) return false;
    const VisionGrid1214 max_grid{3u, 3063u};
    if (!ensure_workspace(max_grid, err_out)) return false;
    const size_t pbytes = max_patch_stage_bytes();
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
    const size_t need = workspace_bytes(grid);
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

bool VisionEncoder1214::init(
    const char* pack_path,
    cudaStream_t stream,
    std::string* err_out,
    const uint8_t* expected_checkpoint_sha256,
    bool allow_synthetic
) {
    release();
    VisionWeights1214 w{};
    if (!load_vision_pack_cuda(pack_path, w, stream, err_out, expected_checkpoint_sha256, allow_synthetic)) return false;
    weights_ = w;
    owns_weights_ = true;
    if (!ensure_impl(err_out)) {
        release();
        return false;
    }
    return true;
}

bool VisionEncoder1214::init_from_pack(const ds41::pack::PackVmmLoader& loader, std::string* err_out) {
    release();
    VisionWeights1214 w{};
    if (!bind_vision_weights_from_pack(loader, w, err_out)) return false;
    weights_ = w;
    owns_weights_ = false;
    if (!ensure_impl(err_out)) {
        release();
        return false;
    }
    return true;
}

bool VisionEncoder1214::init_with_weights(const VisionWeights1214& w, std::string* err_out) {
    release();
    if (!w.valid()) return fail_msg(err_out, "invalid externally-owned vision weights");
    weights_ = w;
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
    using C = VisionConfig1214;
    if (!weights_.valid()) return fail_msg(err_out, "vision weights not initialized");
    if (!grid.valid()) return fail_msg(err_out, "invalid VisionGrid1214");
    if (!d_patches_f32 || !d_aligner_out_bf16) return fail_msg(err_out, "null patch/output pointer");
    if (!ensure_workspace(grid, err_out)) return false;

    const cublasStatus_t ss = impl_->cublas_api.set_stream(impl_->cublas, stream);
    if (ss != CUBLAS_STATUS_SUCCESS) {
        return fail_msg(err_out, "cublasSetStream failed: " + std::to_string(int(ss)));
    }

    const uint32_t L = grid.num_patches();
    const uint32_t N = grid.num_aligner_tokens();

    const size_t x_bytes    = a256(size_t(L) * C::kHidden * 2u);
    const size_t h_bytes    = a256(std::max<size_t>(size_t(L) * C::kHidden, size_t(L) * C::kPatchDim) * 2u);
    const size_t big_elems  = std::max<size_t>({size_t(L) * (2u * C::kMlpInter), size_t(L) * (3u * C::kHidden), size_t(N) * C::kAlignerInDim});
    const size_t big_bytes  = a256(big_elems * 2u);
    const size_t qkv_one    = a256(size_t(L) * C::kHidden * 2u);
    const size_t aux_bytes  = a256(std::max<size_t>({3u * qkv_one, size_t(L) * C::kMlpInter * 2u, size_t(N) * C::kTextHidden * 2u * 2u}));
    const size_t rope_bytes = a256(size_t(L) * C::kRopeDim * sizeof(float));

    uint8_t* base = static_cast<uint8_t*>(impl_->d_ws);
    auto* x_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += x_bytes;
    auto* h_buf    = reinterpret_cast<__nv_bfloat16*>(base); base += h_bytes;
    auto* big_buf  = reinterpret_cast<__nv_bfloat16*>(base); base += big_bytes;
    auto* aux_base = base;                                   base += aux_bytes;
    auto* cos_tbl  = reinterpret_cast<float*>(base);         base += rope_bytes;
    auto* sin_tbl  = reinterpret_cast<float*>(base);

    auto* q_h = reinterpret_cast<__nv_bfloat16*>(aux_base);
    auto* k_h = reinterpret_cast<__nv_bfloat16*>(aux_base + qkv_one);
    auto* v_h = reinterpret_cast<__nv_bfloat16*>(aux_base + 2u * qkv_one);
    auto* swiglu_buf = reinterpret_cast<__nv_bfloat16*>(aux_base);

    // 1. Patch embedding: [L, 588] -> BF16 -> Linear(588->1024) + bias
    kernels::launch_cast_f32_to_bf16(d_patches_f32, h_buf, uint64_t(L) * C::kPatchDim, stream);
    if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, weights_.patch_proj_w, x_buf, L, C::kHidden, C::kPatchDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_add_bias_bf16(x_buf, weights_.patch_proj_b, L, C::kHidden, stream);
    kernels::launch_rope_cos_sin_2d_1214(cos_tbl, sin_tbl, grid.n_vit_h, grid.n_vit_w, C::kRopeTheta, stream);

    // 2. 32 Pre-Norm ViT Encoder Blocks
    for (uint32_t l = 0u; l < C::kNumLayers; ++l) {
        const auto& B = weights_.blocks[l];
        kernels::launch_rmsnorm_bf16(x_buf, B.norm1_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
        if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.wqkv_w, big_buf, L, 3u * C::kHidden, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_qkv_bias_split_rope_1214(big_buf, B.wqkv_b, cos_tbl, sin_tbl, q_h, k_h, v_h, L, stream);
        kernels::launch_flash_attn_noncausal_d64(q_h, k_h, v_h, big_buf, L, stream);
        if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, big_buf, B.wo_w, h_buf, L, C::kHidden, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_add_bias_residual_bf16(x_buf, h_buf, B.wo_b, L, C::kHidden, stream);

        kernels::launch_rmsnorm_bf16(x_buf, B.norm2_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
        if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, h_buf, B.mlp_w1, big_buf, L, 2u * C::kMlpInter, C::kHidden, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_swiglu_bf16(big_buf, swiglu_buf, L, C::kMlpInter, stream);
        if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, swiglu_buf, B.mlp_w2, h_buf, L, C::kHidden, C::kMlpInter, 0.0f, err_out)) {
            return false;
        }
        kernels::launch_add_bias_residual_bf16(x_buf, h_buf, nullptr, L, C::kHidden, stream);
    }

    // 3. Final RMSNorm -> 3x3 Unfold [N, 9216] -> Aligner W1+bias -> GELU(erf) -> W2+bias
    kernels::launch_rmsnorm_bf16(x_buf, weights_.final_norm_w, h_buf, L, C::kHidden, cfg.rms_norm_eps, stream);
    kernels::launch_aligner_unfold_3x3(h_buf, big_buf, grid.n_vit_h, grid.n_vit_w, stream);

    auto* align1_buf = reinterpret_cast<__nv_bfloat16*>(aux_base);
    if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, big_buf, weights_.aligner_w1_w, align1_buf, N, C::kTextHidden, C::kAlignerInDim, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_gelu_erf_bias_inplace(align1_buf, weights_.aligner_w1_b, N, C::kTextHidden, stream);
    if (!gemm_bf16_rowmajor(impl_->cublas_api, impl_->cublas, align1_buf, weights_.aligner_w2_w, d_aligner_out_bf16, N, C::kTextHidden, C::kTextHidden, 0.0f, err_out)) {
        return false;
    }
    kernels::launch_add_bias_bf16(d_aligner_out_bf16, weights_.aligner_w2_b, N, C::kTextHidden, stream);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return fail_msg(err_out, std::string("CUDA vision forward error: ") + cudaGetErrorString(err));
    }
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
    if (!grid.valid() || !d_span_out_bf16) return fail_msg(err_out, "invalid grid or span output pointer");
    if (!ensure_workspace(grid, err_out)) return false;

    using C = VisionConfig1214;
    const uint32_t L = grid.num_patches();
    const uint32_t N = grid.num_aligner_tokens();
    const size_t x_bytes   = a256(size_t(L) * C::kHidden * 2u);
    const size_t h_bytes   = a256(std::max<size_t>(size_t(L) * C::kHidden, size_t(L) * C::kPatchDim) * 2u);
    const size_t big_elems = std::max<size_t>({size_t(L) * (2u * C::kMlpInter), size_t(L) * (3u * C::kHidden), size_t(N) * C::kAlignerInDim});
    const size_t big_bytes = a256(big_elems * 2u);
    const size_t align_slot_bytes = a256(size_t(N) * C::kTextHidden * 2u);
    uint8_t* aux_base = static_cast<uint8_t*>(impl_->d_ws) + x_bytes + h_bytes + big_bytes;
    // Place aligner output in second half of aux_base (non-overlapping with align1_buf at aux_base!)
    auto* d_aligner_tmp = reinterpret_cast<__nv_bfloat16*>(aux_base + align_slot_bytes);

    if (!encode_image(d_patches_f32, grid, d_aligner_tmp, stream, cfg, err_out)) return false;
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
    if (!ensure_impl(err_out)) return false;
    // Allocate workspace BEFORE queuing any async H2D from caller host memory so OOM is 100% clean!
    if (!ensure_workspace(grid, err_out)) return false;
    const size_t nbytes = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim * sizeof(float);
    if (impl_->patch_cap < nbytes) {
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
    }
    const cudaError_t mc = cudaMemcpyAsync(impl_->d_patch_stage, h_patches_f32, nbytes, cudaMemcpyHostToDevice, stream);
    if (mc != cudaSuccess) {
        return fail_msg(err_out, std::string("H2D patch copy failed: ") + cudaGetErrorString(mc));
    }
    return encode_and_assemble_span(impl_->d_patch_stage, grid, d_span_out_bf16, stream, cfg, err_out);
}

} // namespace ds41::vision
