#pragma once

// ============================================================================
// include/ds41_dspark_mxfp4_head.cuh — Blackwell MXFP4-BF16TC C1 Draft Head
//   + Zero-Workspace Exact-BF16 Stripe Refine Kernels
//
// Design:
//   - Weight storage: 87.91 MB/rank for [32320, 5120] (82.74 MB E2M1 + 5.17 MB UE8M0).
//   - Pass 1 (`k_mxfp4_bf16_tc` / `k_mxfp4_bf16_tc_r16`):
//       Widens E2M1 nibbles + UE8M0 scales to BF16 in registers and runs split-K
//       `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly on exact
//       BF16 activations (zero activation quantization error, 251 GB/s on GB10).
//       Register-widening helper (`widen16_fp4_to_bf16`) and split-K tiled GEMV
//       structure adapted from MiaAI-Lab's MIT-licensed `gemv_fp4.cu`.
//   - Pass 2 (`k_bf16_stripe_refine<STRIPE, TOP_R>`, modes 1 and 2):
//       Rescores top-2 candidates per 1024-token (or 512-token) stripe using
//       the already-resident BF16 `head.weight` (zero extra weight VRAM, zero
//       extra workspace), restoring 100.00% Top-1 and 99.66-99.80% Top-8 recall
//       vs exact BF16 at 0.372-0.386 ms/step (M=5) and 0.378-0.397 ms/step (M=7).
// ============================================================================

#include "ds41_dspark_mxfp4_head.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ds41::dspark_mxfp4_head::cuda {

namespace detail {

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 16 E2M1 nibbles (8 bytes in lo, hi) -> 8 bf16x2 words of w * 2^(s - 127).
// Exact for all 16 E2M1 codes (including subnormal +-0.5) when 1 <= s <= 128.
// Adapted from MiaAI-Lab (MIT) gemv_fp4.cu.
__device__ __forceinline__ void widen16_fp4_to_bf16(
    uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]
) {
    const __nv_bfloat162 f = __bfloat162bfloat162(
        __ushort_as_bfloat16(static_cast<uint16_t>((s + 126u) << 7)));
    const uint32_t v[2] = {lo, hi};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w4 = v[h] >> 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t y = __byte_perm(v[h], w4, ((4 + j) << 12) | ((4 + j) << 8) | (j << 4) | j);
            uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
            __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
            o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
        }
    }
}

__device__ __forceinline__ float coop_bf16_dot_4warp(
    const __nv_bfloat16* __restrict__ xrow,
    const __nv_bfloat16* __restrict__ wrow,
    int K, float* sm_red
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* xu4 = reinterpret_cast<const uint4*>(xrow);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wrow);
    const int n8 = K >> 3;

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = ldg_stream128(wu4 + i);
        const uint4 xv = __ldg(xu4 + i);
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
              fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
              fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
              fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) sm_red[warp] = acc;
    __syncthreads();
    if (tid == 0) return sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    return 0.0f;
}

} // namespace detail

// ============================================================================
// 1. One-time GPU Quantizer: BF16 head.weight [N, K] -> Tiled MXFP4 (MSE-opt)
// ============================================================================
template <int = 0>
__global__ void build_mxfp4_draft_head_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_tiled,
    uint8_t* __restrict__ S_tiled,
    uint32_t* __restrict__ err_flag,
    int N, int K
) {
    const int k_blks = K >> 5;
    const size_t total_blks = static_cast<size_t>(N) * static_cast<size_t>(k_blks);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    const int n  = static_cast<int>(idx / static_cast<size_t>(k_blks));
    const int kb = static_cast<int>(idx - static_cast<size_t>(n) * static_cast<size_t>(k_blks));
    const __nv_bfloat16* src = W_bf16 + static_cast<size_t>(n) * K + kb * 32;

    float vals[32];
    bool non_finite = false;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(src[i]);
        if (!isfinite(v)) non_finite = true;
        vals[i] = v;
    }
    if (non_finite) {
        atomicExch(err_flag, 1u);
        return;
    }

    alignas(8) uint8_t packed[16];
    const uint8_t s4 = ds41::dspark_diet_p20a::quantize_block32_to_mxfp4_mse(vals, packed);
    if (s4 == 0u || s4 > 128u) {
        atomicExch(err_flag, 2u);
        return;
    }

    const int J = K >> 7;
    const size_t tile = static_cast<size_t>(n >> 3) * J + static_cast<size_t>(kb >> 2);
    const int g   = n & 7;
    const int sub = kb & 3;
    S_tiled[tile * 32u + g * 4 + sub] = s4;

    const int h  = sub >> 1;
    const int t0 = (sub & 1) * 2;
    const int t1 = t0 + 1;
    uint2 p0{}, p1{};
    std::memcpy(&p0, packed + 0, sizeof(uint2));
    std::memcpy(&p1, packed + 8, sizeof(uint2));
    uint8_t* dst = W_tiled + tile * 512u + g * 64;
    *reinterpret_cast<uint2*>(dst + t0 * 16 + h * 8) = p0;
    *reinterpret_cast<uint2*>(dst + t1 * 16 + h * 8) = p1;
}

// ============================================================================
// 2. Pass 1: Split-K MXFP4-BF16TC GEMV (M <= 8 and 9 <= M <= 16)
//    Adapted from MiaAI-Lab (MIT) gemv_fp4.cu (MT=2, WN=1, WK=8 -> 251 GB/s).
// ============================================================================
template <int MT = 2, int WN = 1, int WK = 8>
__global__ void __launch_bounds__(32 * WN * WK)
k_mxfp4_bf16_tc_r8(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int N, int K, float* __restrict__ yf
) {
    constexpr int RB = 8;
    constexpr int KU = 2;
    constexpr int ROWS_CTA = WN * 8 * MT;
    __shared__ float red[WK * RB * ROWS_CTA];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wi_n = warp % WN, wi_k = warp / WN;
    const int n_cta = blockIdx.x * ROWS_CTA, n0 = n_cta + wi_n * 8 * MT;
    const int J = K >> 7;
    const int j0 = (J * wi_k) / WK, j1 = (J * (wi_k + 1)) / WK;
    const bool live = g < M;

    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + static_cast<size_t>(n >> 3) * J * 512u + 16 * lane;
        srow[i] = S + static_cast<size_t>(n >> 3) * J * 32u + 4 * g;
    }
    const __nv_bfloat16* xrow = x + static_cast<size_t>(live ? g : 0) * K + 16 * t;
    const int sh = 8 * (t >> 1);

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint32_t sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u)
            if (j + u < j1)
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = detail::ldg_stream128(wrow[i] + static_cast<size_t>(j + u) * 512u);
                    s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + static_cast<size_t>(j + u) * 32u));
                }
    };
    auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0;
                if (live) {
                    a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    uint32_t wv[8];
                    detail::widen16_fp4_to_bf16(h ? b[u][i].z : b[u][i].x,
                                                h ? b[u][i].w : b[u][i].y,
                                                (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
                    detail::mma_bf16_m16n8k16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
                    detail::mma_bf16_m16n8k16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
                    detail::mma_bf16_m16n8k16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
                    detail::mma_bf16_m16n8k16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
            red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * ROWS_CTA; idx += blockDim.x) {
        const int m = idx / ROWS_CTA, r = idx - m * ROWS_CTA;
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < WK; ++k) v += red[(k * RB + m) * ROWS_CTA + r];
        yf[static_cast<size_t>(m) * N + n_cta + r] = v;
    }
}

template <int MT = 2, int WN = 1, int WK = 8>
__global__ void __launch_bounds__(32 * WN * WK)
k_mxfp4_bf16_tc_r16(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int N, int K, float* __restrict__ yf
) {
    constexpr int RB = 16;
    constexpr int KU = 2;
    constexpr int ROWS_CTA = WN * 8 * MT;
    __shared__ float red[WK * RB * ROWS_CTA];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wi_n = warp % WN, wi_k = warp / WN;
    const int n_cta = blockIdx.x * ROWS_CTA, n0 = n_cta + wi_n * 8 * MT;
    const int J = K >> 7;
    const int j0 = (J * wi_k) / WK, j1 = (J * (wi_k + 1)) / WK;
    const bool live  = g < M;
    const bool live2 = (g + 8) < M;

    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int n = n0 + 8 * i;
        wrow[i] = W + static_cast<size_t>(n >> 3) * J * 512u + 16 * lane;
        srow[i] = S + static_cast<size_t>(n >> 3) * J * 32u + 4 * g;
    }
    const __nv_bfloat16* xrow  = x + static_cast<size_t>(live  ? g     : 0) * K + 16 * t;
    const __nv_bfloat16* xrow2 = x + static_cast<size_t>(live2 ? g + 8 : 0) * K + 16 * t;
    const int sh = 8 * (t >> 1);

    float c[MT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.0f;

    uint4 ba[KU][MT], bb[KU][MT];
    uint32_t sa[KU][MT], sb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u)
            if (j + u < j1)
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    b[u][i] = detail::ldg_stream128(wrow[i] + static_cast<size_t>(j + u) * 512u);
                    s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + static_cast<size_t>(j + u) * 32u));
                }
    };
    auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
        #pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (j + u >= j1) break;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = (2 * (j + u) + h) * 64;
                uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0, b0 = a0, b1 = a0;
                if (live) {
                    a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
                    a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
                }
                if (live2) {
                    b0 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0));
                    b1 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
                }
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    uint32_t wv[8];
                    detail::widen16_fp4_to_bf16(h ? b[u][i].z : b[u][i].x,
                                                h ? b[u][i].w : b[u][i].y,
                                                (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
                    detail::mma_bf16_m16n8k16(c[i], a0.x, b0.x, a0.y, b0.y, wv[0], wv[1]);
                    detail::mma_bf16_m16n8k16(c[i], a0.z, b0.z, a0.w, b0.w, wv[2], wv[3]);
                    detail::mma_bf16_m16n8k16(c[i], a1.x, b1.x, a1.y, b1.y, wv[4], wv[5]);
                    detail::mma_bf16_m16n8k16(c[i], a1.z, b1.z, a1.w, b1.w, wv[6], wv[7]);
                }
            }
        }
    };

    load(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * KU) {
        if (j + KU < j1) load(bb, sb, j + KU);
        comp(ba, sa, j);
        if (j + KU >= j1) break;
        if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
        comp(bb, sb, j + KU);
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g) * ROWS_CTA + r]     = c[i][0];
            red[(wi_k * RB + g) * ROWS_CTA + r + 1] = c[i][1];
        }
    }
    if (live2) {
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wi_n * 8 * MT + 8 * i + 2 * t;
            red[(wi_k * RB + g + 8) * ROWS_CTA + r]     = c[i][2];
            red[(wi_k * RB + g + 8) * ROWS_CTA + r + 1] = c[i][3];
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * ROWS_CTA; idx += blockDim.x) {
        const int m = idx / ROWS_CTA, r = idx - m * ROWS_CTA;
        float v = 0.0f;
        #pragma unroll
        for (int k = 0; k < WK; ++k) v += red[(k * RB + m) * ROWS_CTA + r];
        yf[static_cast<size_t>(m) * N + n_cta + r] = v;
    }
}

// ============================================================================
// 3. Pass 2: Zero-Workspace Exact-BF16 Stripe Refine (Top-R per STRIPE)
//    Reads resident BF16 `head.weight` directly — zero extra VRAM/workspace,
//    row-independent (BINV=1), deterministic tie-break on smallest token id.
// ============================================================================
template <int STRIPE, int TOP_R>
__global__ void __launch_bounds__(128)
k_bf16_stripe_refine(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_bf16,
    float* __restrict__ Y,
    int N, int K
) {
    static_assert((STRIPE % 128) == 0);
    const int m    = static_cast<int>(blockIdx.y);
    const int base = static_cast<int>(blockIdx.x) * STRIPE;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* ym = Y + static_cast<size_t>(m) * N;

    __shared__ float sm_val[4];
    __shared__ int   sm_id[4];
    __shared__ int   sel[TOP_R];
    __shared__ float sm_red[4];

    constexpr int PER_T = STRIPE / 128;
    float v[PER_T];
    int   id[PER_T];
    #pragma unroll
    for (int i = 0; i < PER_T; ++i) {
        const int idx = base + i * 128 + tid;
        id[i] = (idx < N) ? idx : -1;
        v[i]  = (idx < N) ? ym[idx] : -1e38f;
    }

    for (int r = 0; r < TOP_R; ++r) {
        float bv = -1e38f;
        int   bi = -1;
        #pragma unroll
        for (int i = 0; i < PER_T; ++i) {
            if (id[i] >= 0 && v[i] > bv) { bv = v[i]; bi = id[i]; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_val[warp] = bv; sm_id[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_val[0];
            int   gi = sm_id[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (sm_val[w] > gv || (sm_val[w] == gv && sm_id[w] >= 0 && (gi < 0 || sm_id[w] < gi))) {
                    gv = sm_val[w]; gi = sm_id[w];
                }
            }
            sel[r] = gi;
        }
        __syncthreads();
        const int chosen = sel[r];
        #pragma unroll
        for (int i = 0; i < PER_T; ++i) {
            if (id[i] == chosen) { id[i] = -1; v[i] = -1e38f; }
        }
    }

    const __nv_bfloat16* xrow = X + static_cast<size_t>(m) * K;
    for (int r = 0; r < TOP_R; ++r) {
        const int n = sel[r];
        if (n >= 0 && n < N) {
            const float exact_v = detail::coop_bf16_dot_4warp(
                xrow, W_bf16 + static_cast<size_t>(n) * K, K, sm_red);
            if (tid == 0) ym[n] = exact_v;
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Public Launchers
// ============================================================================
inline cudaError_t launch_build_mxfp4_draft_head(
    const __nv_bfloat16* d_w_bf16,
    uint8_t* d_w4,
    uint8_t* d_s4,
    uint32_t* d_overflow_cnt,
    int N, int K,
    cudaStream_t stream
) {
    if (!d_w_bf16 || !d_w4 || !d_s4 || !d_overflow_cnt || !shape_valid(N, K)) {
        return cudaErrorInvalidValue;
    }
    const size_t total_blks = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    const unsigned int grid = static_cast<unsigned int>((total_blks + 255u) / 256u);
    build_mxfp4_draft_head_kernel<><<<grid, 256, 0, stream>>>(
        d_w_bf16, d_w4, d_s4, d_overflow_cnt, N, K);
    return cudaGetLastError();
}

inline bool launch_mxfp4_draft_head(
    const __nv_bfloat16* d_x,
    const DeviceView& head,
    const __nv_bfloat16* d_w_bf16,
    float* d_y,
    int M, int N, int K,
    Mode mode,
    cudaStream_t stream
) {
    if (!is_enabled(mode) || !d_x || !head.valid() || !d_y ||
        head.vocab_local != N || head.hidden_size != K ||
        !can_launch(M, N, K, false) ||
        ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(head.w4) & 15u) != 0u)) {
        return false;
    }
    if (needs_bf16_refine(mode)) {
        if (!d_w_bf16 || ((reinterpret_cast<uintptr_t>(d_w_bf16) & 15u) != 0u)) {
            return false;
        }
    }

    constexpr int MT = 2, WN = 1, WK = 8;
    constexpr int ROWS_CTA = WN * 8 * MT; // 16
    const dim3 grid(static_cast<unsigned int>(N / ROWS_CTA));
    const dim3 block(32u * WN * WK);

    if (M <= 8) {
        k_mxfp4_bf16_tc_r8<MT, WN, WK><<<grid, block, 0, stream>>>(
            d_x, M, head.w4, head.s4, N, K, d_y);
    } else {
        k_mxfp4_bf16_tc_r16<MT, WN, WK><<<grid, block, 0, stream>>>(
            d_x, M, head.w4, head.s4, N, K, d_y);
    }

    if (mode == Mode::Refine1024Top2) {
        k_bf16_stripe_refine<1024, 2><<<dim3(static_cast<unsigned int>((N + 1023) / 1024),
                                             static_cast<unsigned int>(M)),
                                        128, 0, stream>>>(d_x, d_w_bf16, d_y, N, K);
    } else if (mode == Mode::Refine512Top2) {
        k_bf16_stripe_refine<512, 2><<<dim3(static_cast<unsigned int>((N + 511) / 512),
                                            static_cast<unsigned int>(M)),
                                       128, 0, stream>>>(d_x, d_w_bf16, d_y, N, K);
    }
    return true;
}

} // namespace ds41::dspark_mxfp4_head::cuda
