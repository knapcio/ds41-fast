// src/runtime/05_embed_mhc.cuh — Embedding, vision injection, and 4-stream mHC kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/05_embed_mhc.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 1. Embedding Lookup + 4-Stream mHC Init
// ============================================================================
__global__ void rt_embed_mhc_init_kernel(
    const int32_t* __restrict__ token_ids,
    const void* __restrict__ embed_w,
    uint32_t embed_dtype,
    __nv_bfloat16* __restrict__ h4_out, // [M, 4, H]
    float* __restrict__ pre_mix_out,    // [M, 4]
    int M, int H, int vocab_size,
    int32_t* topk_count = nullptr, int32_t* candidate_count = nullptr
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    if (d == 0) {
        if (topk_count) topk_count[m] = 0;
        if (candidate_count) candidate_count[m] = 0;
        pre_mix_out[m * 4 + 0] = 1.0f;
        pre_mix_out[m * 4 + 1] = 0.0f;
        pre_mix_out[m * 4 + 2] = 0.0f;
        pre_mix_out[m * 4 + 3] = 0.0f;
    }
    if (d >= H) return;
    int tid = token_ids[m];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    float v = dev_load_dense_elem(embed_w, embed_dtype, static_cast<size_t>(tid) * H + d);
    __nv_bfloat16 bv = __float2bfloat16(v);
    const size_t base = static_cast<size_t>(m) * 4 * H;
    h4_out[base + 0 * H + d] = bv;
    h4_out[base + 1 * H + d] = bv;
    h4_out[base + 2 * H + d] = bv;
    h4_out[base + 3 * H + d] = bv;
}

#if defined(DS41_PACKED_BF16_HPP_INCLUDED)
// Stage B W1: Exact 0-ULP 12-bit Packed BF16 Embedding Lookup + 4-Stream mHC Init
// (Credit: Christopher Owen `spark-ds41f` `packed_bf16.py`, Apache-2.0).
// Opt-in path: 0 impact on standard `rt_embed_mhc_init_kernel` when inactive!
__global__ void rt_embed_mhc_init_packed12_kernel(
    const int32_t* __restrict__ token_ids,
    ::ds41::packed_bf16::PackedBf16DeviceView embed_packed12,
    __nv_bfloat16* __restrict__ h4_out, // [M, 4, H]
    float* __restrict__ pre_mix_out,    // [M, 4]
    int M, int H, int vocab_size,
    int32_t* topk_count = nullptr, int32_t* candidate_count = nullptr
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    if (d == 0) {
        if (topk_count) topk_count[m] = 0;
        if (candidate_count) candidate_count[m] = 0;
        pre_mix_out[m * 4 + 0] = 1.0f;
        pre_mix_out[m * 4 + 1] = 0.0f;
        pre_mix_out[m * 4 + 2] = 0.0f;
        pre_mix_out[m * 4 + 3] = 0.0f;
    }
    if (d >= H) return;
    int tid = token_ids[m];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    const uint16_t raw_bf16 = ::ds41::packed_bf16::load_packed12_bf16_u16(embed_packed12, tid, d);
    const __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw_bf16);
    const size_t base = static_cast<size_t>(m) * 4 * H;
    h4_out[base + 0 * H + d] = bv;
    h4_out[base + 1 * H + d] = bv;
    h4_out[base + 2 * H + d] = bv;
    h4_out[base + 3 * H + d] = bv;
}
#endif

// v0.7 Native Vision: overwrite image-span rows in d_h4_a_ across all 4 mHC streams.
// Never launched on text-only prompts (zero overhead, 0-ULP text-only invariance).
// WH-10 P0-3: When `rx_comp != nullptr` (worker async RoCE receive), verify completion
// record BEFORE reading any BF16 bytes from `vis_embeds` (fail-closed against stale/partial slab!).
__global__ void rt_vision_inject_mhc_kernel(
    const __nv_bfloat16* __restrict__ vis_embeds, // [num_embeds, H]
    const uint32_t* __restrict__ chunk_rows,      // [K]
    const uint32_t* __restrict__ embed_indices,   // [K]
    __nv_bfloat16* __restrict__ h4_out,           // [M, 4, H]
    int K, int H,
    const ds41::vision::VisionRxCompletion* __restrict__ rx_comp = nullptr,
    uint32_t rx_expected_seq = 0u
) {
    const int k = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K || d >= H) return;
    if (rx_comp != nullptr && !ds41::vision::vision_rx_completion_valid(*rx_comp, rx_expected_seq)) {
        return;
    }
    const uint32_t row  = chunk_rows[k];
    const uint32_t eidx = embed_indices[k];
    const __nv_bfloat16 bv = vis_embeds[static_cast<size_t>(eidx) * H + d];
    const size_t base = static_cast<size_t>(row) * 4 * H;
    h4_out[base + 0 * H + d] = bv;
    h4_out[base + 1 * H + d] = bv;
    h4_out[base + 2 * H + d] = bv;
    h4_out[base + 3 * H + d] = bv;
}

// ============================================================================
// 2. Exact 4-Stream mHC Hyper-Connection Projection + Sinkhorn-20
//    Vectorized uint4 BF16 + Blackwell TC MMA for large M (100% lossless!)
// ============================================================================
__global__ void rt_mhc_rsqrt_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, H4] (H4 = 20480, multiple of 8)
    float* __restrict__ out_rsqrt,        // [M]
    int M, int H4, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint4* hm4 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4);
    const int n8 = H4 >> 3;

    double d_sq = 0.0;
    for (int i = tid; i < n8; i += blockDim.x) {
        const uint4 v = __ldg(hm4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        d_sq += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        d_sq += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        d_sq += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        d_sq += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
    }
    // Warp-then-block deterministic reduction in FP64 for exactness
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    __shared__ double sm_w[8];
    if ((tid & 31) == 0) sm_w[tid >> 5] = d_sq;
    __syncthreads();
    if (tid == 0) {
        double tot = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(H4) + static_cast<double>(eps)));
    }
}

// Fast Small-M (M <= 16) mHC Projection: 24 CTAs (1 per output row j) x 256 threads,
// reading hc_fn[j] ONCE via uint4 (8xBF16) for up to 8 tokens simultaneously!
// 0-ULP bit-identical across M = 1..16 (same deterministic reduction order per token)!
__global__ void rt_mhc_project_smallm_bf16_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, H4]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, H4]
    const float* __restrict__ rsqrt_vals,    // [M]
    float* __restrict__ out_mixes,           // [M, 24]
    int M, int H4
) {
    const int j = static_cast<int>(blockIdx.x);      // 0..23
    const int m_base = static_cast<int>(blockIdx.y) * 8;
    const int m_cnt = min(8, M - m_base);
    if (j >= 24 || m_cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int n8 = H4 >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_fn + static_cast<size_t>(j) * H4);
    const uint64_t w_pol = (M > 8) ? dev_evict_last_pol() : dev_evict_first_pol();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = tid; i < n8; i += blockDim.x) {
        const uint4 wv = dev_ld_u4_pol(w4 + i, w_pol);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if (mi < m_cnt) {
                const uint4* hm4 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m_base + mi) * H4);
                const uint4 hv = __ldg(hm4 + i);
                const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                const float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
                const float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
                acc[mi] = fmaf(h0.x, w0.x, fmaf(h0.y, w0.y, acc[mi]));
                acc[mi] = fmaf(h1.x, w1.x, fmaf(h1.y, w1.y, acc[mi]));
                acc[mi] = fmaf(h2.x, w2.x, fmaf(h2.y, w2.y, acc[mi]));
                acc[mi] = fmaf(h3.x, w3.x, fmaf(h3.y, w3.y, acc[mi]));
            }
        }
    }

    __shared__ float sm_w[8][8]; // [m_local][warp_id]
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int mi = 0; mi < m_cnt; ++mi) {
        float v = acc[mi];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) sm_w[mi][warp_id] = v;
    }
    __syncthreads();
    if (tid < m_cnt) {
        const int gm = m_base + tid;
        float tot = sm_w[tid][0] + sm_w[tid][1] + sm_w[tid][2] + sm_w[tid][3]
                  + sm_w[tid][4] + sm_w[tid][5] + sm_w[tid][6] + sm_w[tid][7];
        out_mixes[static_cast<size_t>(gm) * 24 + j] = tot * rsqrt_vals[gm];
    }
}

// Shared 0-ULP Warp-Register Sinkhorn-20 helper (exact left-to-right sum order,
// L2-coherent `dev_ld_cg_f32x4` reads of split-K partials -> safe for last-CTA fusion!).
#include "ds41_mhc_sinkhorn.cuh"

// Coalesced float4 + MLP=2 Prefetched + Last-CTA Fused Sinkhorn Split-K=8 F32 mHC Projection
template <int M_BLK, int SPLIT_K = 1, int J_BLK = 1, bool EXACT_M = false>
__global__ __launch_bounds__((SPLIT_K > 1 ? 128 : 256), (J_BLK * M_BLK <= 16 ? 4 : 2)) void rt_mhc_project_smallm_f32_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, H4]
    const float* __restrict__ hc_fn,      // [24, H4] FP32
    const float* __restrict__ rsqrt_vals, // [M]
    float* __restrict__ out_mixes,        // [M, 24] (SPLIT_K==1) or [M, 24, SPLIT_K] (SPLIT_K>1)
    int M, int H4,
    uint32_t* __restrict__ arrive_ctr = nullptr, // optional last-CTA fused Sinkhorn-20!
    const void* __restrict__ hc_scale = nullptr, uint32_t scale_dtype = 0,
    const void* __restrict__ hc_base  = nullptr, uint32_t base_dtype  = 0,
    float* __restrict__ out_pre  = nullptr,
    float* __restrict__ out_post = nullptr,
    float* __restrict__ out_comb = nullptr
) {
    constexpr int N_WARPS = (SPLIT_K > 1) ? 4 : 8;
    constexpr int THREADS = N_WARPS * 32;
    const int j_base = static_cast<int>(blockIdx.x) * J_BLK;
    const int m_base = static_cast<int>(blockIdx.y) * M_BLK;
    const int sk = (SPLIT_K > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int m_cnt = min(M_BLK, M - m_base);
    if (j_base >= 24 || m_cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int n4 = H4 >> 2;
    const int chunk = n4 / SPLIT_K;
    const int i_beg = sk * chunk;
    const int i_end = (sk + 1 == SPLIT_K) ? n4 : (i_beg + chunk);
    const uint4* w_base4 = reinterpret_cast<const uint4*>(hc_fn);
    const uint2* h_base2 = reinterpret_cast<const uint2*>(h4);
    const uint64_t w_pol = (M > M_BLK) ? dev_evict_last_pol() : dev_evict_first_pol();

    float acc[J_BLK][M_BLK];
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) acc[jb][mi] = 0.0f;
    }

    auto body_fma = [&](int c, const float4 wv[J_BLK]) {
        #pragma unroll
        for (int mi = 0; mi < M_BLK; ++mi) {
            if (EXACT_M || M_BLK == 1 || mi < m_cnt) {
                const uint2 hv = __ldg(h_base2 + static_cast<size_t>(m_base + mi) * n4 + c);
                const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                #pragma unroll
                for (int jb = 0; jb < J_BLK; ++jb) {
                    acc[jb][mi] = fmaf(h0.x, wv[jb].x, fmaf(h0.y, wv[jb].y, acc[jb][mi]));
                    acc[jb][mi] = fmaf(h1.x, wv[jb].z, fmaf(h1.y, wv[jb].w, acc[jb][mi]));
                }
            }
        }
    };

    if (SPLIT_K == 8 && H4 == 20480) {
        float4 wv_cur[J_BLK];
        #pragma unroll
        for (int jb = 0; jb < J_BLK; ++jb) {
            const uint4 wu = dev_ld_u4_pol(w_base4 + static_cast<size_t>(j_base + jb) * n4 + (i_beg + tid), w_pol);
            wv_cur[jb] = *reinterpret_cast<const float4*>(&wu);
        }
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            float4 wv_nxt[J_BLK];
            if (it + 1 < 5) {
                #pragma unroll
                for (int jb = 0; jb < J_BLK; ++jb) {
                    const uint4 wu = dev_ld_u4_pol(
                        w_base4 + static_cast<size_t>(j_base + jb) * n4 + (i_beg + tid + (it + 1) * THREADS), w_pol);
                    wv_nxt[jb] = *reinterpret_cast<const float4*>(&wu);
                }
            }
            body_fma(i_beg + tid + it * THREADS, wv_cur);
            if (it + 1 < 5) {
                #pragma unroll
                for (int jb = 0; jb < J_BLK; ++jb) wv_cur[jb] = wv_nxt[jb];
            }
        }
    } else {
        for (int c = i_beg + tid; c < i_end; c += THREADS) {
            float4 wv[J_BLK];
            #pragma unroll
            for (int jb = 0; jb < J_BLK; ++jb) {
                const uint4 wu = dev_ld_u4_pol(w_base4 + static_cast<size_t>(j_base + jb) * n4 + c, w_pol);
                wv[jb] = *reinterpret_cast<const float4*>(&wu);
            }
            body_fma(c, wv);
        }
    }

    __shared__ float sm_w[J_BLK][M_BLK][N_WARPS];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int jb = 0; jb < J_BLK; ++jb) {
        for (int mi = 0; mi < m_cnt; ++mi) {
            float v = acc[jb][mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) sm_w[jb][mi][warp_id] = v;
        }
    }
    __syncthreads();
    const int total_out = J_BLK * m_cnt;
    if (tid < total_out) {
        const int jb = (J_BLK == 1) ? 0 : (tid / m_cnt);
        const int mi = (J_BLK == 1) ? tid : (tid - jb * m_cnt);
        const int gm = m_base + mi;
        const int j  = j_base + jb;
        float tot = (sm_w[jb][mi][0] + sm_w[jb][mi][1]) + (sm_w[jb][mi][2] + sm_w[jb][mi][3]);
        if constexpr (N_WARPS == 8) {
            tot += (sm_w[jb][mi][4] + sm_w[jb][mi][5]) + (sm_w[jb][mi][6] + sm_w[jb][mi][7]);
        }
        if constexpr (SPLIT_K > 1) {
            out_mixes[(static_cast<size_t>(gm) * 24 + j) * SPLIT_K + sk] = tot;
        } else {
            out_mixes[static_cast<size_t>(gm) * 24 + j] = tot * rsqrt_vals[gm];
        }
    }

    if constexpr (SPLIT_K > 1) {
        if (arrive_ctr != nullptr) {
            __threadfence();
            __syncthreads();
            __shared__ int sm_is_last;
            if (tid == 0) {
                const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
                sm_is_last = ds41::prim::last_arrival_gpu(arrive_ctr, total_ctas) ? 1 : 0;
            }
            __syncthreads();
            if (sm_is_last) {
                for (int m = warp_id; m < M; m += N_WARPS) {
                    if (lane < 16) {
                        dev_mhc_split_sinkhorn_warp16<SPLIT_K>(
                            m, lane, out_mixes, rsqrt_vals,
                            hc_scale, scale_dtype, hc_base, base_dtype,
                            out_pre, out_post, out_comb);
                    }
                }
            }
        }
    }
}

#include "ds41_mhc_split40.cuh"
#include "ds41_mhc_sharded.cuh"
#define DS41_P41A_SPLIT40_IMPL
#include "ds41_mhc_behind_ar.hpp"

// Ultra-Fast Super-Fused Post-Update + Next-Sublayer Pre-Packed 3-Term Exact BF16 TC mHC Projection +
// Next-Sublayer Pre-Mix Collapse + Fused In-L2 RMSNorm & Block-32 MXFP8 Quant Epilogue!
//   - M_TILE=16, 128T (4 warps), __launch_bounds__(128, 2) -> 2 CTAs/SM (46.7 KB SMEM <= 100 KB/2, 0 B spills)!
//   - 96 active CTAs x 163.8 KB out_x_pre = 15.73 MB < 24 MB L2 (100% L2 hit in fused epilogue!)
//   - 2 CTAs/SM overlaps CTA 1 DRAM streaming across CTA 0 barriers & TC MMAs -> full 232 GB/s DRAM!
template <bool SubOutIsBf16 = false, bool OnTheFlyF32 = false>
__global__ __launch_bounds__(128, 2) void rt_mhc_post_update_next_fused_hilo_kernel(
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, H]
    const void* __restrict__ sub_out_ptr,          // [M, H] FP32 (SubOutIsBf16=false) or BF16 (true)
    const float* __restrict__ hc_post,             // [M, 4]
    const float* __restrict__ hc_comb,             // [M, 16]
    const float* __restrict__ pre_mix_next,        // [M, 4]
    const void* __restrict__ hc_fn_hilo,           // OnTheFlyF32 ? float[24, 4*H] : bf16[H/64, 4, 3, 24, 64]
    const __nv_bfloat16* __restrict__ norm_w_next, // [H] BF16 norm weight for fused epilogue
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, H]
    float* __restrict__ out_mixes_next,            // [M, 24]
    __nv_bfloat16* __restrict__ out_x_norm,        // [M, H] (L2-resident x_pre -> optional scaled x_norm)
    uint8_t* __restrict__ out_act_fp8,             // [M, H] fused MXFP8 quant output
    uint8_t* __restrict__ out_act_scale,           // [M, H/32] fused UE8M0 scales
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int role = tid >> 5;                     // 0..3 (0,1,2 = N8 TC warps for M=16)
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const int wn = role * 8;
    const int row_u = tid >> 3;                    // 0..15 (4 rows/warp, 8 consecutive lanes/row)
    const int c8    = tid & 7;                     // 0..7  (8 BF16s/lane -> 64 BF16s/row)
    const int gm_u  = m_cta + row_u;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // 46,720 B total static SMEM -> GUARANTEED 2 CTAs/SM (93.4 KB <= 100 KB)!
    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];        //  8,192 B (XOR c8 ^ (row & 7))
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];         // 36,864 B (pre-swizzled 3-term contiguous!)
    __shared__ float sm_comb[M_TILE][16];                       //  1,024 B
    __shared__ float sm_post[M_TILE][4];                        //    256 B
    __shared__ float sm_pm[M_TILE][4];                          //    256 B
    __shared__ float sm_rsqrt[M_TILE];                          //     64 B
    __shared__ float sm_x_rsqrt[M_TILE];                        //     64 B

    for (int u = tid; u < M_TILE * 16; u += 128) {
        const int r = u >> 4, c = u & 15, gm = m_cta + r;
        sm_comb[r][c] = (gm < M) ? __ldg(hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
    }
    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_post[r][c] = (gm < M) ? __ldg(hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];

    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;
    const int row_swz_u = c8 ^ (row_u & 7);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    double sq_h4_acc = 0.0;
    double sq_x_acc  = 0.0;

    for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
        if constexpr (OnTheFlyF32) {
            dev_mhc_load_smB_onthefly_f32<128>(smB_flat, static_cast<const float*>(hc_fn_hilo), d_blk, H, tid, el);
        } else {
            // 1. Issue ALL 36 KB (18 contiguous 16B cp.async/thr) of pre-split 3-term hc_fn_hilo FIRST!
            const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
            #pragma unroll
            for (int u = 0; u < 18; ++u) {
                const int idx = u * 128 + tid;
                dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
            }
            dev_cp_async_commit();
        }

        // 2. Stream h4_in + sub_out (evict_first), compute h4_out (evict_first) + x_pre (evict_last -> L2!)
        const int col = (d_blk << 6) + c8 * 8;
        if (gm_u < M) {
            const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 0 * H + col), ef);
            const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 1 * H + col), ef);
            const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 2 * H + col), ef);
            const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 3 * H + col), ef);

            const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};

            float2 s0[4], s1[4], s2[4], s3[4], sub[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            }
            if constexpr (SubOutIsBf16) {
                const uint4 sv = dev_ld_u4_pol(
                    reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + x_base_u + col), ef);
                const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
                }
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr);
                const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col), ef);
                const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col + 4), ef);
                sub[0] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub[1] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub[2] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub[3] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }

            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            double sq_h4_step = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                const float pr = sm_post[row_u][r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
                    const float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
                    ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    const float2 bf = __bfloat1622float2(b2);
                    sq_h4_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                                + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
                const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                smA_u4[r][row_u][row_swz_u] = out_u4;
            }
            sq_h4_acc += sq_h4_step;

            uint32_t xw[4];
            double sq_x_step = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                sq_x_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                           + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            sq_x_acc += sq_x_step;
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                          make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if constexpr (!OnTheFlyF32) {
            dev_cp_async_wait0();
        }
        __syncthreads();

        // 3. Exact 3-term BF16 Tensor-Core projection across ALL 4 streams with ZERO inner barriers!
        if (role < 3) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    const int c4 = ks2 * 4;
                    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                    uint32_t b0, b1, b2, b3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                }
            }
            if (n_blks == 80 && (d_blk & 1) == 1) {
                // Exact 40-split (p0+p1)+(p2+p3) reduction order matching split40 decode (0-ULP!)
                const float v0 = d0 + (dm0 + dl0);
                const float v1 = d1 + (dm1 + dl1);
                const float v2 = d2 + (dm2 + dl2);
                const float v3 = d3 + (dm3 + dl3);
                d0 = d1 = d2 = d3 = 0.0f;
                dm0 = dm1 = dm2 = dm3 = 0.0f;
                dl0 = dl1 = dl2 = dl3 = 0.0f;
                const int sk_mod4 = (d_blk >> 1) & 3;
                if (sk_mod4 == 0) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else if (sk_mod4 == 1) {
                    g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3;
                } else if (sk_mod4 == 2) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else {
                    acc0 += g01_0 + (gp0 + v0);
                    acc1 += g01_1 + (gp1 + v1);
                    acc2 += g01_2 + (gp2 + v2);
                    acc3 += g01_3 + (gp3 + v3);
                }
            }
        }
        __syncthreads();
    }

    // 4. Exact FP64 rsqrt reductions across the 8 consecutive lanes owning each row_u
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
    }
    __syncthreads();

    if (role < 3) {
        const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
        const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
        const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
        const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
        const int r0 = g;
        const int r1 = g + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0    ] = t0 * rs;
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0 + 1] = t1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0    ] = t2 * rs;
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0 + 1] = t3 * rs;
        }
    }

    // 5. Fused In-L2 Epilogue: RMSNorm scale + Block-32 MXFP8 Quant (100% L2 hit on 15.73 MB!)
    const float inv_rms = sm_x_rsqrt[row_u];
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    for (int d_off = 0; d_off < H; d_off += K_STEP) {
        const int col = d_off + c8 * 8;
        float2 fy[4];
        uint32_t yw[4];
        float amax = 0.0f;
        if (gm_u < M) {
            const uint4 xv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_base_u + col), ef);
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_next + col));
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                fy[k] = __bfloat1622float2(b);
                amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
            }
            if (write_x_norm) {
                dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                              make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        if (gm_u < M) {
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * inv_s)))) << 24);
            const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * inv_s)))) << 24);
            dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
            if (sc_sub == 0) {
                dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
            }
        }
    }
}

// Single-pass Fused mHC Project (pre-packed 3-term exact BF16) + Pre-Mix Collapse + Fused In-L2 RMSNorm & MXFP8 Quant!
// M_TILE=16, 128T (4 warps), 2 CTAs/SM -> 15.73 MB L2 working set!
template <bool OnTheFlyF32 = false>
__global__ __launch_bounds__(128, 2) void rt_mhc_project_and_pre_mix_fused_hilo_kernel(
    const __nv_bfloat16* __restrict__ h4,          // [M, 4, H]
    const float* __restrict__ pre_mix,             // [M, 4]
    const void* __restrict__ hc_fn_hilo,           // OnTheFlyF32 ? float[24, 4*H] : bf16[H/64, 4, 3, 24, 64]
    const __nv_bfloat16* __restrict__ norm_w,      // [H] BF16 norm weight
    float* __restrict__ out_mixes,                 // [M, 24]
    __nv_bfloat16* __restrict__ out_x_norm,        // [M, H]
    uint8_t* __restrict__ out_act_fp8,             // [M, H]
    uint8_t* __restrict__ out_act_scale,           // [M, H/32]
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;
    const int gm_u  = m_cta + row_u;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_pm[r][c] = (gm < M) ? __ldg(pre_mix + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];

    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;
    const int row_swz_u = c8 ^ (row_u & 7);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    double sq_h4_acc = 0.0;
    double sq_x_acc  = 0.0;

    for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
        if constexpr (OnTheFlyF32) {
            dev_mhc_load_smB_onthefly_f32<128>(smB_flat, static_cast<const float*>(hc_fn_hilo), d_blk, H, tid, el);
        } else {
            const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
            #pragma unroll
            for (int u = 0; u < 18; ++u) {
                const int idx = u * 128 + tid;
                dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
            }
            dev_cp_async_commit();
        }

        const int col = (d_blk << 6) + c8 * 8;
        if (gm_u < M) {
            const uint4 v[4] = {
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 0 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 1 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 2 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 3 * H + col), ef)
            };
            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            double sq_h4_step = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                smA_u4[r][row_u][row_swz_u] = v[r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                const uint32_t aw[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
                    sq_h4_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                                + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
            }
            sq_h4_acc += sq_h4_step;
            uint32_t xw[4];
            double sq_x_step = 0.0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                sq_x_step += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                           + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            sq_x_acc += sq_x_step;
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                          make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (!OnTheFlyF32) {
            dev_cp_async_wait0();
        }
        __syncthreads();

        if (role < 3) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    const int c4 = ks2 * 4;
                    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                    uint32_t b0, b1, b2, b3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                }
            }
            if (n_blks == 80 && (d_blk & 1) == 1) {
                // Exact 40-split (p0+p1)+(p2+p3) reduction order matching split40 decode (0-ULP!)
                const float v0 = d0 + (dm0 + dl0);
                const float v1 = d1 + (dm1 + dl1);
                const float v2 = d2 + (dm2 + dl2);
                const float v3 = d3 + (dm3 + dl3);
                d0 = d1 = d2 = d3 = 0.0f;
                dm0 = dm1 = dm2 = dm3 = 0.0f;
                dl0 = dl1 = dl2 = dl3 = 0.0f;
                const int sk_mod4 = (d_blk >> 1) & 3;
                if (sk_mod4 == 0) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else if (sk_mod4 == 1) {
                    g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3;
                } else if (sk_mod4 == 2) {
                    gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3;
                } else {
                    acc0 += g01_0 + (gp0 + v0);
                    acc1 += g01_1 + (gp1 + v1);
                    acc2 += g01_2 + (gp2 + v2);
                    acc3 += g01_3 + (gp3 + v3);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
    }
    __syncthreads();

    if (role < 3) {
        const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
        const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
        const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
        const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
        const int r0 = g;
        const int r1 = g + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes[static_cast<size_t>(gm0) * 24 + c0    ] = t0 * rs;
            out_mixes[static_cast<size_t>(gm0) * 24 + c0 + 1] = t1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes[static_cast<size_t>(gm1) * 24 + c0    ] = t2 * rs;
            out_mixes[static_cast<size_t>(gm1) * 24 + c0 + 1] = t3 * rs;
        }
    }

    const float inv_rms = sm_x_rsqrt[row_u];
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    for (int d_off = 0; d_off < H; d_off += K_STEP) {
        const int col = d_off + c8 * 8;
        float2 fy[4];
        uint32_t yw[4];
        float amax = 0.0f;
        if (gm_u < M) {
            const uint4 xv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_base_u + col), ef);
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + col));
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                fy[k] = __bfloat1622float2(b);
                amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
            }
            if (write_x_norm) {
                dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                              make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        if (gm_u < M) {
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * inv_s)))) << 24);
            const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * inv_s))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * inv_s)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * inv_s)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * inv_s)))) << 24);
            dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
            if (sc_sub == 0) {
                dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
            }
        }
    }
}

// Super-Fused Post-Update + Next-Sublayer mHC Projection (Exact 2-Term BF16 TC for F32 hc_fn) +
// Next-Sublayer Pre-Mix Collapse + Exact FP64 rsqrt(h4) & rsqrt(x_pre) in ONE single pass over h4!
// Eliminates TWO 168 MB DRAM reads of h4 per sublayer (336 MB/sublayer = 26.9 GB across 40L!).
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(256, 2) void rt_mhc_post_update_next_fused_f32_kernel(
    const __nv_bfloat16* __restrict__ h4_in,      // [M, 4, H]
    const void* __restrict__ sub_out_ptr,         // [M, H] FP32 (false) or BF16 (true)
    const float* __restrict__ hc_post,            // [M, 4]
    const float* __restrict__ hc_comb,            // [M, 16]
    const float* __restrict__ pre_mix_next,       // [M, 4]
    const float* __restrict__ hc_fn_next,         // [24, 4*H] FP32
    __nv_bfloat16* __restrict__ h4_out,           // [M, 4, H]
    float* __restrict__ out_mixes_next,           // [M, 24]
    __nv_bfloat16* __restrict__ out_x_pre,        // [M, H]
    float* __restrict__ out_x_rsqrt,              // [M]
    int M, int H, float eps
) {
    constexpr int M_TILE = 32;
    constexpr int N_TILE = 24;
    constexpr int K_STEP = 64;
    constexpr int SM_STRIDE = 72; // 64 + 8 BF16 pad = 144B (16B aligned, 0 bank conflicts!)

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const int m_grp = warp_id >> 2;                // 0 or 1
    const int role  = warp_id & 3;                 // 0,1,2 = N8 TC warps
    const int wm = m_grp * 16;
    const int wn = role * 8;
    const int row_u = tid >> 3;                    // 0..31 (4 rows/warp, 8 consecutive lanes/row!)
    const int c8    = tid & 7;                     // 0..7  (8 BF16s/lane -> 64 BF16s/row!)
    const int gm_u  = m_cta + row_u;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) __nv_bfloat16 smA[4][M_TILE][SM_STRIDE]; // 18,432 B
    __shared__ __align__(16) __nv_bfloat16 smB_hi[N_TILE][SM_STRIDE]; //  3,456 B
    __shared__ __align__(16) __nv_bfloat16 smB_mid[N_TILE][SM_STRIDE];//  3,456 B
    __shared__ __align__(16) __nv_bfloat16 smB_lo[N_TILE][SM_STRIDE]; //  3,456 B
    __shared__ float sm_comb[M_TILE][16];                             //  2,048 B
    __shared__ float sm_post[M_TILE][4];                              //    512 B
    __shared__ float sm_pm[M_TILE][4];                                //    512 B
    __shared__ float sm_rsqrt[M_TILE];                                //    128 B

    // Preload per-row mHC coefficients into SMEM once
    for (int u = tid; u < M_TILE * 16; u += 256) {
        const int r = u >> 4, c = u & 15, gm = m_cta + r;
        sm_comb[r][c] = (gm < M) ? __ldg(hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
    }
    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_post[r][c] = (gm < M) ? __ldg(hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    double sq_h4_acc = 0.0;
    double sq_x_acc  = 0.0;

    for (int d_off = 0; d_off < H; d_off += K_STEP) {
        const int col = d_off + c8 * 8;
        if (gm_u < M) {
            const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 0 * H + col), ef);
            const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 1 * H + col), ef);
            const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 2 * H + col), ef);
            const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 3 * H + col), ef);

            const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};

            float2 s0[4], s1[4], s2[4], s3[4], sub[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            }
            if constexpr (SubOutIsBf16) {
                const uint4 sv = dev_ld_u4_pol(
                    reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + x_base_u + col), ef);
                const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
                }
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr);
                const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col), ef);
                const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col + 4), ef);
                sub[0] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub[1] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub[2] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub[3] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }

            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            float sq_h4_step = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                const float pr = sm_post[row_u][r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                uint32_t ow[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
                    const float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
                    ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    const float2 bf = __bfloat1622float2(b2);
                    sq_h4_step = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_h4_step));
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
                const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                *reinterpret_cast<uint4*>(&smA[r][row_u][c8 * 8]) = out_u4;
            }
            sq_h4_acc += static_cast<double>(sq_h4_step);

            uint32_t xw[4];
            float sq_x_step = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                sq_x_step = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_x_step));
            }
            sq_x_acc += static_cast<double>(sq_x_step);
            *reinterpret_cast<uint4*>(out_x_pre + x_base_u + col) = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *reinterpret_cast<uint4*>(&smA[r][row_u][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Exact 3-term BF16 Tensor-Core projection across all 4 streams directly from SMEM!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int k0 = r * H + d_off;
            for (int u = tid; u < 384; u += 256) {
                const int nr = u >> 4;
                const int c4 = u & 15;
                const uint4 wu = dev_ld_u4_pol(reinterpret_cast<const uint4*>(
                    hc_fn_next + static_cast<size_t>(nr) * H4 + k0 + c4 * 4), el);
                const float4 wf = *reinterpret_cast<const float4*>(&wu);
                const __nv_bfloat162 hi0 = __floats2bfloat162_rn(wf.x, wf.y);
                const __nv_bfloat162 hi1 = __floats2bfloat162_rn(wf.z, wf.w);
                const float2 hf0 = __bfloat1622float2(hi0);
                const float2 hf1 = __bfloat1622float2(hi1);
                const float rx0 = wf.x - hf0.x, ry0 = wf.y - hf0.y;
                const float rx1 = wf.z - hf1.x, ry1 = wf.w - hf1.y;
                const __nv_bfloat162 mid0 = __floats2bfloat162_rn(rx0, ry0);
                const __nv_bfloat162 mid1 = __floats2bfloat162_rn(rx1, ry1);
                const float2 mf0 = __bfloat1622float2(mid0);
                const float2 mf1 = __bfloat1622float2(mid1);
                const __nv_bfloat162 lo0 = __floats2bfloat162_rn(rx0 - mf0.x, ry0 - mf0.y);
                const __nv_bfloat162 lo1 = __floats2bfloat162_rn(rx1 - mf1.x, ry1 - mf1.y);
                const int bc = c4 * 4;
                *reinterpret_cast<__nv_bfloat162*>(&smB_hi[nr][bc + 0]) = hi0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_hi[nr][bc + 2]) = hi1;
                *reinterpret_cast<__nv_bfloat162*>(&smB_mid[nr][bc + 0]) = mid0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_mid[nr][bc + 2]) = mid1;
                *reinterpret_cast<__nv_bfloat162*>(&smB_lo[nr][bc + 0]) = lo0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_lo[nr][bc + 2]) = lo1;
            }
            __syncthreads();
            if (role < 3) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g    ][ko + t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g + 8][ko + t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g    ][ko + 8 + t * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g + 8][ko + 8 + t * 2]);
                    const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[wn + g][ko + t * 2]);
                    const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi);
                    const uint32_t b0_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[wn + g][ko + t * 2]);
                    const uint32_t b1_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_mid, b1_mid);
                    const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[wn + g][ko + t * 2]);
                    const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo);
                }
            }
            __syncthreads();
        }
    }

    // Exact FP64 reduction across the 8 consecutive lanes owning each row_u
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u] = static_cast<float>(
            1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        if (gm_u < M) {
            out_x_rsqrt[gm_u] = static_cast<float>(
                1.0 / sqrt(sq_x_acc / static_cast<double>(H) + static_cast<double>(eps)));
        }
    }
    __syncthreads();

    if (role < 3) {
        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0    ] = d0 * rs;
            out_mixes_next[static_cast<size_t>(gm0) * 24 + c0 + 1] = d1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0    ] = d2 * rs;
            out_mixes_next[static_cast<size_t>(gm1) * 24 + c0 + 1] = d3 * rs;
        }
    }
}

// Single-pass Fused mHC Projection (F32 hc_fn) + Pre-Mix Collapse + Exact FP64 rsqrt(h4) & rsqrt(x_pre)!
// Used when entering a sublayer without a preceding fused post_update (L0, Engram L1/L14, single-layer tests).
__global__ __launch_bounds__(256, 2) void rt_mhc_project_and_pre_mix_fused_f32_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, 4, H]
    const float* __restrict__ pre_mix,         // [M, 4]
    const float* __restrict__ hc_fn,           // [24, 4*H] FP32
    float* __restrict__ out_mixes,             // [M, 24]
    __nv_bfloat16* __restrict__ out_x_pre,     // [M, H]
    float* __restrict__ out_x_rsqrt,           // [M]
    int M, int H, float eps
) {
    constexpr int M_TILE = 32;
    constexpr int N_TILE = 24;
    constexpr int K_STEP = 64;
    constexpr int SM_STRIDE = 72;

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_grp = warp_id >> 2;
    const int role  = warp_id & 3;
    const int wm = m_grp * 16;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;
    const int gm_u  = m_cta + row_u;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) __nv_bfloat16 smA[4][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_hi[N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_mid[N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_lo[N_TILE][SM_STRIDE];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];

    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_pm[r][c] = (gm < M) ? __ldg(pre_mix + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    double sq_h4_acc = 0.0;
    double sq_x_acc  = 0.0;

    for (int d_off = 0; d_off < H; d_off += K_STEP) {
        const int col = d_off + c8 * 8;
        if (gm_u < M) {
            const uint4 v[4] = {
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 0 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 1 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 2 * H + col), ef),
                dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4 + h4_base_u + 3 * H + col), ef)
            };
            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            float sq_h4_step = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *reinterpret_cast<uint4*>(&smA[r][row_u][c8 * 8]) = v[r];
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                const uint32_t aw[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
                    sq_h4_step = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_h4_step));
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
            }
            sq_h4_acc += static_cast<double>(sq_h4_step);
            uint32_t xw[4];
            float sq_x_step = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 bf = __bfloat1622float2(b2);
                sq_x_step = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_x_step));
            }
            sq_x_acc += static_cast<double>(sq_x_step);
            *reinterpret_cast<uint4*>(out_x_pre + x_base_u + col) = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *reinterpret_cast<uint4*>(&smA[r][row_u][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int k0 = r * H + d_off;
            for (int u = tid; u < 384; u += 256) {
                const int nr = u >> 4;
                const int c4 = u & 15;
                const uint4 wu = dev_ld_u4_pol(reinterpret_cast<const uint4*>(
                    hc_fn + static_cast<size_t>(nr) * H4 + k0 + c4 * 4), el);
                const float4 wf = *reinterpret_cast<const float4*>(&wu);
                const __nv_bfloat162 hi0 = __floats2bfloat162_rn(wf.x, wf.y);
                const __nv_bfloat162 hi1 = __floats2bfloat162_rn(wf.z, wf.w);
                const float2 hf0 = __bfloat1622float2(hi0);
                const float2 hf1 = __bfloat1622float2(hi1);
                const float rx0 = wf.x - hf0.x, ry0 = wf.y - hf0.y;
                const float rx1 = wf.z - hf1.x, ry1 = wf.w - hf1.y;
                const __nv_bfloat162 mid0 = __floats2bfloat162_rn(rx0, ry0);
                const __nv_bfloat162 mid1 = __floats2bfloat162_rn(rx1, ry1);
                const float2 mf0 = __bfloat1622float2(mid0);
                const float2 mf1 = __bfloat1622float2(mid1);
                const __nv_bfloat162 lo0 = __floats2bfloat162_rn(rx0 - mf0.x, ry0 - mf0.y);
                const __nv_bfloat162 lo1 = __floats2bfloat162_rn(rx1 - mf1.x, ry1 - mf1.y);
                const int bc = c4 * 4;
                *reinterpret_cast<__nv_bfloat162*>(&smB_hi[nr][bc + 0]) = hi0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_hi[nr][bc + 2]) = hi1;
                *reinterpret_cast<__nv_bfloat162*>(&smB_mid[nr][bc + 0]) = mid0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_mid[nr][bc + 2]) = mid1;
                *reinterpret_cast<__nv_bfloat162*>(&smB_lo[nr][bc + 0]) = lo0;
                *reinterpret_cast<__nv_bfloat162*>(&smB_lo[nr][bc + 2]) = lo1;
            }
            __syncthreads();
            if (role < 3) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g    ][ko + t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g + 8][ko + t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g    ][ko + 8 + t * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[r][wm + g + 8][ko + 8 + t * 2]);
                    const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[wn + g][ko + t * 2]);
                    const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi);
                    const uint32_t b0_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[wn + g][ko + t * 2]);
                    const uint32_t b1_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_mid, b1_mid);
                    const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[wn + g][ko + t * 2]);
                    const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[wn + g][ko + 8 + t * 2]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
        sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
    }
    if (c8 == 0) {
        sm_rsqrt[row_u] = static_cast<float>(
            1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        if (gm_u < M) {
            out_x_rsqrt[gm_u] = static_cast<float>(
                1.0 / sqrt(sq_x_acc / static_cast<double>(H) + static_cast<double>(eps)));
        }
    }
    __syncthreads();

    if (role < 3) {
        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes[static_cast<size_t>(gm0) * 24 + c0    ] = d0 * rs;
            out_mixes[static_cast<size_t>(gm0) * 24 + c0 + 1] = d1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes[static_cast<size_t>(gm1) * 24 + c0    ] = d2 * rs;
            out_mixes[static_cast<size_t>(gm1) * 24 + c0 + 1] = d3 * rs;
        }
    }
}

// Single-pass Fused mHC rsqrt + Exact 2-Term BF16 Tensor-Core Projection for F32 `hc_fn [24, 20480]`.
// K_STEP=64 (halves CTA syncs!) + L2::evict_last on hc_fn + L2::evict_first on h4!
__global__ __launch_bounds__(256, 2) void rt_mhc_project_fused_large_f32_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, 20480]
    const float* __restrict__ hc_fn,      // [24, 20480] FP32
    float* __restrict__ out_mixes,        // [M, 24]
    int M, int H4, float eps
) {
    constexpr int M_TILE = 32;
    constexpr int N_TILE = 24;
    constexpr int K_STEP = 64;
    constexpr int SM_STRIDE = 72; // 64 + 8 BF16 pad = 144B (16B aligned, 0 bank conflicts!)

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_grp = warp_id >> 2;  // 0 (m=0..15) or 1 (m=16..31)
    const int role  = warp_id & 3;   // 0,1,2 = N8 TC warp; 3 = FP64 sum_sq warp
    const int wm = m_grp * 16;
    const int wn = role * 8;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_hi[2][N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_mid[2][N_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB_lo[2][N_TILE][SM_STRIDE];
    __shared__ float sm_rsqrt[M_TILE];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    double sq_acc = 0.0;

    auto load_k64 = [&](int k0, int buf) {
        // 32 rows * 8 uint4 = 256 copies of BF16 h4 (1 per thread!) via cp.async with evict_first
        {
            const int r = tid >> 3;
            const int c8 = tid & 7;
            const int gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b_pol(&smA[buf][r][c8 * 8], h4 + static_cast<size_t>(gm) * H4 + k0 + c8 * 8, ef);
            } else {
                *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
        // 24 rows * 16 float4 = 384 coalesced L2-pinned loads -> exact 3-term BF16 split!
        for (int u = tid; u < 384; u += 256) {
            const int r = u >> 4;
            const int c4 = u & 15;
            const uint4 wu = dev_ld_u4_pol(reinterpret_cast<const uint4*>(
                hc_fn + static_cast<size_t>(r) * H4 + k0 + c4 * 4), el);
            const float4 wf = *reinterpret_cast<const float4*>(&wu);
            const __nv_bfloat162 hi0 = __floats2bfloat162_rn(wf.x, wf.y);
            const __nv_bfloat162 hi1 = __floats2bfloat162_rn(wf.z, wf.w);
            const float2 hf0 = __bfloat1622float2(hi0);
            const float2 hf1 = __bfloat1622float2(hi1);
            const float rx0 = wf.x - hf0.x, ry0 = wf.y - hf0.y;
            const float rx1 = wf.z - hf1.x, ry1 = wf.w - hf1.y;
            const __nv_bfloat162 mid0 = __floats2bfloat162_rn(rx0, ry0);
            const __nv_bfloat162 mid1 = __floats2bfloat162_rn(rx1, ry1);
            const float2 mf0 = __bfloat1622float2(mid0);
            const float2 mf1 = __bfloat1622float2(mid1);
            const __nv_bfloat162 lo0 = __floats2bfloat162_rn(rx0 - mf0.x, ry0 - mf0.y);
            const __nv_bfloat162 lo1 = __floats2bfloat162_rn(rx1 - mf1.x, ry1 - mf1.y);
            const int col = c4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&smB_hi[buf][r][col + 0]) = hi0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_hi[buf][r][col + 2]) = hi1;
            *reinterpret_cast<__nv_bfloat162*>(&smB_mid[buf][r][col + 0]) = mid0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_mid[buf][r][col + 2]) = mid1;
            *reinterpret_cast<__nv_bfloat162*>(&smB_lo[buf][r][col + 0]) = lo0;
            *reinterpret_cast<__nv_bfloat162*>(&smB_lo[buf][r][col + 2]) = lo1;
        }
    };

    const int n_steps = H4 / K_STEP;
    int cur = 0;
    if (n_steps > 0) {
        load_k64(0, cur);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) load_k64((step + 1) * K_STEP, nxt);

        if (role < 3) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + 8 + t * 2]);
                const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[cur][wn + g][ko + t * 2]);
                const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&smB_hi[cur][wn + g][ko + 8 + t * 2]);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_hi, b1_hi);
                const uint32_t b0_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[cur][wn + g][ko + t * 2]);
                const uint32_t b1_mid = *reinterpret_cast<const uint32_t*>(&smB_mid[cur][wn + g][ko + 8 + t * 2]);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_mid, b1_mid);
                const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[cur][wn + g][ko + t * 2]);
                const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&smB_lo[cur][wn + g][ko + 8 + t * 2]);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo);
            }
        } else {
            const int r = wm + (lane >> 1);
            const int c8_0 = (lane & 1) * 4;
            float local_sq = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][r][(c8_0 + blk) * 8]);
                const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[k]));
                    local_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, local_sq));
                }
            }
            sq_acc += static_cast<double>(local_sq);
        }

        if (step + 1 < n_steps) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    if (role == 3) {
        sq_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_acc, 1);
        if ((lane & 1) == 0) {
            const int r = wm + (lane >> 1);
            sm_rsqrt[r] = static_cast<float>(
                1.0 / sqrt(sq_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        }
    }
    __syncthreads();

    if (role < 3) {
        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes[static_cast<size_t>(gm0) * 24 + c0    ] = d0 * rs;
            out_mixes[static_cast<size_t>(gm0) * 24 + c0 + 1] = d1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes[static_cast<size_t>(gm1) * 24 + c0    ] = d2 * rs;
            out_mixes[static_cast<size_t>(gm1) * 24 + c0 + 1] = d3 * rs;
        }
    }
}

// Single-pass Fused mHC rsqrt + BF16 TC Projection (`h4 [M, 20480] @ hc_fn^T [24, 20480] * rsqrt`)
// for M > 16: eliminates the separate 84 MB `rt_mhc_rsqrt_kernel` DRAM pass completely!
// 8 warps = 2 M16 tiles x (3 N8 TC warps + 1 FP64 sum_sq warp reading smA with ZERO extra DRAM traffic)!
__global__ __launch_bounds__(256, 2) void rt_mhc_project_fused_large_kernel(
    const __nv_bfloat16* __restrict__ h4,    // [M, 20480]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, 20480]
    float* __restrict__ out_mixes,           // [M, 24]
    int M, int H4, float eps
) {
    constexpr int M_TILE = 32;
    constexpr int N_TILE = 24;
    constexpr int SM_STRIDE = 40; // 32 + 8 BF16 pad

    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_grp = warp_id >> 2;  // 0 (m=0..15) or 1 (m=16..31)
    const int role  = warp_id & 3;   // 0,1,2 = N8 TC warp; 3 = FP64 sum_sq warp
    const int wm = m_grp * 16;
    const int wn = role * 8;

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB[2][N_TILE][SM_STRIDE];
    __shared__ float sm_rsqrt[M_TILE];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    double sq_acc = 0.0;

    auto issue_k32 = [&](int k0, int buf) {
        // 32 rows * 4 uint4 = 128 copies (threads 0..127)
        // 24 rows * 4 uint4 = 96 copies  (threads 128..223)
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < 128) {
            const int r = tid >> 2;
            const int c8 = tid & 3;
            const int gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b(&smA[buf][r][c8 * 8], h4 + static_cast<size_t>(gm) * H4 + k0 + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (tid < 224) {
            const int u = tid - 128;
            const int r = u >> 2;
            const int c8 = u & 3;
            dev_cp_async_16b(&smB[buf][r][c8 * 8], hc_fn + static_cast<size_t>(r) * H4 + k0 + c8 * 8);
        }
        dev_cp_async_commit();
    };

    const int n_steps = H4 >> 5;
    int cur = 0;
    if (n_steps > 0) {
        issue_k32(0, cur);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) issue_k32((step + 1) * 32, nxt);

        if (role < 3) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][wm + g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][wn + g][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][wn + g][ko + 8 + t * 2]);
                dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        } else {
            // 2 lanes per row (lane>>1 = 0..15, lane&1 = half 0..1 of 32 BF16s = 2 uint4s!)
            const int r = wm + (lane >> 1);
            const int c8_0 = (lane & 1) * 2;
            const uint4 v0 = *reinterpret_cast<const uint4*>(&smA[cur][r][c8_0 * 8]);
            const uint4 v1 = *reinterpret_cast<const uint4*>(&smA[cur][r][(c8_0 + 1) * 8]);
            const uint32_t w8[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float local_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w8[k]));
                local_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, local_sq));
            }
            sq_acc += static_cast<double>(local_sq);
        }

        if (step + 1 < n_steps) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    if (role == 3) {
        sq_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_acc, 1);
        if ((lane & 1) == 0) {
            const int r = wm + (lane >> 1);
            sm_rsqrt[r] = static_cast<float>(
                1.0 / sqrt(sq_acc / static_cast<double>(H4) + static_cast<double>(eps)));
        }
    }
    __syncthreads();

    if (role < 3) {
        const int r0 = wm + g;
        const int r1 = r0 + 8;
        const int gm0 = m_cta + r0;
        const int gm1 = m_cta + r1;
        const int c0 = wn + t * 2;
        if (gm0 < M) {
            const float rs = sm_rsqrt[r0];
            out_mixes[static_cast<size_t>(gm0) * 24 + c0    ] = d0 * rs;
            out_mixes[static_cast<size_t>(gm0) * 24 + c0 + 1] = d1 * rs;
        }
        if (gm1 < M) {
            const float rs = sm_rsqrt[r1];
            out_mixes[static_cast<size_t>(gm1) * 24 + c0    ] = d2 * rs;
            out_mixes[static_cast<size_t>(gm1) * 24 + c0 + 1] = d3 * rs;
        }
    }
}

__global__ void rt_mhc_project_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, 4, H] (flattened [M, 20480])
    const void* __restrict__ hc_fn,       // [24, 20480]
    uint32_t fn_dtype,
    float* __restrict__ out_mixes,        // [M, 24]
    int M, int H4, float eps
) {
    // Fallback for non-BF16 hc_fn weights
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * H4;

    double sum_sq = 0.0;
    for (int i = tid; i < H4; i += blockDim.x) {
        double v = static_cast<double>(__bfloat162float(__ldg(hm + i)));
        sum_sq += v * v;
    }
    __shared__ double sm_red[256];
    sm_red[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_red[tid] += sm_red[tid + s];
        __syncthreads();
    }
    const float rsqrt_val = static_cast<float>(
        1.0 / sqrt(sm_red[0] / static_cast<double>(H4) + static_cast<double>(eps)));

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int j = warp_id; j < 24; j += 8) {
        double dot = 0.0;
        const size_t w_base = static_cast<size_t>(j) * H4;
        for (int i = lane; i < H4; i += 32) {
            double hv = static_cast<double>(__bfloat162float(__ldg(hm + i)));
            double wv = static_cast<double>(dev_load_dense_elem(hc_fn, fn_dtype, w_base + i));
            dot += hv * wv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) {
            out_mixes[static_cast<size_t>(m) * 24 + j] = static_cast<float>(dot) * rsqrt_val;
        }
    }
}

__global__ void rt_mhc_split_sinkhorn_kernel(
    const float* __restrict__ mixes, // [M, 24]
    const void* __restrict__ hc_scale,
    uint32_t scale_dtype,
    const void* __restrict__ hc_base,
    uint32_t base_dtype,
    float* __restrict__ out_pre,     // [M, 4]
    float* __restrict__ out_post,    // [M, 4]
    float* __restrict__ out_comb,    // [M, 16]
    int M,
    const float* __restrict__ mixes_split = nullptr, // optional [M, 24, split_k] deterministic split-K partials
    const float* __restrict__ rsqrt_vals  = nullptr, // optional [M] rsqrt when mixes_split != nullptr
    int split_k                           = 4
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 16 threads
    if (m >= M || tid >= 16) return;

    const float sc0 = dev_load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = dev_load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = dev_load_dense_elem(hc_scale, scale_dtype, 2);
    const float* mx = mixes + static_cast<size_t>(m) * 24;
    const float rsq = (mixes_split != nullptr) ? rsqrt_vals[m] : 1.0f;
    auto load_mx = [&](int j) -> float {
        if (mixes_split != nullptr) {
            if (split_k == 40) {
                const float4* sp4 = reinterpret_cast<const float4*>(
                    mixes_split + (static_cast<size_t>(m) * 24 + j) * 40);
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < 10; ++k) {
                    const float4 p = sp4[k];
                    acc += (p.x + p.y) + (p.z + p.w);
                }
                return acc * rsq;
            }
            if (split_k == 16) {
                const float* sp = mixes_split + (static_cast<size_t>(m) * 24 + j) * 16;
                const float4 p0 = *reinterpret_cast<const float4*>(sp + 0);
                const float4 p1 = *reinterpret_cast<const float4*>(sp + 4);
                const float4 p2 = *reinterpret_cast<const float4*>(sp + 8);
                const float4 p3 = *reinterpret_cast<const float4*>(sp + 12);
                const float s0 = (p0.x + p0.y) + (p0.z + p0.w);
                const float s1 = (p1.x + p1.y) + (p1.z + p1.w);
                const float s2 = (p2.x + p2.y) + (p2.z + p2.w);
                const float s3 = (p3.x + p3.y) + (p3.z + p3.w);
                return ((s0 + s1) + (s2 + s3)) * rsq;
            }
            if (split_k == 8) {
                const float* sp = mixes_split + (static_cast<size_t>(m) * 24 + j) * 8;
                const float4 p0 = *reinterpret_cast<const float4*>(sp + 0);
                const float4 p1 = *reinterpret_cast<const float4*>(sp + 4);
                return (((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w))) * rsq;
            }
            const float4 p = *reinterpret_cast<const float4*>(
                mixes_split + (static_cast<size_t>(m) * 24 + j) * 4);
            return ((p.x + p.y) + (p.z + p.w)) * rsq;
        }
        return mx[j];
    };

    if (tid < 4) {
        float b_pre  = dev_load_dense_elem(hc_base, base_dtype, tid);
        float b_post = dev_load_dense_elem(hc_base, base_dtype, 4 + tid);
        float z_pre  = fmaf(load_mx(tid), sc0, b_pre);
        float z_post = fmaf(load_mx(4 + tid), sc1, b_post);
        out_pre[m * 4 + tid]  = (1.0f / (1.0f + expf(-z_pre))) + kHcEps;
        out_post[m * 4 + tid] = 2.0f / (1.0f + expf(-z_post));
    }

    // Pass 7A-v2: ZERO-SMEM Pure Warp-Register Sinkhorn-20 (exact left-to-right sum order -> 0-ULP bit-exact!)
    const int r = tid >> 2;
    const int c = tid & 3;
    const int r_base = r << 2;
    float b_comb = dev_load_dense_elem(hc_base, base_dtype, 8 + tid);
    float v = fmaf(load_mx(8 + tid), sc2, b_comb);

    // 1. Row-wise softmax(-1) + eps
    {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base + 0);
        const float r1 = __shfl_sync(0xFFFFu, v, r_base + 1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base + 2);
        const float r3 = __shfl_sync(0xFFFFu, v, r_base + 3);
        const float rmax = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
        const float ev = expf(v - rmax);
        const float e0 = __shfl_sync(0xFFFFu, ev, r_base + 0);
        const float e1 = __shfl_sync(0xFFFFu, ev, r_base + 1);
        const float e2 = __shfl_sync(0xFFFFu, ev, r_base + 2);
        const float e3 = __shfl_sync(0xFFFFu, ev, r_base + 3);
        const float rs = e0 + e1 + e2 + e3;
        v = ev / rs + kHcEps;
    }

    // 2. First col normalize
    {
        const float c0 = __shfl_sync(0xFFFFu, v, 0 + c);
        const float c1 = __shfl_sync(0xFFFFu, v, 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8 + c);
        const float c3 = __shfl_sync(0xFFFFu, v, 12 + c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }

    // 3. Remaining 19 iterations (100% register shuffles, ZERO SMEM / ZERO syncwarp stalls!)
    #pragma unroll 4
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base + 0);
        const float r1 = __shfl_sync(0xFFFFu, v, r_base + 1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base + 2);
        const float r3 = __shfl_sync(0xFFFFu, v, r_base + 3);
        v /= (r0 + r1 + r2 + r3 + kHcEps);

        const float c0 = __shfl_sync(0xFFFFu, v, 0 + c);
        const float c1 = __shfl_sync(0xFFFFu, v, 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8 + c);
        const float c3 = __shfl_sync(0xFFFFu, v, 12 + c);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + tid] = v;
}

// Consume the partials on the projection stream before the next window reuses scratch.
template <class Project>
inline void launch_prefill_mhc_windows(const __nv_bfloat16* h4, const float* rsqrt, int rows, cudaStream_t s,
                                       const void* scale, uint32_t scale_type, const void* base, uint32_t base_type,
                                       float* pre, float* post, float* comb, float* scratch, Project&& project) {
    static_assert(force_prefill_fast::kMhcMaxRows == mhc_behind_ar::kMhcSplitScratchMaxM);
    force_prefill_fast::for_each_mhc_window(rows, [&](int first, int n) {
        const int split_k = project(h4 + first * kHcMult * kHiddenSize, n);
        rt_mhc_split_sinkhorn_kernel<<<n, 16, 0, s>>>(
            scratch, scale, scale_type, base, base_type, pre + first * kHcMult, post + first * kHcMult,
            comb + first * 16, n, scratch, rsqrt + first, split_k);
    });
}

// Shared per-row body: collapse 4 streams via `pre_mix[src_m]` -> BF16 -> RMSNorm -> BF16 at `dst_m`.
// Exact same FP32/FP64/BF16 arithmetic for both contiguous (`src_m == dst_m`) and indexed tail gather.
template <bool USE_PDL>
__device__ __forceinline__ void rt_mhc_pre_mix_rmsnorm_row_body(
    const __nv_bfloat16* __restrict__ h4,      // [M_src, 4, H]
    const float* __restrict__ pre_mix,         // [M_src, 4]
    const void* __restrict__ norm_w,           // [H] (nullptr => skip norm, just collapse!)
    uint32_t norm_dtype,
    __nv_bfloat16* __restrict__ x_out,         // [M_dst, H]
    int src_m, int dst_m, int H, float eps,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    __nv_bfloat16* __restrict__ x_pre_out
) {
    const int tid = static_cast<int>(threadIdx.x);
    ds41::prim::pdl_wait<USE_PDL>();
    const size_t base = static_cast<size_t>(src_m) * 4 * H;
    const float w0 = pre_mix[src_m * 4 + 0];
    const float w1 = pre_mix[src_m * 4 + 1];
    const float w2 = pre_mix[src_m * 4 + 2];
    const float w3 = pre_mix[src_m * 4 + 3];

    __shared__ alignas(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ double sm_w[8];
    __shared__ float sm_inv_rms;

    const uint4* s0 = reinterpret_cast<const uint4*>(h4 + base + 0 * H);
    const uint4* s1 = reinterpret_cast<const uint4*>(h4 + base + 1 * H);
    const uint4* s2 = reinterpret_cast<const uint4*>(h4 + base + 2 * H);
    const uint4* s3 = reinterpret_cast<const uint4*>(h4 + base + 3 * H);
    uint4* sm4 = reinterpret_cast<uint4*>(sm_x);
    const int n8 = H >> 3;

    double d_sq = 0.0;
    for (int i = tid; i < n8; i += blockDim.x) {
        const uint4 v0 = __ldg(s0 + i);
        const uint4 v1 = __ldg(s1 + i);
        const uint4 v2 = __ldg(s2 + i);
        const uint4 v3 = __ldg(s3 + i);
        const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
        uint32_t out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
            float rx = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
            float ry = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
            __nv_bfloat162 b2 = __floats2bfloat162_rn(rx, ry);
            out_w[k] = *reinterpret_cast<const uint32_t*>(&b2);
            float2 bf = __bfloat1622float2(b2);
            d_sq += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                  + static_cast<double>(bf.y) * static_cast<double>(bf.y);
        }
        sm4[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }

    if (x_pre_out != nullptr) {
        uint4* pre4 = reinterpret_cast<uint4*>(x_pre_out + static_cast<size_t>(dst_m) * H);
        for (int i = tid; i < n8; i += blockDim.x) pre4[i] = sm4[i];
    }

    if (norm_w == nullptr) {
        uint4* dst4 = reinterpret_cast<uint4*>(x_out + static_cast<size_t>(dst_m) * H);
        for (int i = tid; i < n8; i += blockDim.x) dst4[i] = sm4[i];
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    if ((tid & 31) == 0) sm_w[tid >> 5] = d_sq;
    __syncthreads();
    if (tid == 0) {
        const double tot = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
        sm_inv_rms = static_cast<float>(
            1.0 / sqrt(tot / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    if (norm_dtype == ds41::pack::DTYPE_BF16 && act_fp8_out != nullptr && act_sc_out != nullptr && ((H & 31) == 0)) {
        const __nv_bfloat16* nw = static_cast<const __nv_bfloat16*>(norm_w);
        __nv_bfloat16* dst = x_out + static_cast<size_t>(dst_m) * H;
        const int n_blks = H >> 5;
        uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(dst_m) * H;
        uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(dst_m) * n_blks;
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        for (int b = warp_id; b < n_blks; b += 8) {
            const int d = b * 32 + lane;
            const float fx = __bfloat162float(sm_x[d]);
            const float fw = __bfloat162float(__ldg(nw + d));
            const __nv_bfloat16 bv = __float2bfloat16_rn(fw * (fx * inv_rms));
            dst[d] = bv;
            const float fv = __bfloat162float(bv);
            float amax = fabsf(fv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            fp8_row[d] = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
            if (lane == 0) sc_row[b] = s;
        }
    } else if (norm_dtype == ds41::pack::DTYPE_BF16) {
        uint4* dst4 = reinterpret_cast<uint4*>(x_out + static_cast<size_t>(dst_m) * H);
        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
        for (int i = tid; i < n8; i += blockDim.x) {
            const uint4 xv = sm4[i];
            const uint4 wv = __ldg(nw4 + i);
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t oa[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                oa[k] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            dst4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        }
    } else {
        __nv_bfloat16* dst = x_out + static_cast<size_t>(dst_m) * H;
        for (int d = tid; d < H; d += blockDim.x) {
            float nw = dev_load_dense_elem(norm_w, norm_dtype, d);
            dst[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// Collapse 4 streams via `pre_mix` -> BF16 -> RMSNorm -> BF16 (vectorized uint4!)
// Optionally fuses exact block-32 MXFP8 activation quantization directly into `act_fp8_out`/`act_sc_out`!
template <bool USE_PDL = false>
__global__ void rt_mhc_pre_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M, 4, H]
    const float* __restrict__ pre_mix,         // [M, 4]
    const void* __restrict__ norm_w,           // [H] (nullptr => skip norm, just collapse!)
    uint32_t norm_dtype,
    __nv_bfloat16* __restrict__ x_out,         // [M, H]
    int M, int H, float eps,
    uint8_t* __restrict__ act_fp8_out = nullptr,
    uint8_t* __restrict__ act_sc_out  = nullptr,
    __nv_bfloat16* __restrict__ x_pre_out = nullptr
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        ds41::prim::pdl_wait<USE_PDL>();
        ds41::prim::pdl_launch_dependents<USE_PDL>();
        return;
    }
    rt_mhc_pre_mix_rmsnorm_row_body<USE_PDL>(
        h4, pre_mix, norm_w, norm_dtype, x_out, m, m, H, eps,
        act_fp8_out, act_sc_out, x_pre_out);
}

// Batched prefill tail gather + collapse + RMSNorm: processes up to 64 arbitrary tail rows
// in ONE launch with 0-ULP bit-identical per-row arithmetic vs per-row `rt_mhc_pre_mix_rmsnorm_kernel`.
__global__ void rt_mhc_pre_mix_rmsnorm_tail_gather_kernel(
    const __nv_bfloat16* __restrict__ h4,      // [M_src, 4, H]
    const float* __restrict__ pre_mix,         // [M_src, 4]
    const void* __restrict__ norm_w,           // [H]
    uint32_t norm_dtype,
    __nv_bfloat16* __restrict__ x_out,         // [M_out, H]
    ds41::fork_tail::TailRowMap row_map,
    int M_out, int H, float eps
) {
    const int dst_m = static_cast<int>(blockIdx.x);
    if (dst_m >= M_out || dst_m >= ds41::fork_tail::TailRowMap::kMaxRows) return;
    const int src_m = row_map.src_row[dst_m];
    rt_mhc_pre_mix_rmsnorm_row_body<false>(
        h4, pre_mix, norm_w, norm_dtype, x_out, src_m, dst_m, H, eps,
        nullptr, nullptr, nullptr);
}

// Post-sublayer 4-stream update (vectorized uint4: 8 BF16s per thread = 128-bit coalesced!)
template <bool SubOutIsBf16 = false>
__global__ void rt_mhc_post_update_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,     // [M, H] FP32 (false) or BF16 (true) or [nb, M, sub_band_cols]
    const float* __restrict__ hc_post,        // [M, 4]
    const float* __restrict__ hc_comb,        // [M, 16]
    __nv_bfloat16* __restrict__ h4_out,
    int M, int H,
    int sub_band_cols = 0
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); // 8 dims/thread!
    const int d = d8 * 8;
    if (m >= M || d >= H) return;

    const uint64_t ef = dev_evict_first_pol();
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 0 * H + d), ef);
    const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 1 * H + d), ef);
    const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 2 * H + d), ef);
    const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 3 * H + d), ef);

    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};

    float2 s0[4], s1[4], s2[4], s3[4], sub[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
        s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
        s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
        s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
    }
    if constexpr (SubOutIsBf16) {
        size_t sub_off;
        if (sub_band_cols > 0) {
            const int b = (sub_band_cols == (H >> 1)) ? ((d >= sub_band_cols) ? 1 : 0) : (d / sub_band_cols);
            const int lb = d - b * sub_band_cols;
            sub_off = (static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(m))
                    * static_cast<size_t>(sub_band_cols) + static_cast<size_t>(lb);
        } else {
            sub_off = static_cast<size_t>(m) * H + d;
        }
        const uint4 sv = dev_ld_u4_pol(
            reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + sub_off), ef);
        const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
        }
    } else {
        const float* sub_out = static_cast<const float*>(sub_out_ptr);
        const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m) * H + d), ef);
        const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + static_cast<size_t>(m) * H + d + 4), ef);
        sub[0] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
        sub[1] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
        sub[2] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
        sub[3] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
    }

    const float* ds = hc_comb + static_cast<size_t>(m) * 16;
    const float* hp = hc_post + static_cast<size_t>(m) * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float c0 = ds[0 * 4 + r], c1 = ds[1 * 4 + r], c2 = ds[2 * 4 + r], c3 = ds[3 * 4 + r];
        const float pr = hp[r];
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
            float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
            __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        if (M <= 128) {
            *reinterpret_cast<uint4*>(h4_out + base + r * H + d) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        } else {
            dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + base + r * H + d), make_uint4(ow[0], ow[1], ow[2], ow[3]), ef);
        }
    }
}

// Pass 7A-v4: Zero-Spill 256-Thread Fused Small-M Post-Update + Next rsqrt + Pre-Mix + RMSNorm + MXFP8 Quant!
// - Moves 24 mHC scalars into broadcast SMEM (0 register spills, 4 CTAs/SM!)
// - Executes FP64 1.0/sqrt() ONLY on 2 single threads (tid==0 & tid==32 in parallel, eliminating 510 FP64 sqrts/CTA!)
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(256, 2) void rt_mhc_post_update_rsqrt_premix_kernel(
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, H]
    const void* __restrict__ sub_out_ptr,          // [M, H] FP32 or BF16
    const float* __restrict__ hc_post,             // [M, 4]
    const float* __restrict__ hc_comb,             // [M, 16]
    const float* __restrict__ next_pre_mix,        // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w, // [H] BF16
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, H]
    float* __restrict__ out_rsqrt,                 // [M]
    __nv_bfloat16* __restrict__ x_out,             // [M, H]
    uint8_t* __restrict__ act_fp8_out,             // [M, H]
    uint8_t* __restrict__ act_sc_out,              // [M, H/32]
    int M, int H, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const int n8 = H >> 3;

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ float  sm_hc[24]; // 0..15: hc_comb, 16..19: hc_post, 20..23: next_pre_mix
    __shared__ double sm_w_h4[8];
    __shared__ double sm_w_x[8];
    __shared__ float  sm_inv_rms;

    if (tid < 16) {
        sm_hc[tid] = hc_comb[static_cast<size_t>(m) * 16 + tid];
    } else if (tid < 20) {
        sm_hc[tid] = hc_post[static_cast<size_t>(m) * 4 + (tid - 16)];
    } else if (tid < 24) {
        sm_hc[tid] = next_pre_mix[static_cast<size_t>(m) * 4 + (tid - 20)];
    }
    __syncthreads();

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
    uint4* sm4  = reinterpret_cast<uint4*>(sm_x);

    double sum_sq_h4 = 0.0;
    double sum_sq_x  = 0.0;

    auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                            uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
        const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
        const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));

        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            sm_hc[0] * s0.x + sm_hc[4] * s1.x + sm_hc[8]  * s2.x + sm_hc[12] * s3.x + sm_hc[16] * sub_p.x,
            sm_hc[0] * s0.y + sm_hc[4] * s1.y + sm_hc[8]  * s2.y + sm_hc[12] * s3.y + sm_hc[16] * sub_p.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            sm_hc[1] * s0.x + sm_hc[5] * s1.x + sm_hc[9]  * s2.x + sm_hc[13] * s3.x + sm_hc[17] * sub_p.x,
            sm_hc[1] * s0.y + sm_hc[5] * s1.y + sm_hc[9]  * s2.y + sm_hc[13] * s3.y + sm_hc[17] * sub_p.y);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(
            sm_hc[2] * s0.x + sm_hc[6] * s1.x + sm_hc[10] * s2.x + sm_hc[14] * s3.x + sm_hc[18] * sub_p.x,
            sm_hc[2] * s0.y + sm_hc[6] * s1.y + sm_hc[10] * s2.y + sm_hc[14] * s3.y + sm_hc[18] * sub_p.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(
            sm_hc[3] * s0.x + sm_hc[7] * s1.x + sm_hc[11] * s2.x + sm_hc[15] * s3.x + sm_hc[19] * sub_p.x,
            sm_hc[3] * s0.y + sm_hc[7] * s1.y + sm_hc[11] * s2.y + sm_hc[15] * s3.y + sm_hc[19] * sub_p.y);

        r0 = *reinterpret_cast<const uint32_t*>(&b0);
        r1 = *reinterpret_cast<const uint32_t*>(&b1);
        r2 = *reinterpret_cast<const uint32_t*>(&b2);
        r3 = *reinterpret_cast<const uint32_t*>(&b3);

        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);

        sum_sq_h4 += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        sum_sq_h4 += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        sum_sq_h4 += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        sum_sq_h4 += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);

        const __nv_bfloat162 bx = __floats2bfloat162_rn(
            sm_hc[20] * f0.x + sm_hc[21] * f1.x + sm_hc[22] * f2.x + sm_hc[23] * f3.x,
            sm_hc[20] * f0.y + sm_hc[21] * f1.y + sm_hc[22] * f2.y + sm_hc[23] * f3.y);
        rx_out = *reinterpret_cast<const uint32_t*>(&bx);
        const float2 bxf = __bfloat1622float2(bx);
        sum_sq_x += static_cast<double>(bxf.x) * static_cast<double>(bxf.x) + static_cast<double>(bxf.y) * static_cast<double>(bxf.y);
    };

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    // (audit #2 P1 #5): Canonical 20-warp FP64 reduction tree matching PDL & p12 bit-for-bit.
    double warp_tot_h4 = 0.0;
    double warp_tot_x  = 0.0;
    for (int base_i = 0; base_i < n8; base_i += 256) {
        sum_sq_h4 = 0.0;
        sum_sq_x  = 0.0;
        const int i = base_i + tid;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i);
            const uint4 v1 = __ldg(in1 + i);
            const uint4 v2 = __ldg(in2 + i);
            const uint4 v3 = __ldg(in3 + i);

            float2 sub0, sub1, sub2, sub3;
            if constexpr (SubOutIsBf16) {
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
                sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
                sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
                sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
                sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
            } else {
                const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
                const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
                const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
                sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
            }

            uint4 o0, o1, o2, o3, ox;
            process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
            process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
            process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
            process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);

            out0[i] = o0;
            out1[i] = o1;
            out2[i] = o2;
            out3[i] = o3;
            sm4[i]  = ox;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, sum_sq_h4, off);
            sum_sq_x  += __shfl_down_sync(0xFFFFFFFFu, sum_sq_x,  off);
        }
        if (lane == 0) {
            warp_tot_h4 += sum_sq_h4;
            warp_tot_x  += sum_sq_x;
        }
    }

    if (lane == 0) {
        sm_w_h4[warp_id] = warp_tot_h4;
        sm_w_x[warp_id]  = warp_tot_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                            + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                           + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks = H >> 5;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    // Vectorized 8-threads-per-block-32 (uint2 BF16 store + uint32_t FP8 store, 5 iters vs 20!)
    const int grp_id = tid >> 3; // 0..31
    const int grp_ln = tid & 7;  // 0..7 (4 elems/thread)
    for (int b = grp_id; b < n_blks; b += 32) {
        const int d4 = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4));
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&b0);
        ov.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + d4) = ov;
        const float2 fv0 = __bfloat1622float2(b0);
        const float2 fv1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint32_t p0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t p1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t p2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t p3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4) = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

// 4-CTA-Per-Token Small-M (`M <= 16`) Fused Post-Update + rsqrt + Pre-Mix + RMSNorm + MXFP8 Quant!
// Launches `dim3(4, M)` CTAs (4..64 CTAs on 48-SM GB10 -> 4x more SMs active, 1-iter Loop 1, 2-iter vectorized Loop 2!).
// Uses self-resetting epoch barrier (`barrier_buf[0..15]=arrive, [16..31]=epoch`) — 100% CUDA-Graph-safe & 0-ULP deterministic!
template <bool SubOutIsBf16 = false>
__global__ __launch_bounds__(256, 4) void rt_mhc_post_update_rsqrt_premix_4cta_kernel(
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, H]
    const void* __restrict__ sub_out_ptr,          // [M, H] FP32 or BF16
    const float* __restrict__ hc_post,             // [M, 4]
    const float* __restrict__ hc_comb,             // [M, 16]
    const float* __restrict__ next_pre_mix,        // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w, // [H] BF16
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, H]
    float* __restrict__ out_rsqrt,                 // [M]
    __nv_bfloat16* __restrict__ x_out,             // [M, H]
    uint8_t* __restrict__ act_fp8_out,             // [M, H]
    uint8_t* __restrict__ act_sc_out,              // [M, H/32]
    double* __restrict__ sq_part_buf,              // [16, 4, 2]
    float* __restrict__ inv_rms_buf,               // [16]
    uint32_t* __restrict__ barrier_buf,            // [32] ([0..15]=arrive, [16..31]=epoch)
    int M, int H, float eps
) {
    const int s_id = static_cast<int>(blockIdx.x); // 0..3
    const int m    = static_cast<int>(blockIdx.y); // 0..M-1
    if (m >= M || s_id >= 4) return;
    const int tid  = static_cast<int>(threadIdx.x); // 256 threads
    const int n8   = H >> 3;                        // 640
    const int n8_q = n8 >> 2;                       // 160
    const int i_base = s_id * n8_q;
    const size_t base = static_cast<size_t>(m) * 4 * H;

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize / 4]; // 2.5 KB!
    __shared__ float    sm_hc[24];
    __shared__ double   sm_w_h4[8];
    __shared__ double   sm_w_x[8];
    __shared__ uint32_t sm_ep;
    __shared__ float    sm_inv_rms;

    if (tid == 0) {
        sm_ep = dev_ld_acquire_u32(barrier_buf + 16 + m);
    }
    if (tid < 16) {
        sm_hc[tid] = hc_comb[static_cast<size_t>(m) * 16 + tid];
    } else if (tid < 20) {
        sm_hc[tid] = hc_post[static_cast<size_t>(m) * 4 + (tid - 16)];
    } else if (tid < 24) {
        sm_hc[tid] = next_pre_mix[static_cast<size_t>(m) * 4 + (tid - 20)];
    }
    __syncthreads();

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;

    if (tid < n8_q) {
        const int i = i_base + tid;
        const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
        const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
        const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
        const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
        uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
        uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
        uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
        uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);
        uint4* sm4  = reinterpret_cast<uint4*>(sm_x);

        const uint4 v0 = __ldg(in0 + i);
        const uint4 v1 = __ldg(in1 + i);
        const uint4 v2 = __ldg(in2 + i);
        const uint4 v3 = __ldg(in3 + i);

        float2 sub0, sub1, sub2, sub3;
        if constexpr (SubOutIsBf16) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(sub_out_ptr) + static_cast<size_t>(m) * H) + i);
            sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
            sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
            sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
            sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
        } else {
            const float* sub_out = static_cast<const float*>(sub_out_ptr) + static_cast<size_t>(m) * H + i * 8;
            const float4 sub_lo = __ldg(reinterpret_cast<const float4*>(sub_out + 0));
            const float4 sub_hi = __ldg(reinterpret_cast<const float4*>(sub_out + 4));
            sub0 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
            sub1 = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
            sub2 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
            sub3 = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
        }

        float sum_sq_h4 = 0.0f;
        float sum_sq_x  = 0.0f;
        auto process_pair = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float2 sub_p,
                                uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& rx_out) {
            const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
            const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
            const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
            const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));

            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                sm_hc[0] * s0.x + sm_hc[4] * s1.x + sm_hc[8]  * s2.x + sm_hc[12] * s3.x + sm_hc[16] * sub_p.x,
                sm_hc[0] * s0.y + sm_hc[4] * s1.y + sm_hc[8]  * s2.y + sm_hc[12] * s3.y + sm_hc[16] * sub_p.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                sm_hc[1] * s0.x + sm_hc[5] * s1.x + sm_hc[9]  * s2.x + sm_hc[13] * s3.x + sm_hc[17] * sub_p.x,
                sm_hc[1] * s0.y + sm_hc[5] * s1.y + sm_hc[9]  * s2.y + sm_hc[13] * s3.y + sm_hc[17] * sub_p.y);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                sm_hc[2] * s0.x + sm_hc[6] * s1.x + sm_hc[10] * s2.x + sm_hc[14] * s3.x + sm_hc[18] * sub_p.x,
                sm_hc[2] * s0.y + sm_hc[6] * s1.y + sm_hc[10] * s2.y + sm_hc[14] * s3.y + sm_hc[18] * sub_p.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(
                sm_hc[3] * s0.x + sm_hc[7] * s1.x + sm_hc[11] * s2.x + sm_hc[15] * s3.x + sm_hc[19] * sub_p.x,
                sm_hc[3] * s0.y + sm_hc[7] * s1.y + sm_hc[11] * s2.y + sm_hc[15] * s3.y + sm_hc[19] * sub_p.y);

            r0 = *reinterpret_cast<const uint32_t*>(&b0);
            r1 = *reinterpret_cast<const uint32_t*>(&b1);
            r2 = *reinterpret_cast<const uint32_t*>(&b2);
            r3 = *reinterpret_cast<const uint32_t*>(&b3);

            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);

            sum_sq_h4 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum_sq_h4));
            sum_sq_h4 = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq_h4));
            sum_sq_h4 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sum_sq_h4));
            sum_sq_h4 = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sum_sq_h4));

            const __nv_bfloat162 bx = __floats2bfloat162_rn(
                sm_hc[20] * f0.x + sm_hc[21] * f1.x + sm_hc[22] * f2.x + sm_hc[23] * f3.x,
                sm_hc[20] * f0.y + sm_hc[21] * f1.y + sm_hc[22] * f2.y + sm_hc[23] * f3.y);
            rx_out = *reinterpret_cast<const uint32_t*>(&bx);
            const float2 bxf = __bfloat1622float2(bx);
            sum_sq_x = fmaf(bxf.x, bxf.x, fmaf(bxf.y, bxf.y, sum_sq_x));
        };

        uint4 o0, o1, o2, o3, ox;
        process_pair(v0.x, v1.x, v2.x, v3.x, sub0, o0.x, o1.x, o2.x, o3.x, ox.x);
        process_pair(v0.y, v1.y, v2.y, v3.y, sub1, o0.y, o1.y, o2.y, o3.y, ox.y);
        process_pair(v0.z, v1.z, v2.z, v3.z, sub2, o0.z, o1.z, o2.z, o3.z, ox.z);
        process_pair(v0.w, v1.w, v2.w, v3.w, sub3, o0.w, o1.w, o2.w, o3.w, ox.w);

        out0[i]   = o0;
        out1[i]   = o1;
        out2[i]   = o2;
        out3[i]   = o3;
        sm4[tid]  = ox;
        d_sq_h4   = static_cast<double>(sum_sq_h4);
        d_sq_x    = static_cast<double>(sum_sq_x);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    if (lane == 0) {
        sm_w_h4[warp_id] = d_sq_h4;
        sm_w_x[warp_id]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double part_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                             + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        const double part_x  = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                             + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sq_part_buf[(m * 4 + s_id) * 2 + 0] = part_h4;
        sq_part_buf[(m * 4 + s_id) * 2 + 1] = part_x;
        __threadfence();
        const uint32_t prev = atomicAdd(barrier_buf + m, 1u);
        if (prev == 3u) {
            const double tot_h4 = dev_ld_cg_f64(sq_part_buf + (m * 4 + 0) * 2 + 0)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 1) * 2 + 0)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 2) * 2 + 0)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 3) * 2 + 0);
            const double tot_x  = dev_ld_cg_f64(sq_part_buf + (m * 4 + 0) * 2 + 1)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 1) * 2 + 1)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 2) * 2 + 1)
                                + dev_ld_cg_f64(sq_part_buf + (m * 4 + 3) * 2 + 1);
            out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
            const float inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
            inv_rms_buf[m] = inv_rms;
            barrier_buf[m] = 0u;
            __threadfence();
            dev_st_release_u32(barrier_buf + 16 + m, sm_ep + 1u);
            sm_inv_rms = inv_rms;
        } else {
            while (dev_ld_acquire_u32(barrier_buf + 16 + m) == sm_ep) {}
            sm_inv_rms = dev_ld_cg_f32(inv_rms_buf + m);
        }
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    const int n_blks_q = (H >> 5) >> 2; // 40 block-32s per CTA
    const int b_base   = s_id * n_blks_q;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * (H >> 5);
    const int grp_id = tid >> 3; // 0..31
    const int grp_ln = tid & 7;  // 0..7
    for (int bl = grp_id; bl < n_blks_q; bl += 32) {
        const int b = b_base + bl;
        const int d4_loc = bl * 32 + grp_ln * 4;
        const int d4_glb = b * 32 + grp_ln * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + d4_loc);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(next_norm_w + d4_glb));
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&b0);
        ov.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + d4_glb) = ov;
        const float2 fv0 = __bfloat1622float2(b0);
        const float2 fv1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint32_t p0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
        const uint32_t p1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
        const uint32_t p2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
        const uint32_t p3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(fp8_row + d4_glb) = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        if (grp_ln == 0) sc_row[b] = s;
    }
}

