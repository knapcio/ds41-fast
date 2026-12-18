#pragma once

// ============================================================================
// include/ds41_router_l2_prefetch_cuda.cuh — Pass 20B + 20D GPU Kernels
//   Target architecture: NVIDIA Blackwell GB10 (sm_121a), CUDA Graph safe,
//   0-ULP bit-identical, BINV=1 deterministic.
//
// Contains:
//   1. Pass 20B: `p20b_attn_window_l2pf_kernel` + `launch_attn_window_l2pf`
//      Lightweight 2-CTA (default, configurable 1..8) `L2::evict_last` prefetcher
//      for `wo_a + wo_b` Z2B (or raw FP8 fallback) overlapped on `s_aux_` during
//      FlashAttention (`-0.61 to -0.66 ms/40L` on GB10 silicon, 0-ULP, Graph safe!).
//   2. Pass 20D-1:
//      - `p20d_build_cert_int8_router_kernel` (boot-time per-row symmetric INT8
//        + exact FP64 Cauchy-Schwarz & Higham MMA bound builder)
//      - `p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel`
//        (192-CTA Pass 17E co-scheduled Shared W1W3 + Certified INT8 Router
//         Screen + last-CTA Filter hidden behind Shared W1W3!)
//      - `p20d_cert_router_screen_gemv_96cta_kernel` (zero-spill 96-CTA 384-warp
//        INT8 Screen + last-CTA Filter for M = 1..8)
//      - `p20d_cert_router_screen_standalone_kernel` (48-CTA MMA INT8 Screen +
//        last-CTA Filter for M = 9..32)
//      - `p20d_cert_router_rescore_topk6_csr_kernel`
//        (48-CTA PDL 2-burst W+X Static-SMEM Exact Ascending-K BF16 TC MMA
//         Rescore ONLY for surviving candidates — zero L2/DRAM stalls inside K-loop!
//         + 48th-CTA canonical TopK-6 + FP64 norm + O(1) CSR for M = 1..32!)
// ============================================================================

#include "ds41_router_l2_prefetch.hpp"
#include "ds41_l2pf_windows.hpp"

#if defined(__CUDACC__)

#include "ds41_decode_fused.cuh"
#include "ds41_dspark_int8_head.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>

namespace ds41::p20bd::cuda {

// ============================================================================
// 1. Pass 20B — Attention-Window `wo_a + wo_b` L2 Prefetch Kernel
// ============================================================================
__device__ __forceinline__ void p20b_prefetch_l2_evict_last(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

// DS41_L2PF_WINDOWS bit 4: the same hint at normal priority (the ring-wait prefetch uses this one).
__device__ __forceinline__ void p20b_prefetch_l2_evict_normal(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

template <int THREADS = 128>
__global__ __launch_bounds__(THREADS, 4)
void p20b_attn_window_l2pf_kernel(
    const uint8_t* __restrict__ ptr0,
    size_t bytes0,
    const uint8_t* __restrict__ ptr1,
    size_t bytes1,
    uint32_t pace_ns,
    bool bulk0, bool bulk1,
    bool evict_normal = false
) {
    const size_t tid        = static_cast<size_t>(blockIdx.x) * THREADS + static_cast<size_t>(threadIdx.x);
    const size_t grid_lines = static_cast<size_t>(gridDim.x)  * THREADS;

    auto stream_span = [&](const uint8_t* base, size_t nbytes, bool bulk) {
        if (!base || nbytes == 0u || nbytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(base)) return;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (bulk) {
            const auto span = plan_z2b_bulk_span(reinterpret_cast<uintptr_t>(base), nbytes);
            // Stripe consecutive chunks across CTAs. A prefetch hint requires
            // no completion barrier, commit, wait or pacing sleep.
            const size_t start = static_cast<size_t>(threadIdx.x) * gridDim.x + blockIdx.x;
            for (size_t i = start; i < span.chunk_count(); i += grid_lines) {
                const uint32_t bytes = span.chunk_bytes(i);
                const auto* src = base + span.offset + i * kZ2bBulkChunkBytes;
                if (!z2b_bulk_chunk_ok(reinterpret_cast<uintptr_t>(src), bytes)) continue;  // never true
                if (evict_normal) {
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                                 :: "l"(src), "r"(bytes) : "memory");
                } else {
                    uint64_t policy;
                    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
                    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                                 :: "l"(src), "r"(bytes), "l"(policy));
                }
            }
            return;
        }
#else
        (void)bulk;
#endif
        const size_t n_lines = 1u + ((nbytes - 1u) >> 7);
        for (size_t line = tid; line < n_lines; line += grid_lines) {
            if (evict_normal) p20b_prefetch_l2_evict_normal(base + (line << 7));
            else              p20b_prefetch_l2_evict_last(base + (line << 7));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            if (pace_ns > 0u && line + grid_lines < n_lines) {
                __nanosleep(pace_ns);
            }
#else
            (void)pace_ns;
#endif
        }
    };

    stream_span(ptr0, bytes0, bulk0);
    stream_span(ptr1, bytes1, bulk1);
}

inline void launch_attn_window_l2pf(
    const AttnWindowL2pfPlan& plan,
    int n_ctas,
    uint32_t pace_ns,
    cudaStream_t stream,
    bool bulk = env_z2b_bulk_l2_prefetch(),
    bool evict_normal = false
) noexcept {
    if (!plan.valid()) return;
    const int ctas = (n_ctas < 1) ? 1 : ((n_ctas > 8) ? 8 : n_ctas);
    p20b_attn_window_l2pf_kernel<128><<<static_cast<unsigned int>(ctas), 128, 0, stream>>>(
        plan.ptr0, plan.bytes0, plan.ptr1, plan.bytes1, pace_ns,
        bulk && plan.woa_is_z2b, bulk && plan.wob_is_z2b, evict_normal);
}

// ============================================================================
// 2. Pass 20D-1 — Boot-Time Certified INT8 Router Weight Builder
// ============================================================================
__global__ __launch_bounds__(256, 4)
void p20d_build_cert_int8_router_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    int8_t* __restrict__ W_int8,
    float* __restrict__ row_scale,
    float* __restrict__ row_bound,
    int E,
    int K
) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= E) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* w_row = W_bf16 + static_cast<size_t>(e) * K;
    int8_t*              q_row = W_int8 + static_cast<size_t>(e) * K;

    __shared__ float  sm_amax[8];
    __shared__ double sm_w2[8];
    __shared__ double sm_e2[8];
    __shared__ int    sm_bad;
    if (tid == 0) sm_bad = 0;
    __syncthreads();

    float  loc_amax = 0.0f;
    double loc_w2   = 0.0;
    int    loc_bad  = 0;
    for (int k = tid; k < K; k += 256) {
        const float v = __bfloat162float(w_row[k]);
        if (!isfinite(v)) {
            loc_bad = 1;
        } else {
            const float av = fabsf(v);
            if (av > loc_amax) loc_amax = av;
            const double dv = static_cast<double>(v);
            loc_w2 += dv * dv;
        }
    }
    if (loc_bad) atomicOr(&sm_bad, 1);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_amax = fmaxf(loc_amax, __shfl_xor_sync(0xFFFFFFFFu, loc_amax, off));
        loc_w2  += __shfl_xor_sync(0xFFFFFFFFu, loc_w2, off);
    }
    if (lane == 0) {
        sm_amax[wid] = loc_amax;
        sm_w2[wid]   = loc_w2;
    }
    __syncthreads();

    __shared__ float  sm_scale;
    __shared__ double sm_wnorm;
    if (tid == 0) {
        if (sm_bad != 0) {
            sm_scale = 0.0f;
            sm_wnorm = CUDART_INF;
            row_scale[e] = 0.0f;
            row_bound[e] = CUDART_INF_F;
        } else {
            float  am = 0.0f;
            double w2 = 0.0;
            for (int w = 0; w < 8; ++w) {
                am = fmaxf(am, sm_amax[w]);
                w2 += sm_w2[w];
            }
            const float sc = (am > 0.0f) ? static_cast<float>(static_cast<double>(am) / 127.0) : 0.0f;
            sm_scale = sc;
            sm_wnorm = sqrt(w2);
            row_scale[e] = sc;
        }
    }
    __syncthreads();

    if (sm_bad != 0) {
        for (int k = tid; k < K; k += 256) q_row[k] = 0;
        return;
    }

    const float  sc     = sm_scale;
    const double inv_sc = (sc > 0.0f) ? (1.0 / static_cast<double>(sc)) : 0.0;
    double loc_e2 = 0.0;
    for (int k = tid; k < K; k += 256) {
        const double dv = static_cast<double>(__bfloat162float(w_row[k]));
        int qi = 0;
        if (sc > 0.0f) {
            qi = __double2int_rn(dv * inv_sc);
            qi = max(-127, min(127, qi));
        }
        q_row[k] = static_cast<int8_t>(qi);
        const double diff = dv - static_cast<double>(qi) * static_cast<double>(sc);
        loc_e2 += diff * diff;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        loc_e2 += __shfl_xor_sync(0xFFFFFFFFu, loc_e2, off);
    }
    if (lane == 0) sm_e2[wid] = loc_e2;
    __syncthreads();

    if (tid == 0) {
        double e2 = 0.0;
        for (int w = 0; w < 8; ++w) e2 += sm_e2[w];
        row_bound[e] = compute_cert_router_row_bound(sqrt(e2), sm_wnorm);
    }
}

// ============================================================================
// Shared Device Helpers
// ============================================================================
namespace detail {

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float sum_sq_bf16_u4(uint4 v) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
           fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
           fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
           fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

__device__ __forceinline__ float dot4_i8_bf16(uint32_t w32, uint32_t xb0, uint32_t xb1) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb1));
    return fmaf(static_cast<float>(static_cast<int8_t>(w32 & 0xFFu)), f0.x,
           fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu)), f0.y,
           fmaf(static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu)), f1.x,
                static_cast<float>(static_cast<int8_t>((w32 >> 24) & 0xFFu)) * f1.y)));
}

__device__ __forceinline__ float dot16_i8_bf16(uint4 wq, uint4 x0, uint4 x1) {
    return (dot4_i8_bf16(wq.x, x0.x, x0.y) + dot4_i8_bf16(wq.y, x0.z, x0.w)) +
           (dot4_i8_bf16(wq.z, x1.x, x1.y) + dot4_i8_bf16(wq.w, x1.z, x1.w));
}

// Compute `sm_xnorm[0..M-1]` directly from L2-hot `X_bf16` inside the last CTA (128T = 4 warps).
__device__ __forceinline__ void p20d_compute_xnorm_from_l2(
    const __nv_bfloat16* __restrict__ X_bf16,
    float* sm_xnorm,
    int M, int K, int tid, int warp_id, int lane
) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_bf16);
    const int n8 = K >> 3;
    if (M == 1) {
        float loc = 0.0f;
        for (int i = tid; i < n8; i += 128) {
            loc += sum_sq_bf16_u4(__ldg(x_u4 + i));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) loc += __shfl_xor_sync(0xFFFFFFFFu, loc, off);
        __shared__ float sm_w[4];
        if (lane == 0) sm_w[warp_id] = loc;
        __syncthreads();
        if (tid == 0) {
            const float s = (sm_w[0] + sm_w[1]) + (sm_w[2] + sm_w[3]);
            sm_xnorm[0] = isfinite(s) ? sqrtf(s) : CUDART_INF_F;
        }
    } else {
        for (int m = warp_id; m < M; m += 4) {
            const uint4* xm = x_u4 + static_cast<size_t>(m) * n8;
            float loc = 0.0f;
            for (int i = lane; i < n8; i += 32) {
                loc += sum_sq_bf16_u4(__ldg(xm + i));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) loc += __shfl_xor_sync(0xFFFFFFFFu, loc, off);
            if (lane == 0) sm_xnorm[m] = isfinite(loc) ? sqrtf(loc) : CUDART_INF_F;
        }
    }
    __syncthreads();
}

// Pack exact certified score interval [lb, ub] into 1 uint32_t using hardware
// IEEE-754 directed rounding: lo_h = cvt.rm.f16(lb) <= lb, hi_h = cvt.rp.f16(ub) >= ub.
// Any non-finite value or FP16 overflow (>65504) encodes 0x7E007E00u -> fail-closed!
__device__ __forceinline__ uint32_t p20d_pack_bounds_f16(
    float s_hat, float xn, float rb, float bias
) {
    if (!isfinite(xn) || xn < 0.0f) return 0x7E007E00u;
    float lb = 0.0f, ub = 0.0f;
    bool ok = false;
    cert_router_score_bounds(s_hat, xn * rb, bias, lb, ub, ok);
    if (!ok || !isfinite(lb) || !isfinite(ub)) return 0x7E007E00u;
    uint16_t lo_h = 0u, hi_h = 0u;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lo_h) : "f"(lb));
    asm("cvt.rp.f16.f32 %0, %1;" : "=h"(hi_h) : "f"(ub));
    if (((lo_h & 0x7C00u) == 0x7C00u) || ((hi_h & 0x7C00u) == 0x7C00u)) {
        return 0x7E007E00u;
    }
    return static_cast<uint32_t>(lo_h) | (static_cast<uint32_t>(hi_h) << 16);
}

__device__ __forceinline__ bool p20d_unpack_bounds_f16(
    uint32_t packed, float& lb, float& ub
) {
    const uint16_t lo_h = static_cast<uint16_t>(packed & 0xFFFFu);
    const uint16_t hi_h = static_cast<uint16_t>(packed >> 16);
    if (((lo_h & 0x7C00u) == 0x7C00u) || ((hi_h & 0x7C00u) == 0x7C00u)) {
        lb = -CUDART_INF_F;
        ub = CUDART_INF_F;
        return false;
    }
    asm("cvt.f32.f16 %0, %1;" : "=f"(lb) : "h"(lo_h));
    asm("cvt.f32.f16 %0, %1;" : "=f"(ub) : "h"(hi_h));
    return true;
}

// Ultra-fast Certified Filter executed by the last arriving Screen CTA (128T = 4 warps).
// All expf/log1pf/sqrtf bounds were ALREADY computed 48x/96x in parallel by every Screen CTA
// and packed as directed-rounded FP16 intervals into `router_packed_bounds`!
// Zero SFU ops, zero stack frame, ~1.5 us total for M = 1..16!
__device__ __noinline__ void p20d_run_cert_filter_packed_last_cta(
    const uint32_t* __restrict__ router_packed_bounds, // [M, 384]
    uint32_t* __restrict__ d_surv_mask,                // [M, 12]
    int32_t*  __restrict__ d_cand_eids,                // [384]
    int32_t*  __restrict__ d_cand_cnt,                 // [1]
    uint32_t* sm_union_mask,                           // [12] in SMEM
    uint32_t* sm_row_words,                            // [4 * 12] in SMEM
    int M, int tid, int warp_id, int lane
) {
    if (tid < kCertRouterMaskWords) sm_union_mask[tid] = 0u;
    __syncthreads();

    uint32_t* my_rw = sm_row_words + warp_id * kCertRouterMaskWords;
    for (int m = warp_id; m < M; m += 4) {
        const uint32_t* row = router_packed_bounds + static_cast<size_t>(m) * kCertRouterExperts;
        float lb_reg[12];
        float ub_reg[12];
        bool loc_ok = true;
        #pragma unroll
        for (int tt = 0; tt < 12; ++tt) {
            const uint32_t pk = ld_cg_u32(row + tt * 32 + lane);
            loc_ok = p20d_unpack_bounds_f16(pk, lb_reg[tt], ub_reg[tt]) && loc_ok;
        }

        bool fail_closed = (__any_sync(0xFFFFFFFFu, !loc_ok) != 0);
        float L6 = -CUDART_INF_F;
        if (!fail_closed) {
            uint32_t used_mask = 0u;
            #pragma unroll
            for (int k = 0; k < kCertRouterTopK; ++k) {
                float   best_lb = -CUDART_INF_F;
                int32_t best_e  = (1 << 29);
                #pragma unroll
                for (int tt = 0; tt < 12; ++tt) {
                    if ((used_mask & (1u << tt)) == 0u) {
                        const float   c_lb = lb_reg[tt];
                        const int32_t c_e  = tt * 32 + lane;
                        if (c_lb > best_lb || (c_lb == best_lb && c_e < best_e)) {
                            best_lb = c_lb; best_e = c_e;
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   o_lb = __shfl_xor_sync(0xFFFFFFFFu, best_lb, off);
                    const int32_t o_e  = __shfl_xor_sync(0xFFFFFFFFu, best_e,  off);
                    if (o_lb > best_lb || (o_lb == best_lb && o_e < best_e)) {
                        best_lb = o_lb; best_e = o_e;
                    }
                }
                if (best_e < kCertRouterExperts && (best_e & 31) == lane) {
                    used_mask |= (1u << (best_e >> 5));
                }
                if (k == kCertRouterTopK - 1) L6 = best_lb;
            }
            if (!isfinite(L6)) fail_closed = true;
        }

        int row_pop = 0;
        if (fail_closed) {
            if (lane < kCertRouterMaskWords) my_rw[lane] = 0xFFFFFFFFu;
            row_pop = kCertRouterExperts;
        } else {
            #pragma unroll
            for (int tt = 0; tt < 12; ++tt) {
                const uint32_t w = __ballot_sync(0xFFFFFFFFu, ub_reg[tt] >= L6);
                if (lane == 0) my_rw[tt] = w;
                row_pop += __popc(w);
            }
            if (row_pop < kCertRouterTopK && lane < kCertRouterMaskWords) {
                my_rw[lane] = 0xFFFFFFFFu;
            }
        }
        __syncwarp();
        if (lane < kCertRouterMaskWords) {
            const uint32_t w = my_rw[lane];
            d_surv_mask[static_cast<size_t>(m) * kCertRouterMaskWords + lane] = w;
            atomicOr(&sm_union_mask[lane], w);
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        const uint32_t w = (lane < kCertRouterMaskWords) ? sm_union_mask[lane] : 0u;
        const int cnt = __popc(w);
        int pref = cnt;
        #pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, pref, s);
            if (lane >= s) pref += v;
        }
        if (lane == kCertRouterMaskWords - 1) {
            d_cand_cnt[0] = pref;
        }
        if (lane < kCertRouterMaskWords && w != 0u) {
            int dst = pref - cnt;
            uint32_t rem = w;
            const int base_e = lane * 32;
            while (rem != 0u) {
                const int b = __ffs(static_cast<int>(rem)) - 1;
                d_cand_eids[dst++] = base_e + b;
                rem &= (rem - 1u);
            }
        }
    }
    __syncthreads();
    __threadfence();
}

// Fast O(1) CSR packer supporting M = 1..32 (`n_pairs <= 192`) with 128 or 256 threads!
template <int THREADS = 256>
__device__ __forceinline__ void p20d_router_pack_csr_fast_o1(
    const int16_t* sm_eids,
    const float*   sm_rw,
    int32_t*       sm_counts,
    int32_t*       sm_exp_base,
    int32_t*       active_exp,
    int32_t*       expert_offs,
    int32_t*       expert_rows,
    float*         pair_rw,
    int32_t*       tok_to_pairs,
    uint8_t*       pair_slot,
    int32_t*       out_num_active,
    int M, int tid, int wid, int lane
) {
    __shared__ int32_t sm_w_act[4], sm_w_off[4], sm_n_act;
    const int n_pairs = M * kCertRouterTopK;

    int c0 = 0, c1 = 0, c2 = 0, loc_act = 0, loc_off = 0, p_act = 0, p_off = 0;
    if (tid < 128) {
        const int eb = tid * 3;
        c0 = sm_counts[eb]; c1 = sm_counts[eb + 1]; c2 = sm_counts[eb + 2];
        loc_act = (c0 > 0) + (c1 > 0) + (c2 > 0);
        loc_off = c0 + c1 + c2;
        p_act = loc_act; p_off = loc_off;
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
            if (lane >= s) { p_act += va; p_off += vo; }
        }
        if (lane == 31) { sm_w_act[wid] = p_act; sm_w_off[wid] = p_off; }
    }
    __syncthreads();
    if (wid == 0) {
        int wa = (lane < 4) ? sm_w_act[lane] : 0;
        int wo = (lane < 4) ? sm_w_off[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 4; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            if (lane >= s) { wa += va; wo += vo; }
        }
        if (lane < 4) { sm_w_act[lane] = wa; sm_w_off[lane] = wo; }
        if (lane == 3) { sm_n_act = wa; expert_offs[0] = 0; out_num_active[0] = wa; }
    }
    __syncthreads();

    const int n_act = sm_n_act;
    if (tid < 128) {
        const int ba = (wid > 0) ? sm_w_act[wid - 1] : 0;
        const int bo = (wid > 0) ? sm_w_off[wid - 1] : 0;
        int cur_act = ba + p_act - loc_act;
        int cur_off = bo + p_off - loc_off;
        const int cs[3] = {c0, c1, c2};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (cs[k] > 0) {
                const int e = tid * 3 + k;
                active_exp[cur_act]      = e;
                expert_offs[cur_act + 1] = cur_off + cs[k];
                sm_exp_base[e]           = cur_off;
                ++cur_act; cur_off += cs[k];
            }
        }
    }
    for (int e = n_act + tid; e < kCertRouterExperts; e += THREADS) {
        active_exp[e]      = 0;
        expert_offs[e + 1] = n_pairs;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += THREADS) {
        const int e = static_cast<int>(sm_eids[i]);
        int rank_in_e = 0;
        for (int j = 0; j < i; ++j) {
            if (static_cast<int>(sm_eids[j]) == e) ++rank_in_e;
        }
        const int dst = sm_exp_base[e] + rank_in_e;
        expert_rows[dst]  = i / kCertRouterTopK;
        pair_rw[dst]      = sm_rw[i];
        tok_to_pairs[i]   = dst;
        if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kCertRouterTopK);
    }
}

template <int THREADS = 256>
__device__ __forceinline__ void p20d_run_topk6_csr_from_surv(
    const float*    __restrict__ router_raw_exact,
    const void*     __restrict__ gate_bias, uint32_t bias_dtype,
    const uint32_t* __restrict__ d_surv_mask,
    const int32_t*  __restrict__ d_cand_eids,
    int n_cand,
    int32_t*  __restrict__ out_ids,
    float*    __restrict__ out_weights,
    int32_t*  __restrict__ active_exp,
    int32_t*  __restrict__ expert_offs,
    int32_t*  __restrict__ expert_rows,
    float*    __restrict__ pair_rw,
    int32_t*  __restrict__ tok_to_pairs,
    uint8_t*  __restrict__ pair_slot,
    int32_t*  __restrict__ out_num_active,
    int32_t*  sm_counts,
    int32_t*  sm_exp_base,
    int16_t*  sm_eids,
    float*    sm_rw,
    int M, int tid, int warp_id, int lane
) {
    constexpr int N_WARPS = THREADS / 32;
    for (int e = tid; e < kCertRouterExperts; e += THREADS) sm_counts[e] = 0;
    __shared__ int32_t sm_ceid[32];
    __shared__ float   sm_cbias[32];
    const bool compact_fast = (n_cand > 0 && n_cand <= 32 && d_cand_eids != nullptr);
    if (compact_fast && tid < 32) {
        const int32_t eid = (tid < n_cand) ? ld_cg_i32(d_cand_eids + tid) : -1;
        sm_ceid[tid]  = eid;
        sm_cbias[tid] = (eid >= 0) ? ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, eid) : 0.0f;
    }
    __syncthreads();

    if (compact_fast) {
        const int32_t my_ce = sm_ceid[lane];
        const float   my_cb = sm_cbias[lane];
        for (int m = warp_id; m < M; m += N_WARPS) {
            const float*    rs   = router_raw_exact + static_cast<size_t>(m) * kCertRouterExperts;
            const uint32_t* mask = d_surv_mask      + static_cast<size_t>(m) * kCertRouterMaskWords;
            bool avail = false;
            float r_val = 0.0f;
            float b_val = -CUDART_INF_F;
            if (my_ce >= 0) {
                const uint32_t mw = ld_cg_u32(mask + (my_ce >> 5));
                if ((mw >> (my_ce & 31)) & 1u) {
                    r_val = ds41::decode_fused::detail::ld_cg_f32(rs + my_ce);
                    b_val = r_val + my_cb;
                    avail = true;
                }
            }
            int32_t my_id = 0;
            float   my_r  = 0.0f;
            #pragma unroll
            for (int k = 0; k < kCertRouterTopK; ++k) {
                float   lb = avail ? b_val : -1.0e30f;
                float   lr = avail ? r_val : 0.0f;
                int32_t le = avail ? my_ce : (1 << 29);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                    const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                    const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                    if (ob > lb || (ob == lb && oe < le)) {
                        lb = ob; lr = or_; le = oe;
                    }
                }
                if (my_ce == le) avail = false;
                if (lane == k) { my_id = le; my_r = lr; }
            }
            double denom = 1.0e-20;
            #pragma unroll
            for (int k = 0; k < kCertRouterTopK; ++k) {
                denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
            }
            if (lane < kCertRouterTopK) {
                const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
                int rank = 0;
                #pragma unroll
                for (int j = 0; j < kCertRouterTopK; ++j) {
                    const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                    if (oid < my_id || (oid == my_id && j < lane)) ++rank;
                }
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(my_r) / denom) * static_cast<double>(kCertRouterScaleFactor));
                const int p = m * kCertRouterTopK + rank;
                out_ids[p]     = my_id;
                out_weights[p] = w;
                sm_eids[p]     = static_cast<int16_t>(my_id);
                sm_rw[p]       = w;
                atomicAdd(&sm_counts[my_id], 1);
            }
        }
        if (M == 1) {
            // Ultra-fast M == 1 direct CSR: 6 distinct experts already sorted ascending by rank!
            if (warp_id == 0 && lane < kCertRouterTopK) {
                const int p = lane;
                const int32_t eid = static_cast<int32_t>(sm_eids[p]);
                active_exp[p]    = eid;
                expert_offs[p]   = p;
                expert_rows[p]   = 0;
                pair_rw[p]       = sm_rw[p];
                tok_to_pairs[p]  = p;
                if (pair_slot) pair_slot[p] = static_cast<uint8_t>(p);
            }
            if (tid == 0) {
                expert_offs[kCertRouterTopK] = kCertRouterTopK;
                out_num_active[0]            = kCertRouterTopK;
            }
            for (int e = kCertRouterTopK + tid; e < kCertRouterExperts; e += THREADS) {
                active_exp[e]      = 0;
                expert_offs[e + 1] = kCertRouterTopK;
            }
            __syncthreads();
            return;
        }
        __syncthreads();
        p20d_router_pack_csr_fast_o1<THREADS>(
            sm_eids, sm_rw, sm_counts, sm_exp_base,
            active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
            out_num_active, M, tid, warp_id, lane);
        __syncthreads();
        return;
    }

    float bi_reg[12];
    #pragma unroll
    for (int tt = 0; tt < 12; ++tt) {
        bi_reg[tt] = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, tt * 32 + lane);
    }

    for (int m = warp_id; m < M; m += N_WARPS) {
        const float*    rs   = router_raw_exact + static_cast<size_t>(m) * kCertRouterExperts;
        const uint32_t* mask = d_surv_mask      + static_cast<size_t>(m) * kCertRouterMaskWords;

        float    r_reg[12];
        float    b_reg[12];
        uint32_t active_mask = 0u;
        #pragma unroll
        for (int tt = 0; tt < 12; ++tt) {
            const uint32_t mw = ld_cg_u32(mask + tt);
            if ((mw >> lane) & 1u) {
                const int e   = tt * 32 + lane;
                const float r = ds41::decode_fused::detail::ld_cg_f32(rs + e);
                r_reg[tt] = r;
                b_reg[tt] = r + bi_reg[tt];
                active_mask |= (1u << tt);
            } else {
                r_reg[tt] = 0.0f;
                b_reg[tt] = -CUDART_INF_F;
            }
        }

        uint32_t used_mask = (~active_mask) & 0x0FFFu;
        int32_t  my_id = 0;
        float    my_r  = 0.0f;
        #pragma unroll
        for (int k = 0; k < kCertRouterTopK; ++k) {
            float   lb = -1.0e30f;
            float   lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int tt = 0; tt < 12; ++tt) {
                if ((used_mask & (1u << tt)) == 0u) {
                    const float   cb = b_reg[tt];
                    const int32_t ce = tt * 32 + lane;
                    if (cb > lb || (cb == lb && ce < le)) {
                        lb = cb; lr = r_reg[tt]; le = ce;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
                const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
                const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
                if (ob > lb || (ob == lb && oe < le)) {
                    lb = ob; lr = or_; le = oe;
                }
            }
            if (le < kCertRouterExperts && (le & 31) == lane) {
                used_mask |= (1u << (le >> 5));
            }
            if (lane == k) {
                my_id = le;
                my_r  = lr;
            }
        }

        double denom = 1.0e-20;
        #pragma unroll
        for (int k = 0; k < kCertRouterTopK; ++k) {
            denom += static_cast<double>(__shfl_sync(0xFFFFFFFFu, my_r, k));
        }
        if (lane < kCertRouterTopK) {
            const bool invalid = ds41::router_guard::repair_lanes(my_id, denom, lane, m);
            int rank = 0;
            #pragma unroll
            for (int j = 0; j < kCertRouterTopK; ++j) {
                const int32_t oid = __shfl_sync(0x3Fu, my_id, j);
                if (oid < my_id || (oid == my_id && j < lane)) ++rank;
            }
            const float w = invalid ? 0.0f : static_cast<float>(
                (static_cast<double>(my_r) / denom) * static_cast<double>(kCertRouterScaleFactor));
            const int p = m * kCertRouterTopK + rank;
            out_ids[p]     = my_id;
            out_weights[p] = w;
            sm_eids[p]     = static_cast<int16_t>(my_id);
            sm_rw[p]       = w;
            atomicAdd(&sm_counts[my_id], 1);
        }
    }
    __syncthreads();

    p20d_router_pack_csr_fast_o1<THREADS>(
        sm_eids, sm_rw, sm_counts, sm_exp_base,
        active_exp, expert_offs, expert_rows, pair_rw, tok_to_pairs, pair_slot,
        out_num_active, M, tid, warp_id, lane);
    __syncthreads();
}

} // namespace detail

// ============================================================================
// 3. Pass 20D-1 Fused Pass 17E Co-Scheduled Shared W1W3 (144C) +
//    Certified INT8 Router Screen + Hidden Last-CTA Filter (48C) — 192 CTAs
// ============================================================================
template <int M_SMEM, int K_STEP = 16, int STAGES = 2, bool USE_PDL = true>
__global__ __launch_bounds__(128, 4)
void p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_fp8, const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_fp8, const uint8_t* __restrict__ W3_scale,
    float* __restrict__ scratch_gu, uint32_t* __restrict__ blk_arrive_ctr,
    uint8_t* __restrict__ sh_out_fp8, uint8_t* __restrict__ sh_out_scale,
    int I_shared,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int8_t* __restrict__ W_router_i8,
    const float*  __restrict__ router_row_scale,
    const float*  __restrict__ router_row_bound,
    const void*   __restrict__ gate_bias, uint32_t bias_dtype,
    float*    __restrict__ router_raw_shat, // [M, 384]
    uint32_t* __restrict__ d_surv_mask,     // [M, 12]
    int32_t*  __restrict__ d_cand_eids,     // [384]
    int32_t*  __restrict__ d_cand_cnt,      // [1]
    uint32_t* __restrict__ d_arrive_ctr,    // [2] (slot 0)
    int M, int K
) {
    static_assert(M_SMEM == 8 || M_SMEM == 16);
    static_assert(K_STEP == 8 || K_STEP == 16);
    static_assert(STAGES == 2 || STAGES == 3);
    constexpr int K_BLKS_STEP = K_STEP;
    constexpr int K16_STEP    = K_STEP;
    constexpr int K_U4        = K_STEP * 2;
    constexpr int K_U4_SH     = (K_STEP == 16) ? 5 : 4;
    constexpr int K_SC_SH     = (K_STEP == 16) ? 4 : 3;
    constexpr int K_I8_U4     = K_STEP;
    constexpr int K_I8_U4_SH  = (K_STEP == 16) ? 4 : 3;
    constexpr int THREADS     = 128;
    constexpr int kRouterCtas = ds41::decode_fused::kBinvCoschedRouterCtas; // 48

    struct MainSmem {
        __align__(16) uint4   smA[STAGES][M_SMEM][K_U4];
        __align__(16) uint4   smB[STAGES][8][K_U4];
        uint8_t               smSFA[STAGES][M_SMEM][K_BLKS_STEP];
        uint8_t               smSFB[STAGES][K_BLKS_STEP];
    };
    struct FilterSmem {
        uint32_t sm_union_mask[kCertRouterMaskWords];
        uint32_t sm_row_words[4 * kCertRouterMaskWords];
        float    sm_xnorm[16];
    };
    union SharedBuf {
        MainSmem   main;
        FilterSmem filt;
    };
    __shared__ SharedBuf sm;
    __shared__ int       sm_is_last;

    const int bid     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const uint64_t ef = ds41::decode_fused::detail::evict_first_pol();
    const uint64_t el = ds41::decode_fused::detail::evict_last_pol();

    // Role A: CTAs [0..47] — Pure cp.async INT8 Router Screen (in-reg BF16 unpack!)
    //         + Hidden Last-CTA Certified Filter
    if (bid < kRouterCtas) {
        const int n_cta     = bid * 8;
        const int k16_total = K >> 4;
        const int n_steps   = k16_total / K16_STEP;

        if (M < M_SMEM) {
            const int pad_u4 = (M_SMEM - M) * K_U4;
            for (int u = tid; u < pad_u4; u += THREADS) {
                const int r = M + (u >> K_U4_SH);
                const int c = u & (K_U4 - 1);
                #pragma unroll
                for (int st = 0; st < STAGES; ++st) {
                    sm.main.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // Reuse sm.main.smB[st][8][K_U4] as smB_i8 (first K_I8_U4 uint4s per row)!
        auto issue_b_i8 = [&](int step_idx, int buf) {
            if (tid < 8 * K_I8_U4) {
                const int lr  = tid >> K_I8_U4_SH;
                const int c16 = tid & (K_I8_U4 - 1);
                ds41::decode_fused::detail::cp_async_16b_pol(
                    &sm.main.smB[buf][lr][c16 ^ (lr & 7)],
                    W_router_i8 + static_cast<size_t>(n_cta + lr) * K +
                        (static_cast<size_t>(step_idx) * K_I8_U4 + c16) * 16,
                    ef);
            }
        };
        auto issue_a_rtr = [&](int k16_0, int buf) {
            const int tot_a = M * K_U4;
            for (int u = tid; u < tot_a; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                ds41::decode_fused::detail::cp_async_16b_pol(
                    &sm.main.smA[buf][r][c16 ^ (r & 7)],
                    X_bf16 + static_cast<size_t>(r) * K + k16_0 * 16 + c16 * 8,
                    el);
            }
        };

        const int preload = min(STAGES - 1, n_steps);
        if constexpr (STAGES == 3) {
            if (preload >= 2) {
                issue_b_i8(0, 0); issue_b_i8(1, 1); ds41::decode_fused::detail::cp_async_commit();
                ds41::decode_fused::detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0); ds41::decode_fused::detail::cp_async_commit();
                issue_a_rtr(K16_STEP, 1); ds41::decode_fused::detail::cp_async_commit();
            } else if (preload == 1) {
                issue_b_i8(0, 0); ds41::decode_fused::detail::cp_async_commit();
                ds41::decode_fused::detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0); ds41::decode_fused::detail::cp_async_commit();
            } else {
                ds41::decode_fused::detail::pdl_wait<USE_PDL>();
            }
        } else {
            if (preload > 0) {
                issue_b_i8(0, 0); ds41::decode_fused::detail::cp_async_commit();
                ds41::decode_fused::detail::pdl_wait<USE_PDL>();
                issue_a_rtr(0, 0); ds41::decode_fused::detail::cp_async_commit();
            } else {
                ds41::decode_fused::detail::pdl_wait<USE_PDL>();
            }
        }

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0   = g;
        const int r1   = g + 8;
        const int ar   = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
        const int a_lc = lane >> 4;
        // Warps 1..3 are idle during Warp 0's MMA -> accumulate X^2 directly from SMEM for FREE!
        constexpr int XSQ_SLOTS = (M_SMEM + 2) / 3;
        float xsq_acc[XSQ_SLOTS];
        #pragma unroll
        for (int xi = 0; xi < XSQ_SLOTS; ++xi) xsq_acc[xi] = 0.0f;

        for (int step = 0; step < n_steps; ++step) {
            const int cur      = step % STAGES;
            const int nxt_step = step + (STAGES - 1);
            if (nxt_step < n_steps) {
                issue_b_i8(nxt_step, nxt_step % STAGES);
                issue_a_rtr(nxt_step * K16_STEP, nxt_step % STAGES);
                ds41::decode_fused::detail::cp_async_commit();
                if constexpr (STAGES == 3) ds41::decode_fused::detail::cp_async_wait_n<2>();
                else                       ds41::decode_fused::detail::cp_async_wait_n<1>();
            } else {
                ds41::decode_fused::detail::cp_async_wait0();
            }
            __syncthreads();

            if (warp_id == 0) {
                #pragma unroll 4
                for (int ks = 0; ks < K16_STEP; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ds41::decode_fused::detail::ldmatrix_x4(
                        a0, a1, a2, a3, &sm.main.smA[cur][ar][(ks * 2 + a_lc) ^ (ar & 7)]);
                    if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                    const uint16_t* brow = reinterpret_cast<const uint16_t*>(&sm.main.smB[cur][g][ks ^ (g & 7)]);
                    const uint32_t b0v = ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2(static_cast<uint32_t>(brow[t]));
                    const uint32_t b1v = ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2(static_cast<uint32_t>(brow[4 + t]));
                    ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                }
            } else {
                const int iw = warp_id - 1; // 0..2
                #pragma unroll
                for (int xi = 0; xi < XSQ_SLOTS; ++xi) {
                    const int mr = iw + xi * 3;
                    if (mr < M) {
                        #pragma unroll
                        for (int c = lane; c < K_U4; c += 32) {
                            xsq_acc[xi] += detail::sum_sq_bf16_u4(sm.main.smA[cur][mr][c ^ (mr & 7)]);
                        }
                    }
                }
            }
            if (step + 1 < n_steps) __syncthreads();
        }

        // Finalize SMEM-accumulated x_norm (0 extra L2 reads!) and pack exact [LB,UB] bounds 48x parallel!
        __syncthreads();
        if (warp_id > 0) {
            const int iw = warp_id - 1;
            #pragma unroll
            for (int xi = 0; xi < XSQ_SLOTS; ++xi) {
                const int mr = iw + xi * 3;
                if (mr < M) {
                    float s = xsq_acc[xi];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                    if (lane == 0) sm.filt.sm_xnorm[mr] = isfinite(s) ? sqrtf(s) : CUDART_INF_F;
                }
            }
        }
        __syncthreads();
        uint32_t* packed_out = reinterpret_cast<uint32_t*>(router_raw_shat);
        if (warp_id == 0) {
            const int c0     = n_cta + t * 2;
            const float sc0  = __ldg(router_row_scale + c0);
            const float sc1  = __ldg(router_row_scale + c0 + 1);
            const float rb0  = __ldg(router_row_bound + c0);
            const float rb1  = __ldg(router_row_bound + c0 + 1);
            const float bi0  = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, c0);
            const float bi1  = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, c0 + 1);
            if (r0 < M) {
                const float xn0 = sm.filt.sm_xnorm[r0];
                packed_out[static_cast<size_t>(r0) * kCertRouterExperts + c0]     = detail::p20d_pack_bounds_f16(d0 * sc0, xn0, rb0, bi0);
                packed_out[static_cast<size_t>(r0) * kCertRouterExperts + c0 + 1] = detail::p20d_pack_bounds_f16(d1 * sc1, xn0, rb1, bi1);
            }
            if constexpr (M_SMEM > 8) {
                if (r1 < M) {
                    const float xn1 = sm.filt.sm_xnorm[r1];
                    packed_out[static_cast<size_t>(r1) * kCertRouterExperts + c0]     = detail::p20d_pack_bounds_f16(d2 * sc0, xn1, rb0, bi0);
                    packed_out[static_cast<size_t>(r1) * kCertRouterExperts + c0 + 1] = detail::p20d_pack_bounds_f16(d3 * sc1, xn1, rb1, bi1);
                }
            }
        }

        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(d_arrive_ctr, 1u);
            if (prev + 1u == static_cast<uint32_t>(kRouterCtas)) {
                d_arrive_ctr[0] = 0u;
                sm_is_last = 1;
            } else {
                sm_is_last = 0;
            }
        }
        __syncthreads();
        if (!sm_is_last) return;

        detail::p20d_run_cert_filter_packed_last_cta(
            packed_out, d_surv_mask, d_cand_eids, d_cand_cnt,
            sm.filt.sm_union_mask, sm.filt.sm_row_words,
            M, tid, warp_id, lane);
        ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    // Role B: CTAs [48..191] — Exact Pass 17E Shared W1W3 MXFP8 + SwiGLU+Quant
    const int sbid     = bid - kRouterCtas;
    const int n_tiles8 = I_shared >> 3;
    if (sbid >= n_tiles8 * 2) {
        ds41::decode_fused::detail::pdl_wait<USE_PDL>();
        ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int is_w3 = (sbid >= n_tiles8) ? 1 : 0;
    const int t8    = is_w3 ? (sbid - n_tiles8) : sbid;
    const int n_cta = t8 * 8;
    const int nb    = n_cta >> 5;
    const uint8_t* W_fp8 = is_w3 ? W3_fp8 : W1_fp8;
    const uint8_t* W_sc  = is_w3 ? W3_scale : W1_scale;
    const int k_blocks = K >> 5;
    const int n_blocks = I_shared >> 5;

    if (M < M_SMEM) {
        for (int u = tid; u < (M_SMEM - M) * K_U4; u += THREADS) {
            const int r = M + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.main.smA[st][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < (M_SMEM - M) * K_BLKS_STEP; u += THREADS) {
            const int r = M + (u >> K_SC_SH);
            const int s = u & (K_BLKS_STEP - 1);
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) sm.main.smSFA[st][r][s] = 127u;
        }
    }

    auto issue_b = [&](int kb0, int st) {
        #pragma unroll
        for (int u = tid; u < 8 * K_U4; u += THREADS) {
            const int lr  = u >> K_U4_SH;
            const int c16 = u & (K_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &sm.main.smB[st][lr][c16 ^ (lr & 7)],
                W_fp8 + static_cast<size_t>(n_cta + lr) * K + kb0 * 32 + c16 * 16,
                ef);
        }
        if (tid < K_BLKS_STEP) {
            sm.main.smSFB[st][tid] = __ldg(W_sc + static_cast<size_t>(nb) * k_blocks + kb0 + tid);
        }
    };
    auto issue_a = [&](int kb0, int st) {
        for (int u = tid; u < M * K_U4; u += THREADS) {
            const int r   = u >> K_U4_SH;
            const int c16 = u & (K_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &sm.main.smA[st][r][c16 ^ (r & 7)],
                A_fp8 + static_cast<size_t>(r) * K + kb0 * 32 + c16 * 16,
                el);
        }
        for (int u = tid; u < M * K_BLKS_STEP; u += THREADS) {
            sm.main.smSFA[st][u >> K_SC_SH][u & (K_BLKS_STEP - 1)] =
                __ldg(A_scale + static_cast<size_t>(u >> K_SC_SH) * k_blocks + kb0 + (u & (K_BLKS_STEP - 1)));
        }
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_steps = k_blocks / K_BLKS_STEP;
    const int preload = min(STAGES - 1, n_steps);
    if constexpr (STAGES == 3) {
        if (preload >= 2) {
            issue_b(0, 0); issue_b(K_BLKS_STEP, 1); ds41::decode_fused::detail::cp_async_commit();
            ds41::decode_fused::detail::pdl_wait<USE_PDL>();
            issue_a(0, 0); ds41::decode_fused::detail::cp_async_commit();
            issue_a(K_BLKS_STEP, 1); ds41::decode_fused::detail::cp_async_commit();
        } else if (preload == 1) {
            issue_b(0, 0); ds41::decode_fused::detail::cp_async_commit();
            ds41::decode_fused::detail::pdl_wait<USE_PDL>();
            issue_a(0, 0); ds41::decode_fused::detail::cp_async_commit();
        } else {
            ds41::decode_fused::detail::pdl_wait<USE_PDL>();
        }
    } else {
        if (preload > 0) {
            issue_b(0, 0); ds41::decode_fused::detail::cp_async_commit();
            ds41::decode_fused::detail::pdl_wait<USE_PDL>();
            issue_a(0, 0); ds41::decode_fused::detail::cp_async_commit();
        } else {
            ds41::decode_fused::detail::pdl_wait<USE_PDL>();
        }
    }

    const int ar      = (M_SMEM == 8) ? (lane & 7) : (lane & 15);
    const int a_lc    = lane >> 4;
    const int sfa_row = (M_SMEM == 8) ? g : ((t & 1) ? (g + 8) : g);
    for (int step = 0; step < n_steps; ++step) {
        const int cur      = step % STAGES;
        const int nxt_step = step + (STAGES - 1);
        if (nxt_step < n_steps) {
            issue_b(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            issue_a(nxt_step * K_BLKS_STEP, nxt_step % STAGES);
            ds41::decode_fused::detail::cp_async_commit();
            if constexpr (STAGES == 3) ds41::decode_fused::detail::cp_async_wait_n<2>();
            else                       ds41::decode_fused::detail::cp_async_wait_n<1>();
        } else {
            ds41::decode_fused::detail::cp_async_wait0();
        }
        __syncthreads();
        if (warp_id == 0) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                ds41::decode_fused::detail::ldmatrix_x4(
                    a0, a1, a2, a3, &sm.main.smA[cur][ar][(kb_in * 2 + a_lc) ^ (ar & 7)]);
                if constexpr (M_SMEM == 8) { a1 = 0u; a3 = 0u; }
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.main.smB[cur][g][(kb_in * 2 + 0) ^ (g & 7)])[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.main.smB[cur][g][(kb_in * 2 + 1) ^ (g & 7)])[t];
                ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(
                    d0, d1, d2, d3, a0, a1, a2, a3, b0, b1,
                    sm.main.smSFA[cur][sfa_row][kb_in], sm.main.smSFB[cur][kb_in]);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (warp_id == 0) {
        float* dst_base = scratch_gu + static_cast<size_t>(is_w3) * M * I_shared;
        const int c0 = n_cta + t * 2;
        if (g < M) {
            dst_base[static_cast<size_t>(g) * I_shared + c0]     = d0;
            dst_base[static_cast<size_t>(g) * I_shared + c0 + 1] = d1;
        }
        if constexpr (M_SMEM > 8) {
            if (g + 8 < M) {
                dst_base[static_cast<size_t>(g + 8) * I_shared + c0]     = d2;
                dst_base[static_cast<size_t>(g + 8) * I_shared + c0 + 1] = d3;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(blk_arrive_ctr + nb, 1u);
        if (prev == 7u) { blk_arrive_ctr[nb] = 0u; sm_is_last = 1; }
        else            { sm_is_last = 0; }
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int n_blk_col = nb * 32 + lane;
    for (int mr = warp_id; mr < M; mr += 4) {
        const float ga  = __bfloat162float(__float2bfloat16_rn(ds41::decode_fused::detail::ld_cg_f32(scratch_gu + static_cast<size_t>(mr) * I_shared + n_blk_col)));
        const float ua  = __bfloat162float(__float2bfloat16_rn(ds41::decode_fused::detail::ld_cg_f32(scratch_gu + static_cast<size_t>(M + mr) * I_shared + n_blk_col)));
        const float g_c = fminf(ga, ds41::kSwiGluLimit);
        const float u_c = fmaxf(-ds41::kSwiGluLimit, fminf(ua, ds41::kSwiGluLimit));
        const float v   = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g_c / (1.0f + expf(-g_c)), u_c)));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const uint8_t s = ds41::decode_fused::detail::ue8m0_from_amax_fp8(amax);
        sh_out_fp8[static_cast<size_t>(mr) * I_shared + n_blk_col] =
            ds41::decode_fused::detail::float_to_fp8_e4m3(
                fmaxf(-448.0f, fminf(448.0f, v * ds41::decode_fused::detail::ue8m0_to_inv_float(s))));
        if (lane == 0) sh_out_scale[static_cast<size_t>(mr) * n_blocks + nb] = s;
    }
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 4a. Pass 20D-1 Zero-Spill 96-CTA (384 Warps) INT8 Screen + Last-CTA Filter
//     (M = 1 specialist: 3.4 KiB SMEM, 0 stack frame, ~24 us!)
// ============================================================================
template <int M_FIXED, bool EXACT_M, bool USE_PDL = true>
__global__ __launch_bounds__(128, 6)
void p20d_cert_router_screen_gemv_96cta_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const int8_t* __restrict__ W_router_i8,
    const float*  __restrict__ router_row_scale,
    const float*  __restrict__ router_row_bound,
    const void*   __restrict__ gate_bias, uint32_t bias_dtype,
    float*    __restrict__ router_raw_shat, // [M, 384]
    uint32_t* __restrict__ d_surv_mask,     // [M, 12]
    int32_t*  __restrict__ d_cand_eids,     // [384]
    int32_t*  __restrict__ d_cand_cnt,      // [1]
    uint32_t* __restrict__ d_arrive_ctr,    // [2] (slot 0)
    int M, int K
) {
    constexpr int kScreenCtas = 96;
    __shared__ uint32_t sm_union_mask[kCertRouterMaskWords];
    __shared__ uint32_t sm_row_words[4 * kCertRouterMaskWords];
    __shared__ float    sm_xnorm[8];
    __shared__ int      sm_is_last;

    const int bid     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int e       = bid * 4 + warp_id;
    const int n16     = K >> 4;
    const int n8      = K >> 3;
    const uint64_t ef = ds41::decode_fused::detail::evict_first_pol();

    const uint4* w_u4 = reinterpret_cast<const uint4*>(W_router_i8 + static_cast<size_t>(e) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_bf16);

    ds41::decode_fused::detail::pdl_wait<USE_PDL>();

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;
    float xsq0 = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        const uint4 wq = ds41::runtime::dspark_int8::ld_u4_evict(w_u4 + i, ef);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            if (EXACT_M || m < M) {
                const uint4* xm = x_u4 + static_cast<size_t>(m) * n8;
                const uint4 x0 = __ldg(xm + (i << 1));
                const uint4 x1 = __ldg(xm + (i << 1) + 1);
                acc[m] += detail::dot16_i8_bf16(wq, x0, x1);
                if constexpr (M_FIXED == 1) {
                    xsq0 += detail::sum_sq_bf16_u4(x0) + detail::sum_sq_bf16_u4(x1);
                }
            }
        }
    }

    float xn_reg0 = 0.0f;
    if constexpr (M_FIXED == 1) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) xsq0 += __shfl_xor_sync(0xFFFFFFFFu, xsq0, off);
        xn_reg0 = isfinite(xsq0) ? sqrtf(xsq0) : CUDART_INF_F;
    } else {
        detail::p20d_compute_xnorm_from_l2(X_bf16, sm_xnorm, M, K, tid, warp_id, lane);
    }
    uint32_t* packed_out = reinterpret_cast<uint32_t*>(router_raw_shat);
    const float sc = __ldg(router_row_scale + e);
    const float rb = __ldg(router_row_bound + e);
    const float bi = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, e);
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        if (EXACT_M || m < M) {
            float s = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                const float xn = (M_FIXED == 1) ? xn_reg0 : sm_xnorm[m];
                packed_out[static_cast<size_t>(m) * kCertRouterExperts + e] =
                    detail::p20d_pack_bounds_f16(s * sc, xn, rb, bi);
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_arrive_ctr, 1u);
        if (prev + 1u == static_cast<uint32_t>(kScreenCtas)) {
            d_arrive_ctr[0] = 0u;
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    detail::p20d_run_cert_filter_packed_last_cta(
        packed_out, d_surv_mask, d_cand_eids, d_cand_cnt,
        sm_union_mask, sm_row_words, M, tid, warp_id, lane);
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 4b. Pass 20D-1 Standalone 48-CTA Pure cp.async INT8 Tensor Core Screen
//     (M = 2..32: K_STEP=32 for M<=16 -> 4 KiB/SM in flight, only 10 steps,
//      in-register i8->bf16 unpack -> ZERO sync stalls, ZERO scalar GEMV!)
// ============================================================================
template <int M_TILE, int K_STEP, bool USE_PDL = true>
__global__ __launch_bounds__(128, 3)
void p20d_cert_router_screen_standalone_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const int8_t* __restrict__ W_router_i8,
    const float*  __restrict__ router_row_scale,
    const float*  __restrict__ router_row_bound,
    const void*   __restrict__ gate_bias, uint32_t bias_dtype,
    float*    __restrict__ router_raw_shat, // [M, 384]
    uint32_t* __restrict__ d_surv_mask,     // [M, 12]
    int32_t*  __restrict__ d_cand_eids,     // [384]
    int32_t*  __restrict__ d_cand_cnt,      // [1]
    uint32_t* __restrict__ d_arrive_ctr,    // [2] (slot 0)
    int M, int K
) {
    static_assert(M_TILE == 8 || M_TILE == 16 || M_TILE == 32);
    static_assert(K_STEP == 16 || K_STEP == 32);
    constexpr int M_WARPS     = (M_TILE > 16) ? 2 : 1;
    constexpr int K_U4        = K_STEP * 2;
    constexpr int K_U4_SH     = (K_STEP == 32) ? 6 : 5;
    constexpr int K_I8_U4     = K_STEP;
    constexpr int K_I8_U4_SH  = (K_STEP == 32) ? 5 : 4;
    constexpr int THREADS     = 128;
    constexpr int kRouterCtas = 48;

    struct MainSmem {
        __align__(16) uint4 smA[2][M_TILE][K_U4];
        __align__(16) uint4 smB_i8[2][8][K_I8_U4];
    };
    struct FilterSmem {
        uint32_t sm_union_mask[kCertRouterMaskWords];
        uint32_t sm_row_words[4 * kCertRouterMaskWords];
        float    sm_xnorm[kCertRouterHardMaxM];
    };
    union SharedBuf {
        MainSmem   main;
        FilterSmem filt;
    };
    __shared__ SharedBuf sm;
    __shared__ int       sm_is_last;

    const int bid     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int n_cta   = bid * 8;
    const int n_steps = (K >> 4) / K_STEP;
    const uint64_t ef = ds41::decode_fused::detail::evict_first_pol();
    const uint64_t el = ds41::decode_fused::detail::evict_last_pol();

    if (M < M_TILE) {
        const int pad_u4 = (M_TILE - M) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            const int r = M + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            sm.main.smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            sm.main.smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_b_i8 = [&](int step_idx, int buf) {
        #pragma unroll
        for (int u = tid; u < 8 * K_I8_U4; u += THREADS) {
            const int lr  = u >> K_I8_U4_SH;
            const int c16 = u & (K_I8_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &sm.main.smB_i8[buf][lr][c16 ^ (lr & 7)],
                W_router_i8 + static_cast<size_t>(n_cta + lr) * K +
                    (static_cast<size_t>(step_idx) * K_I8_U4 + c16) * 16,
                ef);
        }
    };
    auto issue_a = [&](int k16_0, int buf) {
        const int tot_a = M * K_U4;
        for (int u = tid; u < tot_a; u += THREADS) {
            const int r   = u >> K_U4_SH;
            const int c16 = u & (K_U4 - 1);
            ds41::decode_fused::detail::cp_async_16b_pol(
                &sm.main.smA[buf][r][c16 ^ (r & 7)],
                X_bf16 + static_cast<size_t>(r) * K + k16_0 * 16 + c16 * 8,
                el);
        }
    };

    if (n_steps > 0) {
        issue_b_i8(0, 0);
        ds41::decode_fused::detail::cp_async_commit();
        ds41::decode_fused::detail::pdl_wait<USE_PDL>();
        issue_a(0, 0);
        ds41::decode_fused::detail::cp_async_commit();
    } else {
        ds41::decode_fused::detail::pdl_wait<USE_PDL>();
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int ar   = (M_TILE == 8) ? (lane & 7) : (lane & 15);
    const int a_lc = lane >> 4;
    // Idle warps (M_WARPS..3) accumulate X^2 directly from smA during MMA -> 0 extra L2 reads!
    constexpr int IDLE_WARPS = 4 - M_WARPS;
    constexpr int XSQ_SLOTS  = (M_TILE + IDLE_WARPS - 1) / IDLE_WARPS;
    float xsq_acc[XSQ_SLOTS];
    #pragma unroll
    for (int xi = 0; xi < XSQ_SLOTS; ++xi) xsq_acc[xi] = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            issue_b_i8(step + 1, nxt);
            issue_a((step + 1) * K_STEP, nxt);
            ds41::decode_fused::detail::cp_async_commit();
            ds41::decode_fused::detail::cp_async_wait_n<1>();
        } else {
            ds41::decode_fused::detail::cp_async_wait0();
        }
        __syncthreads();

        if (warp_id < M_WARPS) {
            const int m_base = warp_id * 16;
            #pragma unroll 4
            for (int ks = 0; ks < K_STEP; ++ks) {
                uint32_t a0, a1, a2, a3;
                ds41::decode_fused::detail::ldmatrix_x4(
                    a0, a1, a2, a3, &sm.main.smA[cur][m_base + ar][(ks * 2 + a_lc) ^ ((m_base + ar) & 7)]);
                if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
                const uint16_t* brow = reinterpret_cast<const uint16_t*>(&sm.main.smB_i8[cur][g][ks ^ (g & 7)]);
                const uint32_t b0v = ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2(static_cast<uint32_t>(brow[t]));
                const uint32_t b1v = ds41::runtime::dspark_int8::i8x2_packed_to_bf16x2(static_cast<uint32_t>(brow[4 + t]));
                ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
            }
        } else {
            const int iw = warp_id - M_WARPS;
            #pragma unroll
            for (int xi = 0; xi < XSQ_SLOTS; ++xi) {
                const int mr = iw + xi * IDLE_WARPS;
                if (mr < M) {
                    for (int c = lane; c < K_U4; c += 32) {
                        xsq_acc[xi] += detail::sum_sq_bf16_u4(sm.main.smA[cur][mr][c ^ (mr & 7)]);
                    }
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    __syncthreads();
    if (warp_id >= M_WARPS) {
        const int iw = warp_id - M_WARPS;
        #pragma unroll
        for (int xi = 0; xi < XSQ_SLOTS; ++xi) {
            const int mr = iw + xi * IDLE_WARPS;
            if (mr < M) {
                float s = xsq_acc[xi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
                if (lane == 0) sm.filt.sm_xnorm[mr] = isfinite(s) ? sqrtf(s) : CUDART_INF_F;
            }
        }
    }
    __syncthreads();
    uint32_t* packed_out = reinterpret_cast<uint32_t*>(router_raw_shat);
    if (warp_id < M_WARPS) {
        const int r0    = warp_id * 16 + g;
        const int r1    = r0 + 8;
        const int c0    = n_cta + t * 2;
        const float sc0 = __ldg(router_row_scale + c0);
        const float sc1 = __ldg(router_row_scale + c0 + 1);
        const float rb0 = __ldg(router_row_bound + c0);
        const float rb1 = __ldg(router_row_bound + c0 + 1);
        const float bi0 = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, c0);
        const float bi1 = ds41::decode_fused::detail::load_dense_elem(gate_bias, bias_dtype, c0 + 1);
        if (r0 < M) {
            const float xn0 = sm.filt.sm_xnorm[r0];
            packed_out[static_cast<size_t>(r0) * kCertRouterExperts + c0]     = detail::p20d_pack_bounds_f16(d0 * sc0, xn0, rb0, bi0);
            packed_out[static_cast<size_t>(r0) * kCertRouterExperts + c0 + 1] = detail::p20d_pack_bounds_f16(d1 * sc1, xn0, rb1, bi1);
        }
        if constexpr (M_TILE > 8) {
            if (r1 < M) {
                const float xn1 = sm.filt.sm_xnorm[r1];
                packed_out[static_cast<size_t>(r1) * kCertRouterExperts + c0]     = detail::p20d_pack_bounds_f16(d2 * sc0, xn1, rb0, bi0);
                packed_out[static_cast<size_t>(r1) * kCertRouterExperts + c0 + 1] = detail::p20d_pack_bounds_f16(d3 * sc1, xn1, rb1, bi1);
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(d_arrive_ctr, 1u);
        if (prev + 1u == static_cast<uint32_t>(kRouterCtas)) {
            d_arrive_ctr[0] = 0u;
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    detail::p20d_run_cert_filter_packed_last_cta(
        packed_out, d_surv_mask, d_cand_eids, d_cand_cnt,
        sm.filt.sm_union_mask, sm.filt.sm_row_words,
        M, tid, warp_id, lane);
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 5. Pass 20D-1 Double-Buffered Multi-Expert Static-SMEM Exact BF16 MMA Rescore
//    + Last-CTA Canonical TopK-6 + FP64 Norm + O(1) CSR (48 CTAs x 256T, PDL)
//
//    - M_CAP=1:  1-burst K_CHUNK=5120, W_SLOTS=2, 1-stage (30 KiB SMEM)
//    - M_CAP=8:  2-stage double-buffered K_CHUNK=512, W_SLOTS=8 (32 KiB SMEM,
//                packs up to 8 experts/CTA -> 4x less X traffic, full MMA N=8!)
//    - M_CAP=16: 2-stage double-buffered K_CHUNK=256, W_SLOTS=8 (24 KiB SMEM)
//    - M_CAP=32: 2-stage double-buffered K_CHUNK=256, W_SLOTS=8 (40 KiB SMEM)
// ============================================================================
template <int M_CAP, int K_CHUNK, int W_SLOTS, int STAGES, bool USE_PDL = true>
__global__ __launch_bounds__(256, 2)
void p20d_cert_router_rescore_topk6_csr_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ W_router_bf16,
    const void*   __restrict__ gate_bias, uint32_t bias_dtype,
    const uint32_t* __restrict__ d_surv_mask,
    const int32_t*  __restrict__ d_cand_eids,
    const int32_t*  __restrict__ d_cand_cnt,
    float*    __restrict__ router_raw_out,
    int32_t*  __restrict__ out_ids,
    float*    __restrict__ out_weights,
    int32_t*  __restrict__ active_exp,
    int32_t*  __restrict__ expert_offs,
    int32_t*  __restrict__ expert_rows,
    float*    __restrict__ pair_rw,
    int32_t*  __restrict__ tok_to_pairs,
    uint8_t*  __restrict__ pair_slot,
    int32_t*  __restrict__ out_num_active,
    uint32_t* __restrict__ out_work_ctr,
    uint32_t* __restrict__ d_arrive_ctr,
    int M, int K
) {
    static_assert(STAGES == 1 || STAGES == 2);
    constexpr int THREADS      = 256;
    constexpr int kRescoreCtas = 48;
    constexpr int M_WARPS      = (M_CAP > 16) ? 2 : 1;
    constexpr int K_U32        = K_CHUNK >> 1;
    constexpr int K_U32_STRIDE = K_U32 + 4; // +16B pad -> 16B aligned & ZERO 8-way SMEM bank conflicts!
    constexpr int K_U4         = K_CHUNK >> 3;

    struct BurstSmem {
        __align__(16) uint32_t smX[STAGES][M_CAP][K_U32_STRIDE];
        __align__(16) uint32_t smW[STAGES][W_SLOTS][K_U32_STRIDE];
    };
    struct TopkCsrSmem {
        int32_t sm_counts[kCertRouterExperts];
        int32_t sm_exp_base[kCertRouterExperts];
        int16_t sm_eids[kCertRouterHardMaxM * kCertRouterTopK];
        float   sm_rw[kCertRouterHardMaxM * kCertRouterTopK];
    };
    union SharedBuf {
        BurstSmem   burst;
        TopkCsrSmem topk;
    };
    __shared__ SharedBuf sm;
    __shared__ int32_t   sm_eid[8];
    __shared__ int       sm_n_cand;
    __shared__ int       sm_is_last;

    const int bid     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const uint64_t ef = ds41::decode_fused::detail::evict_first_pol();
    const uint64_t el = ds41::decode_fused::detail::evict_last_pol();

    ds41::decode_fused::detail::pdl_wait<USE_PDL>();

    if (tid == 0) sm_n_cand = detail::ld_cg_i32(d_cand_cnt);
    __syncthreads();

    const int n_cand = sm_n_cand;
    // Fast 1-CTA zero-fence zero-atomic path whenever n_cand <= W_SLOTS (99%+ of M=1 steps!),
    // else pack up to W_SLOTS (8) experts per CTA to minimize X traffic & fill all 8 MMA N-lanes!
    int per_cta = 1;
    if (n_cand > 0) {
        if (n_cand <= W_SLOTS) {
            per_cta = n_cand; // n_active == 1: ZERO __threadfence(), ZERO atomicAdd!
        } else {
            const int target_ctas = (M_CAP <= 8) ? 6 : 12;
            const int p_pack = (n_cand + target_ctas - 1) / target_ctas;
            const int p_min  = (n_cand + kRescoreCtas - 1) / kRescoreCtas;
            per_cta = max(p_min, min(W_SLOTS, p_pack));
        }
    }
    const int n_active = (n_cand > 0) ? ((n_cand + per_cta - 1) / per_cta) : 1;
    if (bid >= n_active) return; // Inactive CTAs exit immediately (zero barrier contention!)
    const int base_c   = bid * per_cta;
    const int my_cnt   = (n_cand > 0 && base_c < n_cand) ? min(per_cta, n_cand - base_c) : 0;

    if (my_cnt > 0) {
        if (tid < my_cnt) sm_eid[tid] = detail::ld_cg_i32(d_cand_eids + base_c + tid);
        __syncthreads();

        const int m0 = warp_id * 16 + g;
        const int m1 = m0 + 8;
        const int n_ksteps = K / K_CHUNK;

        for (int sub = 0; sub < my_cnt; sub += W_SLOTS) {
            const int scnt = min(W_SLOTS, my_cnt - sub);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            auto issue_chunk = [&](int ks_idx, int buf) {
                const int k0 = ks_idx * K_CHUNK;
                const int tot_x = M * K_U4;
                for (int u = tid; u < tot_x; u += THREADS) {
                    const int m  = u / K_U4;
                    const int ku = u - m * K_U4;
                    ds41::decode_fused::detail::cp_async_16b_pol(
                        reinterpret_cast<uint4*>(sm.burst.smX[buf][m]) + ku,
                        reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(m) * K + k0) + ku,
                        el);
                }
                const int tot_w = scnt * K_U4;
                for (int u = tid; u < tot_w; u += THREADS) {
                    const int r  = u / K_U4;
                    const int ku = u - r * K_U4;
                    ds41::decode_fused::detail::cp_async_16b_pol(
                        reinterpret_cast<uint4*>(sm.burst.smW[buf][r]) + ku,
                        reinterpret_cast<const uint4*>(
                            W_router_bf16 + static_cast<size_t>(sm_eid[sub + r]) * K + k0) + ku,
                        ef);
                }
                ds41::decode_fused::detail::cp_async_commit();
            };

            if constexpr (STAGES == 1) {
                for (int ks_idx = 0; ks_idx < n_ksteps; ++ks_idx) {
                    issue_chunk(ks_idx, 0);
                    ds41::decode_fused::detail::cp_async_wait0();
                    __syncthreads();
                    if (warp_id < M_WARPS) {
                        #pragma unroll 8
                        for (int k2 = 0; k2 < K_U32; k2 += 8) {
                            const uint32_t a0 = (m0 < M) ? sm.burst.smX[0][m0][k2 + t] : 0u;
                            const uint32_t a2 = (m0 < M) ? sm.burst.smX[0][m0][k2 + 4 + t] : 0u;
                            uint32_t a1 = 0u, a3 = 0u;
                            if constexpr (M_CAP > 8) {
                                a1 = (m1 < M) ? sm.burst.smX[0][m1][k2 + t] : 0u;
                                a3 = (m1 < M) ? sm.burst.smX[0][m1][k2 + 4 + t] : 0u;
                            }
                            const uint32_t b0 = (g < scnt) ? sm.burst.smW[0][g][k2 + t] : 0u;
                            const uint32_t b1 = (g < scnt) ? sm.burst.smW[0][g][k2 + 4 + t] : 0u;
                            ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        }
                    }
                    if (ks_idx + 1 < n_ksteps) __syncthreads();
                }
            } else {
                if (n_ksteps > 0) issue_chunk(0, 0);
                for (int ks_idx = 0; ks_idx < n_ksteps; ++ks_idx) {
                    const int cur = ks_idx & 1;
                    const int nxt = cur ^ 1;
                    if (ks_idx + 1 < n_ksteps) {
                        issue_chunk(ks_idx + 1, nxt);
                        ds41::decode_fused::detail::cp_async_wait_n<1>();
                    } else {
                        ds41::decode_fused::detail::cp_async_wait0();
                    }
                    __syncthreads();
                    if (warp_id < M_WARPS) {
                        #pragma unroll 8
                        for (int k2 = 0; k2 < K_U32; k2 += 8) {
                            const uint32_t a0 = (m0 < M) ? sm.burst.smX[cur][m0][k2 + t] : 0u;
                            const uint32_t a2 = (m0 < M) ? sm.burst.smX[cur][m0][k2 + 4 + t] : 0u;
                            uint32_t a1 = 0u, a3 = 0u;
                            if constexpr (M_CAP > 8) {
                                a1 = (m1 < M) ? sm.burst.smX[cur][m1][k2 + t] : 0u;
                                a3 = (m1 < M) ? sm.burst.smX[cur][m1][k2 + 4 + t] : 0u;
                            }
                            const uint32_t b0 = (g < scnt) ? sm.burst.smW[cur][g][k2 + t] : 0u;
                            const uint32_t b1 = (g < scnt) ? sm.burst.smW[cur][g][k2 + 4 + t] : 0u;
                            ds41::decode_fused::detail::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        }
                    }
                    if (ks_idx + 1 < n_ksteps) __syncthreads();
                }
            }

            if (warp_id < M_WARPS) {
                const int c0 = t * 2;
                const int e0 = (c0 < scnt)     ? sm_eid[sub + c0]     : -1;
                const int e1 = (c0 + 1 < scnt) ? sm_eid[sub + c0 + 1] : -1;
                if (m0 < M) {
                    if (e0 >= 0) router_raw_out[static_cast<size_t>(m0) * kCertRouterExperts + e0] = router_epilogue_f32(d0);
                    if (e1 >= 0) router_raw_out[static_cast<size_t>(m0) * kCertRouterExperts + e1] = router_epilogue_f32(d1);
                }
                if constexpr (M_CAP > 8) {
                    if (m1 < M) {
                        if (e0 >= 0) router_raw_out[static_cast<size_t>(m1) * kCertRouterExperts + e0] = router_epilogue_f32(d2);
                        if (e1 >= 0) router_raw_out[static_cast<size_t>(m1) * kCertRouterExperts + e1] = router_epilogue_f32(d3);
                    }
                }
            }
            if (sub + W_SLOTS < my_cnt) __syncthreads();
        }
        if (n_active > 1) __threadfence();
    }

    __syncthreads();
    if (n_active == 1) {
        if (tid == 0 && out_work_ctr) {
            out_work_ctr[0] = 0u;
            out_work_ctr[1] = 0u;
        }
    } else {
        if (tid == 0) {
            const uint32_t prev = atomicAdd(d_arrive_ctr + 1, 1u);
            if (prev + 1u == static_cast<uint32_t>(n_active)) {
                d_arrive_ctr[1] = 0u;
                if (out_work_ctr) {
                    out_work_ctr[0] = 0u;
                    out_work_ctr[1] = 0u;
                }
                sm_is_last = 1;
            } else {
                sm_is_last = 0;
            }
        }
        __syncthreads();
        if (!sm_is_last) return;
    }

    detail::p20d_run_topk6_csr_from_surv<THREADS>(
        router_raw_out, gate_bias, bias_dtype, d_surv_mask, d_cand_eids, n_cand,
        out_ids, out_weights, active_exp, expert_offs, expert_rows,
        pair_rw, tok_to_pairs, pair_slot, out_num_active,
        sm.topk.sm_counts, sm.topk.sm_exp_base, sm.topk.sm_eids, sm.topk.sm_rw,
        M, tid, warp_id, lane);
    ds41::decode_fused::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 6. Launch Wrappers for Runtime Integration
// ============================================================================
inline void launch_cert_router_rescore_topk6_csr(
    const __nv_bfloat16* X_bf16,
    const __nv_bfloat16* W_router_bf16,
    const void* gate_bias, uint32_t bias_dtype,
    const uint32_t* d_surv_mask,
    const int32_t*  d_cand_eids,
    const int32_t*  d_cand_cnt,
    float*    router_raw_out,
    int32_t*  out_ids, float* out_weights,
    int32_t*  active_exp, int32_t* expert_offs,
    int32_t*  expert_rows, float* pair_rw,
    int32_t*  tok_to_pairs, uint8_t* pair_slot,
    int32_t*  out_num_active, uint32_t* out_work_ctr,
    uint32_t* d_arrive_ctr,
    int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const bool use_pdl = ds41::decode_fused::decode_pdl_enabled(M, pdl_override);
    const dim3 grid(48u);

    auto dispatch = [&](auto mc_tag, auto kc_tag, auto ws_tag, auto st_tag) {
        constexpr int MC = decltype(mc_tag)::value;
        constexpr int KC = decltype(kc_tag)::value;
        constexpr int WS = decltype(ws_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        if (use_pdl) {
            ds41::decode_fused::detail::launch_pdl_kernel<true>(
                grid, dim3(256), 0, stream,
                p20d_cert_router_rescore_topk6_csr_kernel<MC, KC, WS, ST, true>,
                X_bf16, W_router_bf16, gate_bias, bias_dtype,
                d_surv_mask, d_cand_eids, d_cand_cnt,
                router_raw_out, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw,
                tok_to_pairs, pair_slot, out_num_active, out_work_ctr,
                d_arrive_ctr, M, K);
        } else {
            p20d_cert_router_rescore_topk6_csr_kernel<MC, KC, WS, ST, false><<<grid, 256, 0, stream>>>(
                X_bf16, W_router_bf16, gate_bias, bias_dtype,
                d_surv_mask, d_cand_eids, d_cand_cnt,
                router_raw_out, out_ids, out_weights,
                active_exp, expert_offs, expert_rows, pair_rw,
                tok_to_pairs, pair_slot, out_num_active, out_work_ctr,
                d_arrive_ctr, M, K);
        }
    };

    if (M == 1 && (K % 1024 == 0)) {
        // 2-stage double-buffered: 4 KiB X + 33 KiB W (8 experts/CTA -> 1-CTA zero-fence for nc<=8!) = 37 KiB SMEM!
        dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1024>{},
                 std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    } else if (M <= 8 && (K % 512 == 0)) {
        // 2-stage double-buffered: 16 KiB X + 16 KiB W (8 experts/CTA!) = 32 KiB SMEM!
        dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{},
                 std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    } else if (M <= 16 && (K % 256 == 0)) {
        // 2-stage double-buffered: 16 KiB X + 8 KiB W (8 experts/CTA!) = 24 KiB SMEM!
        dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 256>{},
                 std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    } else {
        // 2-stage double-buffered: 32 KiB X + 8 KiB W (8 experts/CTA!) = 40 KiB SMEM!
        dispatch(std::integral_constant<int, 32>{}, std::integral_constant<int, 256>{},
                 std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    }
}

inline void launch_binv_cosched_shared_w1w3_plus_cert_int8_router(
    const uint8_t* A_fp8, const uint8_t* A_sc,
    const uint8_t* W1_fp8, const uint8_t* W1_sc,
    const uint8_t* W3_fp8, const uint8_t* W3_sc,
    float* scratch_gu, uint32_t* blk_arrive_ctr,
    uint8_t* sh_out_fp8, uint8_t* sh_out_sc, int I_shared,
    const __nv_bfloat16* X_bf16,
    const CertInt8RouterView& cr,
    const void* gate_bias, uint32_t bias_dtype,
    float* router_raw_shat,
    uint32_t* d_surv_mask, int32_t* d_cand_eids, int32_t* d_cand_cnt,
    uint32_t* d_arrive_ctr,
    int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    const auto spec = ds41::decode_fused::compute_binv_cosched_grid(M, I_shared, K);
    if (!spec.valid || !cr.valid()) return;
    const bool use_pdl = ds41::decode_fused::decode_pdl_enabled(M, pdl_override);
    const dim3 grid(static_cast<unsigned int>(spec.total_ctas));

    auto dispatch = [&](auto m_tag, auto ks_tag, auto st_tag) {
        constexpr int MS = decltype(m_tag)::value;
        constexpr int KS = decltype(ks_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        if (use_pdl) {
            ds41::decode_fused::detail::launch_pdl_kernel<true>(
                grid, dim3(128), 0, stream,
                p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel<MS, KS, ST, true>,
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16,
                cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_shat, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        } else {
            p20d_binv_cosched_shared_w1w3_plus_cert_int8_router_kernel<MS, KS, ST, false><<<grid, 128, 0, stream>>>(
                A_fp8, A_sc, W1_fp8, W1_sc, W3_fp8, W3_sc, scratch_gu, blk_arrive_ctr,
                sh_out_fp8, sh_out_sc, I_shared, X_bf16,
                cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_shat, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        }
    };

    if (spec.m_smem == 8) {
        dispatch(std::integral_constant<int, 8>{},  std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    } else {
        dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{});
    }
}

inline void launch_cert_router_standalone(
    const __nv_bfloat16* X_bf16,
    const __nv_bfloat16* W_router_bf16,
    const CertInt8RouterView& cr,
    const void* gate_bias, uint32_t bias_dtype,
    float*    router_raw_out,
    uint32_t* d_surv_mask,
    int32_t*  d_cand_eids,
    int32_t*  d_cand_cnt,
    int32_t*  out_ids, float* out_weights,
    int32_t*  active_exp, int32_t* expert_offs,
    int32_t*  expert_rows, float* pair_rw,
    int32_t*  tok_to_pairs, uint8_t* pair_slot,
    int32_t*  out_num_active, uint32_t* out_work_ctr,
    uint32_t* d_arrive_ctr,
    int M, int K, cudaStream_t stream,
    int pdl_override = -1
) {
    if (!cr.valid() || M <= 0 || M > kCertRouterHardMaxM || (K % 512) != 0) return;
    const bool use_pdl = ds41::decode_fused::decode_pdl_enabled(M, pdl_override);
    const dim3 grid(48u);

    auto launch_mma = [&](auto mt_tag, auto ks_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int KS = decltype(ks_tag)::value;
        if (use_pdl) {
            ds41::decode_fused::detail::launch_pdl_kernel<true>(
                grid, dim3(128), 0, stream,
                p20d_cert_router_screen_standalone_kernel<MT, KS, true>,
                X_bf16, cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_out, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        } else {
            p20d_cert_router_screen_standalone_kernel<MT, KS, false><<<grid, 128, 0, stream>>>(
                X_bf16, cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_out, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        }
    };

    if (M == 1) {
        const dim3 g96(96u);
        if (use_pdl) {
            ds41::decode_fused::detail::launch_pdl_kernel<true>(
                g96, dim3(128), 0, stream,
                p20d_cert_router_screen_gemv_96cta_kernel<1, true, true>,
                X_bf16, cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_out, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        } else {
            p20d_cert_router_screen_gemv_96cta_kernel<1, true, false><<<g96, 128, 0, stream>>>(
                X_bf16, cr.w_int8, cr.row_scale, cr.row_bound, gate_bias, bias_dtype,
                router_raw_out, d_surv_mask, d_cand_eids, d_cand_cnt,
                d_arrive_ctr, M, K);
        }
    } else if (M <= 8) {
        // Pure cp.async K_STEP=32 (4 KiB/SM in flight, 10 steps, 24 KiB SMEM)!
        launch_mma(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{});
    } else if (M <= 16) {
        // Pure cp.async K_STEP=32 (4 KiB/SM in flight, 10 steps, 40 KiB SMEM)!
        launch_mma(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{});
    } else {
        // Pure cp.async K_STEP=16 (36 KiB SMEM, M=17..32)!
        launch_mma(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{});
    }

    launch_cert_router_rescore_topk6_csr(
        X_bf16, W_router_bf16, gate_bias, bias_dtype,
        d_surv_mask, d_cand_eids, d_cand_cnt,
        router_raw_out, out_ids, out_weights,
        active_exp, expert_offs, expert_rows, pair_rw,
        tok_to_pairs, pair_slot, out_num_active, out_work_ctr,
        d_arrive_ctr, M, K, stream, pdl_override);
}

} // namespace ds41::p20bd::cuda

#endif // defined(__CUDACC__)
