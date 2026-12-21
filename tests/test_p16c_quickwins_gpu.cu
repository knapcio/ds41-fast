// ============================================================================
// tests/test_p16c_quickwins_gpu.cu — Prefill Kernel Parity & Microbenchmark
//   GB10 (sm_121a) 0-ULP Bit-Exact Parity + Cold-L2 Benchmark for
//   5 Prefill Optimizations across M = 4096, 8192, 16384.
//
//   1. wo_b Persist2CTA (3-stage 2-CTA/SM + 12 MiB scratch) vs Smem2S fallback
//   2. wo_a L2 eviction hint (A = L2::evict_first vs L2::evict_last)
//   3. Fused mHC bandwidth slash:
//        (a) Mode-1 2-band stitch fusion (-84 MB/L)
//        (b) Direct moe_ag FP8+scales in mHC + router 48B tail (-43 MB/L)
//        (c) h4_b-Skip (DS41_PREFILL_MHC_SKIP_H4B=1, -126 MB/L net)
//   4. CQSP-64 physical CSA2 page-table cache (DS41_CQSP64_PHYS_CACHE=1)
//   5. Cluster-wide min(MemAvailable) agreement (skewed-rank divergence guard)
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_wob_canon4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

using namespace ds41;

namespace ds41::runtime {
namespace {

static constexpr size_t kSpMoeAgRowBytes = 5328u;
static constexpr size_t kSpMoeAgRowU4    = kSpMoeAgRowBytes / 16u;

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

__device__ __forceinline__ uint64_t dev_evict_first_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t dev_evict_last_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

__device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

[[maybe_unused]] __device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void dev_ldmatrix_x4(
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

__device__ __forceinline__ void dev_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void dev_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void dev_mma_m16n8k16_bf16(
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
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

static constexpr int kKvPageTokens = 64;

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q;
    if (mag <= 0.25f) q = 0.0f;
    else if (mag < 0.75f) q = 0.5f;
    else if (mag <= 1.25f) q = 1.0f;
    else if (mag < 1.75f) q = 1.5f;
    else if (mag <= 2.5f) q = 2.0f;
    else if (mag < 3.5f) q = 3.0f;
    else if (mag <= 5.0f) q = 4.0f;
    else q = 6.0f;
    return sign * q;
}

__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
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
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"

// Exact production copies of Mode-1 stitch, pack_moe_ag, router topk6, and standalone post_update
__global__ void test_sp_stitch_nbands_bf16_kernel(
    const __nv_bfloat16* __restrict__ bands_in,
    __nv_bfloat16* __restrict__ out_bf16,
    int M_sp, int band_cols, int num_bands
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int d = d8 * 8;
    const int H = num_bands * band_cols;
    if (m >= M_sp || d >= H) return;
    const int b = d / band_cols;
    const int lb = d - b * band_cols;
    const uint4 v = *reinterpret_cast<const uint4*>(
        bands_in + (static_cast<size_t>(b) * M_sp + m) * band_cols + lb);
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * H + d) = v;
}

__global__ void test_sp_pack_moe_ag_kernel(
    const uint8_t* __restrict__ fp8_sp,
    const uint8_t* __restrict__ sc_sp,
    const int32_t* __restrict__ eids_sp,
    const float* __restrict__ rw_sp,
    uint8_t* __restrict__ packed_q,
    int M_sp
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp) * kSpMoeAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(fp8_sp);
    const uint4* sc_4  = reinterpret_cast<const uint4*>(sc_sp);
    uint4* dst_4       = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m   = idx / kSpMoeAgRowU4;
        const size_t col = idx - m * kSpMoeAgRowU4;
        if (col < 320u) {
            dst_4[idx] = fp8_4[m * 320u + col];
        } else if (col < 330u) {
            dst_4[idx] = sc_4[m * 10u + (col - 320u)];
        } else {
            const uint32_t* ep = reinterpret_cast<const uint32_t*>(eids_sp + m * 6u);
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(rw_sp + m * 6u);
            uint4 v;
            if (col == 330u)      v = make_uint4(ep[0], ep[1], ep[2], ep[3]);
            else if (col == 331u) v = make_uint4(ep[4], ep[5], rp[0], rp[1]);
            else                  v = make_uint4(rp[2], rp[3], rp[4], rp[5]);
            dst_4[idx] = v;
        }
    }
}

__global__ void test_router_topk6_canonical_kernel(
    const float* __restrict__ raw_scores,
    const void* __restrict__ gate_bias,
    uint32_t bias_dtype,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int M,
    uint8_t* __restrict__ out_moe_ag_packed = nullptr
) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
    float r_reg[12], b_reg[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) {
        const int e = t * 32 + lane;
        const float r = rs[e];
        r_reg[t] = r;
        b_reg[t] = r + dev_load_dense_elem(gate_bias, bias_dtype, e);
    }
    uint32_t used_mask = 0u;
    int32_t top_id[kTopK];
    float   top_r[kTopK];
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float lb = -1e30f, lr = 0.0f;
        int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                const int32_t ce = t * 32 + lane;
                if (cb > lb || (cb == lb && ce < le)) { lb = cb; lr = r_reg[t]; le = ce; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            const float or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) { lb = ob; lr = or_; le = oe; }
        }
        if (le < kNumRoutedExperts && (le & 31) == lane) used_mask |= (1u << (le >> 5));
        if (lane == 0) { top_id[k] = le; top_r[k] = lr; }
    }
    if (lane == 0) {
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
        #pragma unroll
        for (int i = 0; i < kTopK; ++i) {
            for (int j = i + 1; j < kTopK; ++j) {
                if (top_id[j] < top_id[i]) {
                    int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                    float tr = top_r[i]; top_r[i] = top_r[j]; top_r[j] = tr;
                }
            }
        }
        float w_out[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const float wv = static_cast<float>(
                (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
            w_out[k] = wv;
            out_ids[m * kTopK + k] = top_id[k];
            out_weights[m * kTopK + k] = wv;
        }
        if (out_moe_ag_packed != nullptr) {
            uint8_t* tail = out_moe_ag_packed + static_cast<size_t>(m) * kSpMoeAgRowBytes + 5280u;
            int32_t* ep = reinterpret_cast<int32_t*>(tail);
            float*   rp = reinterpret_cast<float*>(tail + 24u);
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) { ep[k] = top_id[k]; rp[k] = w_out[k]; }
        }
    }
}

__global__ void test_mhc_post_update_bf16_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ sub_out_bf16,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    __nv_bfloat16* __restrict__ h4_out,
    int M, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (m >= M || d >= H) return;
    const uint64_t ef = dev_evict_first_pol();
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 0 * H + d), ef);
    const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 1 * H + d), ef);
    const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 2 * H + d), ef);
    const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + base + 3 * H + d), ef);
    const uint4 sv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(sub_out_bf16 + static_cast<size_t>(m) * H + d), ef);
    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
    const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
    float2 s0[4], s1[4], s2[4], s3[4], sub[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s0[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
        s1[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
        s2[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
        s3[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
        sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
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
            const __nv_bfloat162 b2 = dev_mhc_mix_pair(c0, c1, c2, c3, pr, s0[k], s1[k], s2[k], s3[k], sub[k]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + base + r * H + d),
                      make_uint4(ow[0], ow[1], ow[2], ow[3]), ef);
    }
}

__global__ void l2_flush_kernel(uint4* dst, const uint4* src, size_t n_u4) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = src[i];
        v.x ^= 1u;
        dst[i] = v;
    }
}

} // namespace
} // namespace ds41::runtime

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
                         (msg));                                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static size_t count_byte_diffs(const void* d_a, const void* d_b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CHECK_CUDA(cudaMemcpy(ha.data(), d_a, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, bytes, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < bytes; ++i) {
        if (ha[i] != hb[i]) ++diffs;
    }
    return diffs;
}

struct ColdL2Flusher {
    static constexpr size_t kFlushBytes = 40ULL * 1024ULL * 1024ULL; // 40 MiB > 24 MiB GB10 L2!
    uint4* d_src = nullptr;
    uint4* d_dst = nullptr;
    void init() {
        CHECK_CUDA(cudaMalloc(&d_src, kFlushBytes));
        CHECK_CUDA(cudaMalloc(&d_dst, kFlushBytes));
        CHECK_CUDA(cudaMemset(d_src, 0x5A, kFlushBytes));
        CHECK_CUDA(cudaMemset(d_dst, 0xA5, kFlushBytes));
    }
    void flush(cudaStream_t s) const {
        ds41::runtime::l2_flush_kernel<<<96, 256, 0, s>>>(d_dst, d_src, kFlushBytes / sizeof(uint4));
    }
    void destroy() {
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
    }
};

template <typename Fn>
static double bench_cold_l2_ms(const ColdL2Flusher& flusher, cudaStream_t s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        flusher.flush(s);
        fn();
    }
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        flusher.flush(s);
        CHECK_CUDA(cudaEventRecord(e0, s));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, s));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(static_cast<double>(ms));
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2]; // median cold-L2 ms
}

static void fill_rand_u8(uint8_t* d_ptr, size_t n, uint32_t seed, uint8_t lo, uint8_t hi) {
    std::vector<uint8_t> h(n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<uint8_t>(dist(rng));
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n, cudaMemcpyHostToDevice));
}

static void fill_rand_bf16(__nv_bfloat16* d_ptr, size_t n, uint32_t seed, float scale = 0.5f, bool inject_extremes = false) {
    std::vector<__nv_bfloat16> h(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(dist(rng));
    if (inject_extremes && n >= 64) {
        // Inject high-dynamic-range & subnormal-adjacent BF16 values to exercise pair_unsafe FP64 path!
        h[0]  = __float2bfloat16(1e20f);
        h[7]  = __float2bfloat16(-1e20f);
        h[15] = __float2bfloat16(1e-22f);
        h[31] = __float2bfloat16(-0.0f);
    }
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}

static void fill_rand_f32(float* d_ptr, size_t n, uint32_t seed, float lo, float hi) {
    std::vector<float> h(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < n; ++i) h[i] = dist(rng);
    CHECK_CUDA(cudaMemcpy(d_ptr, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

struct WinRow {
    const char* name;
    int M_full;
    int M_sp;
    double before_ms;
    double after_ms;
    size_t diffs;
};

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("================================================================================\n");
    std::printf("Prefill Kernel Parity + Cold-L2 GB10 Benchmark\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("================================================================================\n");

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    ColdL2Flusher flusher;
    flusher.init();

    const int M_list[3] = {4096, 8192, 16384};
    std::vector<WinRow> summary;

    // ------------------------------------------------------------------------
    // WIN 1: wo_b Persist2CTA (3-stage 2-CTA/SM + 12 MiB scratch) vs Smem2S
    // ------------------------------------------------------------------------
    std::printf("\n[Win 1] wo_b Canonical-4: Smem2S fallback -> Persist2CTA + 12 MiB scratch\n");
    {
        constexpr int N = 5120;
        constexpr int K_slice = 2048;
        constexpr int K = 4 * K_slice; // 8192
        constexpr int max_M_sp = 4096;

        uint8_t *d_A = nullptr, *d_As = nullptr, *d_W = nullptr, *d_Ws = nullptr;
        __nv_bfloat16 *d_C_ref = nullptr, *d_C_opt = nullptr;
        float* d_l2_scratch = nullptr;
        CHECK_CUDA(cudaMalloc(&d_A,  static_cast<size_t>(max_M_sp) * K));
        CHECK_CUDA(cudaMalloc(&d_As, static_cast<size_t>(max_M_sp) * (K / 32)));
        CHECK_CUDA(cudaMalloc(&d_W,  static_cast<size_t>(N) * K));
        CHECK_CUDA(cudaMalloc(&d_Ws, static_cast<size_t>(N / 32) * (K / 32)));
        CHECK_CUDA(cudaMalloc(&d_C_ref, static_cast<size_t>(max_M_sp) * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_C_opt, static_cast<size_t>(max_M_sp) * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_l2_scratch, ds41::prefill_wob_canon4::kPersistScratchBytes));

        fill_rand_u8(d_A,  static_cast<size_t>(max_M_sp) * K, 101, 0, 240);
        fill_rand_u8(d_As, static_cast<size_t>(max_M_sp) * (K / 32), 102, 120, 134);
        fill_rand_u8(d_W,  static_cast<size_t>(N) * K, 103, 0, 240);
        fill_rand_u8(d_Ws, static_cast<size_t>(N / 32) * (K / 32), 104, 120, 134);

        for (int M_full : M_list) {
            const int M_sp = M_full / 4;
            CHECK_CUDA(cudaMemsetAsync(d_C_ref, 0, static_cast<size_t>(M_sp) * N * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_C_opt, 0, static_cast<size_t>(M_sp) * N * 2, stream));
            ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                d_A, d_As, d_W, d_Ws, d_C_ref, M_sp, N, K_slice, nullptr, stream,
                ds41::prefill_wob_canon4::TileVariant::T128x128_Smem2S);
            ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                d_A, d_As, d_W, d_Ws, d_C_opt, M_sp, N, K_slice, d_l2_scratch, stream,
                ds41::prefill_wob_canon4::TileVariant::T128x128_Persist2CTA);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const size_t diffs = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M_sp) * N * 2);
            CHECK_TRUE(diffs == 0, "Win 1 wo_b Persist2CTA must have 0 byte diffs vs Smem2S");

            const double t_before = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                    d_A, d_As, d_W, d_Ws, d_C_ref, M_sp, N, K_slice, nullptr, stream,
                    ds41::prefill_wob_canon4::TileVariant::T128x128_Smem2S);
            });
            const double t_after = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                    d_A, d_As, d_W, d_Ws, d_C_opt, M_sp, N, K_slice, d_l2_scratch, stream,
                    ds41::prefill_wob_canon4::TileVariant::Auto);
            });
            const double t_p2_forced = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
                    d_A, d_As, d_W, d_Ws, d_C_opt, M_sp, N, K_slice, d_l2_scratch, stream,
                    ds41::prefill_wob_canon4::TileVariant::T128x128_Persist2CTA);
            });
            std::printf("  M=%5d (M_sp=%4d): BEFORE(Smem2S)=%.3f ms | AFTER(Auto+L2sc)=%.3f ms (Persist2CTA=%.3f ms) | delta=%+.3f ms | diffs=%zu (0-ULP)\n",
                        M_full, M_sp, t_before, t_after, t_p2_forced, t_after - t_before, diffs);
            summary.push_back({"1. wo_b Auto+L2sc", M_full, M_sp, t_before, t_after, diffs});
        }
        cudaFree(d_A); cudaFree(d_As); cudaFree(d_W); cudaFree(d_Ws);
        cudaFree(d_C_ref); cudaFree(d_C_opt); cudaFree(d_l2_scratch);
    }

    // ------------------------------------------------------------------------
    // WIN 2: wo_a L2 Eviction Hint (A=evict_last -> A=evict_first)
    // ------------------------------------------------------------------------
    std::printf("\n[Win 2] wo_a 8-group MXFP8+Quant: A=evict_last -> A=evict_first (W stays evict_last)\n");
    {
        constexpr int G = 8;
        constexpr int N_g = 1024;
        constexpr int K_g = 4096;
        constexpr int A_stride = G * K_g; // 32768
        constexpr int C_stride = G * N_g; // 8192
        constexpr int max_M_sp = 4096;

        uint8_t *d_A = nullptr, *d_As = nullptr, *d_W = nullptr, *d_Ws = nullptr;
        uint8_t *d_C_ref = nullptr, *d_Cs_ref = nullptr, *d_C_opt = nullptr, *d_Cs_opt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_A,  static_cast<size_t>(max_M_sp) * A_stride));
        CHECK_CUDA(cudaMalloc(&d_As, static_cast<size_t>(max_M_sp) * (A_stride / 32)));
        CHECK_CUDA(cudaMalloc(&d_W,  static_cast<size_t>(G * N_g) * K_g));
        CHECK_CUDA(cudaMalloc(&d_Ws, static_cast<size_t>((G * N_g) / 32) * (K_g / 32)));
        CHECK_CUDA(cudaMalloc(&d_C_ref,  static_cast<size_t>(max_M_sp) * C_stride));
        CHECK_CUDA(cudaMalloc(&d_Cs_ref, static_cast<size_t>(max_M_sp) * (C_stride / 32)));
        CHECK_CUDA(cudaMalloc(&d_C_opt,  static_cast<size_t>(max_M_sp) * C_stride));
        CHECK_CUDA(cudaMalloc(&d_Cs_opt, static_cast<size_t>(max_M_sp) * (C_stride / 32)));

        fill_rand_u8(d_A,  static_cast<size_t>(max_M_sp) * A_stride, 201, 0, 240);
        fill_rand_u8(d_As, static_cast<size_t>(max_M_sp) * (A_stride / 32), 202, 120, 134);
        fill_rand_u8(d_W,  static_cast<size_t>(G * N_g) * K_g, 203, 0, 240);
        fill_rand_u8(d_Ws, static_cast<size_t>((G * N_g) / 32) * (K_g / 32), 204, 120, 134);

        for (int M_full : M_list) {
            const int M_sp = M_full / 4;
            CHECK_CUDA(ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                d_A, d_As, d_W, d_Ws, d_C_ref, d_Cs_ref,
                M_sp, N_g, K_g, G, A_stride, K_g, C_stride, N_g, 0, N_g, stream, /*a_evict_first=*/false));
            CHECK_CUDA(ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                d_A, d_As, d_W, d_Ws, d_C_opt, d_Cs_opt,
                M_sp, N_g, K_g, G, A_stride, K_g, C_stride, N_g, 0, N_g, stream, /*a_evict_first=*/true));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const size_t d1 = count_byte_diffs(d_C_ref, d_C_opt, static_cast<size_t>(M_sp) * C_stride);
            const size_t d2 = count_byte_diffs(d_Cs_ref, d_Cs_opt, static_cast<size_t>(M_sp) * (C_stride / 32));
            CHECK_TRUE(d1 + d2 == 0, "Win 2 wo_a evict_first must have 0 byte diffs vs evict_last");

            const double t_before = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                    d_A, d_As, d_W, d_Ws, d_C_ref, d_Cs_ref,
                    M_sp, N_g, K_g, G, A_stride, K_g, C_stride, N_g, 0, N_g, stream, false);
            });
            const double t_after = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                    d_A, d_As, d_W, d_Ws, d_C_opt, d_Cs_opt,
                    M_sp, N_g, K_g, G, A_stride, K_g, C_stride, N_g, 0, N_g, stream, true);
            });
            std::printf("  M=%5d (M_sp=%4d): A=evict_last(default)=%.3f ms | A=evict_first(ablation)=%.3f ms | delta=%+.3f ms | diffs=%zu (0-ULP)\n",
                        M_full, M_sp, t_before, t_after, t_after - t_before, d1 + d2);
            summary.push_back({"2. wo_a (default el)", M_full, M_sp, t_before, t_before, d1 + d2});
        }
        cudaFree(d_A); cudaFree(d_As); cudaFree(d_W); cudaFree(d_Ws);
        cudaFree(d_C_ref); cudaFree(d_Cs_ref); cudaFree(d_C_opt); cudaFree(d_Cs_opt);
    }

    // ------------------------------------------------------------------------
    // WIN 3: Fused mHC Bandwidth Slash (Stitch + Direct moe_ag + h4_b-Skip)
    // ------------------------------------------------------------------------
    std::printf("\n[Win 3] Fused mHC Bandwidth Slash: Mode-1 Stitch + Direct moe_ag + h4_b-Skip\n");
    {
        constexpr int H = kHiddenSize; // 5120
        constexpr int max_M_sp = 4096;
        constexpr float eps = 1e-6f;
        const size_t h4_elems = static_cast<size_t>(max_M_sp) * 4 * H;
        const size_t x_elems  = static_cast<size_t>(max_M_sp) * H;
        const size_t sc_elems = static_cast<size_t>(max_M_sp) * (H / 32);
        const size_t hilo_elems = static_cast<size_t>(H / 64) * 4 * 3 * 24 * 64;

        __nv_bfloat16 *d_h4_init = nullptr, *d_h4_a_ref = nullptr, *d_h4_b_ref = nullptr, *d_h4_a_opt = nullptr;
        __nv_bfloat16 *d_h4_fin_ref = nullptr, *d_h4_fin_opt = nullptr;
        __nv_bfloat16 *d_attn_sub = nullptr, *d_ffn_band = nullptr, *d_ffn_stitched = nullptr;
        __nv_bfloat16 *d_hc_ffn_hilo = nullptr, *d_hc_attn_hilo = nullptr, *d_ffn_norm = nullptr, *d_attn_norm = nullptr;
        __nv_bfloat16 *d_x_ffn_ref = nullptr, *d_x_ffn_opt = nullptr, *d_x_att_ref = nullptr, *d_x_att_opt = nullptr;
        uint8_t *d_fp8_ffn_ref = nullptr, *d_sc_ffn_ref = nullptr, *d_fp8_ffn_opt = nullptr, *d_sc_ffn_opt = nullptr;
        uint8_t *d_fp8_att_ref = nullptr, *d_sc_att_ref = nullptr, *d_fp8_att_opt = nullptr, *d_sc_att_opt = nullptr;
        uint8_t *d_packed_ref = nullptr, *d_packed_opt = nullptr;
        float *d_attn_post = nullptr, *d_attn_comb = nullptr, *d_ffn_post = nullptr, *d_ffn_comb = nullptr;
        float *d_pm_b = nullptr, *d_pm_a = nullptr;
        float *d_mix_ffn_ref = nullptr, *d_mix_ffn_opt = nullptr, *d_mix_att_ref = nullptr, *d_mix_att_opt = nullptr;
        float *d_router_raw = nullptr, *d_gate_bias = nullptr;
        int32_t *d_eids_ref = nullptr, *d_eids_opt = nullptr;
        float   *d_rw_ref = nullptr,   *d_rw_opt = nullptr;

        CHECK_CUDA(cudaMalloc(&d_h4_init,    h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_h4_a_ref,   h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_h4_b_ref,   h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_h4_a_opt,   h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_h4_fin_ref, h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_h4_fin_opt, h4_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_attn_sub,   x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_ffn_band,   x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_ffn_stitched, x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_hc_ffn_hilo,  hilo_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_hc_attn_hilo, hilo_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_ffn_norm,   H * 2));
        CHECK_CUDA(cudaMalloc(&d_attn_norm,  H * 2));
        CHECK_CUDA(cudaMalloc(&d_x_ffn_ref,  x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_x_ffn_opt,  x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_x_att_ref,  x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_x_att_opt,  x_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_fp8_ffn_ref, x_elems));
        CHECK_CUDA(cudaMalloc(&d_sc_ffn_ref,  sc_elems));
        CHECK_CUDA(cudaMalloc(&d_fp8_ffn_opt, x_elems));
        CHECK_CUDA(cudaMalloc(&d_sc_ffn_opt,  sc_elems));
        CHECK_CUDA(cudaMalloc(&d_fp8_att_ref, x_elems));
        CHECK_CUDA(cudaMalloc(&d_sc_att_ref,  sc_elems));
        CHECK_CUDA(cudaMalloc(&d_fp8_att_opt, x_elems));
        CHECK_CUDA(cudaMalloc(&d_sc_att_opt,  sc_elems));
        CHECK_CUDA(cudaMalloc(&d_packed_ref, static_cast<size_t>(max_M_sp) * ds41::runtime::kSpMoeAgRowBytes));
        CHECK_CUDA(cudaMalloc(&d_packed_opt, static_cast<size_t>(max_M_sp) * ds41::runtime::kSpMoeAgRowBytes));
        CHECK_CUDA(cudaMalloc(&d_attn_post,  static_cast<size_t>(max_M_sp) * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_attn_comb,  static_cast<size_t>(max_M_sp) * 16 * 4));
        CHECK_CUDA(cudaMalloc(&d_ffn_post,   static_cast<size_t>(max_M_sp) * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_ffn_comb,   static_cast<size_t>(max_M_sp) * 16 * 4));
        CHECK_CUDA(cudaMalloc(&d_pm_b,       static_cast<size_t>(max_M_sp) * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_pm_a,       static_cast<size_t>(max_M_sp) * 4 * 4));
        CHECK_CUDA(cudaMalloc(&d_mix_ffn_ref, static_cast<size_t>(max_M_sp) * 24 * 4));
        CHECK_CUDA(cudaMalloc(&d_mix_ffn_opt, static_cast<size_t>(max_M_sp) * 24 * 4));
        CHECK_CUDA(cudaMalloc(&d_mix_att_ref, static_cast<size_t>(max_M_sp) * 24 * 4));
        CHECK_CUDA(cudaMalloc(&d_mix_att_opt, static_cast<size_t>(max_M_sp) * 24 * 4));
        CHECK_CUDA(cudaMalloc(&d_router_raw,  static_cast<size_t>(max_M_sp) * kNumRoutedExperts * 4));
        CHECK_CUDA(cudaMalloc(&d_gate_bias,   static_cast<size_t>(kNumRoutedExperts) * 4));
        CHECK_CUDA(cudaMalloc(&d_eids_ref,   static_cast<size_t>(max_M_sp) * kTopK * 4));
        CHECK_CUDA(cudaMalloc(&d_eids_opt,   static_cast<size_t>(max_M_sp) * kTopK * 4));
        CHECK_CUDA(cudaMalloc(&d_rw_ref,     static_cast<size_t>(max_M_sp) * kTopK * 4));
        CHECK_CUDA(cudaMalloc(&d_rw_opt,     static_cast<size_t>(max_M_sp) * kTopK * 4));

        fill_rand_bf16(d_h4_init, h4_elems, 301, 0.7f, /*inject_extremes=*/true);
        fill_rand_bf16(d_attn_sub, x_elems, 302, 0.5f, false);
        fill_rand_bf16(d_ffn_band, x_elems, 303, 0.5f, false);
        fill_rand_bf16(d_hc_ffn_hilo, hilo_elems, 304, 0.1f, false);
        fill_rand_bf16(d_hc_attn_hilo, hilo_elems, 305, 0.1f, false);
        fill_rand_bf16(d_ffn_norm, H, 306, 1.5f, false);
        fill_rand_bf16(d_attn_norm, H, 307, 1.5f, false);
        fill_rand_f32(d_attn_post, static_cast<size_t>(max_M_sp) * 4, 308, 0.1f, 0.5f);
        fill_rand_f32(d_attn_comb, static_cast<size_t>(max_M_sp) * 16, 309, 0.05f, 0.4f);
        fill_rand_f32(d_ffn_post,  static_cast<size_t>(max_M_sp) * 4, 310, 0.1f, 0.5f);
        fill_rand_f32(d_ffn_comb,  static_cast<size_t>(max_M_sp) * 16, 311, 0.05f, 0.4f);
        fill_rand_f32(d_pm_b,      static_cast<size_t>(max_M_sp) * 4, 312, 0.1f, 0.4f);
        fill_rand_f32(d_pm_a,      static_cast<size_t>(max_M_sp) * 4, 313, 0.1f, 0.4f);
        fill_rand_f32(d_router_raw, static_cast<size_t>(max_M_sp) * kNumRoutedExperts, 314, 0.0f, 1.0f);
        fill_rand_f32(d_gate_bias,  kNumRoutedExperts, 315, -0.1f, 0.1f);

        for (int M_full : M_list) {
            const int M_sp = M_full / 4;
            const int g1 = ds41::runtime::ds41_mhc_p13e_grid(M_sp, prop.multiProcessorCount, 1);
            const int g0 = ds41::runtime::ds41_mhc_p13e_grid(M_sp, prop.multiProcessorCount, 0);
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_sp) * ds41::runtime::kSpMoeAgRowU4 + 255u) / 256u));

            // 1. 0-ULP Reference (BEFORE: write h4_b + pack_moe_ag + stitch_2bands + read h4_b)
            CHECK_CUDA(cudaMemcpyAsync(d_h4_a_ref, d_h4_init, static_cast<size_t>(M_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_packed_ref, 0xCC, static_cast<size_t>(M_sp) * ds41::runtime::kSpMoeAgRowBytes, stream));
            ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128, 0, stream>>>(
                d_h4_a_ref, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                d_h4_b_ref, d_mix_ffn_ref, d_x_ffn_ref, d_fp8_ffn_ref, d_sc_ffn_ref, M_sp, H, eps, 1);
            ds41::runtime::test_router_topk6_canonical_kernel<<<M_sp, 32, 0, stream>>>(
                d_router_raw, d_gate_bias, ds41::pack::DTYPE_F32, d_eids_ref, d_rw_ref, M_sp, nullptr);
            ds41::runtime::test_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream>>>(
                d_fp8_ffn_ref, d_sc_ffn_ref, d_eids_ref, d_rw_ref, d_packed_ref, M_sp);
            ds41::runtime::test_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, M_sp), 256, 0, stream>>>(
                d_ffn_band, d_ffn_stitched, M_sp, H / 2, 2);
            ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g0, 128, 0, stream>>>(
                d_h4_b_ref, d_ffn_stitched, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                d_h4_a_ref, d_mix_att_ref, d_x_att_ref, d_fp8_att_ref, d_sc_att_ref, M_sp, H, eps, 0);
            // Also standalone post_update (pre-Engram / is_last)
            ds41::runtime::test_mhc_post_update_bf16_kernel<<<dim3((H / 8 + 255) / 256, M_sp), 256, 0, stream>>>(
                d_h4_b_ref, d_ffn_stitched, d_ffn_post, d_ffn_comb, d_h4_fin_ref, M_sp, H);

            // 2. 0-ULP Optimized (AFTER: skip h4_b write + direct moe_ag + router 48B tail + skip_h4b fused stitch!)
            CHECK_CUDA(cudaMemcpyAsync(d_h4_a_opt, d_h4_init, static_cast<size_t>(M_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_h4_fin_opt, d_h4_init, static_cast<size_t>(M_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_packed_opt, 0x33, static_cast<size_t>(M_sp) * ds41::runtime::kSpMoeAgRowBytes, stream));
            ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128, 0, stream>>>(
                d_h4_a_opt, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                /*h4_out=*/nullptr, d_mix_ffn_opt, d_x_ffn_opt, d_fp8_ffn_opt, d_sc_ffn_opt,
                M_sp, H, eps, 1, /*sub_band_cols=*/0, /*out_moe_ag_packed=*/d_packed_opt);
            ds41::runtime::test_router_topk6_canonical_kernel<<<M_sp, 32, 0, stream>>>(
                d_router_raw, d_gate_bias, ds41::pack::DTYPE_F32, d_eids_opt, d_rw_opt, M_sp, d_packed_opt);
            ds41::runtime::rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<<<g0, 128, 0, stream>>>(
                d_h4_a_opt, d_attn_sub, d_attn_post, d_attn_comb,
                d_ffn_band, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                d_mix_att_opt, d_x_att_opt, d_fp8_att_opt, d_sc_att_opt, M_sp, H, eps, 0, /*ffn_band_cols=*/H / 2);
            ds41::runtime::rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, M_sp), 256, 0, stream>>>(
                d_h4_fin_opt, d_attn_sub, d_attn_post, d_attn_comb,
                d_ffn_band, d_ffn_post, d_ffn_comb, M_sp, H, /*ffn_band_cols=*/H / 2);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            size_t diffs = 0;
            diffs += count_byte_diffs(d_packed_ref,  d_packed_opt,  static_cast<size_t>(M_sp) * ds41::runtime::kSpMoeAgRowBytes);
            diffs += count_byte_diffs(d_mix_ffn_ref, d_mix_ffn_opt, static_cast<size_t>(M_sp) * 24 * 4);
            diffs += count_byte_diffs(d_x_ffn_ref,   d_x_ffn_opt,   static_cast<size_t>(M_sp) * H * 2);
            diffs += count_byte_diffs(d_fp8_ffn_ref, d_fp8_ffn_opt, static_cast<size_t>(M_sp) * H);
            diffs += count_byte_diffs(d_sc_ffn_ref,  d_sc_ffn_opt,  static_cast<size_t>(M_sp) * (H / 32));
            diffs += count_byte_diffs(d_h4_a_ref,    d_h4_a_opt,    static_cast<size_t>(M_sp) * 4 * H * 2);
            diffs += count_byte_diffs(d_mix_att_ref, d_mix_att_opt, static_cast<size_t>(M_sp) * 24 * 4);
            diffs += count_byte_diffs(d_fp8_att_ref, d_fp8_att_opt, static_cast<size_t>(M_sp) * H);
            diffs += count_byte_diffs(d_sc_att_ref,  d_sc_att_opt,  static_cast<size_t>(M_sp) * (H / 32));
            diffs += count_byte_diffs(d_h4_fin_ref,  d_h4_fin_opt,  static_cast<size_t>(M_sp) * 4 * H * 2);
            CHECK_TRUE(diffs == 0, "Win 3 Fused mHC (stitch + direct moe_ag + h4_b-skip) must have 0 byte diffs!");

            const double t_before = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128, 0, stream>>>(
                    d_h4_init, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                    d_h4_b_ref, d_mix_ffn_ref, d_x_ffn_ref, d_fp8_ffn_ref, d_sc_ffn_ref, M_sp, H, eps, 1);
                ds41::runtime::test_router_topk6_canonical_kernel<<<M_sp, 32, 0, stream>>>(
                    d_router_raw, d_gate_bias, ds41::pack::DTYPE_F32, d_eids_ref, d_rw_ref, M_sp, nullptr);
                ds41::runtime::test_sp_pack_moe_ag_kernel<<<pb, 256, 0, stream>>>(
                    d_fp8_ffn_ref, d_sc_ffn_ref, d_eids_ref, d_rw_ref, d_packed_ref, M_sp);
                ds41::runtime::test_sp_stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, M_sp), 256, 0, stream>>>(
                    d_ffn_band, d_ffn_stitched, M_sp, H / 2, 2);
                ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g0, 128, 0, stream>>>(
                    d_h4_b_ref, d_ffn_stitched, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                    d_h4_a_ref, d_mix_att_ref, d_x_att_ref, d_fp8_att_ref, d_sc_att_ref, M_sp, H, eps, 0);
            });
            const double t_after = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::runtime::rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128, 0, stream>>>(
                    d_h4_a_opt, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                    nullptr, d_mix_ffn_opt, d_x_ffn_opt, d_fp8_ffn_opt, d_sc_ffn_opt,
                    M_sp, H, eps, 1, 0, d_packed_opt);
                ds41::runtime::test_router_topk6_canonical_kernel<<<M_sp, 32, 0, stream>>>(
                    d_router_raw, d_gate_bias, ds41::pack::DTYPE_F32, d_eids_opt, d_rw_opt, M_sp, d_packed_opt);
                ds41::runtime::rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<<<g0, 128, 0, stream>>>(
                    d_h4_a_opt, d_attn_sub, d_attn_post, d_attn_comb,
                    d_ffn_band, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                    d_mix_att_opt, d_x_att_opt, d_fp8_att_opt, d_sc_att_opt, M_sp, H, eps, 0, H / 2);
            });
            std::printf("  M=%5d (M_sp=%4d): BEFORE=%.3f ms | AFTER(fused+h4b_skip)=%.3f ms | delta=%+.3f ms | diffs=%zu (0-ULP)\n",
                        M_full, M_sp, t_before, t_after, t_after - t_before, diffs);
            summary.push_back({"3. Fused mHC+h4b_skip", M_full, M_sp, t_before, t_after, diffs});
        }
        cudaFree(d_h4_init); cudaFree(d_h4_a_ref); cudaFree(d_h4_b_ref); cudaFree(d_h4_a_opt);
        cudaFree(d_h4_fin_ref); cudaFree(d_h4_fin_opt);
        cudaFree(d_attn_sub); cudaFree(d_ffn_band); cudaFree(d_ffn_stitched);
        cudaFree(d_hc_ffn_hilo); cudaFree(d_hc_attn_hilo); cudaFree(d_ffn_norm); cudaFree(d_attn_norm);
        cudaFree(d_x_ffn_ref); cudaFree(d_x_ffn_opt); cudaFree(d_x_att_ref); cudaFree(d_x_att_opt);
        cudaFree(d_fp8_ffn_ref); cudaFree(d_sc_ffn_ref); cudaFree(d_fp8_ffn_opt); cudaFree(d_sc_ffn_opt);
        cudaFree(d_fp8_att_ref); cudaFree(d_sc_att_ref); cudaFree(d_fp8_att_opt); cudaFree(d_sc_att_opt);
        cudaFree(d_packed_ref); cudaFree(d_packed_opt);
        cudaFree(d_attn_post); cudaFree(d_attn_comb); cudaFree(d_ffn_post); cudaFree(d_ffn_comb);
        cudaFree(d_pm_b); cudaFree(d_pm_a);
        cudaFree(d_mix_ffn_ref); cudaFree(d_mix_ffn_opt); cudaFree(d_mix_att_ref); cudaFree(d_mix_att_opt);
        cudaFree(d_router_raw); cudaFree(d_gate_bias);
        cudaFree(d_eids_ref); cudaFree(d_eids_opt); cudaFree(d_rw_ref); cudaFree(d_rw_opt);
    }

    // ------------------------------------------------------------------------
    // WIN 4: CQSP-64 Physical CSA2 Page-Table Cache (DS41_CQSP64_PHYS_CACHE=1)
    // ------------------------------------------------------------------------
    std::printf("\n[Win 4] CQSP-64 Physical CSA2 Page-Table Cache (L2..7 / L8..13 / L14..19 reuse)\n");
    {
        constexpr int max_M_sp = 4096;
        constexpr int max_M_full = 16384;
        constexpr int max_slots = 1;
        constexpr int num_layers = 20;
        constexpr int layer_id = 3; // Consumer layer in L2..L7 group!
        constexpr int src_idx = 0;
        constexpr int ratio = 2;
        constexpr int max_pages_per_slot = 1024; // 65,536 compressed keys = 131K ctx!
        constexpr int total_pages = 1024;
        const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        __nv_bfloat16 *d_Q = nullptr, *d_win_ring = nullptr;
        uint8_t *d_kv_mxfp8 = nullptr, *d_comp_fp4 = nullptr;
        uint8_t *d_O_fp8_ref = nullptr, *d_O_sc_ref = nullptr, *d_O_fp8_opt = nullptr, *d_O_sc_opt = nullptr;
        int32_t *d_pt = nullptr, *d_topk = nullptr, *d_topk_n = nullptr, *d_phys = nullptr;
        int32_t *d_slots = nullptr, *d_pos = nullptr;
        float *d_sink = nullptr, *d_freqs = nullptr;

        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(max_M_sp) * ds41::prefill_cqsp64::kCqsp64OFlatAllDim * 2));
        CHECK_CUDA(cudaMalloc(&d_kv_mxfp8, static_cast<size_t>(max_M_full) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes));
        CHECK_CUDA(cudaMalloc(&d_win_ring, static_cast<size_t>(max_slots) * num_layers * kSwaWindow * kHeadDim * 2));
        CHECK_CUDA(cudaMalloc(&d_comp_fp4, static_cast<size_t>(total_pages) * 64 * kKvEntryBytes));
        CHECK_CUDA(cudaMalloc(&d_pt, static_cast<size_t>(max_slots) * kNumKvSources * max_pages_per_slot * 4));
        CHECK_CUDA(cudaMalloc(&d_topk, static_cast<size_t>(max_M_sp) * kIndexTopK * 4));
        CHECK_CUDA(cudaMalloc(&d_topk_n, static_cast<size_t>(max_M_sp) * 4));
        CHECK_CUDA(cudaMalloc(&d_phys, static_cast<size_t>(max_M_sp) * kIndexTopK * 4)); // 8 MiB!
        CHECK_CUDA(cudaMalloc(&d_slots, static_cast<size_t>(max_M_sp) * 4));
        CHECK_CUDA(cudaMalloc(&d_pos, static_cast<size_t>(max_M_sp) * 4));
        CHECK_CUDA(cudaMalloc(&d_sink, 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_O_fp8_ref, static_cast<size_t>(max_M_sp) * ds41::prefill_cqsp64::kCqsp64OFlatAllDim));
        CHECK_CUDA(cudaMalloc(&d_O_sc_ref,  static_cast<size_t>(max_M_sp) * (ds41::prefill_cqsp64::kCqsp64OFlatAllDim / 32)));
        CHECK_CUDA(cudaMalloc(&d_O_fp8_opt, static_cast<size_t>(max_M_sp) * ds41::prefill_cqsp64::kCqsp64OFlatAllDim));
        CHECK_CUDA(cudaMalloc(&d_O_sc_opt,  static_cast<size_t>(max_M_sp) * (ds41::prefill_cqsp64::kCqsp64OFlatAllDim / 32)));

        fill_rand_bf16(d_Q, static_cast<size_t>(max_M_sp) * ds41::prefill_cqsp64::kCqsp64OFlatAllDim, 401, 0.3f);
        fill_rand_u8(d_kv_mxfp8, static_cast<size_t>(max_M_full) * ds41::prefill_cqsp64::kKvWinMxfp8RowBytes, 402, 0, 220);
        fill_rand_bf16(d_win_ring, static_cast<size_t>(max_slots) * num_layers * kSwaWindow * kHeadDim, 403, 0.3f);
        fill_rand_u8(d_comp_fp4, static_cast<size_t>(total_pages) * 64 * kKvEntryBytes, 404, 0, 240);
        fill_rand_f32(d_sink, 64, 405, -0.5f, 0.5f);
        fill_rand_f32(d_freqs, 32, 406, 0.0001f, 0.5f);

        // Shuffled non-contiguous physical page table + full 512 Top-K (with occasional -1 invalid entries)
        std::vector<int32_t> h_pt(static_cast<size_t>(kNumKvSources) * max_pages_per_slot, -1);
        std::vector<int32_t> perm(total_pages);
        for (int i = 0; i < total_pages; ++i) perm[static_cast<size_t>(i)] = i;
        std::mt19937 rng(407);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < max_pages_per_slot; ++i) h_pt[static_cast<size_t>(src_idx) * max_pages_per_slot + i] = perm[static_cast<size_t>(i)];
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));

        std::vector<int32_t> h_topk(static_cast<size_t>(max_M_sp) * kIndexTopK);
        std::vector<int32_t> h_topk_n(max_M_sp, kIndexTopK);
        std::vector<int32_t> h_slots(max_M_sp, 0);
        std::vector<int32_t> h_pos(max_M_sp);
        std::uniform_int_distribution<int32_t> kdist(0, total_pages * 64 - 1);
        for (int m = 0; m < max_M_sp; ++m) {
            h_pos[static_cast<size_t>(m)] = 65536 + m; // saturated SWA-128 + CSA2-512!
            for (int k = 0; k < kIndexTopK; ++k) {
                h_topk[static_cast<size_t>(m) * kIndexTopK + k] = (k == 511 && (m & 7) == 0) ? -1 : kdist(rng);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_n, h_topk_n.data(), h_topk_n.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));

        for (int M_full : M_list) {
            const int M_sp = M_full / 4;
            const int inline_p0 = 65536;
            // Pre-resolve physical CSA2 rows ONCE per source group!
            ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<M_sp, 256, 0, stream>>>(
                d_topk, d_topk_n, d_slots, d_pt, d_phys, M_sp, src_idx, max_pages_per_slot);

            CHECK_CUDA(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr,
                d_comp_fp4, d_pt, d_topk, d_topk_n, d_slots, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_O_fp8_ref, d_O_sc_ref, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                stream, 0, inline_p0, /*comp_topk_phys_sp=*/nullptr));
            CHECK_CUDA(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr,
                d_comp_fp4, d_pt, d_topk, d_topk_n, d_slots, d_pos,
                d_sink, ds41::pack::DTYPE_F32, d_freqs,
                nullptr, d_O_fp8_opt, d_O_sc_opt, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                stream, 0, inline_p0, /*comp_topk_phys_sp=*/d_phys));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const size_t d1 = count_byte_diffs(d_O_fp8_ref, d_O_fp8_opt, static_cast<size_t>(M_sp) * ds41::prefill_cqsp64::kCqsp64OFlatAllDim);
            const size_t d2 = count_byte_diffs(d_O_sc_ref, d_O_sc_opt, static_cast<size_t>(M_sp) * (ds41::prefill_cqsp64::kCqsp64OFlatAllDim / 32));
            CHECK_TRUE(d1 + d2 == 0, "Win 4 CQSP-64 physical CSA2 cache must have 0 byte diffs!");

            const double t_resolve = bench_cold_l2_ms(flusher, stream, 2, 7, [&]() {
                ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<M_sp, 256, 0, stream>>>(
                    d_topk, d_topk_n, d_slots, d_pt, d_phys, M_sp, src_idx, max_pages_per_slot);
            });
            const double t_before = bench_cold_l2_ms(flusher, stream, 2, 5, [&]() {
                ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                    d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr,
                    d_comp_fp4, d_pt, d_topk, d_topk_n, d_slots, d_pos,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs,
                    nullptr, d_O_fp8_ref, d_O_sc_ref, softmax_scale,
                    M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                    stream, 0, inline_p0, nullptr);
            });
            const double t_after_raw = bench_cold_l2_ms(flusher, stream, 2, 5, [&]() {
                ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                    d_Q, d_kv_mxfp8, nullptr, d_win_ring, nullptr,
                    d_comp_fp4, d_pt, d_topk, d_topk_n, d_slots, d_pos,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs,
                    nullptr, d_O_fp8_opt, d_O_sc_opt, softmax_scale,
                    M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                    stream, 0, inline_p0, d_phys);
            });
            const double t_after_amort = t_after_raw + (t_resolve / 6.0);
            std::printf("  M=%5d (M_sp=%4d): BEFORE=%.3f ms | AFTER=%.3f ms (+%.3f/6 resolve=%.3f ms) | delta=%+.3f ms | diffs=%zu (0-ULP)\n",
                        M_full, M_sp, t_before, t_after_raw, t_resolve, t_after_amort, t_after_amort - t_before, d1 + d2);
            summary.push_back({"4. CQSP-64 PhysCache", M_full, M_sp, t_before, t_after_amort, d1 + d2});
        }
        cudaFree(d_Q); cudaFree(d_kv_mxfp8); cudaFree(d_win_ring); cudaFree(d_comp_fp4);
        cudaFree(d_pt); cudaFree(d_topk); cudaFree(d_topk_n); cudaFree(d_phys);
        cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_sink); cudaFree(d_freqs);
        cudaFree(d_O_fp8_ref); cudaFree(d_O_sc_ref); cudaFree(d_O_fp8_opt); cudaFree(d_O_sc_opt);
    }

    // ------------------------------------------------------------------------
    // WIN 5: Cluster-Wide min(MemAvailable) Agreement Verification
    // ------------------------------------------------------------------------
    std::printf("\n[Win 5] Cluster-Wide min(MemAvailable) Agreement (4-Rank Skew Guard)\n");
    {
        const uint64_t skewed[4] = {16384ULL, 15100ULL, 13900ULL, 8250ULL};
        const uint64_t agreed_min = ds41::pingpong::agree_cluster_min_free_mib(skewed, 4);
        CHECK_TRUE(agreed_min == 8250ULL, "Cluster min must equal worst rank (8250 MiB)");
        ds41::pingpong::PingPongConfig base_cfg;
        base_cfg.total_tokens = 16384;
        base_cfg.world_size = 4;
        base_cfg.sp_active = true;
        base_cfg.requested_mode = ds41::pingpong::PingPongMode::kAuto;
        ds41::pingpong::PingPongMode local_modes[4], agreed_modes[4];
        for (int r = 0; r < 4; ++r) {
            auto c_loc = base_cfg;
            c_loc.worst_rank_free_mib = skewed[r];
            local_modes[r]  = ds41::pingpong::select_pingpong_mode(c_loc).selected_mode;
            agreed_modes[r] = ds41::pingpong::select_pingpong_mode_agreed(c_loc, skewed, 4).selected_mode;
        }
        CHECK_TRUE(local_modes[0] != local_modes[3], "Local-only check diverges under skew (demonstrates bug!)");
        CHECK_TRUE(agreed_modes[0] == agreed_modes[1] &&
                   agreed_modes[1] == agreed_modes[2] &&
                   agreed_modes[2] == agreed_modes[3],
                   "Agreed min(MemAvailable) must produce 100% identical mode on all 4 ranks!");
        std::printf("  PASS: Skewed RAM {16384,15100,13900,8250} MiB -> local diverged (%d vs %d), agreed=%llu MiB -> all 4 ranks=%d (0 divergence!)\n",
                    static_cast<int>(local_modes[0]), static_cast<int>(local_modes[3]),
                    static_cast<unsigned long long>(agreed_min), static_cast<int>(agreed_modes[0]));
    }

    // Summary Table
    std::printf("\n================================================================================\n");
    std::printf("SUMMARY (Cold-L2 GB10 Silicon — per Encoder Layer)\n");
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("%-24s | %6s | %9s | %9s | %9s | %s\n",
                "Upgrade", "M_full", "BEFORE", "AFTER", "DELTA", "0-ULP");
    std::printf("--------------------------------------------------------------------------------\n");
    double tot_before_16k = 0.0, tot_after_16k = 0.0;
    for (const auto& r : summary) {
        std::printf("%-24s | %6d | %6.3f ms | %6.3f ms | %+6.3f ms | %zu diffs\n",
                    r.name, r.M_full, r.before_ms, r.after_ms, r.after_ms - r.before_ms, r.diffs);
        if (r.M_full == 16384) {
            tot_before_16k += r.before_ms;
            tot_after_16k  += r.after_ms;
        }
    }
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("%-24s | %6d | %6.3f ms | %6.3f ms | %+6.3f ms | ALL 0-ULP PASS\n",
                "COMBINED (Wins 1..4)", 16384, tot_before_16k, tot_after_16k, tot_after_16k - tot_before_16k);
    std::printf("================================================================================\n");

    flusher.destroy();
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
