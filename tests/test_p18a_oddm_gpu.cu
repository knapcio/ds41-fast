// ============================================================================
// tests/test_p18a_oddm_gpu.cu — Pass 18A GB10 (sm_121a) 0-ULP Bit-Exact GPU
//   Verification for:
//     1. Odd-M Mode 1 Split-AB Direct-MR W2 Slot-5 TX + Rank-3 Tail Zeroing +
//        Stitch-Free Split-AB Reduce vs Legacy Staged P13E + Zero-Pad + Stitch
//        across M = 4097, 4098, 4099 (all 4 ranks), 8225, 16213!
//     2. Odd-M `use_skip_h4b` (`rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel`
//        & `rt_mhc_post_update_skip_h4b_kernel`) for BOTH Direct-MR contiguous FFN
//        AND Mode-1 5-band fallback (`ffn_band_row_stride = Mb_sp_stride` with
//        poisoned tail rows) vs non-skip reference across M = 4097, 4098, 4099,
//        8225, 16213 on Rank 2 and Rank 3!
//
// Compile on GB10 (spark-01):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        tests/test_p18a_oddm_gpu.cu -o build/test_p18a_oddm_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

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
#include <utility>
#include <vector>

using namespace ds41;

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

namespace ds41::runtime {
inline constexpr int kKvPageTokens = 64;
namespace {

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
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
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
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
    (void)pol; *ptr = v;
#endif
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol; *ptr = v;
#endif
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol; *ptr = v;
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
    (void)pol; return *ptr;
#endif
}
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol; *ptr = v;
#endif
}
[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol; return __ldg(ptr);
#endif
}
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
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
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_w2_direct_mr.cuh"

__global__ void fill_fp8_kernel(uint8_t* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}

__global__ void fill_u8_kernel(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}

__global__ void fill_f32_pattern_kernel(float* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = static_cast<float>(sv) * 1e-6f;
    }
}

__global__ void fill_bf16_pattern_kernel(__nv_bfloat16* ptr, size_t n, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = __float2bfloat16_rn(static_cast<float>(sv) * 2e-7f);
    }
}

__global__ void count_u32_diffs_kernel(
    const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, size_t n, unsigned long long* diffs
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long loc = 0ull;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(diffs, loc);
}

__global__ void count_u16_diffs_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, size_t n, unsigned long long* diffs
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long loc = 0ull;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(diffs, loc);
}

__global__ void count_u8_diffs_kernel(
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, size_t n, unsigned long long* diffs
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long loc = 0ull;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(diffs, loc);
}

__global__ void stitch_nbands_bf16_kernel(
    const __nv_bfloat16* __restrict__ bands_in,
    __nv_bfloat16* __restrict__ out,
    int M_rows, int band_cols, int num_bands
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int H = band_cols * num_bands;
    const int d = d8 * 8;
    if (m >= M_rows || d >= H) return;
    const int b = d / band_cols;
    const int lb = d - b * band_cols;
    const size_t src_off = (static_cast<size_t>(b) * static_cast<size_t>(M_rows) + static_cast<size_t>(m)) *
                           static_cast<size_t>(band_cols) + static_cast<size_t>(lb);
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H + d) =
        *reinterpret_cast<const uint4*>(bands_in + src_off);
}

__global__ void ref_mhc_post_update_bf16_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ sub_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    __nv_bfloat16* __restrict__ h4_out,
    int M, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (m >= M || d >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const uint4 v0 = *reinterpret_cast<const uint4*>(h4_in + base + 0 * H + d);
    const uint4 v1 = *reinterpret_cast<const uint4*>(h4_in + base + 1 * H + d);
    const uint4 v2 = *reinterpret_cast<const uint4*>(h4_in + base + 2 * H + d);
    const uint4 v3 = *reinterpret_cast<const uint4*>(h4_in + base + 3 * H + d);
    const uint4 sv = *reinterpret_cast<const uint4*>(sub_in + static_cast<size_t>(m) * H + d);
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
        *reinterpret_cast<uint4*>(h4_out + base + r * H + d) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

struct OddmW2Harness {
    static constexpr int H        = 5120;
    static constexpr int I_rank   = 576;
    static constexpr int I_shared = 2048;
    static constexpr int E        = 64;
    static constexpr int TOPK     = 6;
    static constexpr int MAX_M    = 16384;
    static constexpr int MAX_MPAD = 16388;

    uint8_t*  d_w2_pool   = nullptr;
    uint8_t*  d_s2_pool   = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    uint8_t*  d_sh_w2     = nullptr;
    uint8_t*  d_sh_s2     = nullptr;
    uint8_t*  d_sh_act    = nullptr;
    uint8_t*  d_sh_asc    = nullptr;
    float*    d_sh_out    = nullptr;

    uint8_t*  d_moe_act   = nullptr;
    uint8_t*  d_moe_sc    = nullptr;
    int32_t*  d_exp_offs  = nullptr;
    int32_t*  d_act_exp   = nullptr;
    int32_t*  d_exp_rows  = nullptr;
    uint8_t*  d_pair_slot = nullptr;
    int32_t*  d_tile_ei   = nullptr;
    int32_t*  d_tile_moff = nullptr;
    int32_t*  d_num_tiles = nullptr;
    uint32_t* d_ticket    = nullptr;
    uint32_t* d_work_ctr  = nullptr;
    float*    d_out_band  = nullptr;

    float*    d_ref_out   = nullptr;
    float*    d_cand_loc  = nullptr;
    __nv_bfloat16* d_ref_bf16_bands = nullptr;
    __nv_bfloat16* d_ref_bf16_a     = nullptr;
    __nv_bfloat16* d_cand_bf16_a    = nullptr;
    __nv_bfloat16* d_cand_bf16_b    = nullptr;

    ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
    ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
    ds41::comm::GpuRingDevState*      d_ds   = nullptr;
    uint8_t* d_tx_slab[3]    = {nullptr, nullptr, nullptr};
    uint8_t* d_rx_slab[3][3] = {{nullptr, nullptr, nullptr},
                                {nullptr, nullptr, nullptr},
                                {nullptr, nullptr, nullptr}};
    unsigned long long* d_diffs = nullptr;

    void init() {
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        const size_t w2_one = static_cast<size_t>(H) * (I_rank / 2);
        const size_t s2_one = static_cast<size_t>(H) * (I_rank / 32);
        CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2_one));
        CHECK_CUDA(cudaMalloc(&d_s2_pool, static_cast<size_t>(E) * s2_one));
        fill_u8_kernel<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2_one, 11u, 0xFFu, 0u);
        fill_u8_kernel<<<256, 256>>>(d_s2_pool, static_cast<size_t>(E) * s2_one, 22u, 0x07u, 122u);

        std::vector<const uint8_t*> h_wp(E), h_sp(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_w2_pool + static_cast<size_t>(e) * w2_one;
            h_sp[e] = d_s2_pool + static_cast<size_t>(e) * s2_one;
        }
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(const uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(const uint8_t*)));
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_wp.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_sp.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_sh_w2,  static_cast<size_t>(H) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_s2,  static_cast<size_t>(H) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_act, static_cast<size_t>(MAX_M) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_asc, static_cast<size_t>(MAX_M) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        fill_fp8_kernel<<<256, 256>>>(d_sh_w2,  static_cast<size_t>(H) * I_shared, 33u);
        fill_u8_kernel<<<256, 256>>>(d_sh_s2,   static_cast<size_t>(H) * (I_shared / 32), 44u, 0x07u, 122u);
        fill_fp8_kernel<<<256, 256>>>(d_sh_act, static_cast<size_t>(MAX_M) * I_shared, 55u);
        fill_u8_kernel<<<256, 256>>>(d_sh_asc,  static_cast<size_t>(MAX_M) * (I_shared / 32), 66u, 0x07u, 122u);

        const size_t max_pairs = static_cast<size_t>(MAX_M) * TOPK;
        CHECK_CUDA(cudaMalloc(&d_moe_act,   max_pairs * I_rank));
        CHECK_CUDA(cudaMalloc(&d_moe_sc,    max_pairs * (I_rank / 32)));
        fill_fp8_kernel<<<256, 256>>>(d_moe_act, max_pairs * I_rank, 77u);
        fill_u8_kernel<<<256, 256>>>(d_moe_sc,   max_pairs * (I_rank / 32), 88u, 0x07u, 122u);

        CHECK_CUDA(cudaMalloc(&d_exp_offs,  (E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_act_exp,   E * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_exp_rows,  max_pairs * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, max_pairs * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_ei,   4096 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_moff, 4096 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ticket,    static_cast<size_t>(MAX_M) * 20u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ticket, 0,  static_cast<size_t>(MAX_M) * 20u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_work_ctr,  64u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_out_band,  static_cast<size_t>(MAX_M) * 1024u * sizeof(float)));

        CHECK_CUDA(cudaMalloc(&d_ref_out,  static_cast<size_t>(MAX_MPAD) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cand_loc, static_cast<size_t>((MAX_MPAD / 4)) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_bands, static_cast<size_t>((MAX_MPAD / 4)) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_a,     static_cast<size_t>((MAX_MPAD / 4)) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_a,    static_cast<size_t>((MAX_MPAD / 4)) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_b,    static_cast<size_t>((MAX_MPAD / 4)) * H * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaHostAlloc(&h_ctrl, sizeof(*h_ctrl), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(*d_ds)));

        constexpr size_t kQCap = 12u * 1024u * 1024u;
        for (int s = 0; s < 3; ++s) {
            CHECK_CUDA(cudaMalloc(&d_tx_slab[s], 3u * kQCap));
            for (int k = 0; k < 3; ++k) {
                CHECK_CUDA(cudaMalloc(&d_rx_slab[s][k], kQCap));
                fill_f32_pattern_kernel<<<256, 256>>>(
                    reinterpret_cast<float*>(d_rx_slab[s][k]), kQCap / sizeof(float), 1000u + s * 17u + k * 31u);
            }
        }
        CHECK_CUDA(cudaMalloc(&d_diffs, sizeof(unsigned long long)));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void destroy() {
        cudaFree(d_w2_pool); cudaFree(d_s2_pool); cudaFree(d_w2_ptrs); cudaFree(d_s2_ptrs);
        cudaFree(d_sh_w2); cudaFree(d_sh_s2); cudaFree(d_sh_act); cudaFree(d_sh_asc); cudaFree(d_sh_out);
        cudaFree(d_moe_act); cudaFree(d_moe_sc); cudaFree(d_exp_offs); cudaFree(d_act_exp);
        cudaFree(d_exp_rows); cudaFree(d_pair_slot); cudaFree(d_tile_ei); cudaFree(d_tile_moff);
        cudaFree(d_num_tiles); cudaFree(d_ticket); cudaFree(d_work_ctr); cudaFree(d_out_band);
        cudaFree(d_ref_out); cudaFree(d_cand_loc); cudaFree(d_ref_bf16_bands);
        cudaFree(d_ref_bf16_a); cudaFree(d_cand_bf16_a); cudaFree(d_cand_bf16_b);
        for (int s = 0; s < 3; ++s) {
            cudaFree(d_tx_slab[s]);
            for (int k = 0; k < 3; ++k) cudaFree(d_rx_slab[s][k]);
        }
        cudaFree(d_ds); cudaFreeHost(h_ctrl); cudaFree(d_diffs);
    }

    void setup_ring_state(int self_rank) {
        std::memset(h_ctrl, 0, sizeof(*h_ctrl));
        h_ctrl->self_rank = static_cast<uint32_t>(self_rank);
        h_ctrl->world_size = 4u;
        h_ctrl->initial_seq = 0ull;
        h_ctrl->gpu_seq_counter = 0ull;
        for (int s = 0; s < 3; ++s) {
            h_ctrl->slots[s].dev_tx_buf = d_tx_slab[s];
            for (int k = 0; k < 3; ++k) h_ctrl->slots[s].dev_rx_buf[k] = d_rx_slab[s][k];
        }
        ds41::comm::GpuRingDevState h_ds{};
        h_ds.self_rank         = static_cast<uint32_t>(self_rank);
        h_ds.direct_mr_enabled = 1u;
        h_ds.rsbal_enabled     = 1u;
        h_ds.rsbal_min_bytes   = ds41::comm::kGpuDirectRingRsbalMinBytes;
        h_ds.rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
        for (int s = 0; s < 3; ++s) {
            h_ctrl->slots[s].tx_capacity_bytes = ds41::comm::kRingSlotTxBytes;
            h_ctrl->slots[s].rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
            h_ctrl->slots[s].send_done_seq     = 0ull;
            h_ds.tx_buf[s] = d_tx_slab[s];
            for (int k = 0; k < 3; ++k) h_ds.rx_buf[s][k] = d_rx_slab[s][k];
        }
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    }

    void build_csr(int M, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<std::vector<std::pair<int32_t, uint8_t>>> buckets(E);
        std::vector<int> picked(TOPK);
        for (int tok = 0; tok < M; ++tok) {
            int cnt = 0;
            while (cnt < TOPK) {
                const int e = static_cast<int>(rng() % E);
                bool dup = false;
                for (int j = 0; j < cnt; ++j) if (picked[j] == e) { dup = true; break; }
                if (!dup) picked[cnt++] = e;
            }
            std::sort(picked.begin(), picked.end());
            for (int sl = 0; sl < TOPK; ++sl) {
                buckets[picked[sl]].push_back({tok, static_cast<uint8_t>(sl)});
            }
        }
        std::vector<int32_t> h_offs(E + 1, 0), h_act(E), h_rows, h_tei, h_tmoff;
        std::vector<uint8_t> h_slots;
        h_rows.reserve(static_cast<size_t>(M) * TOPK);
        h_slots.reserve(static_cast<size_t>(M) * TOPK);
        for (int e = 0; e < E; ++e) {
            h_act[e] = e;
            h_offs[e] = static_cast<int32_t>(h_rows.size());
            const int cnt = static_cast<int>(buckets[e].size());
            for (auto& pr : buckets[e]) {
                h_rows.push_back(pr.first);
                h_slots.push_back(pr.second);
            }
            for (int mo = 0; mo < cnt; mo += 128) {
                h_tei.push_back(e);
                h_tmoff.push_back(mo);
            }
        }
        h_offs[E] = static_cast<int32_t>(h_rows.size());
        const int n_tiles = static_cast<int>(h_tei.size());
        CHECK_CUDA(cudaMemcpy(d_exp_offs, h_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_exp,  h_act.data(),  E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_exp_rows, h_rows.data(), h_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, h_slots.data(), h_slots.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_ei, h_tei.data(), h_tei.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_moff, h_tmoff.data(), h_tmoff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_tiles, &n_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void run_shared_w2(float* dst, int M, int N, int w_row_off, int c_stride, bool c_evict_last) {
        dim3 grid((N + 127) / 128, (M + 63) / 64, 1);
        rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<grid, 256>>>(
            d_sh_act, d_sh_asc, d_sh_w2, d_sh_s2, dst,
            M, N, I_shared, w_row_off, 0, I_shared,
            I_shared, 0, c_stride, 0, 0, nullptr, nullptr, c_evict_last);
    }

    unsigned long long count_f32_diffs(const float* a, const float* b, size_t n) {
        CHECK_CUDA(cudaMemset(d_diffs, 0, sizeof(unsigned long long)));
        count_u32_diffs_kernel<<<128, 256>>>(
            reinterpret_cast<const uint32_t*>(a), reinterpret_cast<const uint32_t*>(b), n, d_diffs);
        unsigned long long out = 0ull;
        CHECK_CUDA(cudaMemcpy(&out, d_diffs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        return out;
    }

    unsigned long long count_bf16_diffs(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
        CHECK_CUDA(cudaMemset(d_diffs, 0, sizeof(unsigned long long)));
        count_u16_diffs_kernel<<<128, 256>>>(
            reinterpret_cast<const uint16_t*>(a), reinterpret_cast<const uint16_t*>(b), n, d_diffs);
        unsigned long long out = 0ull;
        CHECK_CUDA(cudaMemcpy(&out, d_diffs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        return out;
    }

    void verify_oddm_mode1(int M, int self_rank) {
        const auto split = ds41::pingpong::compute_microbatch_split(M, /*sp_active=*/true, 256);
        CHECK_TRUE(split.valid, "split valid");
        const int Ma = split.a_tokens;
        const int Mb = split.b_tokens;
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(M, H, 12u * 1024u * 1024u, Ma, Mb);
        CHECK_TRUE(plan.valid, "Pass 18A odd-M Split-AB plan MUST be valid!");

        build_csr(M, 300u + static_cast<uint32_t>(M) + static_cast<uint32_t>(self_rank));
        setup_ring_state(self_rank);

        const int M_pad = plan.q_rows * 4; // == Ma + Mb_pad
        CHECK_CUDA(cudaMemset(d_ref_out,  0, static_cast<size_t>(M_pad) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_cand_loc, 0xA5, static_cast<size_t>(plan.q_rows) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ref_bf16_a,  0, static_cast<size_t>(plan.q_rows) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cand_bf16_a, 0x55, static_cast<size_t>(plan.split_ma_sp) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cand_bf16_b, 0x55, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(__nv_bfloat16)));

        // Reference: legacy full d_shared_out_ + P13E into [num_bands, M_pad, band_cols] (tail Mb..Mb_pad zeroed!)
        run_shared_w2(d_sh_out, M, H, 0, H, false);
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32u * sizeof(uint32_t)));
        for (int bd = 0; bd < plan.num_bands; ++bd) {
            float* d_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M_pad) * plan.band_cols;
            rt_prefill_moe_w2_p13e_kernel<128, true><<<48, 512, 65536>>>(
                d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_s2_ptrs, nullptr,
                d_sh_out, d_out_band, d_ticket,
                d_band, d_work_ctr + bd,
                H, bd * plan.tiles_per_band, plan.tiles_per_band,
                plan.band_cols, bd * plan.band_cols, /*shared_in_band=*/false);
            CHECK_CUDA(cudaGetLastError());
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Candidate: Pass 18A Odd-M Split-AB Direct-MR Slot-5 TX + Rank-3 Tail Zeroing + Stitch-Free Reduce!
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32u * sizeof(uint32_t)));
        int ctr_idx = 0;
        unsigned long long tot_loc_diffs = 0ull, tot_tx_diffs = 0ull;
        const size_t qa = static_cast<size_t>(plan.split_ma_sp) * plan.band_cols;
        const size_t qb = static_cast<size_t>(plan.split_mb_sp) * plan.band_cols;

        for (int bd = 0; bd < plan.num_bands; ++bd) {
            const uint32_t sidx = static_cast<uint32_t>(bd % 3);
            // Poison BOTH TX and local_q band before reserve_tx to prove zeroing covers every padding bit!
            CHECK_CUDA(cudaMemset(d_tx_slab[sidx], 0x5A, 3u * plan.q_bytes));
            float* d_loc_bd = d_cand_loc + static_cast<size_t>(bd) * plan.q_elems;
            CHECK_CUDA(cudaMemset(d_loc_bd, 0xA5, plan.q_bytes));

            h_ctrl->slots[sidx].send_done_seq = static_cast<uint64_t>(bd);
            ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                d_ctrl, d_ds, static_cast<uint32_t>(bd),
                static_cast<uint64_t>(plan.q_elems),
                static_cast<uint64_t>(plan.pad_zero_start_elem),
                static_cast<uint64_t>(plan.pad_zero_count),
                d_loc_bd, 20000000u, plan.pad_rank_mask);

            const int nt_begin = bd * plan.tiles_per_band;
            const int nt_end   = nt_begin + plan.tiles_per_band;
            for (int nt0 = nt_begin; nt0 < nt_end; nt0 += plan.sub_nt) {
                const int cur_nt = std::min(plan.sub_nt, nt_end - nt0);
                run_shared_w2(d_out_band, M, cur_nt * 256, nt0 * 256, cur_nt * 256, true);
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<46, 512, 65536>>>(
                    d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                    d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                    d_w2_ptrs, d_s2_ptrs, nullptr,
                    nullptr, d_out_band, d_ticket, d_loc_bd, d_work_ctr + (ctr_idx++),
                    H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, true, cur_nt,
                    d_ds, static_cast<uint32_t>(bd), plan.q_rows,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                CHECK_CUDA(cudaGetLastError());
            }

            float* d_ref_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M_pad) * plan.band_cols;
            const float* d_ref_a = d_ref_band;
            const float* d_ref_b = d_ref_band + static_cast<size_t>(Ma) * plan.band_cols;

            tot_loc_diffs += count_f32_diffs(d_loc_bd,      d_ref_a + static_cast<size_t>(self_rank) * qa, qa);
            tot_loc_diffs += count_f32_diffs(d_loc_bd + qa, d_ref_b + static_cast<size_t>(self_rank) * qb, qb);

            const float* tx_f = reinterpret_cast<const float*>(d_tx_slab[sidx]);
            for (int k = 0; k < 3; ++k) {
                const int peer = ds41::comm::ring_peer_rank(self_rank, k);
                const float* tx_k = tx_f + static_cast<size_t>(k) * plan.q_elems;
                tot_tx_diffs += count_f32_diffs(tx_k,      d_ref_a + static_cast<size_t>(peer) * qa, qa);
                tot_tx_diffs += count_f32_diffs(tx_k + qa, d_ref_b + static_cast<size_t>(peer) * qb, qb);
            }

            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                static_cast<uint64_t>(plan.q_elems), static_cast<uint32_t>(sizeof(float)), 0u, d_ds);

            ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                d_ctrl, d_loc_bd, d_cand_bf16_a, d_cand_bf16_b,
                static_cast<uint64_t>(plan.q_elems),
                H, plan.band_cols, bd * plan.band_cols, plan.split_ma_sp, 0ull, d_ds);

            // Reference staged reduce on ref local A+B -> ref bands
            float* d_tmp_loc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_tmp_loc, plan.q_bytes));
            CHECK_CUDA(cudaMemcpy(d_tmp_loc,      d_ref_a + static_cast<size_t>(self_rank) * qa, qa * sizeof(float), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_tmp_loc + qa, d_ref_b + static_cast<size_t>(self_rank) * qb, qb * sizeof(float), cudaMemcpyDeviceToDevice));
            ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                d_ctrl, d_tmp_loc,
                d_ref_bf16_bands + static_cast<size_t>(bd) * plan.q_elems, nullptr,
                static_cast<uint64_t>(plan.q_elems), 0, 0, 0, 0, 0ull, d_ds);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaFree(d_tmp_loc));
        }

        stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, plan.q_rows), 256>>>(
            d_ref_bf16_bands, d_ref_bf16_a, plan.q_rows, plan.band_cols, plan.num_bands);
        CHECK_CUDA(cudaDeviceSynchronize());

        unsigned long long bf16_diffs = 0ull;
        bf16_diffs += count_bf16_diffs(d_cand_bf16_a, d_ref_bf16_a, static_cast<size_t>(plan.split_ma_sp) * H);
        bf16_diffs += count_bf16_diffs(d_cand_bf16_b, d_ref_bf16_a + static_cast<size_t>(plan.split_ma_sp) * H,
                                       static_cast<size_t>(plan.split_mb_sp) * H);

        std::printf("  [PASS-W2] M=%5d (Ma=%4d Mb=%4d pad=%d) rank=%d | bands=%2dx%4d | loc_diff=%llu tx_diff=%llu bf16_diff=%llu (0-ULP)\n",
                    M, Ma, Mb, plan.pad_zero_rows, self_rank, plan.num_bands, plan.band_cols,
                    tot_loc_diffs, tot_tx_diffs, bf16_diffs);
        CHECK_TRUE(tot_loc_diffs == 0ull, "Local quarter FP32 must be 0-ULP bit-exact!");
        CHECK_TRUE(tot_tx_diffs == 0ull,  "All 3 remote TX MR quarters must be 0-ULP bit-exact!");
        CHECK_TRUE(bf16_diffs == 0ull,    "Stitch-free Split-AB BF16 output must be 0-ULP bit-exact!");
    }
};

static void verify_oddm_skip_h4b() {
    constexpr int H = 5120;
    constexpr int MAX_M_STRIDE = 2048;
    constexpr float eps = 1e-6f;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    __nv_bfloat16 *d_h4_init = nullptr, *d_h4_ref = nullptr, *d_h4_b_ref = nullptr, *d_h4_opt = nullptr;
    __nv_bfloat16 *d_h4_fin_ref = nullptr, *d_h4_fin_opt = nullptr;
    __nv_bfloat16 *d_attn_sub = nullptr, *d_ffn_contig = nullptr, *d_ffn_banded = nullptr, *d_ffn_stitched = nullptr;
    __nv_bfloat16 *d_hc_ffn_hilo = nullptr, *d_hc_attn_hilo = nullptr, *d_ffn_norm = nullptr, *d_attn_norm = nullptr;
    __nv_bfloat16 *d_x_ref = nullptr, *d_x_opt = nullptr;
    float *d_attn_post = nullptr, *d_attn_comb = nullptr, *d_ffn_post = nullptr, *d_ffn_comb = nullptr;
    float *d_pm_a = nullptr, *d_pm_b = nullptr, *d_mix_ref = nullptr, *d_mix_opt = nullptr;
    uint8_t *d_fp8_ref = nullptr, *d_sc_ref = nullptr, *d_fp8_opt = nullptr, *d_sc_opt = nullptr;
    unsigned long long* d_diffs = nullptr;

    CHECK_CUDA(cudaMalloc(&d_h4_init,      static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_ref,       static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_b_ref,     static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_opt,       static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_fin_ref,   static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_fin_opt,   static_cast<size_t>(MAX_M_STRIDE) * 4 * H * 2));
    CHECK_CUDA(cudaMalloc(&d_attn_sub,     static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_ffn_contig,   static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_ffn_banded,   static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_ffn_stitched, static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_hc_ffn_hilo,  static_cast<size_t>(H) * 4 * 24 * 3 * 2));
    CHECK_CUDA(cudaMalloc(&d_hc_attn_hilo, static_cast<size_t>(H) * 4 * 24 * 3 * 2));
    CHECK_CUDA(cudaMalloc(&d_ffn_norm,     static_cast<size_t>(H) * 2));
    CHECK_CUDA(cudaMalloc(&d_attn_norm,    static_cast<size_t>(H) * 2));
    CHECK_CUDA(cudaMalloc(&d_x_ref,        static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_x_opt,        static_cast<size_t>(MAX_M_STRIDE) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_attn_post,    static_cast<size_t>(MAX_M_STRIDE) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_attn_comb,    static_cast<size_t>(MAX_M_STRIDE) * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_ffn_post,     static_cast<size_t>(MAX_M_STRIDE) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_ffn_comb,     static_cast<size_t>(MAX_M_STRIDE) * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_pm_a,         static_cast<size_t>(MAX_M_STRIDE) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_pm_b,         static_cast<size_t>(MAX_M_STRIDE) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_mix_ref,      static_cast<size_t>(MAX_M_STRIDE) * 24 * 4));
    CHECK_CUDA(cudaMalloc(&d_mix_opt,      static_cast<size_t>(MAX_M_STRIDE) * 24 * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_ref,      static_cast<size_t>(MAX_M_STRIDE) * H));
    CHECK_CUDA(cudaMalloc(&d_sc_ref,       static_cast<size_t>(MAX_M_STRIDE) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_fp8_opt,      static_cast<size_t>(MAX_M_STRIDE) * H));
    CHECK_CUDA(cudaMalloc(&d_sc_opt,       static_cast<size_t>(MAX_M_STRIDE) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_diffs,        sizeof(unsigned long long)));

    fill_bf16_pattern_kernel<<<256, 256>>>(d_h4_init,      static_cast<size_t>(MAX_M_STRIDE) * 4 * H, 101u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_attn_sub,     static_cast<size_t>(MAX_M_STRIDE) * H, 102u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_ffn_contig,   static_cast<size_t>(MAX_M_STRIDE) * H, 103u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_hc_ffn_hilo,  static_cast<size_t>(H) * 4 * 24 * 3, 104u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_hc_attn_hilo, static_cast<size_t>(H) * 4 * 24 * 3, 105u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_ffn_norm,     H, 106u);
    fill_bf16_pattern_kernel<<<256, 256>>>(d_attn_norm,    H, 107u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_attn_post,     static_cast<size_t>(MAX_M_STRIDE) * 4, 108u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_attn_comb,     static_cast<size_t>(MAX_M_STRIDE) * 16, 109u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_ffn_post,      static_cast<size_t>(MAX_M_STRIDE) * 4, 110u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_ffn_comb,      static_cast<size_t>(MAX_M_STRIDE) * 16, 111u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_pm_a,          static_cast<size_t>(MAX_M_STRIDE) * 4, 112u);
    fill_f32_pattern_kernel<<<256, 256>>>(d_pm_b,          static_cast<size_t>(MAX_M_STRIDE) * 4, 113u);
    CHECK_CUDA(cudaDeviceSynchronize());

    auto count_bytes = [&](const void* a, const void* b, size_t nbytes) -> unsigned long long {
        CHECK_CUDA(cudaMemset(d_diffs, 0, sizeof(unsigned long long)));
        count_u8_diffs_kernel<<<128, 256>>>(
            static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), nbytes, d_diffs);
        unsigned long long out = 0ull;
        CHECK_CUDA(cudaMemcpy(&out, d_diffs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        return out;
    };

    for (int M : {4097, 4098, 4099, 8225, 16213}) {
        const auto split = ds41::pingpong::compute_microbatch_split(M, true, 256);
        const int Mb = split.b_tokens;
        const int Mb_stride = (Mb + 3) / 4;
        for (int rank : {2, 3}) {
            const int m_sp = std::max(0, std::min(Mb_stride, Mb - rank * Mb_stride));
            const int g1 = ds41_mhc_p13e_grid(m_sp, prop.multiProcessorCount, 1);
            const int g0 = ds41_mhc_p13e_grid(m_sp, prop.multiProcessorCount, 0);

            // Prepare 5-band layout [5, Mb_stride, 1024] with poisoned tail rows [m_sp .. Mb_stride)
            CHECK_CUDA(cudaMemset(d_ffn_banded, 0x7F, static_cast<size_t>(Mb_stride) * H * 2));
            fill_bf16_pattern_kernel<<<256, 256>>>(d_ffn_banded, static_cast<size_t>(Mb_stride) * H, 500u + M + rank);
            // Stitch 5 bands with Mb_stride into d_ffn_stitched (reference unbanded)
            stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, Mb_stride), 256>>>(
                d_ffn_banded, d_ffn_stitched, Mb_stride, H / 5, 5);

            for (int banded : {0, 1}) {
                const __nv_bfloat16* ffn_ref_src = banded ? d_ffn_stitched : d_ffn_contig;
                const __nv_bfloat16* ffn_opt_src = banded ? d_ffn_banded   : d_ffn_contig;
                const int bcols = banded ? (H / 5) : 0;

                // Reference (non-skip: materialize h4_b, then FFN post+next-attn)
                CHECK_CUDA(cudaMemcpy(d_h4_ref, d_h4_init, static_cast<size_t>(m_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice));
                rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128>>>(
                    d_h4_ref, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                    d_h4_b_ref, d_mix_ref, d_x_ref, d_fp8_ref, d_sc_ref, m_sp, H, eps, 1);
                rt_mhc_post_update_next_fused_p13e_kernel<true><<<g0, 128>>>(
                    d_h4_b_ref, ffn_ref_src, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                    d_h4_ref, d_mix_ref, d_x_ref, d_fp8_ref, d_sc_ref, m_sp, H, eps, 0);
                ref_mhc_post_update_bf16_kernel<<<dim3((H / 8 + 255) / 256, m_sp), 256>>>(
                    d_h4_b_ref, ffn_ref_src, d_ffn_post, d_ffn_comb, d_h4_fin_ref, m_sp, H);

                // Candidate (skip_h4b: h4_out=nullptr, then skip_h4b fused & standalone with ffn_band_row_stride=Mb_stride!)
                CHECK_CUDA(cudaMemcpy(d_h4_opt,     d_h4_init, static_cast<size_t>(m_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_h4_fin_opt, d_h4_init, static_cast<size_t>(m_sp) * 4 * H * 2, cudaMemcpyDeviceToDevice));
                rt_mhc_post_update_next_fused_p13e_kernel<true><<<g1, 128>>>(
                    d_h4_opt, d_attn_sub, d_attn_post, d_attn_comb, d_pm_b, d_hc_ffn_hilo, d_ffn_norm,
                    nullptr, d_mix_opt, d_x_opt, d_fp8_opt, d_sc_opt, m_sp, H, eps, 1);
                rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<<<g0, 128>>>(
                    d_h4_opt, d_attn_sub, d_attn_post, d_attn_comb,
                    ffn_opt_src, d_ffn_post, d_ffn_comb, d_pm_a, d_hc_attn_hilo, d_attn_norm,
                    d_mix_opt, d_x_opt, d_fp8_opt, d_sc_opt, m_sp, H, eps, 0, bcols, Mb_stride);
                rt_mhc_post_update_skip_h4b_kernel<<<dim3((H / 8 + 255) / 256, m_sp), 256>>>(
                    d_h4_fin_opt, d_attn_sub, d_attn_post, d_attn_comb,
                    ffn_opt_src, d_ffn_post, d_ffn_comb, m_sp, H, bcols, Mb_stride);
                CHECK_CUDA(cudaDeviceSynchronize());

                unsigned long long diffs = 0ull;
                diffs += count_bytes(d_h4_ref,     d_h4_opt,     static_cast<size_t>(m_sp) * 4 * H * 2);
                diffs += count_bytes(d_mix_ref,    d_mix_opt,    static_cast<size_t>(m_sp) * 24 * 4);
                diffs += count_bytes(d_fp8_ref,    d_fp8_opt,    static_cast<size_t>(m_sp) * H);
                diffs += count_bytes(d_sc_ref,     d_sc_opt,     static_cast<size_t>(m_sp) * (H / 32));
                diffs += count_bytes(d_h4_fin_ref, d_h4_fin_opt, static_cast<size_t>(m_sp) * 4 * H * 2);
                std::printf("  [PASS-SKIP_H4B] M=%5d Mb=%4d rank=%d m_sp=%4d/%4d banded=%d | diffs=%llu (0-ULP)\n",
                            M, Mb, rank, m_sp, Mb_stride, banded, diffs);
                CHECK_TRUE(diffs == 0ull, "Odd-M skip_h4b must have 0 byte diffs!");
            }
        }
    }

    cudaFree(d_h4_init); cudaFree(d_h4_ref); cudaFree(d_h4_b_ref); cudaFree(d_h4_opt);
    cudaFree(d_h4_fin_ref); cudaFree(d_h4_fin_opt); cudaFree(d_attn_sub);
    cudaFree(d_ffn_contig); cudaFree(d_ffn_banded); cudaFree(d_ffn_stitched);
    cudaFree(d_hc_ffn_hilo); cudaFree(d_hc_attn_hilo); cudaFree(d_ffn_norm); cudaFree(d_attn_norm);
    cudaFree(d_x_ref); cudaFree(d_x_opt); cudaFree(d_attn_post); cudaFree(d_attn_comb);
    cudaFree(d_ffn_post); cudaFree(d_ffn_comb); cudaFree(d_pm_a); cudaFree(d_pm_b);
    cudaFree(d_mix_ref); cudaFree(d_mix_opt); cudaFree(d_fp8_ref); cudaFree(d_sc_ref);
    cudaFree(d_fp8_opt); cudaFree(d_sc_opt); cudaFree(d_diffs);
}

} // namespace
} // namespace ds41::runtime

int main() {
    std::printf("=== Pass 18A GB10 Odd-M Direct-MR W2 & use_skip_h4b 0-ULP Verification ===\n");
    {
        ds41::runtime::OddmW2Harness h;
        h.init();
        // Verify M=4099 across ALL 4 ranks + M=4097, 4098, 8225, 16213!
        for (int r = 0; r < 4; ++r) {
            h.verify_oddm_mode1(4099, r);
        }
        h.verify_oddm_mode1(4097, 0);
        h.verify_oddm_mode1(4097, 3);
        h.verify_oddm_mode1(4098, 3);
        h.verify_oddm_mode1(8225, 2);
        h.verify_oddm_mode1(8225, 3);
        h.verify_oddm_mode1(16213, 0);
        h.verify_oddm_mode1(16213, 3);
        h.destroy();
    }
    ds41::runtime::verify_oddm_skip_h4b();
    std::printf("ALL Pass 18A GPU 0-ULP checks PASSED!\n");
    return 0;
}
