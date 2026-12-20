// ============================================================================
// tests/test_p16l_direct_mr_cdfp16_gpu.cu — Pass 16L GB10 (sm_121a) 0-ULP
//   End-to-End 4-Rank GPU Parity & Real 384-Expert Cold-L2 Silicon Benchmark
//
// Compile on GB10 (spark-01):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        -Xptxas -v tests/test_p16l_direct_mr_cdfp16_gpu.cu -o build/test_p16l_direct_mr_cdfp16_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"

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
    (void)pol; *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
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

// Synthetic GPU Direct-MR scatter+encode kernel (mirrors Slot-5 epilogue for arbitrary adversarial tensors)
static __global__ void p16l_synth_scatter_band_kernel(
    const float* __restrict__ d_full_in, // [M, H]
    float* __restrict__ d_local_q_b,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint32_t desc_idx,
    int M, int H, int band, int band_cols,
    int q_rows, int split_m_a, int split_ma_sp, int split_mb_sp,
    size_t max_slice_bytes, size_t r1_codes_bytes,
    uint16_t* __restrict__ d_res16_plane,
    uint16_t* __restrict__ d_extra16_plane,
    bool is_fp32
) {
    const uint32_t di = desc_idx % ds41::comm::kGpuDirectRingSlots;
    const int self_rank = static_cast<int>(ds->direct_tx_slot[di].self_rank);
    uint8_t* tx_base = reinterpret_cast<uint8_t*>(ds->direct_tx_slot[di].tx_base);
    const size_t q_elems = static_cast<size_t>(q_rows) * static_cast<size_t>(band_cols);

    const int warp_id = static_cast<int>((static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane    = static_cast<int>(threadIdx.x & 31);
    const int n_tiles_per_row = band_cols / 256;
    const int total_warps_needed = M * n_tiles_per_row;
    const int total_warps = static_cast<int>((static_cast<size_t>(gridDim.x) * blockDim.x) >> 5);

    for (int w = warp_id; w < total_warps_needed; w += total_warps) {
        const int tok = w / n_tiles_per_row;
        const int tile_in_band = w - tok * n_tiles_per_row;
        const int col_in_band = tile_in_band * 256;
        const int col_global = band * band_cols + col_in_band;

        const float4* src_f4 = reinterpret_cast<const float4*>(
            d_full_in + static_cast<size_t>(tok) * static_cast<size_t>(H) + col_global);
        const float4 a0 = src_f4[lane];
        const float4 a1 = src_f4[lane + 32];

        const auto dest = ds41::prefill_p16b::w2_direct_mr_map_token(
            tok, self_rank, q_rows, band_cols, col_in_band, split_m_a, split_ma_sp, split_mb_sp);
        if (dest.peer_k < 0) {
            float4* dst_f4 = reinterpret_cast<float4*>(d_local_q_b + dest.elem_off);
            dst_f4[lane]      = a0;
            dst_f4[lane + 32] = a1;
        } else if (is_fp32) {
            uint8_t* tx_p = tx_base + static_cast<size_t>(dest.peer_k) * max_slice_bytes +
                            ds41::prefill_p16l::kP16lHeaderBytes;
            float4* tx_f4 = reinterpret_cast<float4*>(tx_p) + (dest.elem_off >> 2);
            __stcg(tx_f4 + lane,      a0);
            __stcg(tx_f4 + lane + 32, a1);
        } else {
            uint8_t* tx_p = tx_base + static_cast<size_t>(dest.peer_k) * max_slice_bytes +
                            ds41::prefill_p16l::kP16lHeaderBytes;
            uint2* tx_c2 = reinterpret_cast<uint2*>(tx_p) + (dest.elem_off >> 2);
            uint8_t* tx_em = tx_p + r1_codes_bytes + (dest.elem_off >> 5);
            const size_t peer_base_el = static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off;
            uint2* res_u2 = reinterpret_cast<uint2*>(d_res16_plane + peer_base_el);
            uint16_t* ext_u16 = d_extra16_plane + peer_base_el;

            auto enc_half = [&](const float4& v, int lane_off) -> uint32_t {
                const uint32_t u0 = __float_as_uint(v.x);
                const uint32_t u1 = __float_as_uint(v.y);
                const uint32_t u2 = __float_as_uint(v.z);
                const uint32_t u3 = __float_as_uint(v.w);
                const uint32_t ex0 = (u0 >> 23) & 0xFFu;
                const uint32_t ex1 = (u1 >> 23) & 0xFFu;
                const uint32_t ex2 = (u2 >> 23) & 0xFFu;
                const uint32_t ex3 = (u3 >> 23) & 0xFFu;
                uint32_t em = max(
                    max((ex0 >= 1u && ex0 <= 254u) ? ex0 : 0u,
                        (ex1 >= 1u && ex1 <= 254u) ? ex1 : 0u),
                    max((ex2 >= 1u && ex2 <= 254u) ? ex2 : 0u,
                        (ex3 >= 1u && ex3 <= 254u) ? ex3 : 0u));
                em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
                em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
                em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
                const uint8_t em8 = static_cast<uint8_t>(em);
                const uint16_t c0 = ds41::cdfp16::encode_elem(u0, em8);
                const uint16_t c1 = ds41::cdfp16::encode_elem(u1, em8);
                const uint16_t c2 = ds41::cdfp16::encode_elem(u2, em8);
                const uint16_t c3 = ds41::cdfp16::encode_elem(u3, em8);
                const uint2 cpack = make_uint2(
                    static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16),
                    static_cast<uint32_t>(c2) | (static_cast<uint32_t>(c3) << 16));
                __stcg(tx_c2 + lane_off, cpack);

                uint16_t r0, r1, r2, r3, e0, e1, e2, e3;
                const bool x0 = ds41::cdfp16::encode_tagged_res16(u0, c0, r0, e0);
                const bool x1 = ds41::cdfp16::encode_tagged_res16(u1, c1, r1, e1);
                const bool x2 = ds41::cdfp16::encode_tagged_res16(u2, c2, r2, e2);
                const bool x3 = ds41::cdfp16::encode_tagged_res16(u3, c3, r3, e3);
                const uint2 rpack = make_uint2(
                    static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16),
                    static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16));
                __stcg(res_u2 + lane_off, rpack);
                if (x0 | x1 | x2 | x3) {
                    const int bi = lane_off * 4;
                    if (x0) ext_u16[bi + 0] = e0;
                    if (x1) ext_u16[bi + 1] = e1;
                    if (x2) ext_u16[bi + 2] = e2;
                    if (x3) ext_u16[bi + 3] = e3;
                }
                return em;
            };
            const uint32_t em_lo = enc_half(a0, lane);
            const uint32_t em_hi = enc_half(a1, lane + 32);
            const uint32_t e0 = __shfl_sync(0xFFFFFFFFu, em_lo, 0);
            const uint32_t e1 = __shfl_sync(0xFFFFFFFFu, em_lo, 8);
            const uint32_t e2 = __shfl_sync(0xFFFFFFFFu, em_lo, 16);
            const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, em_lo, 24);
            const uint32_t e4 = __shfl_sync(0xFFFFFFFFu, em_hi, 0);
            const uint32_t e5 = __shfl_sync(0xFFFFFFFFu, em_hi, 8);
            const uint32_t e6 = __shfl_sync(0xFFFFFFFFu, em_hi, 16);
            const uint32_t e7 = __shfl_sync(0xFFFFFFFFu, em_hi, 24);
            if (lane == 0) {
                const uint2 em_pack = make_uint2(
                    e0 | (e1 << 8) | (e2 << 16) | (e3 << 24),
                    e4 | (e5 << 8) | (e6 << 16) | (e7 << 24));
                __stcg(reinterpret_cast<uint2*>(tx_em), em_pack);
            }
        }
    }
}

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

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 v = make_uint4(val, val ^ 1u, val ^ 2u, val ^ 3u);
    for (size_t i = idx; i < n_u4; i += stride) buf[i] = v;
}

__global__ void advance_sim_seq_kernel(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    uint64_t new_seq
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ds->gpu_seq_counter = new_seq;
        const uint32_t sidx = ds41::comm::ring_slot_index(new_seq, ds->initial_seq);
        ctrl->slots[sidx].send_done_seq = new_seq;
        ctrl->slots[sidx].cpu_done_seq  = new_seq;
    }
}

struct SimRankRig {
    ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
    ds41::comm::GpuRingDevState*      d_ds   = nullptr;
    static constexpr uint32_t kRingSlots = ds41::comm::kGpuDirectRingSlots;
    uint8_t*                          d_tx[kRingSlots]{};
    uint8_t*                          d_rx[kRingSlots][3]{};
    ds41::prefill_p16l::cuda::P16lDirectMrWorkspace ws{};
    size_t                            slice_cap = 0u;

    void init(int rank, size_t max_slice, size_t cap_q_elems) {
        slice_cap = max_slice;
        CHECK_CUDA(cudaHostAlloc(&h_ctrl, sizeof(ds41::comm::GpuDirectRingControl), cudaHostAllocMapped));
        std::memset(h_ctrl, 0, sizeof(ds41::comm::GpuDirectRingControl));
        h_ctrl->self_rank = static_cast<uint32_t>(rank);
        h_ctrl->world_size = 4u;
        h_ctrl->direct_mr_enabled = 1u;
        h_ctrl->rsbal_enabled = 1u;

        ds41::comm::GpuRingDevState h_ds{};
        h_ds.self_rank = static_cast<uint32_t>(rank);
        h_ds.direct_mr_enabled = 1u;
        h_ds.rsbal_enabled = 1u;
        h_ds.rx_capacity_bytes = max_slice;
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            CHECK_CUDA(cudaMalloc(&d_tx[s], 3u * max_slice));
            h_ds.tx_buf[s] = d_tx[s];
            h_ctrl->slots[s].dev_tx_buf = d_tx[s];
            h_ctrl->slots[s].tx_capacity_bytes = 3u * max_slice;
            h_ctrl->slots[s].rx_capacity_bytes = max_slice;
            for (int k = 0; k < 3; ++k) {
                CHECK_CUDA(cudaMalloc(&d_rx[s][k], max_slice));
                h_ds.rx_buf[s][k] = d_rx[s][k];
                h_ctrl->slots[s].dev_rx_buf[k] = d_rx[s][k];
            }
        }
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
        CHECK_TRUE(ws.alloc(cap_q_elems), "P16lDirectMrWorkspace::alloc");
    }

    void destroy() {
        ws.release();
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            if (d_tx[s]) cudaFree(d_tx[s]);
            for (int k = 0; k < 3; ++k) if (d_rx[s][k]) cudaFree(d_rx[s][k]);
        }
        if (d_ds) cudaFree(d_ds);
        if (h_ctrl) cudaFreeHost(h_ctrl);
    }
};

struct MoeW2Fixture {
    int M = 0, H = kHiddenSize, K = 576, E = kNumRoutedExperts;
    int num_tiles = 0;
    uint8_t*  d_act_fp8 = nullptr;
    uint8_t*  d_act_sc  = nullptr;
    int32_t*  d_exp_rows = nullptr;
    uint8_t*  d_pair_slot = nullptr;
    int32_t*  d_exp_offs = nullptr;
    int32_t*  d_act_exp  = nullptr;
    int32_t*  d_tile_ei  = nullptr;
    int32_t*  d_tile_moff = nullptr;
    int32_t*  d_num_tiles = nullptr;
    uint8_t*  d_w2_slab = nullptr;
    uint8_t*  d_s2_slab = nullptr;
    uint8_t** d_w2_ptrs = nullptr;
    uint8_t** d_s2_ptrs = nullptr;
    float*    d_shared_out = nullptr;
    float*    d_band_acc = nullptr;
    uint32_t* d_ticket = nullptr;
    uint32_t* d_work_ctr = nullptr;

    void init(int m_tokens, int m_tile, uint32_t seed) {
        M = m_tokens;
        const int pairs = M * kTopK;
        std::mt19937 rng(seed);
        std::vector<std::vector<std::pair<int, uint8_t>>> exp_lists(E);
        for (int tok = 0; tok < M; ++tok) {
            int chosen[kTopK];
            for (int s = 0; s < kTopK; ++s) {
                int e = static_cast<int>(rng() % static_cast<uint32_t>(E));
                bool dup = true;
                while (dup) {
                    dup = false;
                    for (int j = 0; j < s; ++j) if (chosen[j] == e) { dup = true; e = (e + 1) % E; break; }
                }
                chosen[s] = e;
            }
            std::sort(chosen, chosen + kTopK);
            for (int s = 0; s < kTopK; ++s) {
                exp_lists[chosen[s]].push_back({tok, static_cast<uint8_t>(s)});
            }
        }
        std::vector<int32_t> h_offs(E + 1, 0), h_act(E, 0), h_rows(pairs, 0), h_tei, h_tmoff;
        std::vector<uint8_t> h_slot(pairs, 0);
        int cur = 0;
        for (int e = 0; e < E; ++e) {
            h_act[e] = e;
            h_offs[e] = cur;
            const int cnt = static_cast<int>(exp_lists[e].size());
            for (int i = 0; i < cnt; ++i) {
                h_rows[cur + i] = exp_lists[e][i].first;
                h_slot[cur + i] = exp_lists[e][i].second;
            }
            for (int mo = 0; mo < cnt; mo += m_tile) {
                h_tei.push_back(e);
                h_tmoff.push_back(mo);
            }
            cur += cnt;
        }
        h_offs[E] = cur;
        num_tiles = static_cast<int>(h_tei.size());

        CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(pairs) * K));
        CHECK_CUDA(cudaMalloc(&d_act_sc, static_cast<size_t>(pairs) * 18));
        fill_fp8_kernel<<<64, 256>>>(d_act_fp8, static_cast<size_t>(pairs) * K, seed ^ 0x1111u);
        fill_u8_kernel<<<64, 256>>>(d_act_sc, static_cast<size_t>(pairs) * 18, seed ^ 0x2222u, 0x07u, 123u);

        CHECK_CUDA(cudaMalloc(&d_exp_rows, pairs * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, pairs * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_exp_offs, (E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_act_exp, E * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_ei, num_tiles * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_moff, num_tiles * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_exp_rows, h_rows.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, h_slot.data(), pairs * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_exp_offs, h_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_exp, h_act.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_ei, h_tei.data(), num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_moff, h_tmoff.data(), num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_tiles, &num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));

        const size_t w2_bytes_e = static_cast<size_t>(H) * (K / 2);
        const size_t s2_bytes_e = static_cast<size_t>(H) * 18;
        CHECK_CUDA(cudaMalloc(&d_w2_slab, static_cast<size_t>(E) * w2_bytes_e));
        CHECK_CUDA(cudaMalloc(&d_s2_slab, static_cast<size_t>(E) * s2_bytes_e));
        fill_u8_kernel<<<256, 256>>>(d_w2_slab, static_cast<size_t>(E) * w2_bytes_e, seed ^ 0x3333u, 0xFFu, 0u);
        fill_u8_kernel<<<128, 256>>>(d_s2_slab, static_cast<size_t>(E) * s2_bytes_e, seed ^ 0x4444u, 0x07u, 122u);

        std::vector<uint8_t*> h_wp(E), h_sp(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_w2_slab + static_cast<size_t>(e) * w2_bytes_e;
            h_sp[e] = d_s2_slab + static_cast<size_t>(e) * s2_bytes_e;
        }
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_wp.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_sp.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_shared_out, static_cast<size_t>(M) * H * sizeof(float)));
        fill_f32_pattern_kernel<<<128, 256>>>(d_shared_out, static_cast<size_t>(M) * H, seed ^ 0x5555u);
        CHECK_CUDA(cudaMalloc(&d_band_acc, static_cast<size_t>(M) * 1024 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(M) * 20 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void destroy() {
        cudaFree(d_act_fp8); cudaFree(d_act_sc); cudaFree(d_exp_rows); cudaFree(d_pair_slot);
        cudaFree(d_exp_offs); cudaFree(d_act_exp); cudaFree(d_tile_ei); cudaFree(d_tile_moff);
        cudaFree(d_num_tiles); cudaFree(d_w2_slab); cudaFree(d_s2_slab); cudaFree(d_w2_ptrs);
        cudaFree(d_s2_ptrs); cudaFree(d_shared_out); cudaFree(d_band_acc); cudaFree(d_ticket);
        cudaFree(d_work_ctr);
    }
};

// Runs full 4-rank GPU Pass 16L piggyback pipeline (either using real W2 kernel or synthetic tensor)
// and verifies 0 / N BF16 bit diffs vs exact FP32 reference!
static void verify_gpu_4rank_case(
    const char* name,
    int M, int H, int split_ma, int split_mb, int preferred_bands,
    const std::vector<float>* synth_in4, // nullptr -> run real MXFP8xMXFP4 W2 kernel!
    MoeW2Fixture* real_fix               // non-null when synth_in4 == nullptr
) {
    constexpr size_t k12MiB = 12u * 1024u * 1024u;
    auto plan = ds41::prefill_p16l::plan_w2_direct_mr_cdfp16(
        M, H, k12MiB, 1048576u, split_ma, split_mb, preferred_bands);
    CHECK_TRUE(plan.valid, "plan_w2_direct_mr_cdfp16 must be valid");
    const int B = plan.num_bands;
    const size_t q_el = plan.q_elems;
    const size_t max_sl = plan.max_slice_bytes;

    SimRankRig rigs[4];
    float*    d_in_f32[4]{};
    float*    d_local_q[4]{};
    uint16_t* d_out_a[4]{};
    uint16_t* d_out_b[4]{};
    std::vector<float> h_ref_f32[4];

    for (int r = 0; r < 4; ++r) {
        rigs[r].init(r, max_sl, q_el);
        CHECK_CUDA(cudaMalloc(&d_local_q[r], static_cast<size_t>(B) * q_el * sizeof(float)));
        if (split_ma > 0) {
            CHECK_CUDA(cudaMalloc(&d_out_a[r], static_cast<size_t>(plan.split_ma_sp) * H * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_out_b[r], static_cast<size_t>(plan.split_mb_sp) * H * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemset(d_out_a[r], 0xEE, static_cast<size_t>(plan.split_ma_sp) * H * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemset(d_out_b[r], 0xEE, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(uint16_t)));
        } else {
            CHECK_CUDA(cudaMalloc(&d_out_a[r], static_cast<size_t>(plan.q_rows) * H * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemset(d_out_a[r], 0xEE, static_cast<size_t>(plan.q_rows) * H * sizeof(uint16_t)));
        }
        if (synth_in4 != nullptr) {
            CHECK_CUDA(cudaMalloc(&d_in_f32[r], static_cast<size_t>(M) * H * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_in_f32[r], synth_in4[r].data(),
                                  static_cast<size_t>(M) * H * sizeof(float), cudaMemcpyHostToDevice));
            h_ref_f32[r] = synth_in4[r];
        } else {
            // Compute exact FP32 reference for rank r via Pass 16B non-direct FP32 W2 kernel!
            float* d_ref = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ref, static_cast<size_t>(M) * H * sizeof(float)));
            CHECK_CUDA(cudaMemset(real_fix->d_work_ctr, 0, 32 * sizeof(uint32_t)));
            // Vary shared_out per rank so all 4 ranks have genuinely distinct W2 outputs!
            fill_f32_pattern_kernel<<<64, 256>>>(real_fix->d_shared_out, static_cast<size_t>(M) * H, 0xA000u + r * 997u);
            for (int b = 0; b < B; ++b) {
                rt_prefill_moe_w2_p16b_kernel<128, false, false, true, 0><<<46, 512, 65536>>>(
                    real_fix->d_act_fp8, real_fix->d_act_sc, real_fix->d_exp_rows, real_fix->d_pair_slot,
                    real_fix->d_exp_offs, real_fix->d_act_exp, real_fix->d_tile_ei, real_fix->d_tile_moff,
                    real_fix->d_num_tiles, real_fix->d_w2_ptrs, real_fix->d_s2_ptrs, nullptr,
                    real_fix->d_shared_out, real_fix->d_band_acc, real_fix->d_ticket, d_ref,
                    real_fix->d_work_ctr + b, H, b * plan.tiles_per_band, plan.tiles_per_band,
                    H, 0, false, plan.tiles_per_band);
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            h_ref_f32[r].resize(static_cast<size_t>(M) * H);
            CHECK_CUDA(cudaMemcpy(h_ref_f32[r].data(), d_ref,
                                  static_cast<size_t>(M) * H * sizeof(float), cudaMemcpyDeviceToHost));
            cudaFree(d_ref);
        }
    }

    // Reserve Band 0 on all 4 ranks
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_reserve_tx(
            rigs[r].h_ctrl, rigs[r].d_ds, rigs[r].ws, 0, B, q_el, max_sl, plan.r1_codes_bytes,
            plan.pad_zero_start_elem, plan.pad_zero_count, d_local_q[r], nullptr));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    size_t total_fp32_tx_r0 = 0u, total_p16l_tx_r0 = 0u, last_p16l_r0 = 0u;
    for (int b = 0; b < B; ++b) {
        const bool is_fp32 = ds41::prefill_p16l::p16l_band_is_fp32(b, B);
        const int p_cur = b % ds41::prefill_p16l::kP16lCyclicPlanes;
        const uint64_t seq = static_cast<uint64_t>(b + 1);
        const int sidx = static_cast<int>(ds41::comm::ring_slot_index(seq, 0ull));

        // 1. Producer W2 Direct-MR write on all 4 ranks
        for (int r = 0; r < 4; ++r) {
            float* d_lq_b = d_local_q[r] + static_cast<size_t>(b) * q_el;
            if (synth_in4 != nullptr) {
                p16l_synth_scatter_band_kernel<<<64, 256>>>(
                    d_in_f32[r], d_lq_b, rigs[r].d_ds, static_cast<uint32_t>(b),
                    M, H, b, plan.band_cols, plan.q_rows,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                    max_sl, plan.r1_codes_bytes,
                    rigs[r].ws.d_res16[p_cur], rigs[r].ws.d_extra16[p_cur], is_fp32);
            } else {
                fill_f32_pattern_kernel<<<64, 256>>>(real_fix->d_shared_out, static_cast<size_t>(M) * H, 0xA000u + r * 997u);
                CHECK_CUDA(cudaMemset(real_fix->d_work_ctr + b, 0, sizeof(uint32_t)));
                if (is_fp32) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 1><<<46, 512, 65536>>>(
                        real_fix->d_act_fp8, real_fix->d_act_sc, real_fix->d_exp_rows, real_fix->d_pair_slot,
                        real_fix->d_exp_offs, real_fix->d_act_exp, real_fix->d_tile_ei, real_fix->d_tile_moff,
                        real_fix->d_num_tiles, real_fix->d_w2_ptrs, real_fix->d_s2_ptrs, nullptr,
                        real_fix->d_shared_out, real_fix->d_band_acc, real_fix->d_ticket, d_lq_b,
                        real_fix->d_work_ctr + b, H, b * plan.tiles_per_band, plan.tiles_per_band,
                        plan.band_cols, b * plan.band_cols, false, plan.tiles_per_band,
                        rigs[r].d_ds, static_cast<uint32_t>(b), plan.q_rows,
                        plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                        max_sl, plan.r1_codes_bytes,
                        rigs[r].ws.d_res16[p_cur], rigs[r].ws.d_extra16[p_cur]);
                } else {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 2><<<46, 512, 65536>>>(
                        real_fix->d_act_fp8, real_fix->d_act_sc, real_fix->d_exp_rows, real_fix->d_pair_slot,
                        real_fix->d_exp_offs, real_fix->d_act_exp, real_fix->d_tile_ei, real_fix->d_tile_moff,
                        real_fix->d_num_tiles, real_fix->d_w2_ptrs, real_fix->d_s2_ptrs, nullptr,
                        real_fix->d_shared_out, real_fix->d_band_acc, real_fix->d_ticket, d_lq_b,
                        real_fix->d_work_ctr + b, H, b * plan.tiles_per_band, plan.tiles_per_band,
                        plan.band_cols, b * plan.band_cols, false, plan.tiles_per_band,
                        rigs[r].d_ds, static_cast<uint32_t>(b), plan.q_rows,
                        plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                        max_sl, plan.r1_codes_bytes,
                        rigs[r].ws.d_res16[p_cur], rigs[r].ws.d_extra16[p_cur]);
                }
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // 2. Simulate exact variable-length 1-hop exchange (copy ONLY hdr.total_bytes!)
        for (int src_r = 0; src_r < 4; ++src_r) {
            for (int k = 0; k < 3; ++k) {
                const int dst_r = ds41::comm::ring_peer_rank(src_r, k);
                const int dst_k = ds41::comm::ring_peer_index(dst_r, src_r);
                const uint8_t* tx_p = rigs[src_r].d_tx[sidx] + static_cast<size_t>(k) * max_sl;
                ds41::prefill_p16l::P16lPiggybackHeader hdr{};
                CHECK_CUDA(cudaMemcpy(&hdr, tx_p, sizeof(hdr), cudaMemcpyDeviceToHost));
                CHECK_TRUE(hdr.magic == ds41::prefill_p16l::kP16lVarSliceMagic, "VAR1 magic");
                CHECK_TRUE(hdr.magic2 == ds41::prefill_p16l::kP16lHeaderMagic2, "P16L magic2");
                CHECK_TRUE(hdr.total_bytes >= ds41::prefill_p16l::kP16lHeaderBytes &&
                           hdr.total_bytes <= max_sl, "hdr.total_bytes bounds");
                CHECK_CUDA(cudaMemcpy(rigs[dst_r].d_rx[sidx][dst_k], tx_p, hdr.total_bytes, cudaMemcpyDeviceToDevice));
                if (src_r == 0) {
                    total_fp32_tx_r0 += q_el * sizeof(float);
                    total_p16l_tx_r0 += hdr.total_bytes;
                    if (b == B - 1) last_p16l_r0 += hdr.total_bytes;
                }
            }
            advance_sim_seq_kernel<<<1, 1>>>(rigs[src_r].h_ctrl, rigs[src_r].d_ds, seq);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // 3. Reserve b+1 + process Exchange b on all 4 ranks
        for (int r = 0; r < 4; ++r) {
            if (b + 1 < B) {
                CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_reserve_tx(
                    rigs[r].h_ctrl, rigs[r].d_ds, rigs[r].ws, b + 1, B, q_el, max_sl,
                    plan.r1_codes_bytes, plan.pad_zero_start_elem, plan.pad_zero_count,
                    d_local_q[r] + static_cast<size_t>(b + 1) * q_el, nullptr));
            }
            const float* d_lq_cur = d_local_q[r] + static_cast<size_t>(b) * q_el;
            const float* d_lq_old = (b >= 2) ? (d_local_q[r] + static_cast<size_t>(b - 2) * q_el) : nullptr;
            CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_wait_process_band(
                rigs[r].h_ctrl, rigs[r].d_ds, rigs[r].ws, b, B, d_lq_cur, d_lq_old,
                d_out_a[r], d_out_b[r], q_el, plan.r1_codes_bytes, plan.bmap_bytes, max_sl,
                H, plan.band_cols, plan.split_ma_sp, 4, nullptr, /*skip_ring_wait=*/true));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // Verify 0 / N BF16 bit diffs across ALL 4 ranks!
    size_t diffs = 0u, total = 0u;
    for (int r = 0; r < 4; ++r) {
        std::vector<uint16_t> h_a, h_b;
        if (split_ma > 0) {
            h_a.resize(static_cast<size_t>(plan.split_ma_sp) * H);
            h_b.resize(static_cast<size_t>(plan.split_mb_sp) * H);
            CHECK_CUDA(cudaMemcpy(h_a.data(), d_out_a[r], h_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_b.data(), d_out_b[r], h_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        } else {
            h_a.resize(static_cast<size_t>(plan.q_rows) * H);
            CHECK_CUDA(cudaMemcpy(h_a.data(), d_out_a[r], h_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        for (int lr = 0; lr < plan.q_rows; ++lr) {
            int tok = -1;
            const uint16_t* row_p = nullptr;
            if (split_ma > 0) {
                if (lr < plan.split_ma_sp) {
                    tok = r * plan.split_ma_sp + lr;
                    row_p = h_a.data() + static_cast<size_t>(lr) * H;
                } else {
                    const int lb = lr - plan.split_ma_sp;
                    tok = split_ma + r * plan.split_mb_sp + lb;
                    row_p = h_b.data() + static_cast<size_t>(lb) * H;
                }
            } else {
                tok = r * plan.q_rows + lr;
                row_p = h_a.data() + static_cast<size_t>(lr) * H;
            }
            for (int c = 0; c < H; ++c) {
                float x[4]{0.0f, 0.0f, 0.0f, 0.0f};
                if (tok < M) {
                    for (int rr = 0; rr < 4; ++rr) x[rr] = h_ref_f32[rr][static_cast<size_t>(tok) * H + c];
                }
                const uint16_t exp = ds41::cdfp16::reduce4_exact_bf16_bits(x[0], x[1], x[2], x[3]);
                if (row_p[c] != exp) {
                    if (diffs < 8u) {
                        std::fprintf(stderr, "[GPU FAIL] %s r=%d lr=%d tok=%d col=%d got=0x%04x exp=0x%04x\n",
                                     name, r, lr, tok, c, row_p[c], exp);
                    }
                    ++diffs;
                }
                ++total;
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        if (d_in_f32[r]) cudaFree(d_in_f32[r]);
        cudaFree(d_local_q[r]);
        cudaFree(d_out_a[r]);
        if (d_out_b[r]) cudaFree(d_out_b[r]);
        rigs[r].destroy();
    }

    CHECK_TRUE(diffs == 0u, "GPU 4-rank parity must have 0 bit diffs!");
    const double wire_cut = 100.0 * (1.0 - static_cast<double>(total_p16l_tx_r0) / static_cast<double>(total_fp32_tx_r0));
    std::printf("[GPU PASS] %-30s M=%-4d B=%-2d diffs=0/%zu  wire=-%4.1f%%  last_band_tx=%.2f MiB\n",
                name, M, B, total, wire_cut, static_cast<double>(last_p16l_r0) / (1024.0 * 1024.0));
}

static void bench_cold_l2_gb10(int M) {
    constexpr int H = kHiddenSize;
    constexpr size_t k12MiB = 12u * 1024u * 1024u;
    MoeW2Fixture fix;
    fix.init(M, 128, 0x16160000u + static_cast<uint32_t>(M));

    auto plan_16b_10 = ds41::prefill_p16b::plan_w2_direct_mr_bands(M, H, k12MiB, 0, 0, (M <= 4096) ? 5 : 10);
    auto plan_d1_20  = ds41::prefill_p16b::plan_w2_direct_mr_bands(M, H, k12MiB, 0, 0, 20);
    auto plan_16l    = ds41::prefill_p16l::plan_w2_direct_mr_cdfp16(M, H, k12MiB, 1048576u, 0, 0, (M > 8192) ? 20 : 10);
    CHECK_TRUE(plan_16b_10.valid && plan_d1_20.valid && plan_16l.valid, "bench plans valid");

    // Allocate Direct-MR mapped HOST_NUMA TX slab (same memory tier as real RoCE Direct-MR!)
    uint8_t* h_tx_slab = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_tx_slab, 36u * 1024u * 1024u, cudaHostAllocMapped));
    uint8_t* d_tx_slab = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&d_tx_slab, h_tx_slab, 0));

    ds41::comm::GpuRingDevState h_ds{};
    h_ds.self_rank = 0u;
    for (uint32_t s = 0u; s < ds41::comm::kGpuDirectRingSlots; ++s) {
        h_ds.tx_buf[s] = d_tx_slab;
        h_ds.direct_tx_slot[s].tx_base   = reinterpret_cast<float*>(d_tx_slab);
        h_ds.direct_tx_slot[s].self_rank = 0u;
        h_ds.direct_tx_slot[s].slot_idx  = static_cast<uint32_t>(s);
        h_ds.direct_tx_slot[s].ok        = 1u;
    }
    ds41::comm::GpuRingDevState* d_ds = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ds, sizeof(h_ds)));
    CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));

    float* d_local_q = nullptr;
    CHECK_CUDA(cudaMalloc(&d_local_q, static_cast<size_t>(plan_16l.q_rows) * H * sizeof(float)));
    ds41::prefill_p16l::cuda::P16lDirectMrWorkspace ws;
    CHECK_TRUE(ws.alloc(plan_16l.q_elems), "bench ws alloc");

    uint4* d_l2_flush = nullptr;
    const size_t flush_u4 = (48u * 1024u * 1024u) / sizeof(uint4);
    CHECK_CUDA(cudaMalloc(&d_l2_flush, flush_u4 * sizeof(uint4)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    auto time_fn = [&](auto&& fn, int warmup, int reps) -> float {
        for (int i = 0; i < warmup; ++i) {
            flush_l2_kernel<<<64, 256>>>(d_l2_flush, flush_u4, static_cast<uint32_t>(i));
            fn();
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ms;
        ms.reserve(reps);
        for (int i = 0; i < reps; ++i) {
            flush_l2_kernel<<<64, 256>>>(d_l2_flush, flush_u4, static_cast<uint32_t>(100 + i));
            CHECK_CUDA(cudaEventRecord(ev0));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float t = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };

    auto run_fp32_plan = [&](const ds41::prefill_p16b::W2DirectMrBandPlan& p) {
        CHECK_CUDA(cudaMemsetAsync(fix.d_work_ctr, 0, 32 * sizeof(uint32_t)));
        int ci = 0;
        for (int b = 0; b < p.num_bands; ++b) {
            const int sm = (b == 0) ? 48 : 46;
            float* lq = d_local_q + static_cast<size_t>(b) * p.q_elems;
            const int nt_b = b * p.tiles_per_band, nt_e = nt_b + p.tiles_per_band;
            for (int nt0 = nt_b; nt0 < nt_e; nt0 += p.sub_nt) {
                const int cnt = std::min(p.sub_nt, nt_e - nt0);
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 0><<<sm, 512, 65536>>>(
                    fix.d_act_fp8, fix.d_act_sc, fix.d_exp_rows, fix.d_pair_slot,
                    fix.d_exp_offs, fix.d_act_exp, fix.d_tile_ei, fix.d_tile_moff, fix.d_num_tiles,
                    fix.d_w2_ptrs, fix.d_s2_ptrs, nullptr, fix.d_shared_out, fix.d_band_acc,
                    fix.d_ticket, lq, fix.d_work_ctr + (ci++), H, nt0, cnt,
                    p.band_cols, b * p.band_cols, false, cnt, d_ds, static_cast<uint32_t>(b), p.q_rows);
            }
        }
    };

    auto run_p16l_plan = [&]() {
        CHECK_CUDA(cudaMemsetAsync(fix.d_work_ctr, 0, 32 * sizeof(uint32_t)));
        int ci = 0;
        for (int b = 0; b < plan_16l.num_bands; ++b) {
            const int sm = (b == 0) ? 48 : 46;
            const bool is_fp32 = ds41::prefill_p16l::p16l_band_is_fp32(b, plan_16l.num_bands);
            const int pc = b % ds41::prefill_p16l::kP16lCyclicPlanes;
            float* lq = d_local_q + static_cast<size_t>(b) * plan_16l.q_elems;
            const int nt_b = b * plan_16l.tiles_per_band, nt_e = nt_b + plan_16l.tiles_per_band;
            for (int nt0 = nt_b; nt0 < nt_e; nt0 += plan_16l.sub_nt) {
                const int cnt = std::min(plan_16l.sub_nt, nt_e - nt0);
                if (is_fp32) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 1><<<sm, 512, 65536>>>(
                        fix.d_act_fp8, fix.d_act_sc, fix.d_exp_rows, fix.d_pair_slot,
                        fix.d_exp_offs, fix.d_act_exp, fix.d_tile_ei, fix.d_tile_moff, fix.d_num_tiles,
                        fix.d_w2_ptrs, fix.d_s2_ptrs, nullptr, fix.d_shared_out, fix.d_band_acc,
                        fix.d_ticket, lq, fix.d_work_ctr + (ci++), H, nt0, cnt,
                        plan_16l.band_cols, b * plan_16l.band_cols, false, cnt, d_ds,
                        static_cast<uint32_t>(b), plan_16l.q_rows, 0, 0, 0,
                        plan_16l.max_slice_bytes, plan_16l.r1_codes_bytes,
                        ws.d_res16[pc], ws.d_extra16[pc]);
                } else {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 2><<<sm, 512, 65536>>>(
                        fix.d_act_fp8, fix.d_act_sc, fix.d_exp_rows, fix.d_pair_slot,
                        fix.d_exp_offs, fix.d_act_exp, fix.d_tile_ei, fix.d_tile_moff, fix.d_num_tiles,
                        fix.d_w2_ptrs, fix.d_s2_ptrs, nullptr, fix.d_shared_out, fix.d_band_acc,
                        fix.d_ticket, lq, fix.d_work_ctr + (ci++), H, nt0, cnt,
                        plan_16l.band_cols, b * plan_16l.band_cols, false, cnt, d_ds,
                        static_cast<uint32_t>(b), plan_16l.q_rows, 0, 0, 0,
                        plan_16l.max_slice_bytes, plan_16l.r1_codes_bytes,
                        ws.d_res16[pc], ws.d_extra16[pc]);
                }
            }
        }
    };

    const float t_16b = time_fn([&]() { run_fp32_plan(plan_16b_10); }, 2, 5);
    const float t_d1  = time_fn([&]() { run_fp32_plan(plan_d1_20);  }, 2, 5);
    const float t_16l = time_fn([&]() { run_p16l_plan();            }, 2, 5);

    std::printf("[BENCH M=%-5d] Pass16B(%2dx%3d FP32)=%6.3f ms | D1(%2dx%3d FP32)=%6.3f ms (%+.2f%%) | "
                "Pass16L(%2dx%3d CDFP16)=%6.3f ms (%+.2f%%)\n",
                M, plan_16b_10.num_bands, plan_16b_10.band_cols, t_16b,
                plan_d1_20.num_bands, plan_d1_20.band_cols, t_d1, 100.0 * (t_d1 - t_16b) / t_16b,
                plan_16l.num_bands, plan_16l.band_cols, t_16l, 100.0 * (t_16l - t_16b) / t_16b);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_l2_flush); ws.release(); cudaFree(d_local_q); cudaFree(d_ds); cudaFreeHost(h_tx_slab);
    fix.destroy();
}

static void bench_comm_kernels_16k() {
    // Measure per-band (q_elems=1,048,576 = 16K 256-col band) comm_stream_ GPU kernel time
    // for Pass 16L certify + apply_patch + 3-peer pack_patch across comm_blocks = 2, 4, 8!
    constexpr int M = 16384, H = kHiddenSize;
    constexpr size_t k12MiB = 12u * 1024u * 1024u;
    auto plan = ds41::prefill_p16l::plan_w2_direct_mr_cdfp16(M, H, k12MiB, 1048576u, 0, 0, 20);
    CHECK_TRUE(plan.valid, "16K comm bench plan");

    const size_t q_el = plan.q_elems;
    const size_t max_sl = plan.max_slice_bytes;
    SimRankRig rig;
    rig.init(0, max_sl, q_el);

    float* d_lq = nullptr;
    uint16_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lq, q_el * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(plan.q_rows) * H * sizeof(uint16_t)));
    fill_f32_pattern_kernel<<<64, 256>>>(d_lq, q_el, 0x12345u);

    // Populate realistic 4%-uncertified RX payload for steady-state band b=5
    std::vector<float> h_r[4];
    std::mt19937 rng(777u);
    std::normal_distribution<float> norm(0.0f, 0.35f);
    for (int r = 0; r < 4; ++r) {
        h_r[r].resize(q_el);
        for (size_t i = 0; i < q_el; ++i) {
            h_r[r][i] = (r == 0 ? 1.0f : 0.9f) * norm(rng);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_lq, h_r[0].data(), q_el * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<uint16_t> h_c(q_el), h_res(q_el);
    std::vector<uint8_t> h_em(q_el / 32u);
    std::vector<uint32_t> h_bm(q_el / 32u, 0u);
    // ~4% uncertified bitmap (1-2 bits per 32-word)
    for (size_t w = 0; w < h_bm.size(); ++w) h_bm[w] = ((w & 1u) == 0u) ? 0x00010001u : 0x00000100u;
    size_t n_u_sim = 0u;
    for (uint32_t m : h_bm) n_u_sim += static_cast<size_t>(__builtin_popcount(m));

    for (int k = 0; k < 3; ++k) {
        ds41::cdfp16::encode_host(h_r[k + 1].data(), q_el, h_c.data(), h_em.data());
        for (size_t i = 0; i < q_el; ++i) {
            uint16_t rv = 0u, ev = 0u;
            ds41::cdfp16::encode_tagged_res16(ds41::cdfp16::f32_to_u32(h_r[k + 1][i]), h_c[i], rv, ev);
            h_res[i] = rv;
        }
        CHECK_CUDA(cudaMemcpy(rig.ws.d_res16[1] + static_cast<size_t>(k) * q_el, h_res.data(),
                              q_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(rig.ws.d_rx_c_stash[0] + static_cast<size_t>(k) * q_el, h_c.data(),
                              q_el * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(rig.ws.d_rx_em_stash[0] + static_cast<size_t>(k) * (q_el / 32u), h_em.data(),
                              q_el / 32u, cudaMemcpyHostToDevice));
        // Build RX slice for band 5 carrying R1(5) + bmap(4) + patch(3)
        std::vector<uint8_t> slice(max_sl, 0u);
        const size_t curr_b = plan.r1_payload_bytes;
        const size_t bmap_off = ds41::prefill_p16l::kP16lHeaderBytes + curr_b;
        const size_t pat_off = bmap_off + plan.bmap_bytes;
        const size_t pat_b = ds41::prefill_p16l::p16l_patch_bytes(n_u_sim, 0u);
        ds41::prefill_p16l::P16lPiggybackHeader hdr{};
        hdr.magic = ds41::prefill_p16l::kP16lVarSliceMagic;
        hdr.total_bytes = static_cast<uint32_t>(pat_off + pat_b);
        hdr.flags = ds41::prefill_p16l::kP16lFlagHasBmap | ds41::prefill_p16l::kP16lFlagHasPatch;
        hdr.band_idx = 5u;
        hdr.magic2 = ds41::prefill_p16l::kP16lHeaderMagic2;
        hdr.q_elems = static_cast<uint32_t>(q_el);
        hdr.curr_payload_bytes = static_cast<uint32_t>(curr_b);
        hdr.bmap_offset = static_cast<uint32_t>(bmap_off);
        hdr.bmap_bytes = static_cast<uint32_t>(plan.bmap_bytes);
        hdr.patch_offset = static_cast<uint32_t>(pat_off);
        hdr.patch_n_uncert = static_cast<uint32_t>(n_u_sim);
        hdr.patch_n_extra = 0u;
        hdr.patch_bytes = static_cast<uint32_t>(pat_b);
        hdr.num_bands = 20u;
        std::memcpy(slice.data(), &hdr, sizeof(hdr));
        std::memcpy(slice.data() + ds41::prefill_p16l::kP16lHeaderBytes, h_c.data(), q_el * sizeof(uint16_t));
        std::memcpy(slice.data() + ds41::prefill_p16l::kP16lHeaderBytes + plan.r1_codes_bytes, h_em.data(), q_el / 32u);
        std::memcpy(slice.data() + bmap_off, h_bm.data(), h_bm.size() * sizeof(uint32_t));
        CHECK_CUDA(cudaMemcpy(rig.d_rx[ds41::comm::ring_slot_index(6ull, 0ull)][k], slice.data(), hdr.total_bytes, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMemcpy(rig.ws.d_self_bmap[0], h_bm.data(), h_bm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    advance_sim_seq_kernel<<<1, 1>>>(rig.h_ctrl, rig.d_ds, 6ull);
    CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_reserve_tx(
        rig.h_ctrl, rig.d_ds, rig.ws, 6, 20, q_el, max_sl, plan.r1_codes_bytes, 0u, 0u, d_lq, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int cb : {2, 4, 8}) {
        for (int w = 0; w < 3; ++w) {
            CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_wait_process_band(
                rig.h_ctrl, rig.d_ds, rig.ws, 5, 20, d_lq, d_lq, d_out, nullptr,
                q_el, plan.r1_codes_bytes, plan.bmap_bytes, max_sl, H, 256, 0, cb, nullptr, true));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ms;
        for (int i = 0; i < 10; ++i) {
            CHECK_CUDA(cudaEventRecord(ev0));
            CHECK_CUDA(ds41::prefill_p16l::cuda::launch_p16l_wait_process_band(
                rig.h_ctrl, rig.d_ds, rig.ws, 5, 20, d_lq, d_lq, d_out, nullptr,
                q_el, plan.r1_codes_bytes, plan.bmap_bytes, max_sl, H, 256, 0, cb, nullptr, true));
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float t = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("[COMM 16K 256-col band (q=1M, ~4.7%% uncert)] comm_blocks=%d -> %.3f ms/band (%.3f ms/20b)\n",
                    cb, ms[ms.size() / 2], ms[ms.size() / 2] * 20.0f);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_lq); cudaFree(d_out); rig.destroy();
}

} // namespace
} // namespace ds41::runtime

int main() {
    using namespace ds41::runtime;
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, false, true, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 0>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 1>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    std::printf("=== Pass 16L GB10 Silicon 0-ULP 4-Rank Parity ===\n");
    // 1. Real MXFP8xMXFP4 W2 kernel end-to-end 4-rank parity!
    {
        MoeW2Fixture fix;
        fix.init(256, 128, 0x1616ABCDu);
        verify_gpu_4rank_case("real_w2_kernel_20x256", 256, kHiddenSize, 0, 0, 20, nullptr, &fix);
        fix.destroy();
    }
    // 2. Adversarial GPU (dense extra16 + exact cancellation + BF16 midpoints + Inf/NaN/subnormals)
    {
        const int M = 64, H = kHiddenSize;
        std::mt19937 rng(20261217u);
        std::normal_distribution<float> norm(0.0f, 0.35f);
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) r[k].resize(static_cast<size_t>(M) * H);
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < H; ++col) {
                const size_t idx = static_cast<size_t>(row) * H + col;
                const int band = col / 256;
                if (band == 3) {
                    r[0][idx] = ds41::cdfp16::u32_to_f32(0x00000001u + static_cast<uint32_t>(idx & 0x7Fu));
                    r[1][idx] = ds41::cdfp16::u32_to_f32(0x80000001u + static_cast<uint32_t>(idx & 0x3Fu));
                    r[2][idx] = ((idx & 3u) == 0u) ? ds41::cdfp16::u32_to_f32(0x7F800000u) : ds41::cdfp16::u32_to_f32(0x00400000u);
                    r[3][idx] = ((idx & 7u) == 0u) ? ds41::cdfp16::u32_to_f32(0x7FC01234u) : ds41::cdfp16::u32_to_f32(0x80400000u);
                } else if (band == 5) {
                    r[0][idx] = -1.0f;
                    r[1][idx] = ((idx & 1u) == 0u) ? 1.0f : ds41::cdfp16::u32_to_f32(0x3F800001u);
                    r[2][idx] = 0.0f;
                    r[3][idx] = -0.0f;
                } else {
                    r[0][idx] = ((col & 31) == 0) ? 1.0e6f : 1.0e-6f * (1.0f + norm(rng));
                    r[1][idx] = norm(rng);
                    r[2][idx] = -r[1][idx] + 1.0e-5f * norm(rng);
                    r[3][idx] = ((col & 7) == 0) ? -0.0f : norm(rng) * 0.01f;
                }
            }
        }
        verify_gpu_4rank_case("adversarial_gpu_dense_nan", M, H, 0, 0, 20, r, nullptr);
    }
    // 3. Odd M = 129 (M % 4 != 0)
    {
        const int M = 129, H = kHiddenSize;
        std::mt19937 rng(4242u);
        std::normal_distribution<float> norm(0.0f, 0.35f);
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(static_cast<size_t>(M) * H);
            for (float& v : r[k]) v = norm(rng);
        }
        verify_gpu_4rank_case("odd_m_129_gpu_10x512", M, H, 0, 0, 10, r, nullptr);
    }
    // 4. Mode 1 Split-AB (Ma=64, Mb=96)
    {
        const int Ma = 64, Mb = 96, M = Ma + Mb, H = kHiddenSize;
        std::mt19937 rng(9876u);
        std::normal_distribution<float> norm(0.0f, 0.35f);
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
            r[k].resize(static_cast<size_t>(M) * H);
            for (float& v : r[k]) v = norm(rng);
        }
        verify_gpu_4rank_case("mode1_split_ab_gpu_20x256", M, H, Ma, Mb, 20, r, nullptr);
    }

    std::printf("\n=== Pass 16L GB10 Real 384-Expert Cold-L2 W2 Benchmark ===\n");
    bench_cold_l2_gb10(4096);
    bench_cold_l2_gb10(8192);
    bench_cold_l2_gb10(16384);

    std::printf("\n=== Pass 16L GB10 Comm-Stream Kernel Latency (16K 256-col band) ===\n");
    bench_comm_kernels_16k();

    std::printf("\nALL PASS 16L GB10 SILICON PARITY & BENCHMARK CHECKS PASSED (0 ULP)!\n");
    return 0;
}
