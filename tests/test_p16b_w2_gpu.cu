// ============================================================================
// tests/test_p16b_w2_gpu.cu — Pass 16B GB10 (sm_121a) 0-ULP Bit-Exact Parity
//   & Real 384-Expert Cold-L2 Silicon Benchmark for:
//     1. In-Band L2-Hot `shared_w2` (`DS41_PREFILL_INBAND_SHARED_W2`)
//     2. Producer-to-NIC Direct-MR W2 Slot-5 TX (`DS41_W2_DIRECT_MR_TX`)
//     3. Targeted In-Kernel `discard.global.L2` (`DS41_W2_BAND_DISCARD_L2`)
//     4. `SM_RESERVE=2` (46 SMs) vs `SM_RESERVE=8` (40 SMs)
//
// Compile on GB10 (spark-01):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        -Xptxas -v tests/test_p16b_w2_gpu.cu -o build/test_p16b_w2_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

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

// Exact Device Primitives matching src/ds41_tp4_runtime.cu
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

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t val) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(val, val + 1u, val + 2u, val + 3u);
    }
}

__global__ void stitch_nbands_bf16_kernel(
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

__global__ void count_u32_diffs_kernel(
    const uint32_t* __restrict__ a,
    const uint32_t* __restrict__ b,
    size_t n,
    unsigned long long* __restrict__ d_diffs
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long loc = 0ull;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(d_diffs, loc);
}

__global__ void count_u16_diffs_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    size_t n,
    unsigned long long* __restrict__ d_diffs
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long loc = 0ull;
    for (size_t i = idx; i < n; i += stride) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(d_diffs, loc);
}

struct SyntheticMoeState {
    static constexpr int H        = ds41::kHiddenSize;       // 5120
    static constexpr int I_rank   = ds41::kMoeInterPerRank;  // 576
    static constexpr int I_shared = ds41::kMoeInterPerRank;  // 576 (sharded TP4 shared expert!)
    static constexpr int E        = ds41::kNumRoutedExperts; // 384
    static constexpr int max_M    = 16384 + 4;
    static constexpr int max_pairs = max_M * ds41::kTopK;

    // Real 384 distinct experts (601.6 MB cold W2 weights + scales!)
    uint8_t*  d_w2_pool   = nullptr;
    uint8_t*  d_s2_pool   = nullptr;
    uint8_t** d_w2_ptrs   = nullptr;
    uint8_t** d_s2_ptrs   = nullptr;

    // Shared W2 weights (10.5 MB FP8 + scales)
    uint8_t*  d_sh_w2     = nullptr;
    uint8_t*  d_sh_s2     = nullptr;
    uint8_t*  d_sh_act    = nullptr;
    uint8_t*  d_sh_asc    = nullptr;
    float*    d_sh_out    = nullptr; // 335.5 MB full materialized shared_out (baseline!)

    // Routed activations & CSR metadata
    uint8_t*  d_moe_act   = nullptr;
    uint8_t*  d_moe_sc    = nullptr;
    int32_t*  d_exp_rows  = nullptr;
    uint8_t*  d_pair_slot = nullptr;
    int32_t*  d_exp_offs  = nullptr;
    int32_t*  d_act_exp   = nullptr;
    int32_t*  d_tile_ei   = nullptr;
    int32_t*  d_tile_moff = nullptr;
    int32_t*  d_num_tiles = nullptr;

    // W2 scratch & outputs
    float*    d_out_band  = nullptr; // [max_M, 1024] L2-hot cyclic scratch
    uint32_t* d_ticket    = nullptr; // [max_M, 20]
    uint32_t* d_work_ctr  = nullptr; // [32]
    float*    d_ref_out   = nullptr; // [max_M, H]
    float*    d_cand_loc  = nullptr; // [max_M, H] (uses <= 25% for local_q_f32)
    __nv_bfloat16* d_ref_bf16_bands = nullptr;
    __nv_bfloat16* d_ref_bf16_a     = nullptr;
    __nv_bfloat16* d_ref_bf16_b     = nullptr;
    __nv_bfloat16* d_cand_bf16_a    = nullptr;
    __nv_bfloat16* d_cand_bf16_b    = nullptr;

    // Real mapped Direct-MR Ring control + TX/RX slabs (using cudaHostAllocMapped)
    ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
    ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
    ds41::comm::GpuRingDevState*      d_ds   = nullptr;
    static constexpr uint32_t kRingSlots = ds41::comm::kGpuDirectRingSlots;
    uint8_t* h_tx_slab[kRingSlots]{};
    uint8_t* d_tx_slab[kRingSlots]{};
    uint8_t* h_ref_tx_slab = nullptr;
    uint8_t* d_ref_tx_slab = nullptr;
    float*   d_rx_peer[3]{}; // Simulated peer RX buffers (12 MiB each)

    uint4*   d_l2_flush   = nullptr; // 64 MiB L2 flush buffer
    unsigned long long* d_diffs = nullptr;

    void init() {
        const size_t w2_per_e = static_cast<size_t>(H) * (I_rank / 2); // 1,474,560 B
        const size_t s2_per_e = static_cast<size_t>(H) * (I_rank / 32); // 92,160 B
        CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2_per_e));
        CHECK_CUDA(cudaMalloc(&d_s2_pool, static_cast<size_t>(E) * s2_per_e));
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, static_cast<size_t>(E) * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, static_cast<size_t>(E) * sizeof(uint8_t*)));

        std::vector<uint8_t*> h_w2p(E), h_s2p(E);
        for (int e = 0; e < E; ++e) {
            h_w2p[e] = d_w2_pool + static_cast<size_t>(e) * w2_per_e;
            h_s2p[e] = d_s2_pool + static_cast<size_t>(e) * s2_per_e;
        }
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2p.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        fill_u8_kernel<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2_per_e, 0x12345678u, 0xFFu, 0x00u);
        fill_u8_kernel<<<128, 256>>>(d_s2_pool, static_cast<size_t>(E) * s2_per_e, 0x23456789u, 0x07u, 122u);

        CHECK_CUDA(cudaMalloc(&d_sh_w2, static_cast<size_t>(H) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_s2, static_cast<size_t>(H) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_act, static_cast<size_t>(max_M) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_asc, static_cast<size_t>(max_M) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * H * sizeof(float)));
        fill_fp8_kernel<<<128, 256>>>(d_sh_w2, static_cast<size_t>(H) * I_shared, 0x3456789Au);
        fill_u8_kernel<<<64, 256>>>(d_sh_s2, static_cast<size_t>(H) * (I_shared / 32), 0x456789ABu, 0x07u, 122u);
        fill_fp8_kernel<<<128, 256>>>(d_sh_act, static_cast<size_t>(max_M) * I_shared, 0x56789ABCu);
        fill_u8_kernel<<<64, 256>>>(d_sh_asc, static_cast<size_t>(max_M) * (I_shared / 32), 0x6789ABCDu, 0x07u, 122u);

        CHECK_CUDA(cudaMalloc(&d_moe_act, static_cast<size_t>(max_pairs) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_moe_sc, static_cast<size_t>(max_pairs) * (I_rank / 32)));
        fill_fp8_kernel<<<256, 256>>>(d_moe_act, static_cast<size_t>(max_pairs) * I_rank, 0x789ABCDEu);
        fill_u8_kernel<<<128, 256>>>(d_moe_sc, static_cast<size_t>(max_pairs) * (I_rank / 32), 0x89ABCDEFu, 0x07u, 122u);

        CHECK_CUDA(cudaMalloc(&d_exp_rows,  static_cast<size_t>(max_pairs) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, static_cast<size_t>(max_pairs) * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_exp_offs,  static_cast<size_t>(E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_act_exp,   static_cast<size_t>(E) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_ei,   4096u * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_moff, 4096u * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&d_out_band, static_cast<size_t>(max_M) * 1024u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ticket,   static_cast<size_t>(max_M) * 20u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_work_ctr, 32u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ref_out,  static_cast<size_t>(max_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cand_loc, static_cast<size_t>(max_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(max_M) * 20u * sizeof(uint32_t)));

        const size_t max_q_rows = static_cast<size_t>((max_M + 3) / 4);
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_bands, max_q_rows * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_a,     max_q_rows * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_b,     max_q_rows * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_a,    max_q_rows * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_b,    max_q_rows * H * sizeof(__nv_bfloat16)));

        // Allocate real cudaHostAllocMapped ring control & 36 MiB TX MR slabs!
        CHECK_CUDA(cudaHostAlloc(&h_ctrl, sizeof(ds41::comm::GpuDirectRingControl), cudaHostAllocMapped));
        std::memset(h_ctrl, 0, sizeof(ds41::comm::GpuDirectRingControl));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));
        CHECK_CUDA(cudaMemset(d_ds, 0, sizeof(ds41::comm::GpuRingDevState)));

        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            CHECK_CUDA(cudaHostAlloc(&h_tx_slab[s], ds41::comm::kRingSlotTxBytes, cudaHostAllocMapped));
            CHECK_CUDA(cudaHostGetDevicePointer(&d_tx_slab[s], h_tx_slab[s], 0));
        }
        CHECK_CUDA(cudaHostAlloc(&h_ref_tx_slab, ds41::comm::kRingSlotTxBytes, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_ref_tx_slab, h_ref_tx_slab, 0));

        for (int k = 0; k < 3; ++k) {
            CHECK_CUDA(cudaMalloc(&d_rx_peer[k], ds41::comm::kRingSlotRxBytes));
            fill_f32_pattern_kernel<<<128, 256>>>(
                d_rx_peer[k], ds41::comm::kRingSlotRxBytes / sizeof(float), 0xA0000000u + k * 0x1111111u);
        }

        CHECK_CUDA(cudaMalloc(&d_l2_flush, 64u * 1024u * 1024u));
        CHECK_CUDA(cudaMalloc(&d_diffs, sizeof(unsigned long long)));

        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void setup_ring_state(int self_rank) {
        std::memset(h_ctrl, 0, sizeof(ds41::comm::GpuDirectRingControl));
        h_ctrl->self_rank         = static_cast<uint32_t>(self_rank);
        h_ctrl->world_size        = 4u;
        h_ctrl->num_slots         = 3u;
        h_ctrl->direct_mr_enabled = 1u;
        h_ctrl->rsbal_enabled     = 1u;
        h_ctrl->rsbal_min_bytes   = ds41::comm::kGpuDirectRingRsbalMinBytes;
        h_ctrl->gpu_seq_counter   = 0ull;
        h_ctrl->initial_seq       = 0ull;

        ds41::comm::GpuRingDevState h_ds{};
        h_ds.self_rank         = static_cast<uint32_t>(self_rank);
        h_ds.direct_mr_enabled = 1u;
        h_ds.rsbal_enabled     = 1u;
        h_ds.rsbal_min_bytes   = ds41::comm::kGpuDirectRingRsbalMinBytes;
        h_ds.rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            h_ctrl->slots[s].tx_buf            = h_tx_slab[s];
            h_ctrl->slots[s].dev_tx_buf        = d_tx_slab[s];
            h_ctrl->slots[s].tx_capacity_bytes = ds41::comm::kRingSlotTxBytes;
            h_ctrl->slots[s].rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
            h_ctrl->slots[s].send_done_seq     = 0ull;
            h_ds.tx_buf[s] = d_tx_slab[s];
            for (int k = 0; k < 3; ++k) {
                h_ctrl->slots[s].dev_rx_buf[k] = reinterpret_cast<uint8_t*>(d_rx_peer[k]);
                h_ds.rx_buf[s][k] = reinterpret_cast<uint8_t*>(d_rx_peer[k]);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    }

    // Builds realistic sorted top-6 routing CSR across all 384 experts for M tokens
    int build_csr(int M, uint32_t seed = 42u) {
        std::mt19937 rng(seed);
        std::vector<std::vector<std::pair<int32_t, uint8_t>>> exp_lists(E);
        std::vector<int> picked(ds41::kTopK);
        for (int tok = 0; tok < M; ++tok) {
            int cnt = 0;
            while (cnt < ds41::kTopK) {
                int e = static_cast<int>(rng() % E);
                bool dup = false;
                for (int j = 0; j < cnt; ++j) if (picked[j] == e) { dup = true; break; }
                if (!dup) picked[cnt++] = e;
            }
            std::sort(picked.begin(), picked.end());
            for (int sl = 0; sl < ds41::kTopK; ++sl) {
                exp_lists[picked[sl]].push_back({tok, static_cast<uint8_t>(sl)});
            }
        }
        std::vector<int32_t> h_offs(E + 1, 0), h_act(E, 0);
        std::vector<int32_t> h_rows;
        std::vector<uint8_t> h_slots;
        h_rows.reserve(static_cast<size_t>(M) * ds41::kTopK);
        h_slots.reserve(static_cast<size_t>(M) * ds41::kTopK);
        std::vector<int32_t> h_tei, h_tmoff;
        int ei = 0;
        for (int e = 0; e < E; ++e) {
            if (exp_lists[e].empty()) continue;
            h_act[ei] = e;
            h_offs[ei] = static_cast<int32_t>(h_rows.size());
            const int cnt = static_cast<int>(exp_lists[e].size());
            for (auto& kv : exp_lists[e]) {
                h_rows.push_back(kv.first);
                h_slots.push_back(kv.second);
            }
            for (int mo = 0; mo < cnt; mo += 128) {
                h_tei.push_back(ei);
                h_tmoff.push_back(mo);
            }
            ++ei;
        }
        for (int j = ei; j <= E; ++j) h_offs[j] = static_cast<int32_t>(h_rows.size());
        const int n_tiles = static_cast<int>(h_tei.size());
        CHECK_CUDA(cudaMemcpy(d_exp_offs, h_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_exp,  h_act.data(),  E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_exp_rows, h_rows.data(), h_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, h_slots.data(), h_slots.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_ei, h_tei.data(), h_tei.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_moff, h_tmoff.data(), h_tmoff.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_tiles, &n_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));
        return n_tiles;
    }

    void flush_l2(uint32_t tag) {
        flush_l2_kernel<<<128, 256>>>(d_l2_flush, (64u * 1024u * 1024u) / sizeof(uint4), tag);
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

    void verify_case(int M, int split_ma, int split_mb, int self_rank, bool run_shared, bool discard_l2) {
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(
            M, H, 12u * 1024u * 1024u, split_ma, split_mb);
        CHECK_TRUE(plan.valid, "plan must be valid");
        build_csr(M, 100u + static_cast<uint32_t>(M) + static_cast<uint32_t>(self_rank));
        setup_ring_state(self_rank);

        const int M_pad = (split_ma > 0) ? M : (plan.q_rows * 4);
        CHECK_CUDA(cudaMemset(d_ref_out,  0, static_cast<size_t>(M_pad) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_cand_loc, 0xA5, static_cast<size_t>(plan.q_rows) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ref_bf16_a,  0, static_cast<size_t>(plan.q_rows) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cand_bf16_a, 0, static_cast<size_t>(plan.q_rows) * H * sizeof(__nv_bfloat16)));
        if (split_ma > 0) {
            CHECK_CUDA(cudaMemset(d_ref_bf16_b,  0, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemset(d_cand_bf16_b, 0, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(__nv_bfloat16)));
        }

        // ---- REFERENCE: Full d_shared_out_ + P13E into [num_bands, M_pad, band_cols] ----
        if (run_shared) {
            run_shared_w2(d_sh_out, M, H, 0, H, false);
        }
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32u * sizeof(uint32_t)));
        for (int bd = 0; bd < plan.num_bands; ++bd) {
            float* d_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M_pad) * plan.band_cols;
            rt_prefill_moe_w2_p13e_kernel<128, true><<<48, 512, 65536>>>(
                d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_s2_ptrs, nullptr,
                run_shared ? d_sh_out : nullptr, d_out_band, d_ticket,
                d_band, d_work_ctr + bd,
                H, bd * plan.tiles_per_band, plan.tiles_per_band,
                plan.band_cols, bd * plan.band_cols, /*shared_in_band=*/false);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // ---- CANDIDATE (Pass 16B): In-band shared_w2 + P16B Direct-MR Slot-5 TX + Direct Reduce ----
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32u * sizeof(uint32_t)));
        int ctr_idx = 0;
        unsigned long long tot_loc_diffs = 0ull, tot_tx_diffs = 0ull;

        for (int bd = 0; bd < plan.num_bands; ++bd) {
            const uint32_t sidx = static_cast<uint32_t>(bd) % kRingSlots;
            // Poison TX slot before reserve to prove odd-M padding zeroing + slot-5 write cover every bit!
            CHECK_CUDA(cudaMemset(d_tx_slab[sidx], 0x5A, 3u * plan.q_bytes));
            float* d_loc_bd = d_cand_loc + static_cast<size_t>(bd) * plan.q_elems;

            // Advance send_done_seq on simulated ring so reserve_tx never blocks on host proxy
            h_ctrl->slots[sidx].send_done_seq = static_cast<uint64_t>(bd);

            ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                d_ctrl, d_ds, static_cast<uint32_t>(bd),
                static_cast<uint64_t>(plan.q_elems),
                static_cast<uint64_t>(plan.pad_zero_start_elem),
                static_cast<uint64_t>(plan.pad_zero_count),
                d_loc_bd);

            const int nt_begin = bd * plan.tiles_per_band;
            const int nt_end   = nt_begin + plan.tiles_per_band;
            for (int nt0 = nt_begin; nt0 < nt_end; nt0 += plan.sub_nt) {
                const int cur_nt = std::min(plan.sub_nt, nt_end - nt0);
                if (run_shared) {
                    run_shared_w2(d_out_band, M, cur_nt * 256, nt0 * 256, cur_nt * 256, true);
                }
                if (discard_l2) {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<46, 512, 65536>>>(
                        d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                        d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, nullptr,
                        nullptr, d_out_band, d_ticket, d_loc_bd, d_work_ctr + (ctr_idx++),
                        H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, run_shared, cur_nt,
                        d_ds, static_cast<uint32_t>(bd), plan.q_rows,
                        plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                } else {
                    rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<46, 512, 65536>>>(
                        d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                        d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, nullptr,
                        nullptr, d_out_band, d_ticket, d_loc_bd, d_work_ctr + (ctr_idx++),
                        H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, run_shared, cur_nt,
                        d_ds, static_cast<uint32_t>(bd), plan.q_rows,
                        plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                }
            }

            // Now run reference `ds41_ring_stage_prefill_rs_f32_kernel` on d_ref_out band into d_ref_tx_slab
            // (for Split-AB, compare both A and B sub-quarters packed identically into [A_r | B_r])
            float* d_ref_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M_pad) * plan.band_cols;
            if (split_ma == 0) {
                // Compare local quarter directly against d_ref_band[self_rank * q_elems]
                tot_loc_diffs += count_f32_diffs(
                    d_loc_bd, d_ref_band + static_cast<size_t>(self_rank) * plan.q_elems, plan.q_elems);

                // Run exact production stage kernel into d_ref_tx_slab using a temporary copy of d_ds pointing to d_ref_tx_slab
                ds41::comm::GpuRingDevState h_ds_ref{};
                CHECK_CUDA(cudaMemcpy(&h_ds_ref, d_ds, sizeof(h_ds_ref), cudaMemcpyDeviceToHost));
                h_ds_ref.tx_buf[sidx] = d_ref_tx_slab;
                ds41::comm::GpuRingDevState* d_ds_ref = nullptr;
                CHECK_CUDA(cudaMalloc(&d_ds_ref, sizeof(h_ds_ref)));
                CHECK_CUDA(cudaMemcpy(d_ds_ref, &h_ds_ref, sizeof(h_ds_ref), cudaMemcpyHostToDevice));
                ds41::comm::ds41_ring_stage_prefill_rs_f32_kernel<<<8, 256>>>(
                    d_ctrl, d_ref_band, static_cast<uint64_t>(plan.q_elems), 0ull,
                    static_cast<uint64_t>(plan.q_elems), d_ds_ref);
                CHECK_CUDA(cudaFree(d_ds_ref));

                tot_tx_diffs += count_f32_diffs(
                    reinterpret_cast<const float*>(d_tx_slab[sidx]),
                    reinterpret_cast<const float*>(d_ref_tx_slab),
                    3u * plan.q_elems);
            } else {
                // Split-AB: rank r's quarter is [A_r (Ma_sp rows) | B_r (Mb_sp rows)]
                const size_t qa = static_cast<size_t>(plan.split_ma_sp) * plan.band_cols;
                const size_t qb = static_cast<size_t>(plan.split_mb_sp) * plan.band_cols;
                const float* d_ref_a = d_ref_band;
                const float* d_ref_b = d_ref_band + static_cast<size_t>(split_ma) * plan.band_cols;
                // Local quarter: A_self + B_self
                tot_loc_diffs += count_f32_diffs(d_loc_bd,      d_ref_a + static_cast<size_t>(self_rank) * qa, qa);
                tot_loc_diffs += count_f32_diffs(d_loc_bd + qa, d_ref_b + static_cast<size_t>(self_rank) * qb, qb);
                // Remote 3 peer TX quarters
                const float* tx_f = reinterpret_cast<const float*>(d_tx_slab[sidx]);
                for (int k = 0; k < 3; ++k) {
                    const int peer = ds41::comm::ring_peer_rank(self_rank, k);
                    const float* tx_k = tx_f + static_cast<size_t>(k) * plan.q_elems;
                    tot_tx_diffs += count_f32_diffs(tx_k,      d_ref_a + static_cast<size_t>(peer) * qa, qa);
                    tot_tx_diffs += count_f32_diffs(tx_k + qa, d_ref_b + static_cast<size_t>(peer) * qb, qb);
                }
            }

            // Advance ring seq via signal_ready_kernel, then verify stitch-free direct reduce vs ref reduce + stitch!
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                static_cast<uint64_t>(plan.q_elems), static_cast<uint32_t>(sizeof(float)), 0u, d_ds);

            ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                d_ctrl, d_loc_bd, d_cand_bf16_a,
                (split_ma > 0) ? d_cand_bf16_b : nullptr,
                static_cast<uint64_t>(plan.q_elems),
                H, plan.band_cols, bd * plan.band_cols, plan.split_ma_sp, 0ull, d_ds);

            if (split_ma == 0) {
                ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_kernel<<<4, 256>>>(
                    d_ctrl, d_ref_band,
                    d_ref_bf16_bands + static_cast<size_t>(bd) * plan.q_elems,
                    static_cast<uint64_t>(plan.q_elems), 0ull, static_cast<uint64_t>(plan.q_elems), 0ull, d_ds);
            } else {
                // Reduce A and B into ref bands using same rx_peer offsets [0..qa) and [qa..qa+qb)
                const size_t qa = static_cast<size_t>(plan.split_ma_sp) * plan.band_cols;
                const size_t qb = static_cast<size_t>(plan.split_mb_sp) * plan.band_cols;
                // Use direct kernel in contiguous mode on ref local A+B to form exact ref_bf16_bands
                // (same canonical reduction, then stitched with stitch_nbands_bf16_kernel!)
                float* d_tmp_loc = nullptr;
                CHECK_CUDA(cudaMalloc(&d_tmp_loc, plan.q_bytes));
                CHECK_CUDA(cudaMemcpy(d_tmp_loc,      d_ref_band + static_cast<size_t>(self_rank) * qa, qa * sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(d_tmp_loc + qa, d_ref_band + static_cast<size_t>(split_ma) * plan.band_cols + static_cast<size_t>(self_rank) * qb, qb * sizeof(float), cudaMemcpyDeviceToDevice));
                ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                    d_ctrl, d_tmp_loc,
                    d_ref_bf16_bands + static_cast<size_t>(bd) * plan.q_elems, nullptr,
                    static_cast<uint64_t>(plan.q_elems), 0, 0, 0, 0, 0ull, d_ds);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaFree(d_tmp_loc));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        unsigned long long bf16_diffs = 0ull;
        if (split_ma == 0) {
            stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, plan.q_rows), 256>>>(
                d_ref_bf16_bands, d_ref_bf16_a, plan.q_rows, plan.band_cols, plan.num_bands);
            CHECK_CUDA(cudaDeviceSynchronize());
            bf16_diffs = count_bf16_diffs(d_cand_bf16_a, d_ref_bf16_a, static_cast<size_t>(plan.q_rows) * H);
        } else {
            // Stitch A and B from d_ref_bf16_bands [bd, (Ma_sp + Mb_sp), band_cols]
            stitch_nbands_bf16_kernel<<<dim3((H / 8 + 255) / 256, plan.q_rows), 256>>>(
                d_ref_bf16_bands, d_ref_bf16_a, plan.q_rows, plan.band_cols, plan.num_bands);
            CHECK_CUDA(cudaDeviceSynchronize());
            bf16_diffs += count_bf16_diffs(d_cand_bf16_a, d_ref_bf16_a, static_cast<size_t>(plan.split_ma_sp) * H);
            bf16_diffs += count_bf16_diffs(d_cand_bf16_b, d_ref_bf16_a + static_cast<size_t>(plan.split_ma_sp) * H,
                                           static_cast<size_t>(plan.split_mb_sp) * H);
        }

        std::printf("  [0-ULP] M=%5d split=(%d,%d) rank=%d sh=%d disc=%d | bands=%2dx%4d | loc_diff=%llu tx_diff=%llu bf16_diff=%llu\n",
                    M, split_ma, split_mb, self_rank, run_shared ? 1 : 0, discard_l2 ? 1 : 0,
                    plan.num_bands, plan.band_cols, tot_loc_diffs, tot_tx_diffs, bf16_diffs);
        CHECK_TRUE(tot_loc_diffs == 0ull, "Local quarter FP32 must be 0-ULP bit-exact!");
        CHECK_TRUE(tot_tx_diffs == 0ull,  "All 3 remote TX MR quarters must be 0-ULP bit-exact!");
        CHECK_TRUE(bf16_diffs == 0ull,    "Stitch-free RS BF16 output must be 0-ULP bit-exact!");
    }

    void benchmark_cold_l2(int M, int iters = 8) {
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(M, H, 12u * 1024u * 1024u);
        CHECK_TRUE(plan.valid, "bench plan valid");
        build_csr(M, 777u + static_cast<uint32_t>(M));
        setup_ring_state(0);

        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));

        auto time_fn = [&](auto&& fn) -> float {
            // Warmup 2 iters
            for (int w = 0; w < 2; ++w) { flush_l2(static_cast<uint32_t>(w + 1)); fn(); }
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> times;
            times.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                flush_l2(static_cast<uint32_t>(100 + it));
                CHECK_CUDA(cudaEventRecord(e0));
                fn();
                CHECK_CUDA(cudaEventRecord(e1));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        // 1. BASELINE: Full materialized d_shared_out_ + P13E (40 SMs for bands 1..N-1) + stage_prefill_rs (8 blks)!
        const float ms_base = time_fn([&]() {
            run_shared_w2(d_sh_out, M, H, 0, H, false);
            cudaMemsetAsync(d_work_ctr, 0, 32u * sizeof(uint32_t));
            for (int bd = 0; bd < plan.num_bands; ++bd) {
                const int sms = (bd == 0) ? 48 : 40;
                float* d_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M) * plan.band_cols;
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sms, 512, 65536>>>(
                    d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                    d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                    d_w2_ptrs, d_s2_ptrs, nullptr,
                    d_sh_out, d_out_band, d_ticket, d_band, d_work_ctr + bd,
                    H, bd * plan.tiles_per_band, plan.tiles_per_band,
                    plan.band_cols, bd * plan.band_cols, false);
                ds41::comm::ds41_ring_stage_prefill_rs_f32_kernel<<<8, 256>>>(
                    d_ctrl, d_band, static_cast<uint64_t>(plan.q_elems), 0ull,
                    static_cast<uint64_t>(plan.q_elems), d_ds);
            }
        });

        // 2. IN-BAND SHARED ONLY (P13E + In-Band shared_w2 + stage_prefill_rs, 40 SMs)
        const float ms_inband = time_fn([&]() {
            cudaMemsetAsync(d_work_ctr, 0, 32u * sizeof(uint32_t));
            int ci = 0;
            for (int bd = 0; bd < plan.num_bands; ++bd) {
                const int sms = (bd == 0) ? 48 : 40;
                float* d_band = d_ref_out + static_cast<size_t>(bd) * static_cast<size_t>(M) * plan.band_cols;
                const int nt_b = bd * plan.tiles_per_band;
                const int nt_e = nt_b + plan.tiles_per_band;
                for (int nt0 = nt_b; nt0 < nt_e; nt0 += plan.sub_nt) {
                    const int cur_nt = std::min(plan.sub_nt, nt_e - nt0);
                    run_shared_w2(d_band + (nt0 - nt_b) * 256, M, cur_nt * 256, nt0 * 256, plan.band_cols, true);
                    rt_prefill_moe_w2_p13e_kernel<128, true><<<sms, 512, 65536>>>(
                        d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                        d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w2_ptrs, d_s2_ptrs, nullptr,
                        nullptr, d_out_band, d_ticket, d_band, d_work_ctr + (ci++),
                        H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, true);
                }
                ds41::comm::ds41_ring_stage_prefill_rs_f32_kernel<<<8, 256>>>(
                    d_ctrl, d_band, static_cast<uint64_t>(plan.q_elems), 0ull,
                    static_cast<uint64_t>(plan.q_elems), d_ds);
            }
        });

        // 3. PASS 16B Direct-MR Slot-5 TX + In-Band shared_w2 (46 SMs, DISCARD_L2 = 0)
        auto run_p16b = [&](int ovl_sms, bool disc) {
            setup_ring_state(0);
            cudaMemsetAsync(d_work_ctr, 0, 32u * sizeof(uint32_t));
            int ci = 0;
            for (int bd = 0; bd < plan.num_bands; ++bd) {
                const int sms = (bd == 0) ? 48 : ovl_sms;
                float* d_loc_bd = d_cand_loc + static_cast<size_t>(bd) * plan.q_elems;
                ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                    d_ctrl, d_ds, static_cast<uint32_t>(bd), static_cast<uint64_t>(plan.q_elems));
                const int nt_b = bd * plan.tiles_per_band;
                const int nt_e = nt_b + plan.tiles_per_band;
                for (int nt0 = nt_b; nt0 < nt_e; nt0 += plan.sub_nt) {
                    const int cur_nt = std::min(plan.sub_nt, nt_e - nt0);
                    run_shared_w2(d_out_band, M, cur_nt * 256, nt0 * 256, cur_nt * 256, true);
                    if (disc) {
                        rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sms, 512, 65536>>>(
                            d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                            d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_out_band, d_ticket, d_loc_bd, d_work_ctr + (ci++),
                            H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, true, cur_nt,
                            d_ds, static_cast<uint32_t>(bd), plan.q_rows, 0, 0, 0);
                    } else {
                        rt_prefill_moe_w2_p16b_kernel<128, false, true, false><<<sms, 512, 65536>>>(
                            d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot,
                            d_exp_offs, d_act_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_out_band, d_ticket, d_loc_bd, d_work_ctr + (ci++),
                            H, nt0, cur_nt, plan.band_cols, bd * plan.band_cols, true, cur_nt,
                            d_ds, static_cast<uint32_t>(bd), plan.q_rows, 0, 0, 0);
                    }
                }
            }
        };

        const float ms_p16b_40_nd = time_fn([&]() { run_p16b(40, false); });
        const float ms_p16b_46_nd = time_fn([&]() { run_p16b(46, false); });
        const float ms_p16b_46_d1 = time_fn([&]() { run_p16b(46, true);  });

        const float disc_delta_pct = (ms_p16b_46_nd - ms_p16b_46_d1) / ms_p16b_46_nd * 100.0f;
        std::printf("\n=== Cold-L2 384-Expert Silicon Benchmark (M=%d, H=%d, I_rank=%d, I_sh=%d, bands=%dx%d) ===\n",
                    M, H, I_rank, I_shared, plan.num_bands, plan.band_cols);
        std::printf("  BEFORE  (full d_shared_out + P13E 40SM + ring_stage_rs): %7.3f ms/L\n", ms_base);
        std::printf("  STEP 1  (In-Band shared_w2 + P13E 40SM + ring_stage_rs): %7.3f ms/L  (%+.3f ms/L)\n",
                    ms_inband, ms_inband - ms_base);
        std::printf("  STEP 2  (P16B Direct-MR 40SM, DISCARD=0)               : %7.3f ms/L  (%+.3f ms/L)\n",
                    ms_p16b_40_nd, ms_p16b_40_nd - ms_base);
        std::printf("  AFTER   (P16B Direct-MR 46SM, DISCARD=0)               : %7.3f ms/L  (%+.3f ms/L = %+.1f%%)\n",
                    ms_p16b_46_nd, ms_p16b_46_nd - ms_base, (ms_p16b_46_nd - ms_base) / ms_base * 100.0f);
        std::printf("  DISCARD (P16B Direct-MR 46SM, DISCARD=1)               : %7.3f ms/L  (vs DISCARD=0: %+.3f ms/L = %+.2f%%)\n",
                    ms_p16b_46_d1, ms_p16b_46_d1 - ms_p16b_46_nd, -disc_delta_pct);

        CHECK_CUDA(cudaEventDestroy(e0));
        CHECK_CUDA(cudaEventDestroy(e1));
    }

    void destroy() {
        cudaFree(d_w2_pool); cudaFree(d_s2_pool); cudaFree(d_w2_ptrs); cudaFree(d_s2_ptrs);
        cudaFree(d_sh_w2); cudaFree(d_sh_s2); cudaFree(d_sh_act); cudaFree(d_sh_asc); cudaFree(d_sh_out);
        cudaFree(d_moe_act); cudaFree(d_moe_sc); cudaFree(d_exp_rows); cudaFree(d_pair_slot);
        cudaFree(d_exp_offs); cudaFree(d_act_exp); cudaFree(d_tile_ei); cudaFree(d_tile_moff); cudaFree(d_num_tiles);
        cudaFree(d_out_band); cudaFree(d_ticket); cudaFree(d_work_ctr);
        cudaFree(d_ref_out); cudaFree(d_cand_loc);
        cudaFree(d_ref_bf16_bands); cudaFree(d_ref_bf16_a); cudaFree(d_ref_bf16_b);
        cudaFree(d_cand_bf16_a); cudaFree(d_cand_bf16_b);
        cudaFree(d_ds);
        for (uint32_t s = 0u; s < kRingSlots; ++s) cudaFreeHost(h_tx_slab[s]);
        cudaFreeHost(h_ref_tx_slab);
        cudaFreeHost(h_ctrl);
        for (int k = 0; k < 3; ++k) cudaFree(d_rx_peer[k]);
        cudaFree(d_l2_flush); cudaFree(d_diffs);
    }
};

} // namespace
} // namespace ds41::runtime

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Pass 16B GB10 GPU Verification & Benchmark on %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    ds41::runtime::SyntheticMoeState st;
    st.init();

    std::printf("\n--- Part 1: 0-ULP Bit-Exact Parity (Local Quarter + All 3 Remote TX MR Quarters + Stitch-Free BF16 RS) ---\n");
    // Standard M = 4096, 8192, 16384 across all 4 ranks!
    for (int r = 0; r < 4; ++r) {
        st.verify_case(4096,  0, 0, r, true,  false);
        st.verify_case(4096,  0, 0, r, true,  true);
        st.verify_case(8192,  0, 0, r, true,  false);
        st.verify_case(16384, 0, 0, r, true,  false);
        st.verify_case(16384, 0, 0, r, true,  true);
    }
    // No-shared parity (shared_replicated rank != 0!)
    st.verify_case(8192, 0, 0, 1, false, false);
    st.verify_case(8192, 0, 0, 2, false, true);

    // Odd M (M % 4 != 0) across all 4 ranks (tests Rank 3 tail padding zeroing!)
    for (int r = 0; r < 4; ++r) {
        st.verify_case(4097, 0, 0, r, true, false);
        st.verify_case(8193, 0, 0, r, true, true);
        st.verify_case(8195, 0, 0, r, true, false);
    }

    // Mode 1 Split-AB across all 4 ranks!
    for (int r = 0; r < 4; ++r) {
        st.verify_case(8192,  4096, 4096, r, true, false);
        st.verify_case(16384, 8192, 8192, r, true, true);
    }

    std::printf("\n--- Part 2: Real 384-Expert Cold-L2 Silicon Benchmark (BEFORE vs AFTER) ---\n");
    st.benchmark_cold_l2(4096,  8);
    st.benchmark_cold_l2(8192,  8);
    st.benchmark_cold_l2(16384, 6);

    st.destroy();
    std::printf("\nALL PASS 16B GPU 0-ULP TESTS & BENCHMARKS PASSED!\n");
    return 0;
}
