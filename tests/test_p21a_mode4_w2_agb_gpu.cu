// ============================================================================
// tests/test_p21a_mode4_w2_agb_gpu.cu — Pass 21A GB10 (sm_121a) 0-ULP Parity
//   & Cold-L2 384-Expert Silicon Benchmark for Mode-4 (H16=1):
//     1. Asymmetric (Ma=9344, Mb=7040) Unified 16K W2 (20x256, 4 MiB/peer) +
//        Hoisted shared_w2(A) + Hybrid L2-Hot In-Band shared_w2(B)
//     2. Odd-M Asymmetric (Ma=9344, Mb=6869, M=16213) Unified W2 + Hybrid Shared-W2
//     3. Split Mode-4 W2 (Ma=9344, Mb=7040) with Hoisted shared_w2(A)
//     4. Cold-L2 384-expert A/B (Zipf-0.85 & Uniform) vs Mode-4 Baseline (8192+8192)
//
// Compile on GB10 (spark-01 / spark-02):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        tests/test_p21a_mode4_w2_agb_gpu.cu -o build/test_p21a_mode4_w2_agb_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_pingpong.hpp"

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
    __nv_fp8_e4m3 f8; *reinterpret_cast<uint8_t*>(&f8) = b; return float(f8);
}
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v); return *reinterpret_cast<uint8_t*>(&f8);
}
__device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    float sign = (s < 0.0f) ? -1.0f : 1.0f;
    float mag = fabsf(s);
    float q = (mag <= 0.25f) ? 0.0f : (mag < 0.75f) ? 0.5f : (mag <= 1.25f) ? 1.0f :
              (mag < 1.75f) ? 1.5f : (mag <= 2.5f) ? 2.0f : (mag < 3.5f) ? 3.0f :
              (mag <= 5.0f) ? 4.0f : 6.0f;
    return sign * q;
}
__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
}
__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
    uint16_t v16 = v; asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(ptr), "h"(v16), "l"(pol));
}
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(pol) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
}
__device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory"); return v;
}
__device__ __forceinline__ void dev_st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}
__device__ __forceinline__ void dev_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{%15,%16},%17,{%18,%19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_w2_direct_mr.cuh"

__global__ void fill_fp8_k(uint8_t* ptr, size_t n, uint32_t seed) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}
__global__ void fill_u8_k(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}
__global__ void fill_f32_k(float* ptr, size_t n, uint32_t seed) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h = (h ^ (h >> 16)) * 2246822519u;
        int32_t sv = static_cast<int32_t>(h >> 8) - (1 << 23);
        ptr[i] = static_cast<float>(sv) * 1e-6f;
    }
}
__global__ void flush_l2_k(uint4* buf, size_t n_u4, uint32_t val) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        buf[i] = make_uint4(val, val + 1u, val + 2u, val + 3u);
    }
}
__global__ void count_u32_diffs_k(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* d_diffs) {
    unsigned long long loc = 0ull;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(d_diffs, loc);
}
__global__ void count_u16_diffs_k(const uint16_t* a, const uint16_t* b, size_t n, unsigned long long* d_diffs) {
    unsigned long long loc = 0ull;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(d_diffs, loc);
}

struct P21aGpuHarness {
    static constexpr int H        = ds41::kHiddenSize;       // 5120
    static constexpr int I_rank   = ds41::kMoeInterPerRank;  // 576
    static constexpr int I_shared = ds41::kMoeInterPerRank;  // 576
    static constexpr int E        = ds41::kNumRoutedExperts; // 384
    static constexpr int max_M    = 16384 + 4;
    static constexpr int max_pairs = max_M * ds41::kTopK;

    uint8_t *d_w2_pool = nullptr, *d_s2_pool = nullptr;
    uint8_t **d_w2_ptrs = nullptr, **d_s2_ptrs = nullptr;
    uint8_t *d_sh_w2 = nullptr, *d_sh_s2 = nullptr, *d_sh_act = nullptr, *d_sh_asc = nullptr;
    float   *d_sh_out = nullptr;
    uint8_t *d_moe_act = nullptr, *d_moe_sc = nullptr, *d_pair_slot = nullptr;
    int32_t *d_exp_rows = nullptr, *d_exp_offs = nullptr, *d_exp_mid = nullptr, *d_act_exp = nullptr;
    int32_t *d_tile_ei = nullptr, *d_tile_moff = nullptr, *d_num_tiles = nullptr;

    float    *d_out_band = nullptr, *d_ref_loc = nullptr, *d_cand_loc = nullptr;
    uint32_t *d_ticket = nullptr, *d_work_ctr = nullptr;
    __nv_bfloat16 *d_ref_bf16_a = nullptr, *d_ref_bf16_b = nullptr;
    __nv_bfloat16 *d_cand_bf16_a = nullptr, *d_cand_bf16_b = nullptr;

    ds41::comm::GpuDirectRingControl *h_ctrl = nullptr, *d_ctrl = nullptr;
    ds41::comm::GpuRingDevState      *d_ds   = nullptr;
    static constexpr uint32_t kRingSlots = ds41::comm::kGpuDirectRingSlots;
    uint8_t *h_tx_slab[kRingSlots]{}, *d_tx_slab[kRingSlots]{};
    float   *d_rx_peer[3]{};
    uint4   *d_l2_flush = nullptr;
    unsigned long long *d_diffs = nullptr;

    std::vector<int32_t> h_offs_, h_mid_;
    int h_num_act_ = 0;

    void init() {
        const size_t w2e = static_cast<size_t>(H) * (I_rank / 2);
        const size_t s2e = static_cast<size_t>(H) * (I_rank / 32);
        CHECK_CUDA(cudaMalloc(&d_w2_pool, static_cast<size_t>(E) * w2e));
        CHECK_CUDA(cudaMalloc(&d_s2_pool, static_cast<size_t>(E) * s2e));
        CHECK_CUDA(cudaMalloc(&d_w2_ptrs, static_cast<size_t>(E) * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s2_ptrs, static_cast<size_t>(E) * sizeof(uint8_t*)));
        std::vector<uint8_t*> wp(E), sp(E);
        for (int e = 0; e < E; ++e) { wp[e] = d_w2_pool + static_cast<size_t>(e) * w2e; sp[e] = d_s2_pool + static_cast<size_t>(e) * s2e; }
        CHECK_CUDA(cudaMemcpy(d_w2_ptrs, wp.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_ptrs, sp.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        fill_u8_k<<<256, 256>>>(d_w2_pool, static_cast<size_t>(E) * w2e, 0x12345678u, 0xFFu, 0u);
        fill_u8_k<<<128, 256>>>(d_s2_pool, static_cast<size_t>(E) * s2e, 0x23456789u, 7u, 122u);

        CHECK_CUDA(cudaMalloc(&d_sh_w2,  static_cast<size_t>(H) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_s2,  static_cast<size_t>(H) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_act, static_cast<size_t>(max_M) * I_shared));
        CHECK_CUDA(cudaMalloc(&d_sh_asc, static_cast<size_t>(max_M) * (I_shared / 32)));
        CHECK_CUDA(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * H * sizeof(float)));
        fill_fp8_k<<<128, 256>>>(d_sh_w2,  static_cast<size_t>(H) * I_shared, 0x3456789Au);
        fill_u8_k<<<64, 256>>>  (d_sh_s2,  static_cast<size_t>(H) * (I_shared / 32), 0x456789ABu, 7u, 122u);
        fill_fp8_k<<<128, 256>>>(d_sh_act, static_cast<size_t>(max_M) * I_shared, 0x56789ABCu);
        fill_u8_k<<<64, 256>>>  (d_sh_asc, static_cast<size_t>(max_M) * (I_shared / 32), 0x6789ABCDu, 7u, 122u);

        CHECK_CUDA(cudaMalloc(&d_moe_act, static_cast<size_t>(max_pairs) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_moe_sc,  static_cast<size_t>(max_pairs) * (I_rank / 32)));
        fill_fp8_k<<<256, 256>>>(d_moe_act, static_cast<size_t>(max_pairs) * I_rank, 0x789ABCDEu);
        fill_u8_k<<<128, 256>>> (d_moe_sc,  static_cast<size_t>(max_pairs) * (I_rank / 32), 0x89ABCDEFu, 7u, 122u);

        CHECK_CUDA(cudaMalloc(&d_exp_rows,  static_cast<size_t>(max_pairs) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pair_slot, static_cast<size_t>(max_pairs)));
        CHECK_CUDA(cudaMalloc(&d_exp_offs,  static_cast<size_t>(E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_exp_mid,   static_cast<size_t>(E + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_act_exp,   static_cast<size_t>(E) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_ei,   4096u * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_moff, 4096u * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));

        CHECK_CUDA(cudaMalloc(&d_out_band, static_cast<size_t>(max_M) * 1024u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ticket,   static_cast<size_t>(max_M) * 20u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_work_ctr, 32u * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ref_loc,  static_cast<size_t>(max_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cand_loc, static_cast<size_t>(max_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_ticket, 0, static_cast<size_t>(max_M) * 20u * sizeof(uint32_t)));

        const size_t max_qr = static_cast<size_t>((max_M + 3) / 4);
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_a,  max_qr * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ref_bf16_b,  max_qr * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_a, max_qr * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cand_bf16_b, max_qr * H * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaHostAlloc(&h_ctrl, sizeof(ds41::comm::GpuDirectRingControl), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            CHECK_CUDA(cudaHostAlloc(&h_tx_slab[s], ds41::comm::kRingSlotTxBytes, cudaHostAllocMapped));
            CHECK_CUDA(cudaHostGetDevicePointer(&d_tx_slab[s], h_tx_slab[s], 0));
        }
        for (int k = 0; k < 3; ++k) {
            CHECK_CUDA(cudaMalloc(&d_rx_peer[k], ds41::comm::kRingSlotRxBytes));
            fill_f32_k<<<128, 256>>>(d_rx_peer[k], ds41::comm::kRingSlotRxBytes / sizeof(float), 0xA0000000u + k * 0x1111111u);
        }
        CHECK_CUDA(cudaMalloc(&d_l2_flush, 64u * 1024u * 1024u));
        CHECK_CUDA(cudaMalloc(&d_diffs, sizeof(unsigned long long)));
        CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void setup_ring(int self_rank) {
        std::memset(h_ctrl, 0, sizeof(*h_ctrl));
        h_ctrl->self_rank = static_cast<uint32_t>(self_rank);
        h_ctrl->world_size = 4u;
        h_ctrl->num_slots = 3u;
        h_ctrl->direct_mr_enabled = 1u;
        ds41::comm::GpuRingDevState h_ds{};
        h_ds.self_rank = static_cast<uint32_t>(self_rank);
        h_ds.direct_mr_enabled = 1u;
        h_ds.rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            h_ctrl->slots[s].tx_buf = h_tx_slab[s];
            h_ctrl->slots[s].dev_tx_buf = d_tx_slab[s];
            h_ctrl->slots[s].tx_capacity_bytes = ds41::comm::kRingSlotTxBytes;
            h_ctrl->slots[s].rx_capacity_bytes = ds41::comm::kRingSlotRxBytes;
            h_ds.tx_buf[s] = d_tx_slab[s];
            for (int k = 0; k < 3; ++k) {
                h_ctrl->slots[s].dev_rx_buf[k] = reinterpret_cast<uint8_t*>(d_rx_peer[k]);
                h_ds.rx_buf[s][k] = reinterpret_cast<uint8_t*>(d_rx_peer[k]);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
    }

    void build_ab_csr(int M, int Ma, bool zipf, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<double> cdf(E);
        double sum = 0.0;
        for (int e = 0; e < E; ++e) { sum += zipf ? (1.0 / std::pow(e + 1.0, 0.85)) : 1.0; cdf[e] = sum; }
        for (int e = 0; e < E; ++e) cdf[e] /= sum;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<std::vector<std::pair<int32_t, uint8_t>>> la(E), lb(E);
        std::vector<int> pk(ds41::kTopK);
        for (int tok = 0; tok < M; ++tok) {
            int c = 0;
            while (c < ds41::kTopK) {
                int e = zipf ? static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin())
                             : static_cast<int>(rng() % E);
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < c; ++j) if (pk[j] == e) { dup = true; break; }
                if (!dup) pk[c++] = e;
            }
            std::sort(pk.begin(), pk.end());
            for (int sl = 0; sl < ds41::kTopK; ++sl) {
                ((tok < Ma) ? la[pk[sl]] : lb[pk[sl]]).push_back({tok, static_cast<uint8_t>(sl)});
            }
        }
        h_offs_.assign(E + 1, 0);
        h_mid_.assign(E + 1, 0);
        std::vector<int32_t> ha(E, 0), hr;
        std::vector<uint8_t> hs;
        int ei = 0;
        for (int e = 0; e < E; ++e) {
            if (la[e].empty() && lb[e].empty()) continue;
            ha[ei] = e;
            h_offs_[ei] = static_cast<int32_t>(hr.size());
            for (auto& kv : la[e]) { hr.push_back(kv.first); hs.push_back(kv.second); }
            h_mid_[ei] = static_cast<int32_t>(hr.size());
            for (auto& kv : lb[e]) { hr.push_back(kv.first); hs.push_back(kv.second); }
            ++ei;
        }
        for (int j = ei; j <= E; ++j) h_offs_[j] = h_mid_[j] = static_cast<int32_t>(hr.size());
        h_num_act_ = ei;
        CHECK_CUDA(cudaMemcpy(d_exp_offs, h_offs_.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_exp_mid,  h_mid_.data(),  (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act_exp,  ha.data(),      E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_exp_rows, hr.data(),      hr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pair_slot, hs.data(),     hs.size(), cudaMemcpyHostToDevice));
    }

    void upload_tiles(const std::vector<int32_t>& starts, const std::vector<int32_t>& ends) {
        std::vector<int32_t> tei, tmo;
        for (int ei = 0; ei < h_num_act_; ++ei) {
            int cnt = ends[ei] - starts[ei];
            for (int mo = 0; mo < cnt; mo += 128) { tei.push_back(ei); tmo.push_back(mo); }
        }
        int nt = static_cast<int>(tei.size());
        CHECK_CUDA(cudaMemcpy(d_tile_ei, tei.data(), nt * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_moff, tmo.data(), nt * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_num_tiles, &nt, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void run_sh_slice(int m_off, int m_cnt, int ncols, int woff, float* dst, int c_stride, bool ev_last) {
        dim3 g((ncols + 127) / 128, (m_cnt + 63) / 64, 1);
        rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<g, 256>>>(
            d_sh_act + static_cast<size_t>(m_off) * I_shared,
            d_sh_asc + static_cast<size_t>(m_off) * (I_shared / 32),
            d_sh_w2, d_sh_s2, dst,
            m_cnt, ncols, I_shared, woff, 0, I_shared, I_shared, 0, c_stride, 0, 0, nullptr, nullptr, ev_last);
    }

    unsigned long long count_u32_diffs(const float* a, const float* b, size_t n) {
        CHECK_CUDA(cudaMemset(d_diffs, 0, sizeof(unsigned long long)));
        count_u32_diffs_k<<<128, 256>>>(reinterpret_cast<const uint32_t*>(a), reinterpret_cast<const uint32_t*>(b), n, d_diffs);
        unsigned long long out = 0;
        CHECK_CUDA(cudaMemcpy(&out, d_diffs, sizeof(out), cudaMemcpyDeviceToHost));
        return out;
    }

    unsigned long long count_u16_diffs(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
        CHECK_CUDA(cudaMemset(d_diffs, 0, sizeof(unsigned long long)));
        count_u16_diffs_k<<<128, 256>>>(reinterpret_cast<const uint16_t*>(a), reinterpret_cast<const uint16_t*>(b), n, d_diffs);
        unsigned long long out = 0;
        CHECK_CUDA(cudaMemcpy(&out, d_diffs, sizeof(out), cudaMemcpyDeviceToHost));
        return out;
    }

    void verify_unified_hybrid_0ulp(int M, int Ma, int self_rank) {
        const int Mb = M - Ma;
        const auto plan = ds41::prefill_p16b::plan_h16_unified_w2_bands(
            M, H, ds41::comm::kRingSlotRxBytes, Ma, Mb, 0);
        CHECK_TRUE(plan.valid && plan.num_bands == 20, "unified plan must be 20x256");

        build_ab_csr(M, Ma, /*zipf=*/true, 100u + static_cast<uint32_t>(M + self_rank));
        std::vector<int32_t> ho_next(h_offs_.begin() + 1, h_offs_.end());
        upload_tiles(h_offs_, ho_next);

        // Reference: Unified 16K inline shared_w2 for ALL M tokens (Pass 16B canonical!)
        setup_ring(self_rank);
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ref_bf16_a, 0, static_cast<size_t>(plan.split_ma_sp) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_ref_bf16_b, 0, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(__nv_bfloat16)));
        for (int bd = 0; bd < plan.num_bands; ++bd) {
            const uint32_t sidx = static_cast<uint32_t>(bd) % kRingSlots;
            h_ctrl->slots[sidx].send_done_seq = static_cast<uint64_t>(bd);
            float* loc = d_ref_loc + static_cast<size_t>(bd) * plan.q_elems;
            ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                d_ctrl, d_ds, static_cast<uint32_t>(bd), plan.q_elems,
                plan.pad_zero_start_elem, plan.pad_zero_count, loc, plan.pad_rank_mask);
            run_sh_slice(0, M, 256, bd * 256, d_out_band, 256, true);
            rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<46, 512, 65536>>>(
                d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot, d_exp_offs, d_act_exp,
                d_tile_ei, d_tile_moff, d_num_tiles, d_w2_ptrs, d_s2_ptrs, nullptr,
                nullptr, d_out_band, d_ticket, loc, d_work_ctr + bd,
                H, bd, 1, plan.band_cols, bd * plan.band_cols, true, 1,
                d_ds, static_cast<uint32_t>(bd), plan.q_rows,
                plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                plan.q_elems, sizeof(float), 0u, d_ds);
            ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                d_ctrl, loc, d_ref_bf16_a, d_ref_bf16_b, plan.q_elems,
                H, plan.band_cols, bd * plan.band_cols, plan.split_ma_sp, 0ull, d_ds);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Candidate (Pass 21A): Hoisted shared_w2(A) into d_sh_out[0..Ma) + Hybrid L2-hot In-Band shared_w2(B)!
        setup_ring(self_rank);
        CHECK_CUDA(cudaMemset(d_work_ctr, 0, 32 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_cand_bf16_a, 0, static_cast<size_t>(plan.split_ma_sp) * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_cand_bf16_b, 0, static_cast<size_t>(plan.split_mb_sp) * H * sizeof(__nv_bfloat16)));
        run_sh_slice(0, Ma, H, 0, d_sh_out, H, false); // Hoisted inside WAIT_moe_ag_B!
        for (int bd = 0; bd < plan.num_bands; ++bd) {
            const uint32_t sidx = static_cast<uint32_t>(bd) % kRingSlots;
            h_ctrl->slots[sidx].send_done_seq = static_cast<uint64_t>(bd);
            float* loc = d_cand_loc + static_cast<size_t>(bd) * plan.q_elems;
            ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(
                d_ctrl, d_ds, static_cast<uint32_t>(bd), plan.q_elems,
                plan.pad_zero_start_elem, plan.pad_zero_count, loc, plan.pad_rank_mask);
            run_sh_slice(Ma, Mb, 256, bd * 256, d_out_band + static_cast<size_t>(Ma) * 256u, 256, true);
            rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<46, 512, 65536>>>(
                d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot, d_exp_offs, d_act_exp,
                d_tile_ei, d_tile_moff, d_num_tiles, d_w2_ptrs, d_s2_ptrs, nullptr,
                d_sh_out, d_out_band, d_ticket, loc, d_work_ctr + bd,
                H, bd, 1, plan.band_cols, bd * plan.band_cols, true, 1,
                d_ds, static_cast<uint32_t>(bd), plan.q_rows,
                plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp,
                0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, Ma);
            ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1>>>(
                d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                plan.q_elems, sizeof(float), 0u, d_ds);
            ds41::comm::ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<<<4, 256>>>(
                d_ctrl, loc, d_cand_bf16_a, d_cand_bf16_b, plan.q_elems,
                H, plan.band_cols, bd * plan.band_cols, plan.split_ma_sp, 0ull, d_ds);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const unsigned long long loc_d = count_u32_diffs(d_ref_loc, d_cand_loc, static_cast<size_t>(plan.num_bands) * plan.q_elems);
        const unsigned long long bfa_d = count_u16_diffs(d_ref_bf16_a, d_cand_bf16_a, static_cast<size_t>(plan.split_ma_sp) * H);
        const unsigned long long bfb_d = count_u16_diffs(d_ref_bf16_b, d_cand_bf16_b, static_cast<size_t>(plan.split_mb_sp) * H);
        std::printf("  [0-ULP] M=%5d (Ma=%4d Mb=%4d) rank=%d | loc_diff=%llu bf16_a=%llu bf16_b=%llu\n",
                    M, Ma, Mb, self_rank, loc_d, bfa_d, bfb_d);
        CHECK_TRUE(loc_d == 0ull && bfa_d == 0ull && bfb_d == 0ull, "Pass 21A Unified+HybridShared must be 0-ULP exact!");
    }

    void benchmark_mode4_ab(bool zipf, int iters = 6) {
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        auto tm = [&](auto&& fn) -> float {
            for (int w = 0; w < 2; ++w) { flush_l2_k<<<128, 256>>>(d_l2_flush, 64u*1024*1024/16, w+1); fn(); }
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> ts;
            for (int it = 0; it < iters; ++it) {
                flush_l2_k<<<128, 256>>>(d_l2_flush, 64u*1024*1024/16, 100+it);
                CHECK_CUDA(cudaEventRecord(e0)); fn(); CHECK_CUDA(cudaEventRecord(e1));
                CHECK_CUDA(cudaEventSynchronize(e1));
                float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return ts[iters / 2];
        };

        auto run_split_half = [&](int m_cur, int tok_sub, int sh_off, const int32_t* starts, const int32_t* ends, bool inl) {
            setup_ring(0);
            cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t));
            int qrows = m_cur / 4;
            size_t qel = static_cast<size_t>(qrows) * 512u;
            for (int bd = 0; bd < 10; ++bd) {
                int sm = (bd == 0) ? 48 : 46;
                float* loc = d_cand_loc + static_cast<size_t>(bd) * qel;
                ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(d_ctrl, d_ds, static_cast<uint32_t>(bd), qel);
                if (inl) run_sh_slice(sh_off, m_cur, 512, bd * 512, d_out_band, 512, true);
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm, 512, 65536>>>(
                    d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot, starts, d_act_exp,
                    d_tile_ei, d_tile_moff, d_num_tiles, d_w2_ptrs, d_s2_ptrs, nullptr,
                    inl ? nullptr : (d_sh_out + static_cast<size_t>(sh_off) * H),
                    d_out_band, d_ticket, loc, d_work_ctr + bd,
                    H, bd * 2, 2, 512, bd * 512, inl, 2, d_ds, static_cast<uint32_t>(bd), qrows,
                    0, 0, 0, 0u, 0u, nullptr, nullptr, ends, tok_sub, m_cur);
            }
        };

        // 1. Mode 4 Baseline: 8192 + 8192 Split W2 (10x512 inline)
        build_ab_csr(16384, 8192, zipf, 777u);
        std::vector<int32_t> ho8_next(h_offs_.begin() + 1, h_offs_.end());
        upload_tiles(h_offs_, h_mid_);
        const float ms_base_a = tm([&]() { run_split_half(8192, 0, 0, d_exp_offs, d_exp_mid, true); });
        upload_tiles(h_mid_, ho8_next);
        const float ms_base_b = tm([&]() { run_split_half(8192, 8192, 8192, d_exp_mid, d_exp_offs + 1, true); });
        const float ms_base_w2 = ms_base_a + ms_base_b;

        // 2. Pass 21A Asymmetric (Ma=9344, Mb=7040)
        build_ab_csr(16384, 9344, zipf, 777u);
        std::vector<int32_t> ho9_next(h_offs_.begin() + 1, h_offs_.end());
        const float ms_sh_a_hoisted = tm([&]() { run_sh_slice(0, 9344, H, 0, d_sh_out, H, false); });

        // 2a. Split W2 (DS41_H16_UNIFIED_W2=0): A hoisted + B inline
        upload_tiles(h_offs_, h_mid_);
        const float ms_split_a = tm([&]() { run_split_half(9344, 0, 0, d_exp_offs, d_exp_mid, false); });
        upload_tiles(h_mid_, ho9_next);
        const float ms_split_b = tm([&]() { run_split_half(7040, 9344, 9344, d_exp_mid, d_exp_offs + 1, true); });
        const float ms_split_w2 = ms_split_a + ms_split_b;

        // 2b. Unified 16K W2 (DS41_H16_UNIFIED_W2=1, DEFAULT): 20x256 + Hybrid Shared-W2!
        upload_tiles(h_offs_, ho9_next);
        const float ms_u16_hyb20 = tm([&]() {
            setup_ring(0);
            cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t));
            for (int bd = 0; bd < 20; ++bd) {
                int sm = (bd == 0) ? 48 : 46;
                float* loc = d_cand_loc + static_cast<size_t>(bd) * 4096u * 256u;
                ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32>>>(d_ctrl, d_ds, static_cast<uint32_t>(bd), 4096ull * 256u);
                run_sh_slice(9344, 7040, 256, bd * 256, d_out_band + 9344ull * 256u, 256, true);
                rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm, 512, 65536>>>(
                    d_moe_act, d_moe_sc, d_exp_rows, d_pair_slot, d_exp_offs, d_act_exp,
                    d_tile_ei, d_tile_moff, d_num_tiles, d_w2_ptrs, d_s2_ptrs, nullptr,
                    d_sh_out, d_out_band, d_ticket, loc, d_work_ctr + bd,
                    H, bd, 1, 256, bd * 256, true, 1, d_ds, static_cast<uint32_t>(bd), 4096,
                    9344, 2336, 1760, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, -1, 9344);
            }
        });

        std::printf("\n=== Pass 21A Cold-L2 384-Expert Benchmark (M=16384, %s, Direct-MR 46SM) ===\n",
                    zipf ? "Zipf-0.85" : "Uniform");
        std::printf("  BEFORE (8192+8192 Split 10x512 inl)         : %6.3f ms/L  (20L = %6.1f ms)\n",
                    ms_base_w2, ms_base_w2 * 20.0f);
        std::printf("  P21A Split  (9344+7040, sh_A=%.3f hidden!)  : %6.3f ms/L  (20L = %6.1f ms, W2 delta = %+6.1f ms)\n",
                    ms_sh_a_hoisted, ms_split_w2, ms_split_w2 * 20.0f, (ms_split_w2 - ms_base_w2) * 20.0f);
        std::printf("  P21A Unif20 (9344+7040, 20x256 HybSh, DEF!) : %6.3f ms/L  (20L = %6.1f ms, W2 delta = %+6.1f ms)\n",
                    ms_u16_hyb20, ms_u16_hyb20 * 20.0f, (ms_u16_hyb20 - ms_base_w2) * 20.0f);

        CHECK_CUDA(cudaEventDestroy(e0));
        CHECK_CUDA(cudaEventDestroy(e1));
    }

    void destroy() {
        cudaFree(d_w2_pool); cudaFree(d_s2_pool); cudaFree(d_w2_ptrs); cudaFree(d_s2_ptrs);
        cudaFree(d_sh_w2); cudaFree(d_sh_s2); cudaFree(d_sh_act); cudaFree(d_sh_asc); cudaFree(d_sh_out);
        cudaFree(d_moe_act); cudaFree(d_moe_sc); cudaFree(d_exp_rows); cudaFree(d_pair_slot);
        cudaFree(d_exp_offs); cudaFree(d_exp_mid); cudaFree(d_act_exp);
        cudaFree(d_tile_ei); cudaFree(d_tile_moff); cudaFree(d_num_tiles);
        cudaFree(d_out_band); cudaFree(d_ticket); cudaFree(d_work_ctr);
        cudaFree(d_ref_loc); cudaFree(d_cand_loc);
        cudaFree(d_ref_bf16_a); cudaFree(d_ref_bf16_b); cudaFree(d_cand_bf16_a); cudaFree(d_cand_bf16_b);
        cudaFree(d_ds);
        for (uint32_t s = 0u; s < kRingSlots; ++s) cudaFreeHost(h_tx_slab[s]);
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
    std::printf("Pass 21A Mode-4 GPU Verification & Benchmark on %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    ds41::runtime::P21aGpuHarness st;
    st.init();

    std::printf("\n--- Part 1: 0-ULP Bit-Exact Parity (All 4 Ranks, Asymmetric 9344+7040 & Odd 9344+6869) ---\n");
    for (int r = 0; r < 4; ++r) {
        st.verify_unified_hybrid_0ulp(16384, 9344, r);
        st.verify_unified_hybrid_0ulp(16213, 9344, r);
    }

    std::printf("\n--- Part 2: Cold-L2 384-Expert Silicon Benchmark ---\n");
    st.benchmark_mode4_ab(/*zipf=*/true, 6);
    st.benchmark_mode4_ab(/*zipf=*/false, 5);

    st.destroy();
    std::printf("\nALL PASS 21A GPU 0-ULP PARITY TESTS & BENCHMARKS PASSED!\n");
    return 0;
}
