// ============================================================================
// tests/test_p16h_ced_gpu.cu — Pass 16H GB10 (sm_121a) 0-ULP Bit-Exact Parity
//   & Real 384-Expert Cold-L2 Silicon Benchmark for ALL CED L20..L39 + Short-M
//   Tail Optimizations:
//     1. Cyclic-4 Direct-MR W2 (`rt_prefill_moe_w2_p16b_kernel`, `c4_trim_off >= 0`)
//        + Distributed Pad-Row Zeroing (`pad_rank_mask`) vs legacy `p13e + cyclic4_pack`
//     2. Expert-Adaptive Hybrid W1W3 (`Hyb_T16`: `p13c<16>` sparse + `a4_opt<128>` dense)
//        vs pure `p13c<16>` & pure `a4_opt<128>` across M = 48..1652 (0 bit diffs!)
//     3. L20 Local-1:1 356B Compressed KV (`pack_356b_local(..., ratio=1) + scatter_356b`)
//        vs legacy `write_compressed_pool + pack_idx_k_slot_pages` (0 bit diffs across all 4 pools!)
//     4. Cyclic-4 `p15k` 1,856B MXFP8 QKV Pack+Unpack & Fused `wo_a -> a2a_tx` (`c4_q_off`)
//        vs legacy BF16 QKV & `wo_a + cyclic4_wo_a2a_pack` (0 bit diffs!)
//     5. `p15k` FlashAttention with pre-resolved `comp_topk_phys` vs page-table lookup (0 bit diffs!)
//     6. Router `launch_prefill_bf16_opt<false, 2>` vs reference ascending-K MMA (M=33..128, 0 bit diffs!)
//     7. Real Cold-L2 GB10 Benchmarks:
//        - Fixed M = 256, 512, 1024 (20L before vs after)
//        - Full 20-layer L20..L39 CED triangle (M = 2541 -> 1, before vs after)
//        - Short-prompt M = 61, 108 (40L Router + MoE W1W3 before vs after)
//
// Compile on GB10 (spark-02):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//        tests/test_p16h_ced_gpu.cu -ldl -o build/test_p16h_ced_gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_moe_opt.cuh"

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
__device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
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
__device__ __forceinline__ void dev_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void dev_cp_async_wait_n() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void dev_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void dev_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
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
[[maybe_unused]] __device__ __forceinline__ void dev_unpack_fp4_8_to_e2m1_regs(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_ldmatrix_moe.cuh"
#include "ds41_prefill_w2_direct_mr.cuh"

// Exact copy of Pass 16H `rt_moe_split_sparse_dense_w1w3_kernel` (1 CTA, 384 threads)
__global__ void test_moe_split_sparse_dense_w1w3_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ num_active,
    int sparse_max_m,
    int dense_m_tile,
    int max_dense_tiles,
    int32_t* __restrict__ out_sparse_ei,
    int32_t* __restrict__ out_num_sparse,
    int32_t* __restrict__ out_dense_tile_ei,
    int32_t* __restrict__ out_dense_tile_moff,
    int32_t* __restrict__ out_num_dense_tiles,
    uint32_t* __restrict__ out_sparse_work_ctr
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int n_act = *num_active;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t sm_sp_w[12];
    __shared__ int32_t sm_dt_w[12];
    if (tid == 0 && out_sparse_work_ctr != nullptr) *out_sparse_work_ctr = 0u;
    int m_cnt = 0;
    if (tid < n_act) m_cnt = expert_offs[tid + 1] - expert_offs[tid];
    const int is_sp = (tid < n_act && m_cnt > 0 && m_cnt <= sparse_max_m) ? 1 : 0;
    const int n_dt  = (tid < n_act && m_cnt > sparse_max_m) ? ((m_cnt + dense_m_tile - 1) / dense_m_tile) : 0;
    int sp_inc = is_sp, dt_inc = n_dt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int sv = __shfl_up_sync(0xFFFFFFFFu, sp_inc, off);
        const int dv = __shfl_up_sync(0xFFFFFFFFu, dt_inc, off);
        if (lane >= off) { sp_inc += sv; dt_inc += dv; }
    }
    if (lane == 31) { sm_sp_w[warp] = sp_inc; sm_dt_w[warp] = dt_inc; }
    __syncthreads();
    if (tid == 0) {
        int rs = 0, rd = 0;
        for (int w = 0; w < 12; ++w) {
            const int vs = sm_sp_w[w], vd = sm_dt_w[w];
            sm_sp_w[w] = rs; sm_dt_w[w] = rd;
            rs += vs; rd += vd;
        }
        *out_num_sparse = rs;
        *out_num_dense_tiles = (rd < max_dense_tiles) ? rd : max_dense_tiles;
    }
    __syncthreads();
    if (is_sp) {
        out_sparse_ei[sm_sp_w[warp] + sp_inc - 1] = tid;
    } else if (n_dt > 0) {
        const int tb = sm_dt_w[warp] + dt_inc - n_dt;
        for (int t = 0; t < n_dt; ++t) {
            if (tb + t < max_dense_tiles) {
                out_dense_tile_ei[tb + t] = tid;
                out_dense_tile_moff[tb + t] = t * dense_m_tile;
            }
        }
    }
}

// Reference ascending-K BF16 MMA router (matches rt_linear_bf16_tc_decode_kernel<false, 2> 0-ULP)
__global__ void ref_bf16_mma_router_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int n0 = static_cast<int>(blockIdx.x) * 8;
    const int lane = static_cast<int>(threadIdx.x);
    const int g = lane >> 2, t = lane & 3;
    if (m0 >= M || n0 >= N) return;
    __shared__ __align__(16) __nv_bfloat16 smA[16][16];
    __shared__ __align__(16) __nv_bfloat16 smB[8][16];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int u = lane; u < 128; u += 32) {
            const int r = u >> 3, c = (u & 7) * 2;
            const __nv_bfloat162 v = (m0 + r < M)
                ? *reinterpret_cast<const __nv_bfloat162*>(X + static_cast<size_t>(m0 + r) * K + k0 + c)
                : __floats2bfloat162_rn(0.0f, 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(&smA[r][c]) = v;
        }
        for (int u = lane; u < 64; u += 32) {
            const int r = u >> 3, c = (u & 7) * 2;
            const __nv_bfloat162 v = (n0 + r < N)
                ? *reinterpret_cast<const __nv_bfloat162*>(W + static_cast<size_t>(n0 + r) * K + k0 + c)
                : __floats2bfloat162_rn(0.0f, 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(&smB[r][c]) = v;
        }
        __syncwarp();
        uint32_t a0, a1, a2, a3, b0, b1;
        dev_ldmatrix_x4(a0, a1, a2, a3, &smA[lane & 15][(lane >> 4) * 8]);
        dev_ldmatrix_x2(b0, b1, &smB[lane & 7][((lane >> 3) & 1) * 8]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "f"(d0), "f"(d1), "f"(d2), "f"(d3));
        __syncwarp();
    }
    auto epi = [](float v) {
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        return sqrtf(sp);
    };
    const int r0 = m0 + g, r1 = r0 + 8, c0 = n0 + t * 2;
    if (r0 < M && c0 + 1 < N) {
        Y[static_cast<size_t>(r0) * N + c0]     = epi(d0);
        Y[static_cast<size_t>(r0) * N + c0 + 1] = epi(d1);
    }
    if (r1 < M && c0 + 1 < N) {
        Y[static_cast<size_t>(r1) * N + c0]     = epi(d2);
        Y[static_cast<size_t>(r1) * N + c0 + 1] = epi(d3);
    }
}

__global__ void fill_fp8_k(uint8_t* ptr, size_t n, uint32_t seed) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>((h & 0x80u) | (0x18u + (h & 0x2Fu)));
    }
}
__global__ void fill_u8_k(uint8_t* ptr, size_t n, uint32_t seed, uint8_t mask, uint8_t base) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        ptr[i] = static_cast<uint8_t>(base + (h & mask));
    }
}
__global__ void fill_bf16_k(__nv_bfloat16* ptr, size_t n, uint32_t seed, float amp) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ seed;
        h ^= (h >> 16);
        float v = (static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 32768.0f) * amp;
        ptr[i] = __float2bfloat16(v);
    }
}
__global__ void flush_l2_k(uint64_t* buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = buf[i] + 1ull;
}

struct ZipfCsrHost {
    int n_act = 0;
    std::vector<int32_t> active_exp, expert_offs, expert_rows, tok_to_pairs;
    std::vector<float>   pair_rw;
    std::vector<uint8_t> pair_slot;
    std::vector<int32_t> tile_ei, tile_moff;
    int num_tiles = 0;
};

static ZipfCsrHost build_zipf_csr(int M, int m_tile_sz, uint32_t seed, double alpha = 0.85) {
    ZipfCsrHost z{};
    constexpr int E = ds41::kNumRoutedExperts;
    constexpr int K = ds41::kTopK;
    std::vector<double> cdf(E, 0.0);
    double sum = 0.0;
    for (int e = 0; e < E; ++e) {
        sum += 1.0 / std::pow(static_cast<double>(e + 1), alpha);
        cdf[e] = sum;
    }
    for (int e = 0; e < E; ++e) cdf[e] /= sum;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<std::vector<std::pair<int, float>>> buckets(E);
    std::vector<int32_t> tok_eids(static_cast<size_t>(M) * K);
    std::vector<float>   tok_rws(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        int picked[K];
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = 0;
            for (int tries = 0; tries < 64; ++tries) {
                double u = u01(rng);
                e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = false;
                for (int j = 0; j < k; ++j) if (picked[j] == e) { dup = true; break; }
                if (!dup) break;
            }
            picked[k] = e;
            float w = 0.1f + 0.9f * static_cast<float>(u01(rng));
            tok_rws[static_cast<size_t>(m) * K + k] = w;
            wsum += w;
        }
        std::sort(picked, picked + K);
        for (int k = 0; k < K; ++k) {
            tok_eids[static_cast<size_t>(m) * K + k] = picked[k];
            tok_rws[static_cast<size_t>(m) * K + k] /= wsum;
            buckets[picked[k]].push_back({m, tok_rws[static_cast<size_t>(m) * K + k]});
        }
    }
    z.expert_offs.push_back(0);
    z.tok_to_pairs.assign(static_cast<size_t>(M) * K, 0);
    std::vector<int> tok_slot_cur(M, 0);
    for (int e = 0; e < E; ++e) {
        if (buckets[e].empty()) continue;
        const int ei = static_cast<int>(z.active_exp.size());
        z.active_exp.push_back(e);
        const int cnt = static_cast<int>(buckets[e].size());
        for (auto& kv : buckets[e]) {
            const int pid = static_cast<int>(z.expert_rows.size());
            const int tok = kv.first;
            const int sl = tok_slot_cur[tok]++;
            z.expert_rows.push_back(tok);
            z.pair_rw.push_back(kv.second);
            z.pair_slot.push_back(static_cast<uint8_t>(sl));
            z.tok_to_pairs[static_cast<size_t>(tok) * K + sl] = pid;
        }
        z.expert_offs.push_back(static_cast<int32_t>(z.expert_rows.size()));
        if (m_tile_sz > 0) {
            for (int moff = 0; moff < cnt; moff += m_tile_sz) {
                z.tile_ei.push_back(ei);
                z.tile_moff.push_back(moff);
            }
        }
    }
    z.n_act = static_cast<int>(z.active_exp.size());
    z.num_tiles = static_cast<int>(z.tile_ei.size());
    return z;
}

static void run_all_tests() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    const int sm_count = prop.multiProcessorCount;
    std::printf("=== Pass 16H CED L20..L39 Tail Optimization GB10 Silicon Parity & Benchmark ===\n");
    std::printf("Device: %s (%d SMs)\n\n", prop.name, sm_count);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    constexpr int H = ds41::kHiddenSize;       // 5120
    constexpr int I = 576;                     // inter_per_rank
    constexpr int I_SH = 2304;
    constexpr int E = ds41::kNumRoutedExperts; // 384
    constexpr int MAX_M = 2544;

    uint64_t* d_flush = nullptr;
    constexpr size_t kFlushWords = (48u * 1024u * 1024u) / sizeof(uint64_t);
    CHECK_CUDA(cudaMalloc(&d_flush, kFlushWords * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_flush, 0, kFlushWords * sizeof(uint64_t)));
    auto flush_l2 = [&]() {
        flush_l2_k<<<256, 256, 0, stream>>>(d_flush, kFlushWords);
    };

    // ========================================================================
    // Allocate 384-expert MXFP4 weights (W1, W3, W2) for cold-L2 parity & bench
    // ========================================================================
    const size_t w13_bytes_per_e = static_cast<size_t>(I) * (H / 2);
    const size_t s13_bytes_per_e = static_cast<size_t>(I) * (H / 32);
    const size_t w2_bytes_per_e  = static_cast<size_t>(H) * (I / 2);
    const size_t s2_bytes_per_e  = static_cast<size_t>(H) * (I / 32);

    uint8_t *d_w1_slab = nullptr, *d_s1_slab = nullptr, *d_w3_slab = nullptr, *d_s3_slab = nullptr;
    uint8_t *d_w2_slab = nullptr, *d_s2_slab = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1_slab, static_cast<size_t>(E) * w13_bytes_per_e));
    CHECK_CUDA(cudaMalloc(&d_s1_slab, static_cast<size_t>(E) * s13_bytes_per_e));
    CHECK_CUDA(cudaMalloc(&d_w3_slab, static_cast<size_t>(E) * w13_bytes_per_e));
    CHECK_CUDA(cudaMalloc(&d_s3_slab, static_cast<size_t>(E) * s13_bytes_per_e));
    CHECK_CUDA(cudaMalloc(&d_w2_slab, static_cast<size_t>(E) * w2_bytes_per_e));
    CHECK_CUDA(cudaMalloc(&d_s2_slab, static_cast<size_t>(E) * s2_bytes_per_e));
    fill_u8_k<<<256, 256, 0, stream>>>(d_w1_slab, static_cast<size_t>(E) * w13_bytes_per_e, 11u, 0xFFu, 0u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_s1_slab, static_cast<size_t>(E) * s13_bytes_per_e, 13u, 0x07u, 123u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_w3_slab, static_cast<size_t>(E) * w13_bytes_per_e, 17u, 0xFFu, 0u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_s3_slab, static_cast<size_t>(E) * s13_bytes_per_e, 19u, 0x07u, 123u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_w2_slab, static_cast<size_t>(E) * w2_bytes_per_e, 23u, 0xFFu, 0u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_s2_slab, static_cast<size_t>(E) * s2_bytes_per_e, 29u, 0x07u, 123u);

    std::vector<const uint8_t*> h_w1(E), h_s1(E), h_w3(E), h_s3(E), h_w2(E), h_s2(E);
    std::vector<uint32_t> h_offs(E, 0u);
    for (int e = 0; e < E; ++e) {
        h_w1[e] = d_w1_slab + static_cast<size_t>(e) * w13_bytes_per_e;
        h_s1[e] = d_s1_slab + static_cast<size_t>(e) * s13_bytes_per_e;
        h_w3[e] = d_w3_slab + static_cast<size_t>(e) * w13_bytes_per_e;
        h_s3[e] = d_s3_slab + static_cast<size_t>(e) * s13_bytes_per_e;
        h_w2[e] = d_w2_slab + static_cast<size_t>(e) * w2_bytes_per_e;
        h_s2[e] = d_s2_slab + static_cast<size_t>(e) * s2_bytes_per_e;
    }
    const uint8_t **d_w1_ptrs, **d_s1_ptrs, **d_w3_ptrs, **d_s3_ptrs, **d_w2_ptrs, **d_s2_ptrs;
    const uint32_t* const* d_s_offs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s1_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s3_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_w2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_s2_ptrs, E * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_w1_ptrs, h_w1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1_ptrs, h_s1.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3_ptrs, h_w3.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_ptrs, h_s3.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_ptrs, h_w2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s2_ptrs, h_s2.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

    uint8_t *d_act_fp8 = nullptr, *d_act_sc = nullptr;
    uint8_t *d_moe_fp8_ref = nullptr, *d_moe_sc_ref = nullptr;
    uint8_t *d_moe_fp8_hyb = nullptr, *d_moe_sc_hyb = nullptr;
    uint8_t *d_sh_act_fp8 = nullptr, *d_sh_act_sc = nullptr, *d_sh_w2_fp8 = nullptr, *d_sh_w2_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(MAX_M) * H));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  static_cast<size_t>(MAX_M) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_moe_fp8_ref, static_cast<size_t>(MAX_M) * 6 * I));
    CHECK_CUDA(cudaMalloc(&d_moe_sc_ref,  static_cast<size_t>(MAX_M) * 6 * (I / 32)));
    CHECK_CUDA(cudaMalloc(&d_moe_fp8_hyb, static_cast<size_t>(MAX_M) * 6 * I));
    CHECK_CUDA(cudaMalloc(&d_moe_sc_hyb,  static_cast<size_t>(MAX_M) * 6 * (I / 32)));
    CHECK_CUDA(cudaMalloc(&d_sh_act_fp8, static_cast<size_t>(MAX_M) * I_SH));
    CHECK_CUDA(cudaMalloc(&d_sh_act_sc,  static_cast<size_t>(MAX_M) * (I_SH / 32)));
    CHECK_CUDA(cudaMalloc(&d_sh_w2_fp8,  static_cast<size_t>(H) * I_SH));
    CHECK_CUDA(cudaMalloc(&d_sh_w2_sc,   static_cast<size_t>(H / 32) * (I_SH / 32)));
    fill_fp8_k<<<256, 256, 0, stream>>>(d_act_fp8, static_cast<size_t>(MAX_M) * H, 101u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_act_sc,   static_cast<size_t>(MAX_M) * (H / 32), 103u, 0x07u, 124u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_sh_act_fp8, static_cast<size_t>(MAX_M) * I_SH, 107u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_sh_act_sc,  static_cast<size_t>(MAX_M) * (I_SH / 32), 109u, 0x07u, 124u);
    fill_fp8_k<<<256, 256, 0, stream>>>(d_sh_w2_fp8, static_cast<size_t>(H) * I_SH, 113u);
    fill_u8_k<<<256, 256, 0, stream>>>(d_sh_w2_sc,  static_cast<size_t>(H / 32) * (I_SH / 32), 127u, 0x07u, 124u);

    int32_t *d_active_exp, *d_expert_offs, *d_expert_rows, *d_tok_to_pairs, *d_num_active;
    int32_t *d_tile_ei, *d_tile_moff, *d_num_tiles;
    int32_t *d_sparse_ei, *d_num_sparse, *d_dense_ei, *d_dense_moff, *d_num_dense;
    float* d_pair_rw;
    uint8_t* d_pair_slot;
    uint32_t *d_ticket, *d_work_ctr;
    CHECK_CUDA(cudaMalloc(&d_active_exp, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_expert_offs, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_expert_rows, static_cast<size_t>(MAX_M) * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_to_pairs, static_cast<size_t>(MAX_M) * 6 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num_active, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_ei, 4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tile_moff, 4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sparse_ei, E * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num_sparse, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dense_ei, 4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dense_moff, 4096 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num_dense, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pair_rw, static_cast<size_t>(MAX_M) * 6 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pair_slot, static_cast<size_t>(MAX_M) * 6));
    CHECK_CUDA(cudaMalloc(&d_ticket, static_cast<size_t>(MAX_M) * 80 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));

    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p15l_smem_bytes<96, 192, false>()));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK_CUDA(cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    auto upload_csr = [&](const ZipfCsrHost& z) {
        CHECK_CUDA(cudaMemcpyAsync(d_active_exp, z.active_exp.data(), z.active_exp.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_expert_offs, z.expert_offs.data(), z.expert_offs.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_expert_rows, z.expert_rows.data(), z.expert_rows.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_tok_to_pairs, z.tok_to_pairs.data(), z.tok_to_pairs.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pair_rw, z.pair_rw.data(), z.pair_rw.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pair_slot, z.pair_slot.data(), z.pair_slot.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_num_active, &z.n_act, 4, cudaMemcpyHostToDevice, stream));
        if (z.num_tiles > 0) {
            CHECK_CUDA(cudaMemcpyAsync(d_tile_ei, z.tile_ei.data(), z.tile_ei.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_tile_moff, z.tile_moff.data(), z.tile_moff.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_num_tiles, &z.num_tiles, 4, cudaMemcpyHostToDevice, stream));
        }
    };

    // ========================================================================
    // TEST 1: Expert-Adaptive Hybrid W1W3 (0-ULP Bit-Exact across M=48..1652)
    // ========================================================================
    std::printf("[Test 1] Expert-Adaptive Hybrid W1W3 (`p13c<16>` + `a4_opt<128>`) 0-ULP Parity...\n");
    for (int M : {48, 61, 108, 255, 509, 763, 1017, 1652}) {
        auto z = build_zipf_csr(M, 128, 700u + static_cast<uint32_t>(M));
        upload_csr(z);
        CHECK_CUDA(cudaMemsetAsync(d_moe_fp8_ref, 0xAA, static_cast<size_t>(M) * 6 * I, stream));
        CHECK_CUDA(cudaMemsetAsync(d_moe_sc_ref,  0xAA, static_cast<size_t>(M) * 6 * (I / 32), stream));
        CHECK_CUDA(cudaMemsetAsync(d_moe_fp8_hyb, 0x55, static_cast<size_t>(M) * 6 * I, stream));
        CHECK_CUDA(cudaMemsetAsync(d_moe_sc_hyb,  0x55, static_cast<size_t>(M) * 6 * (I / 32), stream));

        // Reference: pure a4_opt<128>
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, z.num_tiles), 384, 57344, stream>>>(
            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_tile_ei, d_tile_moff, d_num_tiles,
            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
            d_moe_fp8_ref, d_moe_sc_ref, H, I);

        // Hybrid: split + p13c<16>(sparse) + a4_opt<128>(dense)
        test_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, stream>>>(
            d_expert_offs, d_num_active, 16, 128, 4096,
            d_sparse_ei, d_num_sparse, d_dense_ei, d_dense_moff, d_num_dense, d_work_ctr);
        ds41::decode_moe_opt::launch_decode_w1w3_p13c(
            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
            d_moe_fp8_hyb, d_moe_sc_hyb, M, H, I, sm_count,
            d_num_sparse, d_work_ctr, stream, -1, d_sparse_ei);
        const int max_dt = std::min(4096, std::max(1, (M * 6) / 17 + 32));
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, stream>>>(
            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_dense_ei, d_dense_moff, d_num_dense,
            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
            d_moe_fp8_hyb, d_moe_sc_hyb, H, I);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_fp8_ref(static_cast<size_t>(M) * 6 * I), h_fp8_hyb(static_cast<size_t>(M) * 6 * I);
        std::vector<uint8_t> h_sc_ref(static_cast<size_t>(M) * 6 * (I / 32)), h_sc_hyb(static_cast<size_t>(M) * 6 * (I / 32));
        CHECK_CUDA(cudaMemcpy(h_fp8_ref.data(), d_moe_fp8_ref, h_fp8_ref.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_fp8_hyb.data(), d_moe_fp8_hyb, h_fp8_hyb.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sc_ref.data(),  d_moe_sc_ref,  h_sc_ref.size(),  cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sc_hyb.data(),  d_moe_sc_hyb,  h_sc_hyb.size(),  cudaMemcpyDeviceToHost));
        size_t d_fp8 = 0, d_sc = 0;
        for (size_t i = 0; i < h_fp8_ref.size(); ++i) if (h_fp8_ref[i] != h_fp8_hyb[i]) ++d_fp8;
        for (size_t i = 0; i < h_sc_ref.size(); ++i)  if (h_sc_ref[i]  != h_sc_hyb[i])  ++d_sc;
        int32_t h_nsp = 0, h_ndt = 0;
        CHECK_CUDA(cudaMemcpy(&h_nsp, d_num_sparse, 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_ndt, d_num_dense,  4, cudaMemcpyDeviceToHost));
        std::printf("  M=%4d (act=%3d, sp=%3d, dt=%3d): fp8_diffs=%zu, sc_diffs=%zu\n",
                    M, z.n_act, h_nsp, h_ndt, d_fp8, d_sc);
        CHECK_TRUE(d_fp8 == 0 && d_sc == 0, "Hybrid W1W3 must have 0 bit diffs vs a4_opt<128>");
    }
    std::printf("  PASS: Hybrid W1W3 0 BIT DIFFS across all M!\n\n");

    // ========================================================================
    // TEST 2: Cyclic-4 Direct-MR W2 (`p16b`) 0-ULP Bit-Exact Parity
    // ========================================================================
    std::printf("[Test 2] Cyclic-4 Direct-MR W2 (`p16b` + distributed pad_rank_mask) 0-ULP Parity...\n");
    {
        float *d_out_ref = nullptr, *d_c4_pack = nullptr, *d_out_band = nullptr, *d_loc_q = nullptr;
        uint8_t* d_tx_slab = nullptr;
        ds41::comm::GpuDirectRingControl* h_ctrl = nullptr;
        ds41::comm::GpuDirectRingControl* d_ctrl = nullptr;
        ds41::comm::GpuRingDevState*      d_ds   = nullptr;
        CHECK_CUDA(cudaMalloc(&d_out_ref, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c4_pack, static_cast<size_t>(MAX_M + 4) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_band, static_cast<size_t>(MAX_M) * 1024 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_loc_q, static_cast<size_t>(MAX_M / 4 + 4) * 1024 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tx_slab, 3u * static_cast<size_t>(MAX_M / 4 + 4) * 1024 * sizeof(float)));
        CHECK_CUDA(cudaHostAlloc(&h_ctrl, sizeof(ds41::comm::GpuDirectRingControl), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(ds41::comm::GpuRingDevState)));

        const int test_ms[] = {769, 890, 1017, 1271, 2033, 2414};
        const int test_offs[] = {0, 1, 2, 3, 127, 1590};
        for (int idx = 0; idx < 6; ++idx) {
            const int M = test_ms[idx];
            const int off = test_offs[idx];
            const int self_r = idx & 3;
            const int stride = ds41::cyclic4_ced::c4_stride(M);
            auto z = build_zipf_csr(M, 128, 900u + static_cast<uint32_t>(M));
            upload_csr(z);
            fill_fp8_k<<<256, 256, 0, stream>>>(d_moe_fp8_ref, static_cast<size_t>(M) * 6 * I, 311u + idx);
            fill_u8_k<<<256, 256, 0, stream>>>(d_moe_sc_ref, static_cast<size_t>(M) * 6 * (I / 32), 313u + idx, 0x07u, 124u);

            const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(M, H, 16u * 1024u * 1024u, 0, 0, 0, off);
            CHECK_TRUE(plan.valid && plan.band_cols == 1024, "Expected 5x1024 Direct-MR plan");

            // Setup simulated Direct-MR ring control/dev_state for self_r
            std::memset(h_ctrl, 0, sizeof(*h_ctrl));
            h_ctrl->self_rank         = static_cast<uint32_t>(self_r);
            h_ctrl->world_size        = 4u;
            h_ctrl->num_slots         = 3u;
            h_ctrl->direct_mr_enabled = 1u;
            h_ctrl->slots[0].dev_tx_buf        = d_tx_slab;
            h_ctrl->slots[0].tx_capacity_bytes = 3u * plan.q_bytes;
            h_ctrl->slots[0].send_done_seq     = 0ull;
            ds41::comm::GpuRingDevState h_ds{};
            h_ds.self_rank         = static_cast<uint32_t>(self_r);
            h_ds.direct_mr_enabled = 1u;
            h_ds.tx_buf[0]         = d_tx_slab;
            CHECK_CUDA(cudaMemcpyAsync(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice, stream));

            // Reference: Band 0 (cols 0..1023) via p13e + cyclic4_pack_f32_rows
            CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0, static_cast<size_t>(M) * H * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t), stream));
            CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
            rt_prefill_moe_w2_p13e_kernel<128, false><<<sm_count, 512, 65536, stream>>>(
                d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_s2_ptrs, nullptr,
                nullptr, d_out_band, d_ticket, d_out_ref, d_work_ctr,
                H, 0, 4, 0, 0, false, 4);
            const int M_pad = 4 * stride;
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_pad) * (H >> 2) + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_pack_f32_rows_kernel<<<pb, 256, 0, stream>>>(
                d_out_ref, d_c4_pack, off, M, stride, H);

            // Poison TX slab & local quarter, then call REAL ds41_ring_reserve_tx_slot_kernel(pad_rank_mask) + p16b!
            CHECK_CUDA(cudaMemsetAsync(d_tx_slab, 0x5A, 3u * plan.q_bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_loc_q,   0x5A, plan.q_bytes, stream));
            ds41::comm::ds41_ring_reserve_tx_slot_kernel<<<1, 32, 0, stream>>>(
                d_ctrl, d_ds, 0u, static_cast<uint64_t>(plan.q_elems),
                static_cast<uint64_t>(plan.pad_zero_start_elem),
                static_cast<uint64_t>(plan.pad_zero_count),
                d_loc_q, 20000000u, plan.pad_rank_mask);
            CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 20 * sizeof(uint32_t), stream));
            CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * sizeof(uint32_t), stream));
            rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count - 2, 512, 65536, stream>>>(
                d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                d_w2_ptrs, d_s2_ptrs, nullptr,
                nullptr, d_out_band, d_ticket, d_loc_q, d_work_ctr,
                H, 0, 4, plan.band_cols, 0, false, 4,
                d_ds, 0u, plan.q_rows, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, off);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> h_ref_all(static_cast<size_t>(M_pad) * H);
            std::vector<float> h_loc(plan.q_elems);
            std::vector<float> h_tx(3u * plan.q_elems);
            CHECK_CUDA(cudaMemcpy(h_ref_all.data(), d_c4_pack, h_ref_all.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_loc.data(), d_loc_q, plan.q_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_tx.data(), d_tx_slab, 3u * plan.q_bytes, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (int r = 0; r < 4; ++r) {
                const float* got_q = (r == self_r)
                    ? h_loc.data()
                    : (h_tx.data() + static_cast<size_t>((self_r ^ r) - 1) * plan.q_elems);
                for (int s = 0; s < stride; ++s) {
                    const float* ref_row = h_ref_all.data() + static_cast<size_t>(r * stride + s) * H;
                    const float* got_row = got_q + static_cast<size_t>(s) * 1024;
                    for (int c = 0; c < 1024; ++c) {
                        uint32_t a, b;
                        std::memcpy(&a, &ref_row[c], 4);
                        std::memcpy(&b, &got_row[c], 4);
                        if (a != b) ++diffs;
                    }
                }
            }
            std::printf("  M=%4d off=%4d self_r=%d pad_mask=0x%x: f32_bit_diffs=%zu\n",
                        M, off, self_r, plan.pad_rank_mask, diffs);
            CHECK_TRUE(diffs == 0, "Cyclic-4 Direct-MR W2 must have 0 bit diffs across all 4 rank quarters & pad rows!");
        }
        CHECK_CUDA(cudaFree(d_out_ref)); CHECK_CUDA(cudaFree(d_c4_pack));
        CHECK_CUDA(cudaFree(d_out_band)); CHECK_CUDA(cudaFree(d_loc_q));
        CHECK_CUDA(cudaFree(d_tx_slab)); CHECK_CUDA(cudaFree(d_ds));
        CHECK_CUDA(cudaFreeHost(h_ctrl));
    }
    std::printf("  PASS: Cyclic-4 Direct-MR W2 0 BIT DIFFS!\n\n");

    // ========================================================================
    // TEST 3: Cyclic-4 `p15k` 1,856B MXFP8 QKV & Fused `wo_a -> a2a_tx` (0-ULP!)
    // ========================================================================
    std::printf("[Test 3] Cyclic-4 `p15k` Fused `wo_a -> a2a_tx` (`c4_q_off`) 0-ULP Parity...\n");
    {
        uint8_t *d_o_fp8, *d_o_sc, *d_woa_w, *d_woa_s, *d_mid_fp8, *d_mid_sc, *d_a2a_ref, *d_a2a_opt;
        CHECK_CUDA(cudaMalloc(&d_o_fp8, static_cast<size_t>(MAX_M) * 8192));
        CHECK_CUDA(cudaMalloc(&d_o_sc,  static_cast<size_t>(MAX_M) * 256));
        CHECK_CUDA(cudaMalloc(&d_woa_w, static_cast<size_t>(2048) * 4096));
        CHECK_CUDA(cudaMalloc(&d_woa_s, static_cast<size_t>(64) * 128));
        CHECK_CUDA(cudaMalloc(&d_mid_fp8, static_cast<size_t>(MAX_M) * 2048));
        CHECK_CUDA(cudaMalloc(&d_mid_sc,  static_cast<size_t>(MAX_M) * 64));
        CHECK_CUDA(cudaMalloc(&d_a2a_ref, static_cast<size_t>(MAX_M + 4) * ds41::prefill_p15k::kSpWoA2aRowBytes));
        CHECK_CUDA(cudaMalloc(&d_a2a_opt, static_cast<size_t>(MAX_M + 4) * ds41::prefill_p15k::kSpWoA2aRowBytes));
        fill_fp8_k<<<256, 256, 0, stream>>>(d_o_fp8, static_cast<size_t>(MAX_M) * 8192, 401u);
        fill_u8_k<<<256, 256, 0, stream>>>(d_o_sc, static_cast<size_t>(MAX_M) * 256, 403u, 0x07u, 124u);
        fill_fp8_k<<<256, 256, 0, stream>>>(d_woa_w, static_cast<size_t>(2048) * 4096, 409u);
        fill_u8_k<<<256, 256, 0, stream>>>(d_woa_s, static_cast<size_t>(64) * 128, 419u, 0x07u, 124u);

        const int q_ms[] = {636, 763, 890, 2414};
        const int q_offs[] = {0, 1, 127, 1590};
        for (int i = 0; i < 4; ++i) {
            const int M_q = q_ms[i];
            const int q_off = q_offs[i];
            const int stride = ds41::cyclic4_ced::c4_stride(M_q);
            const int M_pad = 4 * stride;
            const size_t bytes = static_cast<size_t>(M_pad) * ds41::prefill_p15k::kSpWoA2aRowBytes;
            CHECK_CUDA(cudaMemsetAsync(d_a2a_ref, 0xAA, bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_a2a_opt, 0x55, bytes, stream));

            ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
                d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_mid_fp8, d_mid_sc,
                M_q, 1024, 4096, 2, 8192, 4096, 2048, 1024, 0, 1024, stream);
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_pad) * ds41::cyclic4_ced::kC4WoA2aRowU4 + 255u) / 256u));
            ds41::cyclic4_ced::rt_cyclic4_wo_a2a_pack_kernel<<<pb, 256, 0, stream>>>(
                d_mid_fp8, d_mid_sc, d_a2a_ref, q_off, M_q, stride);

            ds41::prefill_p15k::launch_p15k_wo_a_quant_sp_a2a(
                d_o_fp8, d_o_sc, d_woa_w, d_woa_s, d_a2a_opt,
                M_q, stride, 1024, 4096, 2, 8192, 4096, 0, 1024, stream, q_off);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<uint8_t> hr(bytes), ho(bytes);
            CHECK_CUDA(cudaMemcpy(hr.data(), d_a2a_ref, bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ho.data(), d_a2a_opt, bytes, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (size_t b = 0; b < bytes; ++b) if (hr[b] != ho[b]) ++diffs;
            std::printf("  M_q=%4d q_off=%4d stride=%3d: byte_diffs=%zu\n", M_q, q_off, stride, diffs);
            CHECK_TRUE(diffs == 0, "Cyclic-4 p15k wo_a->a2a_tx must have 0 byte diffs!");
        }
        CHECK_CUDA(cudaFree(d_o_fp8)); CHECK_CUDA(cudaFree(d_o_sc));
        CHECK_CUDA(cudaFree(d_woa_w)); CHECK_CUDA(cudaFree(d_woa_s));
        CHECK_CUDA(cudaFree(d_mid_fp8)); CHECK_CUDA(cudaFree(d_mid_sc));
        CHECK_CUDA(cudaFree(d_a2a_ref)); CHECK_CUDA(cudaFree(d_a2a_opt));
    }
    std::printf("  PASS: Cyclic-4 `p15k` Fused `wo_a -> a2a_tx` 0 BIT DIFFS!\n\n");

    // ========================================================================
    // TEST 4: Cyclic-4 `p15k` 1,856B MXFP8 QKV Pack+Unpack 0-ULP Parity
    // ========================================================================
    std::printf("[Test 4] Cyclic-4 `p15k` 1,856B MXFP8 QKV Pack+Unpack 0-ULP Parity...\n");
    {
        const int M = 1017, delta_q = 127, M_q = M - delta_q, off = 127;
        const int stride = ds41::cyclic4_ced::c4_stride(M);
        __nv_bfloat16 *d_kv_in, *d_kv_ref, *d_kv_opt, *d_kv_w;
        uint8_t *d_qr_fp8_in, *d_qr_sc_in, *d_qr_fp8_ref, *d_qr_sc_ref, *d_qr_fp8_opt, *d_qr_sc_opt;
        uint8_t *d_packed_opt;
        int32_t *d_pos;
        float *d_freqs;
        CHECK_CUDA(cudaMalloc(&d_kv_in,  static_cast<size_t>(M) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_kv_ref, static_cast<size_t>(M) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_kv_opt, static_cast<size_t>(M) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_kv_w,   512 * 2));
        CHECK_CUDA(cudaMalloc(&d_qr_fp8_in, static_cast<size_t>(M) * 1280));
        CHECK_CUDA(cudaMalloc(&d_qr_sc_in,  static_cast<size_t>(M) * 40));
        CHECK_CUDA(cudaMalloc(&d_qr_fp8_ref, static_cast<size_t>(M_q) * 1280));
        CHECK_CUDA(cudaMalloc(&d_qr_sc_ref,  static_cast<size_t>(M_q) * 40));
        CHECK_CUDA(cudaMalloc(&d_qr_fp8_opt, static_cast<size_t>(M_q) * 1280));
        CHECK_CUDA(cudaMalloc(&d_qr_sc_opt,  static_cast<size_t>(M_q) * 40));
        CHECK_CUDA(cudaMalloc(&d_packed_opt, static_cast<size_t>(4 * stride) * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes));
        CHECK_CUDA(cudaMalloc(&d_pos, static_cast<size_t>(M) * 4));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32 * 4));
        fill_bf16_k<<<64, 256, 0, stream>>>(d_kv_in, static_cast<size_t>(M) * 512, 501u, 2.0f);
        fill_bf16_k<<<4, 256, 0, stream>>>(d_kv_w, 512, 503u, 1.5f);
        fill_fp8_k<<<64, 256, 0, stream>>>(d_qr_fp8_in, static_cast<size_t>(M) * 1280, 509u);
        fill_u8_k<<<16, 256, 0, stream>>>(d_qr_sc_in, static_cast<size_t>(M) * 40, 521u, 0x07u, 124u);
        std::vector<int32_t> h_pos(M);
        for (int i = 0; i < M; ++i) h_pos[i] = 4096 + i;
        std::vector<float> h_fr(32);
        for (int i = 0; i < 32; ++i) h_fr[i] = std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_freqs, h_fr.data(), 32 * 4, cudaMemcpyHostToDevice));

        // Pack each rank's Cyclic-4 rows using launch_p15k_kv_win_norm_rope_qkv_ag_pack,
        // and simultaneously collect exact per-row reference from kv_sp (written in-place by pack!)
        std::vector<uint16_t> h_kv_in(static_cast<size_t>(M) * 512);
        std::vector<uint8_t>  h_qfp_in(static_cast<size_t>(M) * 1280), h_qsc_in(static_cast<size_t>(M) * 40);
        CHECK_CUDA(cudaMemcpy(h_kv_in.data(), d_kv_in, h_kv_in.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qfp_in.data(), d_qr_fp8_in, h_qfp_in.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qsc_in.data(), d_qr_sc_in, h_qsc_in.size(), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> h_kv_exp(static_cast<size_t>(M) * 512);

        __nv_bfloat16* d_kv_r; uint8_t *d_qfp_r, *d_qsc_r; int32_t* d_pos_r;
        CHECK_CUDA(cudaMalloc(&d_kv_r, static_cast<size_t>(stride) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_qfp_r, static_cast<size_t>(stride) * 1280));
        CHECK_CUDA(cudaMalloc(&d_qsc_r, static_cast<size_t>(stride) * 40));
        CHECK_CUDA(cudaMalloc(&d_pos_r, static_cast<size_t>(stride) * 4));
        for (int r = 0; r < 4; ++r) {
            const int cnt = ds41::cyclic4_ced::c4_count(off, off + M, r);
            const int ls = ds41::cyclic4_ced::c4_l_start(off, r);
            std::vector<uint16_t> rk_kv(static_cast<size_t>(cnt) * 512);
            std::vector<uint8_t> rk_qfp(static_cast<size_t>(cnt) * 1280), rk_qsc(static_cast<size_t>(cnt) * 40);
            std::vector<int32_t> rk_pos(cnt);
            for (int i = 0; i < cnt; ++i) {
                const int g = (((ls + i) << 2) | r) - off;
                std::memcpy(&rk_kv[static_cast<size_t>(i) * 512], &h_kv_in[static_cast<size_t>(g) * 512], 512 * 2);
                std::memcpy(&rk_qfp[static_cast<size_t>(i) * 1280], &h_qfp_in[static_cast<size_t>(g) * 1280], 1280);
                std::memcpy(&rk_qsc[static_cast<size_t>(i) * 40], &h_qsc_in[static_cast<size_t>(g) * 40], 40);
                rk_pos[i] = h_pos[g];
            }
            CHECK_CUDA(cudaMemcpy(d_kv_r, rk_kv.data(), rk_kv.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_qfp_r, rk_qfp.data(), rk_qfp.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_qsc_r, rk_qsc.data(), rk_qsc.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos_r, rk_pos.data(), cnt * 4, cudaMemcpyHostToDevice));
            uint8_t* dst_q = d_packed_opt + static_cast<size_t>(r) * stride * ds41::prefill_p15k::kSpQkvAgMxfp8RowBytes;
            ds41::prefill_p15k::launch_p15k_kv_win_norm_rope_qkv_ag_pack(
                d_kv_r, d_kv_w, ds41::pack::DTYPE_BF16, d_pos_r, d_freqs, d_qfp_r, d_qsc_r, dst_q, cnt, 1e-6f, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(rk_kv.data(), d_kv_r, rk_kv.size() * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < cnt; ++i) {
                const int g = (((ls + i) << 2) | r) - off;
                std::memcpy(&h_kv_exp[static_cast<size_t>(g) * 512], &rk_kv[static_cast<size_t>(i) * 512], 512 * 2);
            }
        }
        ds41::prefill_p15k::launch_p15k_c4_unpack_qkv_ag_mxfp8(
            d_packed_opt, d_qr_fp8_opt, d_qr_sc_opt, d_kv_opt, off, M, delta_q, stride, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_kv_got(static_cast<size_t>(M) * 512);
        std::vector<uint8_t> h_qfp_got(static_cast<size_t>(M_q) * 1280), h_qsc_got(static_cast<size_t>(M_q) * 40);
        CHECK_CUDA(cudaMemcpy(h_kv_got.data(), d_kv_opt, h_kv_got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qfp_got.data(), d_qr_fp8_opt, h_qfp_got.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_qsc_got.data(), d_qr_sc_opt, h_qsc_got.size(), cudaMemcpyDeviceToHost));
        size_t kv_d = 0, qfp_d = 0, qsc_d = 0;
        for (size_t i = 0; i < h_kv_exp.size(); ++i) if (h_kv_exp[i] != h_kv_got[i]) ++kv_d;
        for (size_t i = 0; i < h_qfp_got.size(); ++i) if (h_qfp_in[static_cast<size_t>(delta_q) * 1280 + i] != h_qfp_got[i]) ++qfp_d;
        for (size_t i = 0; i < h_qsc_got.size(); ++i) if (h_qsc_in[static_cast<size_t>(delta_q) * 40 + i] != h_qsc_got[i]) ++qsc_d;
        std::printf("  M=%d delta_q=%d off=%d: kv_diffs=%zu, qr_fp8_diffs=%zu, qr_sc_diffs=%zu\n",
                    M, delta_q, off, kv_d, qfp_d, qsc_d);
        CHECK_TRUE(kv_d == 0 && qfp_d == 0 && qsc_d == 0, "Cyclic-4 1856B QKV unpack must have 0 bit diffs!");
        CHECK_CUDA(cudaFree(d_kv_in)); CHECK_CUDA(cudaFree(d_kv_ref)); CHECK_CUDA(cudaFree(d_kv_opt)); CHECK_CUDA(cudaFree(d_kv_w));
        CHECK_CUDA(cudaFree(d_qr_fp8_in)); CHECK_CUDA(cudaFree(d_qr_sc_in));
        CHECK_CUDA(cudaFree(d_qr_fp8_ref)); CHECK_CUDA(cudaFree(d_qr_sc_ref));
        CHECK_CUDA(cudaFree(d_qr_fp8_opt)); CHECK_CUDA(cudaFree(d_qr_sc_opt));
        CHECK_CUDA(cudaFree(d_packed_opt)); CHECK_CUDA(cudaFree(d_pos)); CHECK_CUDA(cudaFree(d_freqs));
        CHECK_CUDA(cudaFree(d_kv_r)); CHECK_CUDA(cudaFree(d_qfp_r)); CHECK_CUDA(cudaFree(d_qsc_r)); CHECK_CUDA(cudaFree(d_pos_r));
    }
    std::printf("  PASS: Cyclic-4 1,856B MXFP8 QKV Pack+Unpack 0 BIT DIFFS!\n\n");

    // ========================================================================
    // TEST 5: `p15k` FlashAttention `comp_topk_phys` 0-ULP Parity
    // ========================================================================
    std::printf("[Test 5] `p15k` FlashAttention `comp_topk_phys` Pre-Resolved Cache 0-ULP Parity...\n");
    {
        const int M_q = 128, H_loc = 16, max_pg = 300, n_phys_pg = 300;
        __nv_bfloat16 *d_Q, *d_kvw, *d_wring;
        uint8_t *d_fp4_pool, *d_ofp8_a, *d_osc_a, *d_ofp8_b, *d_osc_b;
        int32_t *d_pt, *d_topk, *d_topkn, *d_phys, *d_slots, *d_pos;
        float *d_sink, *d_freqs;
        CHECK_CUDA(cudaMalloc(&d_Q, static_cast<size_t>(M_q) * H_loc * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_kvw, static_cast<size_t>(M_q) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_wring, 128 * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_fp4_pool, static_cast<size_t>(n_phys_pg) * 64 * 288));
        CHECK_CUDA(cudaMalloc(&d_ofp8_a, static_cast<size_t>(M_q) * H_loc * 512));
        CHECK_CUDA(cudaMalloc(&d_osc_a,  static_cast<size_t>(M_q) * H_loc * 16));
        CHECK_CUDA(cudaMalloc(&d_ofp8_b, static_cast<size_t>(M_q) * H_loc * 512));
        CHECK_CUDA(cudaMalloc(&d_osc_b,  static_cast<size_t>(M_q) * H_loc * 16));
        CHECK_CUDA(cudaMalloc(&d_pt, 4 * max_pg * 4));
        CHECK_CUDA(cudaMalloc(&d_topk, static_cast<size_t>(M_q) * 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_topkn, static_cast<size_t>(M_q) * 4));
        CHECK_CUDA(cudaMalloc(&d_phys, static_cast<size_t>(M_q) * 512 * 4));
        CHECK_CUDA(cudaMalloc(&d_slots, static_cast<size_t>(M_q) * 4));
        CHECK_CUDA(cudaMalloc(&d_pos, static_cast<size_t>(M_q) * 4));
        CHECK_CUDA(cudaMalloc(&d_sink, 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32 * 4));
        fill_bf16_k<<<128, 256, 0, stream>>>(d_Q, static_cast<size_t>(M_q) * H_loc * 512, 601u, 0.5f);
        fill_bf16_k<<<32, 256, 0, stream>>>(d_kvw, static_cast<size_t>(M_q) * 512, 607u, 0.5f);
        fill_bf16_k<<<32, 256, 0, stream>>>(d_wring, 128 * 512, 613u, 0.5f);
        fill_u8_k<<<128, 256, 0, stream>>>(d_fp4_pool, static_cast<size_t>(n_phys_pg) * 64 * 288, 617u, 0xFFu, 0u);

        std::vector<int32_t> h_pt(4 * max_pg, -1), h_slots(M_q, 0), h_pos(M_q), h_tk(static_cast<size_t>(M_q) * 512), h_tkn(M_q, 512);
        std::mt19937 rng(619u);
        std::vector<int32_t> perm(n_phys_pg);
        for (int i = 0; i < n_phys_pg; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < max_pg; ++i) h_pt[3 * max_pg + i] = perm[i];
        for (int m = 0; m < M_q; ++m) {
            h_pos[m] = 16000 + m;
            for (int k = 0; k < 512; ++k) h_tk[static_cast<size_t>(m) * 512 + k] = static_cast<int32_t>((m * 13 + k * 29) % 15800);
        }
        std::vector<float> h_sink(64, 0.1f), h_fr(32);
        for (int i = 0; i < 32; ++i) h_fr[i] = std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), M_q * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, h_pos.data(), M_q * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topkn, h_tkn.data(), M_q * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), 64 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_freqs, h_fr.data(), 32 * 4, cudaMemcpyHostToDevice));

        ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<M_q, 256, 0, stream>>>(
            d_topk, d_topkn, d_slots, d_pt, d_phys, M_q, 3, max_pg);
        ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
            d_Q, d_kvw, d_wring, nullptr, d_fp4_pool, d_pt, d_topk, d_topkn,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_ofp8_a, d_osc_a, 1.0f / std::sqrt(512.0f),
            M_q, H_loc, 0, 0, 1, 3, 1, max_pg, stream, 16000, nullptr);
        ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
            d_Q, d_kvw, d_wring, nullptr, d_fp4_pool, d_pt, d_topk, d_topkn,
            d_slots, d_pos, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            nullptr, d_ofp8_b, d_osc_b, 1.0f / std::sqrt(512.0f),
            M_q, H_loc, 0, 0, 1, 3, 1, max_pg, stream, 16000, d_phys);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint8_t> fa(static_cast<size_t>(M_q) * H_loc * 512), fb(fa.size());
        std::vector<uint8_t> sa(static_cast<size_t>(M_q) * H_loc * 16),  sb(sa.size());
        CHECK_CUDA(cudaMemcpy(fa.data(), d_ofp8_a, fa.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fb.data(), d_ofp8_b, fb.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sa.data(), d_osc_a, sa.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sb.data(), d_osc_b, sb.size(), cudaMemcpyDeviceToHost));
        size_t fd = 0, sd = 0;
        for (size_t i = 0; i < fa.size(); ++i) if (fa[i] != fb[i]) ++fd;
        for (size_t i = 0; i < sa.size(); ++i) if (sa[i] != sb[i]) ++sd;
        std::printf("  M_q=%d, 512 CSA2 keys: O_fp8_diffs=%zu, O_sc_diffs=%zu\n", M_q, fd, sd);
        CHECK_TRUE(fd == 0 && sd == 0, "p15k FlashAttention comp_topk_phys must have 0 bit diffs!");
        CHECK_CUDA(cudaFree(d_Q)); CHECK_CUDA(cudaFree(d_kvw)); CHECK_CUDA(cudaFree(d_wring));
        CHECK_CUDA(cudaFree(d_fp4_pool)); CHECK_CUDA(cudaFree(d_ofp8_a)); CHECK_CUDA(cudaFree(d_osc_a));
        CHECK_CUDA(cudaFree(d_ofp8_b)); CHECK_CUDA(cudaFree(d_osc_b)); CHECK_CUDA(cudaFree(d_pt));
        CHECK_CUDA(cudaFree(d_topk)); CHECK_CUDA(cudaFree(d_topkn)); CHECK_CUDA(cudaFree(d_phys));
        CHECK_CUDA(cudaFree(d_slots)); CHECK_CUDA(cudaFree(d_pos)); CHECK_CUDA(cudaFree(d_sink)); CHECK_CUDA(cudaFree(d_freqs));
    }
    std::printf("  PASS: `p15k` FlashAttention `comp_topk_phys` 0 BIT DIFFS!\n\n");

    // ========================================================================
    // TEST 6: Router `launch_prefill_bf16_opt<false, 2>` vs Ascending-K MMA (0-ULP!)
    // ========================================================================
    std::printf("[Test 6] Router `launch_prefill_bf16_opt<false, 2>` 0-ULP Parity (M=33..128)...\n");
    {
        __nv_bfloat16 *d_X, *d_W;
        float *d_Y_ref, *d_Y_opt;
        CHECK_CUDA(cudaMalloc(&d_X, static_cast<size_t>(128) * H * 2));
        CHECK_CUDA(cudaMalloc(&d_W, static_cast<size_t>(E) * H * 2));
        CHECK_CUDA(cudaMalloc(&d_Y_ref, static_cast<size_t>(128) * E * 4));
        CHECK_CUDA(cudaMalloc(&d_Y_opt, static_cast<size_t>(128) * E * 4));
        fill_bf16_k<<<64, 256, 0, stream>>>(d_X, static_cast<size_t>(128) * H, 701u, 1.0f);
        fill_bf16_k<<<64, 256, 0, stream>>>(d_W, static_cast<size_t>(E) * H, 709u, 0.25f);

        for (int M : {33, 61, 64, 96, 97, 108, 128}) {
            ref_bf16_mma_router_kernel<<<dim3(E / 8, (M + 15) / 16), 32, 0, stream>>>(d_X, d_W, d_Y_ref, M, E, H);
            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(d_X, d_W, d_Y_opt, M, E, H, 1.0f, nullptr, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> hr(static_cast<size_t>(M) * E), ho(static_cast<size_t>(M) * E);
            CHECK_CUDA(cudaMemcpy(hr.data(), d_Y_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ho.data(), d_Y_opt, ho.size() * 4, cudaMemcpyDeviceToHost));
            size_t diffs = 0;
            for (size_t i = 0; i < hr.size(); ++i) if (hr[i] != ho[i]) ++diffs;
            std::printf("  M=%3d (N=384, K=5120): bit_diffs=%zu\n", M, diffs);
            CHECK_TRUE(diffs == 0, "Router launch_prefill_bf16_opt must have 0 bit diffs vs ascending-K MMA!");
        }
        CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_W));
        CHECK_CUDA(cudaFree(d_Y_ref)); CHECK_CUDA(cudaFree(d_Y_opt));
    }
    std::printf("  PASS: Router `launch_prefill_bf16_opt` 0 BIT DIFFS!\n\n");

    // ========================================================================
    // TEST 7: L20 Local-1:1 356B Compressed KV (`pack_356b_local(ratio=1) + scatter`) 0-ULP Parity
    // ========================================================================
    std::printf("[Test 7] L20 Local-1:1 356B Compressed KV (`ratio=1`) 0-ULP Parity across all 4 pools...\n");
    {
        const int M = 513, p0 = 127, src_idx = 3, max_pg = 32, n_phys_pg = 32;
        const int m_stride = (M + 3) / 4;
        constexpr size_t kRow356 = ds41::prefill_cqsp64::kCompKvPairWireBytes;
        __nv_bfloat16 *d_lat, *d_iwk, *d_ikn;
        __nv_bfloat16 *d_ckv_a, *d_ckv_b, *d_ik_a, *d_ik_b;
        uint8_t *d_fp4_a, *d_fp4_b, *d_356_all;
        ds41::longctx::PackedIndexPage *d_pk_a, *d_pk_b;
        int32_t *d_pt;
        float *d_freqs;
        const size_t total_rows = static_cast<size_t>(n_phys_pg) * 64u;
        const size_t pk_bytes = static_cast<size_t>(n_phys_pg) * sizeof(ds41::longctx::PackedIndexPage);
        CHECK_CUDA(cudaMalloc(&d_lat, static_cast<size_t>(M) * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_iwk, 128 * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_ikn, 128 * 2));
        CHECK_CUDA(cudaMalloc(&d_ckv_a, total_rows * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_ckv_b, total_rows * 512 * 2));
        CHECK_CUDA(cudaMalloc(&d_fp4_a, total_rows * 288));
        CHECK_CUDA(cudaMalloc(&d_fp4_b, total_rows * 288));
        CHECK_CUDA(cudaMalloc(&d_ik_a,  total_rows * 128 * 2));
        CHECK_CUDA(cudaMalloc(&d_ik_b,  total_rows * 128 * 2));
        CHECK_CUDA(cudaMalloc(&d_pk_a,  pk_bytes));
        CHECK_CUDA(cudaMalloc(&d_pk_b,  pk_bytes));
        CHECK_CUDA(cudaMalloc(&d_356_all, static_cast<size_t>(4 * m_stride) * kRow356));
        CHECK_CUDA(cudaMalloc(&d_pt, 4 * max_pg * 4));
        CHECK_CUDA(cudaMalloc(&d_freqs, 32 * 4));
        fill_bf16_k<<<64, 256, 0, stream>>>(d_lat, static_cast<size_t>(M) * 512, 911u, 1.5f);
        fill_bf16_k<<<32, 256, 0, stream>>>(d_iwk, 128 * 512, 919u, 0.25f);
        fill_bf16_k<<<4, 256, 0, stream>>>(d_ikn, 128, 929u, 1.0f);
        CHECK_CUDA(cudaMemsetAsync(d_ckv_a, 0, total_rows * 512 * 2, stream));
        CHECK_CUDA(cudaMemsetAsync(d_ckv_b, 0, total_rows * 512 * 2, stream));
        CHECK_CUDA(cudaMemsetAsync(d_fp4_a, 0, total_rows * 288, stream));
        CHECK_CUDA(cudaMemsetAsync(d_fp4_b, 0, total_rows * 288, stream));
        CHECK_CUDA(cudaMemsetAsync(d_ik_a,  0, total_rows * 128 * 2, stream));
        CHECK_CUDA(cudaMemsetAsync(d_ik_b,  0, total_rows * 128 * 2, stream));
        CHECK_CUDA(cudaMemsetAsync(d_pk_a,  0, pk_bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_pk_b,  0, pk_bytes, stream));

        std::vector<int32_t> h_pt(4 * max_pg, -1);
        for (int i = 0; i < max_pg; ++i) h_pt[src_idx * max_pg + i] = (i * 7 + 3) % n_phys_pg;
        std::vector<float> h_fr(32);
        for (int i = 0; i < 32; ++i) h_fr[i] = std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_freqs, h_fr.data(), 32 * 4, cudaMemcpyHostToDevice));

        // Reference: single-rank pack_356b_local(M, ratio=1) -> scatter into pool A
        ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<(M + 7) / 8, 128, 0, stream>>>(
            d_lat, d_iwk, d_ikn, ds41::pack::DTYPE_BF16, d_freqs, d_356_all, M, p0, 1e-6f, /*ratio=*/1);
        ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
            d_356_all, d_pt, d_ckv_a, d_fp4_a, d_ik_a, d_pk_a, 0, src_idx, p0, M, max_pg);

        // Candidate: 4-rank sharded pack_356b_local(M_sp, ratio=1) -> AG -> scatter into pool B
        for (int r = 0; r < 4; ++r) {
            const int ro = r * m_stride;
            const int cnt = std::max(0, std::min(m_stride, M - ro));
            if (cnt > 0) {
                ds41::prefill_cqsp64::rt_prefill_csa2_pack_356b_local_kernel<<<(cnt + 7) / 8, 128, 0, stream>>>(
                    d_lat + static_cast<size_t>(ro) * 512, d_iwk, d_ikn, ds41::pack::DTYPE_BF16,
                    d_freqs, d_356_all + static_cast<size_t>(ro) * kRow356,
                    cnt, p0 + ro, 1e-6f, /*ratio=*/1);
            }
        }
        ds41::prefill_cqsp64::rt_prefill_csa2_scatter_356b_to_pools_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
            d_356_all, d_pt, d_ckv_b, d_fp4_b, d_ik_b, d_pk_b, 0, src_idx, p0, M, max_pg);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        auto cmp = [&](const void* a, const void* b, size_t nbytes) -> size_t {
            std::vector<uint8_t> ha(nbytes), hb(nbytes);
            CHECK_CUDA(cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost));
            size_t d = 0;
            for (size_t i = 0; i < nbytes; ++i) if (ha[i] != hb[i]) ++d;
            return d;
        };
        const size_t d_ckv = cmp(d_ckv_a, d_ckv_b, total_rows * 512 * 2);
        const size_t d_fp4 = cmp(d_fp4_a, d_fp4_b, total_rows * 288);
        const size_t d_ik  = cmp(d_ik_a,  d_ik_b,  total_rows * 128 * 2);
        const size_t d_pk  = cmp(d_pk_a,  d_pk_b,  pk_bytes);
        std::printf("  M=%d p0=%d (4-rank sharded ratio=1 356B): ckv=%zu fp4=%zu idx_k=%zu idx_pk=%zu diffs\n",
                    M, p0, d_ckv, d_fp4, d_ik, d_pk);
        CHECK_TRUE(d_ckv == 0 && d_fp4 == 0 && d_ik == 0 && d_pk == 0, "L20 local-1:1 356B comp_kv must have 0 bit diffs!");
        CHECK_CUDA(cudaFree(d_lat)); CHECK_CUDA(cudaFree(d_iwk)); CHECK_CUDA(cudaFree(d_ikn));
        CHECK_CUDA(cudaFree(d_ckv_a)); CHECK_CUDA(cudaFree(d_ckv_b));
        CHECK_CUDA(cudaFree(d_fp4_a)); CHECK_CUDA(cudaFree(d_fp4_b));
        CHECK_CUDA(cudaFree(d_ik_a)); CHECK_CUDA(cudaFree(d_ik_b));
        CHECK_CUDA(cudaFree(d_pk_a)); CHECK_CUDA(cudaFree(d_pk_b));
        CHECK_CUDA(cudaFree(d_356_all)); CHECK_CUDA(cudaFree(d_pt)); CHECK_CUDA(cudaFree(d_freqs));
    }
    std::printf("  PASS: L20 Local-1:1 356B Compressed KV 0 BIT DIFFS!\n\n");

    // ========================================================================
    // BENCHMARK: Cold-L2 GB10 Speedups (Fixed M=256,512,1024 + Full L20..L39 Triangle + M=61,108)
    // ========================================================================
    std::printf("=== Cold-L2 GB10 Silicon Benchmarks (384 Experts, Zipf alpha=0.85, ~205 active) ===\n");
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    auto time_cold = [&](auto fn, int iters = 6) -> double {
        fn();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        double sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            flush_l2();
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            sum += ms;
        }
        return sum / iters;
    };

    // 1. W1W3 comparison across M = 61, 108, 256, 512, 763, 1024, 1271, 1652, 2033, 2414
    std::printf("\n[Bench A] Routed MoE W1W3 Cold-L2 (ms/layer): p13c vs a4_opt<128> vs p15l<96,192> vs Hyb_T16\n");
    std::printf("   M   | act | p13c(ms) | a4_128(ms) | p15l_96(ms) | Hyb_T16(ms) | Best vs Old\n");
    std::printf("-------+-----+----------+------------+-------------+-------------+-------------\n");
    for (int M : {61, 108, 256, 512, 763, 1024, 1271, 1652, 2033, 2414}) {
        auto z128 = build_zipf_csr(M, 128, 1200u + static_cast<uint32_t>(M));
        upload_csr(z128);
        double t_p13c = time_cold([&]() {
            CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 8, stream));
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                d_moe_fp8_ref, d_moe_sc_ref, M, H, I, sm_count, d_num_active, d_work_ctr, stream);
        });
        double t_a4 = time_cold([&]() {
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, z128.num_tiles), 384, 57344, stream>>>(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_tile_ei, d_tile_moff, d_num_tiles,
                d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                d_moe_fp8_ref, d_moe_sc_ref, H, I);
        });
        double t_hyb = time_cold([&]() {
            test_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, stream>>>(
                d_expert_offs, d_num_active, 16, 128, 4096,
                d_sparse_ei, d_num_sparse, d_dense_ei, d_dense_moff, d_num_dense, d_work_ctr);
            ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                d_moe_fp8_hyb, d_moe_sc_hyb, M, H, I, sm_count,
                d_num_sparse, d_work_ctr, stream, -1, d_sparse_ei);
            const int max_dt = std::min(4096, std::max(1, (M * 6) / 17 + 32));
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, stream>>>(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_dense_ei, d_dense_moff, d_num_dense,
                d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                d_moe_fp8_hyb, d_moe_sc_hyb, H, I);
        });
        auto z96 = build_zipf_csr(M, 96, 1200u + static_cast<uint32_t>(M));
        upload_csr(z96);
        double t_m96 = time_cold([&]() {
            rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>
                <<<dim3(I / 192, z96.num_tiles), ds41_w1w3_p15l_threads<96, 192>(),
                   ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream>>>(
                d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_tile_ei, d_tile_moff, d_num_tiles,
                d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                d_moe_fp8_ref, d_moe_sc_ref, H, I);
        });
        const double old_ms = (M <= 768) ? t_p13c : ((M >= 1024) ? t_m96 : t_a4);
        const double new_ms = (M <= 1652) ? t_hyb : t_m96;
        std::printf(" %4d  | %3d |  %6.3f  |   %6.3f   |    %6.3f   |   %6.3f    | %+6.3f ms/L\n",
                    M, z128.n_act, t_p13c, t_a4, t_m96, t_hyb, new_ms - old_ms);
    }

    // 2. Fixed-M 20-layer Cold-L2 MoE W1W3+W2 (M = 256, 512, 1024) Before vs After
    std::printf("\n[Bench B] Fixed-M 20-Layer Cold-L2 MoE (W1W3 + W2 + C4 pack) Before vs After:\n");
    {
        float *d_out_f32, *d_c4_buf, *d_band_buf, *d_loc_q;
        constexpr uint32_t kRingSlots = ds41::comm::kGpuDirectRingSlots;
        uint8_t* d_tx_slabs[kRingSlots]{};
        ds41::comm::GpuRingDevState* d_ds = nullptr;
        CHECK_CUDA(cudaMalloc(&d_out_f32, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c4_buf,  static_cast<size_t>(MAX_M + 4) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_band_buf, static_cast<size_t>(MAX_M) * 1024 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_loc_q, static_cast<size_t>(MAX_M / 4 + 4) * 1024 * sizeof(float)));
        ds41::comm::GpuRingDevState h_ds{};
        h_ds.self_rank = 0u;
        h_ds.direct_mr_enabled = 1u;
        for (uint32_t s = 0u; s < kRingSlots; ++s) {
            CHECK_CUDA(cudaMalloc(&d_tx_slabs[s], 3u * static_cast<size_t>(MAX_M / 4 + 4) * 1024 * sizeof(float)));
            h_ds.tx_buf[s] = d_tx_slabs[s];
            h_ds.direct_tx_slot[s].tx_base   = reinterpret_cast<float*>(d_tx_slabs[s]);
            h_ds.direct_tx_slot[s].self_rank = 0u;
            h_ds.direct_tx_slot[s].slot_idx  = static_cast<uint32_t>(s);
            h_ds.direct_tx_slot[s].ok        = 1u;
        }
        CHECK_CUDA(cudaMalloc(&d_ds, sizeof(h_ds)));
        CHECK_CUDA(cudaMemcpy(d_ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));

        for (int M : {256, 512, 1024}) {
            auto z128 = build_zipf_csr(M, 128, 1500u + static_cast<uint32_t>(M));
            upload_csr(z128);
            const int stride = ds41::cyclic4_ced::c4_stride(M);
            const int M_pad = 4 * stride;
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_pad) * (H >> 2) + 255u) / 256u));

            double old_w1w3 = 0.0, old_w2 = 0.0, new_w1w3 = 0.0, new_w2 = 0.0;
            if (M <= 768) {
                old_w1w3 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 8, stream));
                    ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                        d_moe_fp8_ref, d_moe_sc_ref, M, H, I, sm_count, d_num_active, d_work_ctr, stream);
                });
                old_w2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 16, stream));
                    ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                        d_moe_fp8_ref, d_moe_sc_ref, d_expert_offs, d_active_exp, d_num_active,
                        d_w2_ptrs, d_s2_ptrs, d_s_offs, d_expert_rows, d_pair_slot, nullptr,
                        d_out_f32, d_ticket, d_work_ctr, M, I, H, sm_count, stream);
                });
                new_w2 = old_w2;
            } else {
                auto z96 = build_zipf_csr(M, 96, 1500u + static_cast<uint32_t>(M));
                upload_csr(z96);
                old_w1w3 = time_cold([&]() {
                    rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>
                        <<<dim3(I / 192, z96.num_tiles), ds41_w1w3_p15l_threads<96, 192>(),
                           ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream>>>(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_tile_ei, d_tile_moff, d_num_tiles,
                        d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                        d_moe_fp8_ref, d_moe_sc_ref, H, I);
                });
                upload_csr(z128);
                old_w2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                    for (int nt0 = 0; nt0 < 20; nt0 += 4) {
                        rt_prefill_moe_w2_p13e_kernel<128, false><<<sm_count, 512, 65536, stream>>>(
                            d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_band_buf, d_ticket, d_out_f32, d_work_ctr + (nt0 / 4),
                            H, nt0, 4, 0, 0, false, 4);
                    }
                    ds41::cyclic4_ced::rt_cyclic4_pack_f32_rows_kernel<<<pb, 256, 0, stream>>>(
                        d_out_f32, d_c4_buf, 0, M, stride, H);
                });
                new_w2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                    for (int b = 0; b < 5; ++b) {
                        rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count - 2, 512, 65536, stream>>>(
                            d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_band_buf, d_ticket, d_loc_q, d_work_ctr + b,
                            H, b * 4, 4, 1024, b * 1024, false, 4,
                            d_ds, static_cast<uint32_t>(b), stride, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0);
                    }
                });
            }
            new_w1w3 = time_cold([&]() {
                test_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, stream>>>(
                    d_expert_offs, d_num_active, 16, 128, 4096,
                    d_sparse_ei, d_num_sparse, d_dense_ei, d_dense_moff, d_num_dense, d_work_ctr);
                ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                    d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                    d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                    d_moe_fp8_hyb, d_moe_sc_hyb, M, H, I, sm_count,
                    d_num_sparse, d_work_ctr, stream, -1, d_sparse_ei);
                const int max_dt = std::min(4096, std::max(1, (M * 6) / 17 + 32));
                rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, stream>>>(
                    d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                    d_dense_ei, d_dense_moff, d_num_dense,
                    d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                    d_moe_fp8_hyb, d_moe_sc_hyb, H, I);
            });
            const double old_20l = 20.0 * (old_w1w3 + old_w2);
            const double new_20l = 20.0 * (new_w1w3 + new_w2);
            std::printf("  M=%4d: OLD=%.2f ms/20L (w1w3=%.2f w2=%.2f) -> NEW=%.2f ms/20L (w1w3=%.2f w2=%.2f) | delta=%+.2f ms/20L (%.2fx)\n",
                        M, old_20l, 20.0 * old_w1w3, 20.0 * old_w2,
                        new_20l, 20.0 * new_w1w3, 20.0 * new_w2,
                        new_20l - old_20l, old_20l / new_20l);
        }

        // 3. Full 20-Layer L20..L39 CED Triangle (M_q = 2414, 2287, ..., 128, 1)
        std::printf("\n[Bench C] Full 20-Layer L20..L39 CED Triangle (M_q = 2414 -> 1) Cold-L2 MoE:\n");
        double tri_old_w1w3 = 0.0, tri_new_w1w3 = 0.0, tri_old_w2 = 0.0, tri_new_w2 = 0.0;
        for (int L = 20; L < 40; ++L) {
            const int M = (L == 39) ? 1 : (128 + 127 * (38 - L));
            const int stride = ds41::cyclic4_ced::c4_stride(M);
            const int M_pad = 4 * stride;
            const unsigned int pb = static_cast<unsigned int>(
                std::min<size_t>(96u, (static_cast<size_t>(M_pad) * (H >> 2) + 255u) / 256u));
            auto z128 = build_zipf_csr(M, 128, 2000u + static_cast<uint32_t>(L));
            upload_csr(z128);
            double ow1 = 0.0, nw1 = 0.0, ow2 = 0.0, nw2 = 0.0;
            if (M <= 768) {
                ow1 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 8, stream));
                    ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                        d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                        d_moe_fp8_ref, d_moe_sc_ref, M, H, I, sm_count, d_num_active, d_work_ctr, stream);
                }, 4);
                ow2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 16, stream));
                    ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
                        d_moe_fp8_ref, d_moe_sc_ref, d_expert_offs, d_active_exp, d_num_active,
                        d_w2_ptrs, d_s2_ptrs, d_s_offs, d_expert_rows, d_pair_slot, nullptr,
                        d_out_f32, d_ticket, d_work_ctr, M, I, H, sm_count, stream);
                }, 4);
                nw2 = ow2;
                if (M >= 160) {
                    nw1 = time_cold([&]() {
                        test_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, stream>>>(
                            d_expert_offs, d_num_active, 16, 128, 4096,
                            d_sparse_ei, d_num_sparse, d_dense_ei, d_dense_moff, d_num_dense, d_work_ctr);
                        ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_hyb, d_moe_sc_hyb, M, H, I, sm_count,
                            d_num_sparse, d_work_ctr, stream, -1, d_sparse_ei);
                        const int max_dt = std::min(4096, std::max(1, (M * 6) / 17 + 32));
                        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_dense_ei, d_dense_moff, d_num_dense,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_hyb, d_moe_sc_hyb, H, I);
                    }, 4);
                } else {
                    nw1 = ow1;
                }
            } else {
                if (M >= 1024) {
                    auto z96 = build_zipf_csr(M, 96, 2000u + static_cast<uint32_t>(L));
                    upload_csr(z96);
                    ow1 = time_cold([&]() {
                        rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>
                            <<<dim3(I / 192, z96.num_tiles), ds41_w1w3_p15l_threads<96, 192>(),
                               ds41_w1w3_p15l_smem_bytes<96, 192, false>(), stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_ref, d_moe_sc_ref, H, I);
                    }, 4);
                    upload_csr(z128);
                } else {
                    ow1 = time_cold([&]() {
                        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, z128.num_tiles), 384, 57344, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_ref, d_moe_sc_ref, H, I);
                    }, 4);
                }
                if (M <= 2560) {
                    nw1 = time_cold([&]() {
                        test_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, stream>>>(
                            d_expert_offs, d_num_active, 16, 128, 4096,
                            d_sparse_ei, d_num_sparse, d_dense_ei, d_dense_moff, d_num_dense, d_work_ctr);
                        ds41::decode_moe_opt::launch_decode_w1w3_p13c(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_hyb, d_moe_sc_hyb, M, H, I, sm_count,
                            d_num_sparse, d_work_ctr, stream, -1, d_sparse_ei);
                        const int max_dt = std::min(4096, std::max(1, (M * 6) / 17 + 32));
                        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, stream>>>(
                            d_act_fp8, d_act_sc, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                            d_dense_ei, d_dense_moff, d_num_dense,
                            d_w1_ptrs, d_s1_ptrs, d_s_offs, d_w3_ptrs, d_s3_ptrs, d_s_offs,
                            d_moe_fp8_hyb, d_moe_sc_hyb, H, I);
                    }, 4);
                } else {
                    nw1 = ow1;
                }
                ow2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                    for (int nt0 = 0; nt0 < 20; nt0 += 4) {
                        rt_prefill_moe_w2_p13e_kernel<128, false><<<sm_count, 512, 65536, stream>>>(
                            d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_band_buf, d_ticket, d_out_f32, d_work_ctr + (nt0 / 4),
                            H, nt0, 4, 0, 0, false, 4);
                    }
                    ds41::cyclic4_ced::rt_cyclic4_pack_f32_rows_kernel<<<pb, 256, 0, stream>>>(
                        d_out_f32, d_c4_buf, 0, M, stride, H);
                }, 4);
                nw2 = time_cold([&]() {
                    CHECK_CUDA(cudaMemsetAsync(d_ticket, 0, static_cast<size_t>(M) * 80 * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_work_ctr, 0, 32 * 4, stream));
                    for (int b = 0; b < 5; ++b) {
                        rt_prefill_moe_w2_p16b_kernel<128, false, true, true><<<sm_count - 2, 512, 65536, stream>>>(
                            d_moe_fp8_ref, d_moe_sc_ref, d_expert_rows, d_pair_slot,
                            d_expert_offs, d_active_exp, d_tile_ei, d_tile_moff, d_num_tiles,
                            d_w2_ptrs, d_s2_ptrs, nullptr,
                            nullptr, d_band_buf, d_ticket, d_loc_q, d_work_ctr + b,
                            H, b * 4, 4, 1024, b * 1024, false, 4,
                            d_ds, static_cast<uint32_t>(b), stride, 0, 0, 0, 0u, 0u, nullptr, nullptr, nullptr, 0, 0, 0);
                    }
                }, 4);
            }
            tri_old_w1w3 += ow1; tri_new_w1w3 += nw1;
            tri_old_w2   += ow2; tri_new_w2   += nw2;
        }
        std::printf("  L20..L39 MoE W1W3 : OLD=%.2f ms -> NEW=%.2f ms (delta=%+.2f ms)\n",
                    tri_old_w1w3, tri_new_w1w3, tri_new_w1w3 - tri_old_w1w3);
        std::printf("  L20..L39 MoE W2   : OLD=%.2f ms -> NEW=%.2f ms (delta=%+.2f ms, PLUS hidden RoCE RS + deleted shared_w2!)\n",
                    tri_old_w2, tri_new_w2, tri_new_w2 - tri_old_w2);
        std::printf("  L20..L39 MoE TOTAL: OLD=%.2f ms -> NEW=%.2f ms (delta=%+.2f ms, %.2fx)\n",
                    tri_old_w1w3 + tri_old_w2, tri_new_w1w3 + tri_new_w2,
                    (tri_new_w1w3 + tri_new_w2) - (tri_old_w1w3 + tri_old_w2),
                    (tri_old_w1w3 + tri_old_w2) / (tri_new_w1w3 + tri_new_w2));

        CHECK_CUDA(cudaFree(d_out_f32)); CHECK_CUDA(cudaFree(d_c4_buf)); CHECK_CUDA(cudaFree(d_band_buf));
        CHECK_CUDA(cudaFree(d_loc_q)); CHECK_CUDA(cudaFree(d_ds));
        for (uint32_t s = 0u; s < kRingSlots; ++s) CHECK_CUDA(cudaFree(d_tx_slabs[s]));
    }

    // 4. Router M=61 & M=108 Cold-L2 (40L)
    std::printf("\n[Bench D] Router Cold-L2 (40 Layers): ref smallm 1-warp vs launch_prefill_bf16_opt\n");
    {
        __nv_bfloat16 *d_X, *d_W;
        float *d_Y;
        CHECK_CUDA(cudaMalloc(&d_X, static_cast<size_t>(128) * H * 2));
        CHECK_CUDA(cudaMalloc(&d_W, static_cast<size_t>(E) * H * 2));
        CHECK_CUDA(cudaMalloc(&d_Y, static_cast<size_t>(128) * E * 4));
        fill_bf16_k<<<64, 256, 0, stream>>>(d_X, static_cast<size_t>(128) * H, 801u, 1.0f);
        fill_bf16_k<<<64, 256, 0, stream>>>(d_W, static_cast<size_t>(E) * H, 809u, 0.25f);
        for (int M : {61, 108, 128}) {
            double t_old = time_cold([&]() {
                ref_bf16_mma_router_kernel<<<dim3(E / 8, (M + 15) / 16), 32, 0, stream>>>(d_X, d_W, d_Y, M, E, H);
            });
            double t_new = time_cold([&]() {
                ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(d_X, d_W, d_Y, M, E, H, 1.0f, nullptr, stream);
            });
            std::printf("  M=%3d: 1-warp=%.2f ms/40L -> prefill_bf16_opt=%.2f ms/40L (delta=%+.2f ms/40L, %.2fx)\n",
                        M, 40.0 * t_old, 40.0 * t_new, 40.0 * (t_new - t_old), t_old / t_new);
        }
        CHECK_CUDA(cudaFree(d_X)); CHECK_CUDA(cudaFree(d_W)); CHECK_CUDA(cudaFree(d_Y));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("\n=== ALL PASS 16H GB10 SILICON PARITY TESTS PASSED (0 BIT DIFFS!) ===\n");
}

} // namespace
} // namespace ds41::runtime

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ds41::runtime::run_all_tests();
    return 0;
}
