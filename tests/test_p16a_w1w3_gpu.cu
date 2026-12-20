// ============================================================================
// tests/test_p16a_w1w3_gpu.cu — Pass 16A Moonshot-3 GB10 (sm_121a)
//   0-ULP Bit-Exact Verifier & Cold-L2 Silicon Benchmark Harness
//
// Verifies:
//   Part 1: 0-ULP bit-exact parity (`0` bit diffs across `act_fp8` AND `act_sc`)
//           of `rt_prefill_moe_w1w3_p16a_kernel` (1D expert-local N-major, 2D
//           fallback, and 48-CTA persistent; M_TILE=128 & M_TILE=64) vs
//           `rt_prefill_moe_w1w3_a4_opt_kernel` across M = 129, 1027, 4096,
//           4097, 8192, 8193, 16384, 16385 (including M % 4 != 0!), both hybrid
//           compressed scales & raw UE8M0 scales, and uniform + Zipf routing.
//   Part 2: 0-ULP bit-exact end-to-end MoE parity (`W1W3 + W2`, `0` bit diffs
//           across all FP32 elements of `moe_out_f32[0..M, 5120]`) of our
//           Hybrid 16K Partitioned `[A | B]` CSR (`Unified 16K W1W3` +
//           `Partitioned W2 A (8K)` + `Partitioned W2 B (8K)`) against
//           Mode 2 Split (`8K A` + `8K B`) across M = 4097 (2048 + 2049),
//           M = 12288 (6144 + 6144), and M = 16384 (8192 + 8192, Zipf + Unif).
//   Part 3: Real Cold-L2 GB10 silicon benchmark (64 MiB L2 flush between iters,
//           full 384-expert MXFP4 weights = 1.203 GB W1W3 + 0.602 GB W2):
//           - M = 8192 (Uniform & Zipf): `a4_opt` vs `p16a`
//           - M = 16384 unified (`a4_opt` vs `p16a`) vs `2 x 8192` split
//           - End-to-End MoE (`CSR + W1W3 + W2`): Mode 2 `2 x 8K` vs
//             Hybrid `16K P16A W1W3 + Split 8K+8K W2`!
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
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

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                  \
                     #call, __FILE__, __LINE__, cudaGetErrorString(_e));      \
        std::exit(1);                                                         \
    }                                                                         \
} while (0)

namespace ds41::runtime {
inline constexpr int kKvPageTokens = 64;

namespace {

// ============================================================================
// Exact Device Primitives matching src/ds41_tp4_runtime.cu
// ============================================================================
[[maybe_unused]] __device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

[[maybe_unused]] __device__ __forceinline__ float dev_ue8m0_to_float(uint8_t s) {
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

[[maybe_unused]] __device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

[[maybe_unused]] __device__ __forceinline__ float dev_fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

[[maybe_unused]] __device__ __forceinline__ float dev_quant_fp4_e2m1_scalar(float scaled) {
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

__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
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

template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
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
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

[[maybe_unused]] __device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e4m3(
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Include production baseline headers + our new Pass 16A header!
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_ldmatrix_moe.cuh"
#include "ds41_prefill_w1w3_warp_tma.cuh"

// L2 cache buster (64 MiB >> 24 MiB GB10 L2)
__global__ void flush_l2_kernel(uint4* __restrict__ buf, size_t n_u4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(0x13579BDFu, 0x2468ACE0u, 0xCAFEBABEu, 0xDEADBEEFu);
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

struct HostCsr {
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs;
    std::vector<int32_t> expert_rows;
    std::vector<float>   pair_rw;
    std::vector<uint8_t> pair_slot;
    std::vector<int32_t> tile_ei;
    std::vector<int32_t> tile_moff;
    int32_t num_active = 0;
    int32_t num_tiles = 0;
};

HostCsr build_host_csr(const std::vector<int32_t>& eids, const std::vector<float>& rw, int M, int m_tile) {
    HostCsr c;
    std::vector<std::vector<int>> buckets(kNumRoutedExperts);
    for (int i = 0; i < M * kTopK; ++i) {
        buckets[eids[i]].push_back(i);
    }
    c.active_exp.assign(kNumRoutedExperts, 0);
    c.expert_offs.assign(kNumRoutedExperts + 1, 0);
    int n_act = 0, off = 0;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        if (!buckets[e].empty()) {
            c.active_exp[n_act] = e;
            off += static_cast<int>(buckets[e].size());
            ++n_act;
            c.expert_offs[n_act] = off;
        }
    }
    for (int ei = n_act; ei < kNumRoutedExperts; ++ei) c.expert_offs[ei + 1] = off;
    c.num_active = n_act;
    c.expert_rows.resize(M * kTopK);
    c.pair_rw.resize(M * kTopK);
    c.pair_slot.resize(M * kTopK);
    int cur = 0;
    for (int ei = 0; ei < n_act; ++ei) {
        const int e = c.active_exp[ei];
        for (int idx : buckets[e]) {
            c.expert_rows[cur] = idx / kTopK;
            c.pair_rw[cur]     = rw[idx];
            c.pair_slot[cur]   = static_cast<uint8_t>(idx % kTopK);
            ++cur;
        }
    }
    for (int ei = 0; ei < n_act; ++ei) {
        int cnt = c.expert_offs[ei + 1] - c.expert_offs[ei];
        for (int mo = 0; mo < cnt; mo += m_tile) {
            c.tile_ei.push_back(ei);
            c.tile_moff.push_back(mo);
        }
    }
    c.num_tiles = static_cast<int32_t>(c.tile_ei.size());
    return c;
}

void build_hybrid_scale_blob(
    std::mt19937& rng,
    int n_rows, int k_blks,
    std::vector<uint8_t>& blob,
    std::vector<uint32_t>& offs
) {
    blob.clear();
    offs.resize(n_rows);
    for (int r = 0; r < n_rows; ++r) {
        offs[r] = static_cast<uint32_t>(blob.size());
        // Realistic DS-4.1 hybrid scale mix (~95% mode-1, ~4% mode-2, ~1% mode-0;
        // every expert's 576 rows exercise all 3 modes for 0-ULP verification).
        const int m = r % 100;
        if (m < 95) {
            blob.push_back(1u);
            blob.push_back(static_cast<uint8_t>(120 + (rng() % 12)));
            int n_bytes = (k_blks + 7) / 8;
            for (int b = 0; b < n_bytes; ++b) blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else if (m < 99) {
            blob.push_back(2u);
            blob.push_back(static_cast<uint8_t>(118 + (rng() % 12)));
            int n_bytes = (k_blks + 3) / 4;
            for (int b = 0; b < n_bytes; ++b) blob.push_back(static_cast<uint8_t>(rng() & 0xFFu));
        } else {
            blob.push_back(0u);
            for (int k = 0; k < k_blks; ++k) blob.push_back(static_cast<uint8_t>(120 + (rng() % 15)));
        }
    }
}

void gen_routing(std::mt19937& rng, int M, bool zipf, std::vector<int32_t>& eids, std::vector<float>& rw) {
    eids.resize(M * kTopK);
    rw.resize(M * kTopK);
    std::vector<double> probs(kNumRoutedExperts);
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        probs[e] = zipf ? (1.0 / std::pow(static_cast<double>(e + 4), 0.75)) : 1.0;
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    std::uniform_real_distribution<float> u01(0.05f, 0.35f);
    for (int tok = 0; tok < M; ++tok) {
        int chosen[kTopK];
        for (int s = 0; s < kTopK; ++s) {
            int e = 0;
            bool dup = true;
            while (dup) {
                e = dist(rng);
                dup = false;
                for (int j = 0; j < s; ++j) if (chosen[j] == e) dup = true;
            }
            chosen[s] = e;
        }
        std::sort(chosen, chosen + kTopK);
        float sum = 0.0f;
        float w[kTopK];
        for (int s = 0; s < kTopK; ++s) { w[s] = u01(rng); sum += w[s]; }
        for (int s = 0; s < kTopK; ++s) {
            eids[tok * kTopK + s] = chosen[s];
            rw[tok * kTopK + s]   = w[s] / sum;
        }
    }
}

struct BenchFixture {
    static constexpr int H = kHiddenSize;      // 5120
    static constexpr int I = kMoeInterPerRank; // 576
    static constexpr int E = kNumRoutedExperts;// 384
    static constexpr int MAX_M = 16385;
    static constexpr int MAX_PAIRS = MAX_M * kTopK;

    uint8_t*  d_w1_slab = nullptr;
    uint8_t*  d_w3_slab = nullptr;
    uint8_t*  d_w2_slab = nullptr;
    uint8_t*  d_s1_raw_slab = nullptr;
    uint8_t*  d_s3_raw_slab = nullptr;
    uint8_t*  d_s2_raw_slab = nullptr;
    uint8_t*  d_s1_hyb_blob = nullptr;
    uint8_t*  d_s3_hyb_blob = nullptr;
    uint8_t*  d_s2_hyb_blob = nullptr;
    uint32_t* d_s1_hyb_offs = nullptr;
    uint32_t* d_s3_hyb_offs = nullptr;
    uint32_t* d_s2_hyb_offs = nullptr;

    const uint8_t**  d_w1_ptrs = nullptr;
    const uint8_t**  d_w3_ptrs = nullptr;
    const uint8_t**  d_w2_ptrs = nullptr;
    const uint8_t**  d_s1_raw_ptrs = nullptr;
    const uint8_t**  d_s3_raw_ptrs = nullptr;
    const uint8_t**  d_s2_raw_ptrs = nullptr;
    const uint8_t**  d_s1_hyb_ptrs = nullptr;
    const uint8_t**  d_s3_hyb_ptrs = nullptr;
    const uint8_t**  d_s2_hyb_ptrs = nullptr;
    const uint32_t** d_s1_offs_ptrs = nullptr;
    const uint32_t** d_s3_offs_ptrs = nullptr;
    const uint32_t** d_s2_offs_ptrs = nullptr;

    uint8_t*  d_x_fp8 = nullptr;
    uint8_t*  d_x_sc  = nullptr;
    int32_t*  d_eids  = nullptr;
    float*    d_rw    = nullptr;
    int32_t*  d_active_exp = nullptr;
    int32_t*  d_expert_offs = nullptr;
    int32_t*  d_expert_mid = nullptr;
    int32_t*  d_expert_rows = nullptr;
    float*    d_pair_rw = nullptr;
    uint8_t*  d_pair_slot = nullptr;
    int32_t*  d_tok_to_pairs = nullptr;
    int32_t*  d_num_active = nullptr;
    int32_t*  d_tile_ei = nullptr;
    int32_t*  d_tile_moff = nullptr;
    int32_t*  d_num_tiles = nullptr;
    uint32_t* d_work_ctr = nullptr;
    Ds41P16aWorkItem* d_work_items = nullptr;
    int32_t*  d_num_work = nullptr;

    uint8_t*  d_act_fp8_ref = nullptr;
    uint8_t*  d_act_sc_ref  = nullptr;
    uint8_t*  d_act_fp8_cand = nullptr;
    uint8_t*  d_act_sc_cand  = nullptr;

    float*    d_shared_out = nullptr;
    float*    d_moe_out_ref = nullptr;
    float*    d_moe_out_cand = nullptr;
    float*    d_moe_out_band = nullptr;
    uint32_t* d_ticket = nullptr;

    uint4*    d_l2_flush = nullptr;
    size_t    l2_flush_u4 = (64ULL * 1024ULL * 1024ULL) / sizeof(uint4);

    void init() {
        std::mt19937 rng(20261215u);
        const size_t w13_per_e = static_cast<size_t>(I) * (H / 2);
        const size_t w2_per_e  = static_cast<size_t>(H) * (I / 2);
        const size_t s13_raw_e = static_cast<size_t>(I) * (H / 32);
        const size_t s2_raw_e  = static_cast<size_t>(H) * (I / 32);

        CUDA_CHECK(cudaMalloc(&d_w1_slab, static_cast<size_t>(E) * w13_per_e));
        CUDA_CHECK(cudaMalloc(&d_w3_slab, static_cast<size_t>(E) * w13_per_e));
        CUDA_CHECK(cudaMalloc(&d_w2_slab, static_cast<size_t>(E) * w2_per_e));
        CUDA_CHECK(cudaMalloc(&d_s1_raw_slab, static_cast<size_t>(E) * s13_raw_e));
        CUDA_CHECK(cudaMalloc(&d_s3_raw_slab, static_cast<size_t>(E) * s13_raw_e));
        CUDA_CHECK(cudaMalloc(&d_s2_raw_slab, static_cast<size_t>(E) * s2_raw_e));

        std::vector<uint8_t> tmp_w(w13_per_e);
        for (size_t i = 0; i < tmp_w.size(); ++i) tmp_w[i] = static_cast<uint8_t>((rng() & 0x77u) | ((rng() & 1u) << 3) | ((rng() & 1u) << 7));
        std::vector<uint8_t> tmp_s(s13_raw_e);
        for (size_t i = 0; i < tmp_s.size(); ++i) tmp_s[i] = static_cast<uint8_t>(122 + (rng() % 10));

        std::vector<uint8_t> h_s1_hyb, h_s3_hyb, h_s2_hyb;
        std::vector<uint32_t> h_o1_hyb, h_o3_hyb, h_o2_hyb;
        build_hybrid_scale_blob(rng, I, H / 32, h_s1_hyb, h_o1_hyb);
        build_hybrid_scale_blob(rng, I, H / 32, h_s3_hyb, h_o3_hyb);
        build_hybrid_scale_blob(rng, H, I / 32, h_s2_hyb, h_o2_hyb);

        const size_t s1_hyb_e = (h_s1_hyb.size() + 15u) & ~15u;
        const size_t s3_hyb_e = (h_s3_hyb.size() + 15u) & ~15u;
        const size_t s2_hyb_e = (h_s2_hyb.size() + 15u) & ~15u;
        h_s1_hyb.resize(s1_hyb_e, 0);
        h_s3_hyb.resize(s3_hyb_e, 0);
        h_s2_hyb.resize(s2_hyb_e, 0);

        CUDA_CHECK(cudaMalloc(&d_s1_hyb_blob, static_cast<size_t>(E) * s1_hyb_e));
        CUDA_CHECK(cudaMalloc(&d_s3_hyb_blob, static_cast<size_t>(E) * s3_hyb_e));
        CUDA_CHECK(cudaMalloc(&d_s2_hyb_blob, static_cast<size_t>(E) * s2_hyb_e));
        CUDA_CHECK(cudaMalloc(&d_s1_hyb_offs, static_cast<size_t>(E) * I * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_s3_hyb_offs, static_cast<size_t>(E) * I * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_s2_hyb_offs, static_cast<size_t>(E) * H * sizeof(uint32_t)));

        std::vector<const uint8_t*>  pw1(E), pw3(E), pw2(E), ps1r(E), ps3r(E), ps2r(E), ps1h(E), ps3h(E), ps2h(E);
        std::vector<const uint32_t*> po1h(E), po3h(E), po2h(E);

        for (int e = 0; e < E; ++e) {
            tmp_w[e % tmp_w.size()] ^= static_cast<uint8_t>((e * 37 + 11) & 0xFFu);
            tmp_s[e % tmp_s.size()]  = static_cast<uint8_t>(120 + (e % 12));
            CUDA_CHECK(cudaMemcpy(d_w1_slab + static_cast<size_t>(e) * w13_per_e, tmp_w.data(), w13_per_e, cudaMemcpyHostToDevice));
            tmp_w[(e * 3 + 7) % tmp_w.size()] ^= 0x5Au;
            CUDA_CHECK(cudaMemcpy(d_w3_slab + static_cast<size_t>(e) * w13_per_e, tmp_w.data(), w13_per_e, cudaMemcpyHostToDevice));
            tmp_w[(e * 5 + 13) % tmp_w.size()] ^= 0x3Cu;
            CUDA_CHECK(cudaMemcpy(d_w2_slab + static_cast<size_t>(e) * w2_per_e, tmp_w.data(), w2_per_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s1_raw_slab + static_cast<size_t>(e) * s13_raw_e, tmp_s.data(), s13_raw_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s3_raw_slab + static_cast<size_t>(e) * s13_raw_e, tmp_s.data(), s13_raw_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s2_raw_slab + static_cast<size_t>(e) * s2_raw_e, tmp_s.data(), s2_raw_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s1_hyb_blob + static_cast<size_t>(e) * s1_hyb_e, h_s1_hyb.data(), s1_hyb_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s3_hyb_blob + static_cast<size_t>(e) * s3_hyb_e, h_s3_hyb.data(), s3_hyb_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s2_hyb_blob + static_cast<size_t>(e) * s2_hyb_e, h_s2_hyb.data(), s2_hyb_e, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s1_hyb_offs + static_cast<size_t>(e) * I, h_o1_hyb.data(), I * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s3_hyb_offs + static_cast<size_t>(e) * I, h_o3_hyb.data(), I * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s2_hyb_offs + static_cast<size_t>(e) * H, h_o2_hyb.data(), H * sizeof(uint32_t), cudaMemcpyHostToDevice));

            pw1[e]  = d_w1_slab + static_cast<size_t>(e) * w13_per_e;
            pw3[e]  = d_w3_slab + static_cast<size_t>(e) * w13_per_e;
            pw2[e]  = d_w2_slab + static_cast<size_t>(e) * w2_per_e;
            ps1r[e] = d_s1_raw_slab + static_cast<size_t>(e) * s13_raw_e;
            ps3r[e] = d_s3_raw_slab + static_cast<size_t>(e) * s13_raw_e;
            ps2r[e] = d_s2_raw_slab + static_cast<size_t>(e) * s2_raw_e;
            ps1h[e] = d_s1_hyb_blob + static_cast<size_t>(e) * s1_hyb_e;
            ps3h[e] = d_s3_hyb_blob + static_cast<size_t>(e) * s3_hyb_e;
            ps2h[e] = d_s2_hyb_blob + static_cast<size_t>(e) * s2_hyb_e;
            po1h[e] = d_s1_hyb_offs + static_cast<size_t>(e) * I;
            po3h[e] = d_s3_hyb_offs + static_cast<size_t>(e) * I;
            po2h[e] = d_s2_hyb_offs + static_cast<size_t>(e) * H;
        }

        auto upload_ptrs = [&](auto** dst, const auto& vec) {
            CUDA_CHECK(cudaMalloc(dst, vec.size() * sizeof(vec[0])));
            CUDA_CHECK(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice));
        };
        upload_ptrs(&d_w1_ptrs, pw1);
        upload_ptrs(&d_w3_ptrs, pw3);
        upload_ptrs(&d_w2_ptrs, pw2);
        upload_ptrs(&d_s1_raw_ptrs, ps1r);
        upload_ptrs(&d_s3_raw_ptrs, ps3r);
        upload_ptrs(&d_s2_raw_ptrs, ps2r);
        upload_ptrs(&d_s1_hyb_ptrs, ps1h);
        upload_ptrs(&d_s3_hyb_ptrs, ps3h);
        upload_ptrs(&d_s2_hyb_ptrs, ps2h);
        upload_ptrs(&d_s1_offs_ptrs, po1h);
        upload_ptrs(&d_s3_offs_ptrs, po3h);
        upload_ptrs(&d_s2_offs_ptrs, po2h);

        std::vector<uint8_t> h_x_fp8(static_cast<size_t>(MAX_M) * H);
        std::vector<uint8_t> h_x_sc(static_cast<size_t>(MAX_M) * (H / 32));
        for (size_t i = 0; i < h_x_fp8.size(); ++i) {
            uint8_t b = static_cast<uint8_t>(rng() & 0x7Eu);
            if (rng() & 1u) b |= 0x80u;
            h_x_fp8[i] = b;
        }
        for (size_t i = 0; i < h_x_sc.size(); ++i) h_x_sc[i] = static_cast<uint8_t>(122 + (rng() % 10));

        CUDA_CHECK(cudaMalloc(&d_x_fp8, h_x_fp8.size()));
        CUDA_CHECK(cudaMalloc(&d_x_sc, h_x_sc.size()));
        CUDA_CHECK(cudaMemcpy(d_x_fp8, h_x_fp8.data(), h_x_fp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_sc, h_x_sc.data(), h_x_sc.size(), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_eids, MAX_PAIRS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rw, MAX_PAIRS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_active_exp, E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_expert_offs, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_expert_mid, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_expert_rows, MAX_PAIRS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_rw, MAX_PAIRS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pair_slot, MAX_PAIRS * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_tok_to_pairs, MAX_PAIRS * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_num_active, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tile_ei, 4096 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tile_moff, 4096 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_ctr, 32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_items, 24576 * sizeof(Ds41P16aWorkItem)));
        CUDA_CHECK(cudaMalloc(&d_num_work, sizeof(int32_t)));

        CUDA_CHECK(cudaMalloc(&d_act_fp8_ref, static_cast<size_t>(MAX_PAIRS) * I));
        CUDA_CHECK(cudaMalloc(&d_act_sc_ref, static_cast<size_t>(MAX_PAIRS) * (I / 32)));
        CUDA_CHECK(cudaMalloc(&d_act_fp8_cand, static_cast<size_t>(MAX_PAIRS) * I));
        CUDA_CHECK(cudaMalloc(&d_act_sc_cand, static_cast<size_t>(MAX_PAIRS) * (I / 32)));

        CUDA_CHECK(cudaMalloc(&d_shared_out, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        std::vector<float> h_sh(static_cast<size_t>(MAX_M) * H);
        std::uniform_real_distribution<float> u_sh(-0.5f, 0.5f);
        for (size_t i = 0; i < h_sh.size(); ++i) h_sh[i] = u_sh(rng);
        CUDA_CHECK(cudaMemcpy(d_shared_out, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_moe_out_ref, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_out_cand, static_cast<size_t>(MAX_M) * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_out_band, static_cast<size_t>(MAX_M) * 1024 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ticket, static_cast<size_t>(MAX_M) * 10 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_ticket, 0, static_cast<size_t>(MAX_M) * 10 * sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_l2_flush, l2_flush_u4 * sizeof(uint4)));

        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<64>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 40960));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<64, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p16a_dyn_smem_bytes<64>()));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p16a_dyn_smem_bytes<128>()));
        CUDA_CHECK(cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<128, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, ds41_w1w3_p16a_dyn_smem_bytes<128>()));
    }

    void upload_csr(const HostCsr& c) {
        CUDA_CHECK(cudaMemcpy(d_active_exp, c.active_exp.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_offs, c.expert_offs.data(), (E + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_expert_rows, c.expert_rows.data(), c.expert_rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_rw, c.pair_rw.data(), c.pair_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_slot, c.pair_slot.data(), c.pair_slot.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_active, &c.num_active, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_ei, c.tile_ei.data(), c.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tile_moff, c.tile_moff.data(), c.num_tiles * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_tiles, &c.num_tiles, sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void flush_l2(cudaStream_t s = nullptr) {
        flush_l2_kernel<<<192, 256, 0, s>>>(d_l2_flush, l2_flush_u4);
    }
};

template <int M_TILE>
void launch_p16a_nmajor(BenchFixture& f, bool hybrid, int max_tiles, cudaStream_t s = nullptr) {
    constexpr int smem = ds41_w1w3_p16a_dyn_smem_bytes<M_TILE>();
    constexpr int n_tiles = BenchFixture::I / 96;
    const auto s1 = hybrid ? f.d_s1_hyb_ptrs : f.d_s1_raw_ptrs;
    const auto o1 = hybrid ? f.d_s1_offs_ptrs : nullptr;
    const auto s3 = hybrid ? f.d_s3_hyb_ptrs : f.d_s3_raw_ptrs;
    const auto o3 = hybrid ? f.d_s3_offs_ptrs : nullptr;
    rt_p16a_build_expert_work_kernel<<<1, 1, 0, s>>>(
        f.d_expert_offs, f.d_num_active, M_TILE, n_tiles, 24576, f.d_work_items, f.d_num_work);
    rt_prefill_moe_w1w3_p16a_kernel<M_TILE, false><<<max_tiles * n_tiles, 384, smem, s>>>(
        f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
        f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
        f.d_w1_ptrs, s1, o1, f.d_w3_ptrs, s3, o3,
        f.d_act_fp8_cand, f.d_act_sc_cand, BenchFixture::H, BenchFixture::I,
        f.d_work_items, f.d_num_work);
}

void run_parity_suite(BenchFixture& f, int sm_count) {
    std::printf("=== PART 1: 0-ULP Bit-Exact W1W3 Parity (P16A vs A4_OPT) ===\n");
    std::mt19937 rng(42u);
    const int cases_m[] = {129, 1027, 4096, 4097, 8192, 8193, 16384, 16385};
    std::vector<uint8_t> h_fp8_ref, h_fp8_cand, h_sc_ref, h_sc_cand;

    for (int ci = 0; ci < 8; ++ci) {
        const int M = cases_m[ci];
        const bool zipf = (ci % 2 == 1);
        const bool hybrid = (ci % 3 != 2);
        std::vector<int32_t> eids;
        std::vector<float> rw;
        gen_routing(rng, M, zipf, eids, rw);
        const HostCsr csr = build_host_csr(eids, rw, M, 128);
        f.upload_csr(csr);

        const size_t fp8_bytes = static_cast<size_t>(M) * kTopK * BenchFixture::I;
        const size_t sc_bytes  = static_cast<size_t>(M) * kTopK * (BenchFixture::I / 32);
        CUDA_CHECK(cudaMemset(f.d_act_fp8_ref, 0xAA, fp8_bytes));
        CUDA_CHECK(cudaMemset(f.d_act_sc_ref,  0xAA, sc_bytes));

        const auto s1 = hybrid ? f.d_s1_hyb_ptrs : f.d_s1_raw_ptrs;
        const auto o1 = hybrid ? f.d_s1_offs_ptrs : nullptr;
        const auto s3 = hybrid ? f.d_s3_hyb_ptrs : f.d_s3_raw_ptrs;
        const auto o3 = hybrid ? f.d_s3_offs_ptrs : nullptr;
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(BenchFixture::I / 96, csr.num_tiles), 384, 57344>>>(
            f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
            f.d_w1_ptrs, s1, o1, f.d_w3_ptrs, s3, o3,
            f.d_act_fp8_ref, f.d_act_sc_ref, BenchFixture::H, BenchFixture::I);
        CUDA_CHECK(cudaDeviceSynchronize());

        h_fp8_ref.resize(fp8_bytes);
        h_sc_ref.resize(sc_bytes);
        h_fp8_cand.resize(fp8_bytes);
        h_sc_cand.resize(sc_bytes);
        CUDA_CHECK(cudaMemcpy(h_fp8_ref.data(), f.d_act_fp8_ref, fp8_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc_ref.data(),  f.d_act_sc_ref,  sc_bytes,  cudaMemcpyDeviceToHost));

        auto check_variant = [&](const char* tag) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_fp8_cand.data(), f.d_act_fp8_cand, fp8_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sc_cand.data(),  f.d_act_sc_cand,  sc_bytes,  cudaMemcpyDeviceToHost));
            size_t fp8_diffs = 0, sc_diffs = 0;
            for (size_t i = 0; i < fp8_bytes; ++i) if (h_fp8_ref[i] != h_fp8_cand[i]) ++fp8_diffs;
            for (size_t i = 0; i < sc_bytes;  ++i) if (h_sc_ref[i]  != h_sc_cand[i])  ++sc_diffs;
            if (fp8_diffs != 0 || sc_diffs != 0) {
                std::fprintf(stderr, "FAIL M=%d %s: fp8_diffs=%zu sc_diffs=%zu\n", M, tag, fp8_diffs, sc_diffs);
                std::exit(2);
            }
        };

        // 1. Primary production path: 1D Expert-Local N-Major 3-stage unrolled-by-3
        CUDA_CHECK(cudaMemset(f.d_act_fp8_cand, 0x55, fp8_bytes));
        CUDA_CHECK(cudaMemset(f.d_act_sc_cand,  0x55, sc_bytes));
        launch_p16a_nmajor<128>(f, hybrid, csr.num_tiles);
        check_variant("MT128_1D_Nmajor");

        // 2. 2D grid fallback (work_items == nullptr)
        CUDA_CHECK(cudaMemset(f.d_act_fp8_cand, 0x55, fp8_bytes));
        CUDA_CHECK(cudaMemset(f.d_act_sc_cand,  0x55, sc_bytes));
        rt_prefill_moe_w1w3_p16a_kernel<128, false>
            <<<dim3(BenchFixture::I / 96, csr.num_tiles), 384, ds41_w1w3_p16a_dyn_smem_bytes<128>()>>>(
            f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
            f.d_w1_ptrs, s1, o1, f.d_w3_ptrs, s3, o3,
            f.d_act_fp8_cand, f.d_act_sc_cand, BenchFixture::H, BenchFixture::I);
        check_variant("MT128_2D_fallback");

        // 3. Persistent 48-CTA work queue over expert-local work_items
        CUDA_CHECK(cudaMemset(f.d_act_fp8_cand, 0x55, fp8_bytes));
        CUDA_CHECK(cudaMemset(f.d_act_sc_cand,  0x55, sc_bytes));
        CUDA_CHECK(cudaMemset(f.d_work_ctr, 0, sizeof(uint32_t)));
        rt_prefill_moe_w1w3_p16a_kernel<128, true>
            <<<sm_count, 384, ds41_w1w3_p16a_dyn_smem_bytes<128>()>>>(
            f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
            f.d_w1_ptrs, s1, o1, f.d_w3_ptrs, s3, o3,
            f.d_act_fp8_cand, f.d_act_sc_cand, BenchFixture::H, BenchFixture::I,
            f.d_work_items, f.d_num_work, f.d_work_ctr);
        check_variant("MT128_Pers48");

        // 4. M_TILE=64 specialization on smaller M
        if (M <= 4097) {
            const HostCsr csr64 = build_host_csr(eids, rw, M, 64);
            f.upload_csr(csr64);
            CUDA_CHECK(cudaMemset(f.d_act_fp8_cand, 0x55, fp8_bytes));
            CUDA_CHECK(cudaMemset(f.d_act_sc_cand,  0x55, sc_bytes));
            launch_p16a_nmajor<64>(f, hybrid, csr64.num_tiles);
            check_variant("MT64_1D_Nmajor");
        }

        std::printf("  [PASS] M=%5d (%s, %s): 0 / %zu fp8 diffs, 0 / %zu sc diffs across all P16A variants!\n",
                    M, zipf ? "zipf" : "unif", hybrid ? "hybrid-sc" : "raw-sc", fp8_bytes, sc_bytes);
    }
}

void run_hybrid_ab_parity_suite(BenchFixture& f, int sm_count) {
    std::printf("\n=== PART 2: 0-ULP Bit-Exact End-to-End MoE (W1W3 + W2) Hybrid [A|B] vs Split Mode 2 ===\n");
    std::mt19937 rng(777u);
    struct AbCase { int Ma; int Mb; bool zipf; };
    const AbCase cases[] = {
        {2048, 2049, true},   // arbitrary M % 4 != 0!
        {6144, 6144, false},  // 12K
        {8192, 8192, true},   // 16K Zipf
        {8192, 8192, false},  // 16K Uniform
    };

    for (const auto& tc : cases) {
        const int Ma = tc.Ma, Mb = tc.Mb, M = Ma + Mb;
        std::vector<int32_t> eids;
        std::vector<float> rw;
        gen_routing(rng, M, tc.zipf, eids, rw);
        CUDA_CHECK(cudaMemcpy(f.d_eids, eids.data(), static_cast<size_t>(M) * kTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(f.d_rw,   rw.data(),   static_cast<size_t>(M) * kTopK * sizeof(float),   cudaMemcpyHostToDevice));

        // REFERENCE: Mode 2 Split (Half A independently, then Half B independently)
        CUDA_CHECK(cudaMemset(f.d_moe_out_ref, 0, static_cast<size_t>(M) * BenchFixture::H * sizeof(float)));
        CUDA_CHECK(cudaMemset(f.d_ticket, 0, static_cast<size_t>(M) * 10 * sizeof(uint32_t)));
        auto run_split_half = [&](int off, int m_cur) {
            std::vector<int32_t> e_sub(eids.begin() + off * kTopK, eids.begin() + (off + m_cur) * kTopK);
            std::vector<float>   r_sub(rw.begin()   + off * kTopK, rw.begin()   + (off + m_cur) * kTopK);
            HostCsr c = build_host_csr(e_sub, r_sub, m_cur, 128);
            f.upload_csr(c);

            const uint8_t* x_fp8_h = f.d_x_fp8 + static_cast<size_t>(off) * BenchFixture::H;
            const uint8_t* x_sc_h  = f.d_x_sc  + static_cast<size_t>(off) * (BenchFixture::H / 32);
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(BenchFixture::I / 96, c.num_tiles), 384, 57344>>>(
                x_fp8_h, x_sc_h, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
                f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                f.d_w1_ptrs, f.d_s1_hyb_ptrs, f.d_s1_offs_ptrs,
                f.d_w3_ptrs, f.d_s3_hyb_ptrs, f.d_s3_offs_ptrs,
                f.d_act_fp8_ref, f.d_act_sc_ref, BenchFixture::H, BenchFixture::I);

            float* dst_f32 = f.d_moe_out_ref + static_cast<size_t>(off) * BenchFixture::H;
            CUDA_CHECK(cudaMemcpy(dst_f32, f.d_shared_out + static_cast<size_t>(off) * BenchFixture::H,
                                  static_cast<size_t>(m_cur) * BenchFixture::H * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemset(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
            const int nt_per_band = (m_cur <= 4096) ? 4 : 2;
            int ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += nt_per_band) {
                const int cur_nt = std::min(nt_per_band, 20 - nt0);
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_ref, f.d_act_sc_ref, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_offs, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket, dst_f32, f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, cur_nt, BenchFixture::H, 0, /*shared_in_band=*/true);
            }
        };
        run_split_half(0, Ma);
        run_split_half(Ma, Mb);
        CUDA_CHECK(cudaDeviceSynchronize());

        // CANDIDATE: Hybrid [A|B] Partitioned CSR -> Unified P16A W1W3 -> Partitioned W2 A + Partitioned W2 B
        CUDA_CHECK(cudaMemset(f.d_moe_out_cand, 0, static_cast<size_t>(M) * BenchFixture::H * sizeof(float)));
        CUDA_CHECK(cudaMemset(f.d_ticket, 0, static_cast<size_t>(M) * 10 * sizeof(uint32_t)));
        int32_t* d_blk_a = reinterpret_cast<int32_t*>(f.d_moe_out_band);
        int32_t* d_blk_b = d_blk_a + kP16aCsrBlocks * kNumRoutedExperts;
        rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256>>>(
            f.d_eids, Ma * kTopK, f.d_eids + Ma * kTopK, Mb * kTopK, d_blk_a, d_blk_b);
        rt_moe_pack_csr_scan_ab_kernel<<<1, kNumRoutedExperts>>>(
            d_blk_a, d_blk_b, f.d_active_exp, f.d_expert_offs, f.d_expert_mid, f.d_num_active,
            128, 4096, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
        rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256>>>(
            f.d_eids, f.d_rw, Ma * kTopK,
            f.d_eids + Ma * kTopK, f.d_rw + Ma * kTopK, Mb * kTopK, Ma,
            d_blk_a, d_blk_b,
            f.d_expert_rows, f.d_pair_rw, f.d_tok_to_pairs, f.d_pair_slot);

        const int max_tiles = std::min(4096, (M * kTopK + 127) / 128 + kNumRoutedExperts);
        launch_p16a_nmajor<128>(f, true, max_tiles);

        CUDA_CHECK(cudaMemcpy(f.d_moe_out_cand, f.d_shared_out,
                              static_cast<size_t>(M) * BenchFixture::H * sizeof(float), cudaMemcpyDeviceToDevice));

        // Partitioned W2 A
        rt_moe_build_tiles_range_kernel<<<1, 1>>>(
            f.d_expert_offs, f.d_expert_mid, f.d_num_active, 128, 4096,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
        CUDA_CHECK(cudaMemset(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
        {
            const int nt_per_band = (Ma <= 4096) ? 4 : 2;
            int ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += nt_per_band) {
                const int cur_nt = std::min(nt_per_band, 20 - nt0);
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_cand, f.d_act_sc_cand, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_offs, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket, f.d_moe_out_cand, f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, cur_nt, BenchFixture::H, 0, true, 0, f.d_expert_mid, 0, Ma);
            }
        }

        // Partitioned W2 B
        rt_moe_build_tiles_range_kernel<<<1, 1>>>(
            f.d_expert_mid, f.d_expert_offs + 1, f.d_num_active, 128, 4096,
            f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
        CUDA_CHECK(cudaMemset(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
        {
            const int nt_per_band = (Mb <= 4096) ? 4 : 2;
            int ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += nt_per_band) {
                const int cur_nt = std::min(nt_per_band, 20 - nt0);
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_cand, f.d_act_sc_cand, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_mid, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket,
                    f.d_moe_out_cand + static_cast<size_t>(Ma) * BenchFixture::H,
                    f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, cur_nt, BenchFixture::H, 0, true, 0, f.d_expert_offs + 1, Ma, Mb);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        const size_t n_elems = static_cast<size_t>(M) * BenchFixture::H;
        std::vector<uint32_t> h_ref(n_elems), h_cand(n_elems);
        CUDA_CHECK(cudaMemcpy(h_ref.data(),  f.d_moe_out_ref,  n_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cand.data(), f.d_moe_out_cand, n_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            if (h_ref[i] != h_cand[i]) ++bit_diffs;
        }
        if (bit_diffs != 0) {
            std::fprintf(stderr, "FAIL Hybrid [A|B] M=%d (%d+%d): %zu / %zu FP32 bit diffs!\n", M, Ma, Mb, bit_diffs, n_elems);
            std::exit(3);
        }
        std::printf("  [PASS] Hybrid [A|B] M=%5d (%d + %d, %s): 0 / %zu FP32 bit diffs vs Mode 2 Split!\n",
                    M, Ma, Mb, tc.zipf ? "zipf" : "unif", n_elems);
    }
}

void run_cold_l2_benchmarks(BenchFixture& f, int sm_count) {
    std::printf("\n=== PART 3: Real Cold-L2 GB10 Silicon Benchmarks (384 MXFP4 Experts, 1.8 GB DRAM) ===\n");
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto measure_ms = [&](int warmup, int iters, auto&& fn) -> float {
        for (int i = 0; i < warmup; ++i) { f.flush_l2(); fn(); }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            f.flush_l2();
            CUDA_CHECK(cudaEventRecord(ev0));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&times[i], ev0, ev1));
        }
        std::sort(times.begin(), times.end());
        return times[iters / 2];
    };

    std::mt19937 rng(999u);
    auto bench_w1w3_at_m = [&](int M, bool zipf) -> std::pair<float, float> {
        std::vector<int32_t> eids;
        std::vector<float> rw;
        gen_routing(rng, M, zipf, eids, rw);
        const HostCsr csr = build_host_csr(eids, rw, M, 128);
        f.upload_csr(csr);
        const double flops = 4.0 * static_cast<double>(M) * kTopK * BenchFixture::H * BenchFixture::I;

        const float base_ms = measure_ms(2, 9, [&]() {
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(BenchFixture::I / 96, csr.num_tiles), 384, 57344>>>(
                f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
                f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                f.d_w1_ptrs, f.d_s1_hyb_ptrs, f.d_s1_offs_ptrs,
                f.d_w3_ptrs, f.d_s3_hyb_ptrs, f.d_s3_offs_ptrs,
                f.d_act_fp8_ref, f.d_act_sc_ref, BenchFixture::H, BenchFixture::I);
        });
        const float p16a_ms = measure_ms(2, 9, [&]() {
            launch_p16a_nmajor<128>(f, true, csr.num_tiles);
        });

        std::printf("\n--- W1W3 Cold-L2 @ M=%d (%s, %d M-tiles, %.3f TFLOP/L) ---\n",
                    M, zipf ? "Zipf" : "Poisson-Uniform", csr.num_tiles, flops * 1e-12);
        std::printf("  Baseline a4_opt<128> (2-stg grid)  | %6.3f ms/L | %6.1f TF |   +0.0 ms/20L\n",
                    base_ms, flops / (base_ms * 1e9));
        std::printf("  Pass 16A<128> (3-stg N-major)      | %6.3f ms/L | %6.1f TF | %+6.1f ms/20L\n",
                    p16a_ms, flops / (p16a_ms * 1e9), 20.0f * (p16a_ms - base_ms));
        return {base_ms, p16a_ms};
    };

    const auto r8u  = bench_w1w3_at_m(8192, false);
    const auto r8z  = bench_w1w3_at_m(8192, true);
    const auto r16u = bench_w1w3_at_m(16384, false);
    const auto r16z = bench_w1w3_at_m(16384, true);

    std::printf("\n--- W1W3 ASYMMETRY WIN: 2x8K Split (Mode 2) vs 1x16K Unified (Pass 16A) ---\n");
    std::printf("  [Uniform] 2x8K a4_opt: %6.3f ms/L (%5.1f ms/20L) -> 1x16K P16A: %6.3f ms/L (%5.1f ms/20L) | SAVED: %+6.1f ms/20L!\n",
                2.0f * r8u.first, 40.0f * r8u.first, r16u.second, 20.0f * r16u.second,
                20.0f * (2.0f * r8u.first - r16u.second));
    std::printf("  [Zipf]    2x8K a4_opt: %6.3f ms/L (%5.1f ms/20L) -> 1x16K P16A: %6.3f ms/L (%5.1f ms/20L) | SAVED: %+6.1f ms/20L!\n",
                2.0f * r8z.first, 40.0f * r8z.first, r16z.second, 20.0f * r16z.second,
                20.0f * (2.0f * r8z.first - r16z.second));

    // Full End-to-End MoE (CSR + W1W3 + W2) Cold-L2 @ 16,384 tokens
    for (int z = 0; z < 2; ++z) {
        const bool zipf = (z == 1);
        std::vector<int32_t> eids16;
        std::vector<float> rw16;
        gen_routing(rng, 16384, zipf, eids16, rw16);
        CUDA_CHECK(cudaMemcpy(f.d_eids, eids16.data(), 16384ULL * kTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(f.d_rw,   rw16.data(),   16384ULL * kTopK * sizeof(float),   cudaMemcpyHostToDevice));

        std::vector<int32_t> eA(eids16.begin(), eids16.begin() + 8192 * kTopK);
        std::vector<float>   rA(rw16.begin(),   rw16.begin()   + 8192 * kTopK);
        HostCsr csr8 = build_host_csr(eA, rA, 8192, 128);
        f.upload_csr(csr8);
        const float mode2_half_ms = measure_ms(2, 5, [&]() {
            rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(BenchFixture::I / 96, csr8.num_tiles), 384, 57344>>>(
                f.d_x_fp8, f.d_x_sc, f.d_expert_rows, f.d_pair_rw, f.d_expert_offs, f.d_active_exp,
                f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                f.d_w1_ptrs, f.d_s1_hyb_ptrs, f.d_s1_offs_ptrs,
                f.d_w3_ptrs, f.d_s3_hyb_ptrs, f.d_s3_offs_ptrs,
                f.d_act_fp8_ref, f.d_act_sc_ref, BenchFixture::H, BenchFixture::I);
            CUDA_CHECK(cudaMemsetAsync(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
            int ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += 2) {
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_ref, f.d_act_sc_ref, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_offs, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket, f.d_moe_out_ref, f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, 2, BenchFixture::H, 0, true);
            }
        });

        const int max_tiles_16 = std::min(4096, (16384 * kTopK + 127) / 128 + kNumRoutedExperts);
        const float hybrid_16k_ms = measure_ms(2, 5, [&]() {
            int32_t* d_blk_a = reinterpret_cast<int32_t*>(f.d_moe_out_band);
            int32_t* d_blk_b = d_blk_a + kP16aCsrBlocks * kNumRoutedExperts;
            rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256>>>(
                f.d_eids, 8192 * kTopK, f.d_eids + 8192 * kTopK, 8192 * kTopK, d_blk_a, d_blk_b);
            rt_moe_pack_csr_scan_ab_kernel<<<1, kNumRoutedExperts>>>(
                d_blk_a, d_blk_b, f.d_active_exp, f.d_expert_offs, f.d_expert_mid, f.d_num_active,
                128, 4096, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
            rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256>>>(
                f.d_eids, f.d_rw, 8192 * kTopK,
                f.d_eids + 8192 * kTopK, f.d_rw + 8192 * kTopK, 8192 * kTopK, 8192,
                d_blk_a, d_blk_b, f.d_expert_rows, f.d_pair_rw, f.d_tok_to_pairs, f.d_pair_slot);

            launch_p16a_nmajor<128>(f, true, max_tiles_16);

            rt_moe_build_tiles_range_kernel<<<1, 1>>>(
                f.d_expert_offs, f.d_expert_mid, f.d_num_active, 128, 4096,
                f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
            CUDA_CHECK(cudaMemsetAsync(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
            int ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += 2) {
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_cand, f.d_act_sc_cand, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_offs, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket, f.d_moe_out_cand, f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, 2, BenchFixture::H, 0, true, 0, f.d_expert_mid, 0, 8192);
            }
            rt_moe_build_tiles_range_kernel<<<1, 1>>>(
                f.d_expert_mid, f.d_expert_offs + 1, f.d_num_active, 128, 4096,
                f.d_tile_ei, f.d_tile_moff, f.d_num_tiles);
            CUDA_CHECK(cudaMemsetAsync(f.d_work_ctr, 0, 20 * sizeof(uint32_t)));
            ctr = 0;
            for (int nt0 = 0; nt0 < 20; nt0 += 2) {
                rt_prefill_moe_w2_p13e_kernel<128, true><<<sm_count, 512, 65536>>>(
                    f.d_act_fp8_cand, f.d_act_sc_cand, f.d_expert_rows, f.d_pair_slot,
                    f.d_expert_mid, f.d_active_exp, f.d_tile_ei, f.d_tile_moff, f.d_num_tiles,
                    f.d_w2_ptrs, f.d_s2_hyb_ptrs, f.d_s2_offs_ptrs,
                    nullptr, f.d_moe_out_band, f.d_ticket,
                    f.d_moe_out_cand + 8192ULL * BenchFixture::H, f.d_work_ctr + (ctr++),
                    BenchFixture::H, nt0, 2, BenchFixture::H, 0, true, 0, f.d_expert_offs + 1, 8192, 8192);
            }
        });

        const float mode2_16k_ms = 2.0f * mode2_half_ms;
        const double moe_flops = 6.0 * 16384.0 * kTopK * BenchFixture::H * BenchFixture::I;
        std::printf("\n--- END-TO-END MoE (CSR + W1W3 + W2) Cold-L2 @ 16,384 tokens (%s) ---\n",
                    zipf ? "Zipf" : "Uniform");
        std::printf("  Mode 2 Split (2x8K a4_opt + W2):        %6.3f ms/L (%5.1f TF) | %6.1f ms/20L\n",
                    mode2_16k_ms, moe_flops / (mode2_16k_ms * 1e9), 20.0f * mode2_16k_ms);
        std::printf("  Hybrid 16K (P16A W1W3 + Split 8K+8K W2):%6.3f ms/L (%5.1f TF) | %6.1f ms/20L | SAVED: %+6.1f ms/20L!\n",
                    hybrid_16k_ms, moe_flops / (hybrid_16k_ms * 1e9), 20.0f * hybrid_16k_ms,
                    20.0f * (mode2_16k_ms - hybrid_16k_ms));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

} // namespace
} // namespace ds41::runtime

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs, maxSmemPerBlockOptin=%zu B, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.sharedMemPerBlockOptin, prop.l2CacheSize / (1024.0 * 1024.0));

    ds41::runtime::BenchFixture f;
    f.init();
    ds41::runtime::run_parity_suite(f, prop.multiProcessorCount);
    ds41::runtime::run_hybrid_ab_parity_suite(f, prop.multiProcessorCount);
    ds41::runtime::run_cold_l2_benchmarks(f, prop.multiProcessorCount);
    std::printf("\nALL PASS 16A GPU CHECKS PASSED (0-ULP BIT-EXACT)!\n");
    return 0;
}
