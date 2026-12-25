// tests/test_tp2_shard_oracle_gpu.cu — Single-GPU GB10 (sm_121a) verification
//   for TP=2 (`I_rank=1152`, `W=2`) CUDA kernels and `0-ULP` Split-Dispatch
//   Hybrid RAM (`cudaMalloc`) + Cold NVMe (`HOST_NUMA`-style zero-copy) MoE.
//
// Tests executed (ALL require exact 0-ULP bit-for-bit parity, 0 differing bits):
//   1. Width-1152 Decode MoE:
//        - `p13c<1152>` W1/W3 + W2 across M = {1, 4, 8, 16, 17, 32, 64} with
//          raw UE8M0 AND hybrid (mode 0 / 1 / 2) 36-block scales vs FP32 oracle.
//        - `LPT<1152>` standalone lock-free + fused modes {0, 1, 2, 3, 4, 5}
//          vs `p13c<1152>` -> exact 0 bit diffs!
//   2. Width-1152 Prefill MoE:
//        - `P43A<1152>` + `P24D` + `W1W3_PIPE<1152>` vs `p13c<1152>` W1/W3.
//        - `P24A<1152>` (`FUSE_SHARED=false` and `FUSE_SHARED=true`, mixed
//          36-block hybrid scale modes) vs exact reference -> exact 0 bit diffs!
//   3. `0-ULP` Split-Dispatch Hybrid RAM + Cold Zero-Copy MoE:
//        - Decode Method 1 across {0%, 25%, 50%, 75%, 100%} cold residency,
//          exercising `rt_tp2_split_hot_cold_csr_kernel`, canonical 4-slot
//          `Tp2DoorbellAbi` + `rt_tp2_wait_cold_kernel`, Phase A (`cudaMalloc`),
//          Phase B (`cudaHostAlloc` coherent slots read via
//          `ld.acquire.sys.global.u64`), Phase C canonical ascending-slot
//          combine, and Mode A GPU D2D promotion kernel
//          (`rt_tp2_promote_staging_to_resident_kernel`) vs all-resident
//          baseline -> exact 0 bit diffs!
//        - Fail-closed fault/timeout latch, `d_ring_fault` poisoning, and
//          Phase C fail-closed zeroing checks.
//        - Compact resident slots (`ds41_tp2_compact_slot.hpp`): experts with wide scale
//          rows, packed by the promotion kernel, vs the same experts in raw slots.
//        - Late blocks: the decode stream kernel gives the same bits if single blocks start or announce their work late.
//        - Fault boundary: a fault that the host latches before a combine makes every block of it write zeros.
//        - Cold shield (`ds41_tp2_cold_shield.hpp`): the CSR and combine kernels vs their host twins.
//        - Prefill Method 2 (`Tp2PhysicalSlotTmaBank` + table patcher ->
//          `P43A<1152>` + `P24A<1152>`) vs all-resident baseline -> exact 0 bit diffs!
//   4. `W=2` `ds41_prefill_tma.cuh` Non-Deadlock & 0-ULP Parity:
//        - Exercises ALL THREE `wo_b` kernels at `W=2` (`ws_wob_6mb<2>`,
//          `zerows<2>`, `regckpt<2>`) across `M = {512, 1024}`, `N = 5120`,
//          `K_slice = 4096` -> zero deadlock, exact 0 bit diffs across all three!
//   5. Width-1152 DSpark MoE:
//        - `dspark_moe_w2_fused_combine_kernel<1152>` and
//          `dspark_moe_w2_compact_pdl_kernel<..., 1152>` (`M = {1, 6, 8, 12, 16}`)
//          vs exact reference -> exact 0 bit diffs!
//
// Exit code: 0 = all checks passed (0 differing bits), 1 = mismatch, 2 = CUDA error.

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"

// Holds up some blocks of the decode stream kernel at one of its test points, see ds41_split_strips.cuh.
struct LateBlocks {
    int      where;  // test point, -1 = off
    int      block;  // this block only, -1 = one block in `one_in`, drawn anew at every pass of the point
    uint32_t one_in;
    uint32_t us;
};
__device__ LateBlocks g_late = {-1, -1, 1u, 0u};
__device__ __forceinline__ void hold_up_late_blocks(int where) {
    const LateBlocks l = g_late;
    if (l.where != where) return;
    if (l.block >= 0) {
        if (static_cast<int>(blockIdx.x) != l.block) return;
    } else if (((blockIdx.x * 2654435761u + static_cast<uint32_t>(clock64() >> 12)) >> 16) % l.one_in != 0u) {
        return;
    }
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    do {
        __nanosleep(500);
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    } while (t - t0 < static_cast<unsigned long long>(l.us) * 1000ull);
}
#define DS41_SPLIT_STRIPS_TEST_POINT(where) hold_up_late_blocks(where)

#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_pack.h"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_tp2_split_moe.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <type_traits>
#include <vector>

// Instantiate production `rt_prefill_moe_w2_p24a_kernel` inside `namespace ds41::runtime`
// with exact runtime device primitives (matching `tests/w2_gpu_fixture.cuh` and `src/ds41_tp4_runtime.cu`).
namespace ds41::runtime {

__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void dev_cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol);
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
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void dev_cp_async_wait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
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
template <int BID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    static_assert(BID >= 0 && BID < 4, "BID in 0..3");
    constexpr uint16_t kBid = static_cast<uint16_t>(BID);
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"(kBid), "h"((uint16_t)0),
          "r"(sfb_pk), "h"(kBid), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

#include "ds41_prefill_w2_l2reuse.cuh"

} // namespace ds41::runtime

namespace {

#define CHECK_CUDA(expr) do { \
    const cudaError_t err_ = (expr); \
    if (err_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        std::exit(2); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

constexpr int kH      = ds41::kHiddenSize;             // 5120
constexpr int kI      = ds41::moe_w2::kTp2InterPerRank; // 1152
constexpr int kTopK   = ds41::kTopK;                   // 6
constexpr int kE      = ds41::kNumRoutedExperts;       // 384
constexpr int kKbH    = kH / 32;                       // 160
constexpr int kKbI    = kI / 32;                       // 36
constexpr int kStride = 5376;                          // packed AG row stride (5120 + 160 + pad)

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) : n(count) {
        if (count > 0) CHECK_CUDA(cudaMalloc(&p, count * sizeof(T)));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
    void zero() { if (p) CHECK_CUDA(cudaMemset(p, 0, n * sizeof(T))); }
    void fill_byte(int v) { if (p) CHECK_CUDA(cudaMemset(p, v, n * sizeof(T))); }
    void upload(const std::vector<T>& v) {
        CHECK_TRUE(v.size() <= n, "DevBuf upload overflow");
        if (!v.empty()) CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(size_t count = 0) const {
        const size_t cnt = (count == 0) ? n : count;
        std::vector<T> out(cnt);
        if (cnt > 0) CHECK_CUDA(cudaMemcpy(out.data(), p, cnt * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

static size_t count_bit_diffs_f32(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &a[i], 4);
        std::memcpy(&bb, &b[i], 4);
        if (ba != bb) ++diffs;
    }
    return diffs;
}

static size_t count_byte_diffs(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

static float bf16_to_f32_host(__nv_bfloat16 x) noexcept {
    uint16_t u = 0u;
    std::memcpy(&u, &x, 2);
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static size_t count_bf16_bit_diffs(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t ba = 0u, bb = 0u;
        std::memcpy(&ba, &a[i], 2);
        std::memcpy(&bb, &b[i], 2);
        if (ba != bb) ++diffs;
    }
    return diffs;
}

__global__ void fill_pattern_u8_kernel(uint8_t* dst, size_t n, uint32_t seed, uint8_t mask) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += stride) {
        uint32_t x = static_cast<uint32_t>(idx) ^ (seed * 0x9E3779B9u);
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        dst[idx] = static_cast<uint8_t>(x) & mask;
    }
}

// Reference MXFP8 GEMM for verifying W=2 wo_b TMA kernels (pure exact K-ascending FP32 -> BF16).
__global__ void ref_mxfp8_gemm_2slice_kernel(
    const uint8_t* __restrict__ a_fp8,    // [M, 2 * K_slice]
    const uint8_t* __restrict__ a_sc,     // [M, 2 * (K_slice / 32)]
    const uint8_t* __restrict__ w_fp8,    // [N, 2 * K_slice]
    const uint8_t* __restrict__ w_sc,     // [N/32, 2 * (K_slice / 32)]
    __nv_bfloat16* __restrict__ out,      // [M, N]
    int M, int N, int K_slice
) {
    const int row = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    const int K_tot = 2 * K_slice;
    const int kb_slice = K_slice >> 5;
    const int kb_tot = kb_slice * 2;
    const int n_blk = col >> 5;
    float s_slice[2] = {0.0f, 0.0f};
    for (int sr = 0; sr < 2; ++sr) {
        float acc = 0.0f;
        for (int kb = 0; kb < kb_slice; ++kb) {
            const int gk = sr * kb_slice + kb;
            const float sa = ds41::prim::ue8m0_to_float(a_sc[static_cast<size_t>(row) * kb_tot + gk]);
            const float sw = ds41::prim::ue8m0_to_float(w_sc[static_cast<size_t>(n_blk) * kb_tot + gk]);
            const uint8_t* ap = a_fp8 + static_cast<size_t>(row) * K_tot + static_cast<size_t>(gk) * 32u;
            const uint8_t* wp = w_fp8 + static_cast<size_t>(col) * K_tot + static_cast<size_t>(gk) * 32u;
            float dot = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float fa = ds41::prim::fp8_e4m3_to_float(ap[k]);
                const float fw = ds41::prim::fp8_e4m3_to_float(wp[k]);
                dot += fa * fw;
            }
            acc = __fadd_rn(acc, dot * (sa * sw));
        }
        s_slice[sr] = acc;
    }
    out[static_cast<size_t>(row) * N + col] = __float2bfloat16(__fadd_rn(s_slice[0], s_slice[1]));
}

// Build mixed raw + mode-1 + mode-2 hybrid scale blobs for `num_e` experts x `rows` x `k_blks`.
static void build_mixed_scales(
    int num_e, int rows, int k_blks, std::mt19937& rng,
    std::vector<uint8_t>& raw_all,
    std::vector<uint8_t>& hyb_blob,
    std::vector<uint32_t>& hyb_offs,
    std::vector<size_t>& hyb_base
) {
    raw_all.resize(static_cast<size_t>(num_e) * rows * k_blks);
    hyb_blob.clear();
    hyb_offs.resize(static_cast<size_t>(num_e) * rows);
    hyb_base.resize(static_cast<size_t>(num_e));
    const int m1_bytes = (k_blks + 7) / 8;
    const int m2_bytes = (k_blks * 2 + 7) / 8;

    for (int e = 0; e < num_e; ++e) {
        hyb_base[static_cast<size_t>(e)] = hyb_blob.size();
        for (int r = 0; r < rows; ++r) {
            hyb_offs[static_cast<size_t>(e) * rows + r] =
                static_cast<uint32_t>(hyb_blob.size() - hyb_base[static_cast<size_t>(e)]);
            const int mode = (e + r) % 3; // balanced mix of raw (0), 1-bit (1), 2-bit (2)
            uint8_t* raw_row = raw_all.data() + (static_cast<size_t>(e) * rows + r) * k_blks;
            if (mode == 0) {
                hyb_blob.push_back(ds41::pack::kScaleRowRaw);
                for (int b = 0; b < k_blks; ++b) {
                    const uint8_t s = static_cast<uint8_t>(118u + (rng() % 12u));
                    raw_row[b] = s;
                    hyb_blob.push_back(s);
                }
            } else if (mode == 1) {
                const uint8_t base = static_cast<uint8_t>(120u + (rng() % 8u));
                hyb_blob.push_back(ds41::pack::kScaleRow1Bit);
                hyb_blob.push_back(base);
                std::vector<uint8_t> bytes(static_cast<size_t>(m1_bytes), 0u);
                for (int b = 0; b < k_blks; ++b) {
                    const uint8_t d = static_cast<uint8_t>(rng() & 1u);
                    raw_row[b] = static_cast<uint8_t>(base + d);
                    bytes[static_cast<size_t>(b >> 3)] |= static_cast<uint8_t>(d << (b & 7));
                }
                hyb_blob.insert(hyb_blob.end(), bytes.begin(), bytes.end());
            } else {
                const uint8_t base = static_cast<uint8_t>(119u + (rng() % 8u));
                hyb_blob.push_back(ds41::pack::kScaleRow2Bit);
                hyb_blob.push_back(base);
                std::vector<uint8_t> bytes(static_cast<size_t>(m2_bytes), 0u);
                for (int b = 0; b < k_blks; ++b) {
                    const uint8_t d = static_cast<uint8_t>(rng() & 3u);
                    raw_row[b] = static_cast<uint8_t>(base + d);
                    const int bit = b * 2;
                    bytes[static_cast<size_t>(bit >> 3)] |= static_cast<uint8_t>(d << (bit & 7));
                }
                hyb_blob.insert(hyb_blob.end(), bytes.begin(), bytes.end());
            }
        }
    }
}

struct HostCsr {
    int M = 0;
    int topk = 6;
    int active = 0;
    std::vector<int32_t> active_exp;
    std::vector<int32_t> offs;
    std::vector<int32_t> rows;
    std::vector<uint8_t> slot;
    std::vector<float> rw;
};

static HostCsr make_canonical_csr(int M, int num_experts, int topk, std::mt19937& rng) {
    HostCsr c{};
    c.M = M;
    c.topk = topk;
    std::vector<std::vector<int>> tok_e(static_cast<size_t>(M));
    std::vector<std::vector<int32_t>> per_e(static_cast<size_t>(num_experts));
    for (int t = 0; t < M; ++t) {
        std::vector<int> pick;
        while (static_cast<int>(pick.size()) < topk) {
            const int e = static_cast<int>(rng() % static_cast<uint32_t>(num_experts));
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        std::sort(pick.begin(), pick.end());
        tok_e[static_cast<size_t>(t)] = pick;
        for (int e : pick) per_e[static_cast<size_t>(e)].push_back(t);
    }
    c.offs.push_back(0);
    for (int e = 0; e < num_experts; ++e) {
        if (per_e[static_cast<size_t>(e)].empty()) continue;
        c.active_exp.push_back(e);
        for (int t : per_e[static_cast<size_t>(e)]) {
            c.rows.push_back(t);
            const auto& v = tok_e[static_cast<size_t>(t)];
            const int s = static_cast<int>(std::find(v.begin(), v.end(), e) - v.begin());
            c.slot.push_back(static_cast<uint8_t>(s));
            c.rw.push_back(0.125f + 0.05f * static_cast<float>(s));
        }
        c.offs.push_back(static_cast<int32_t>(c.rows.size()));
    }
    c.active = static_cast<int>(c.active_exp.size());
    return c;
}

// ============================================================================
// Test 1 + Test 3A: Width-1152 Decode `p13c` == `LPT` (all 6 modes) ==
//   `0-ULP` Split-Dispatch Hybrid RAM + Cold Zero-Copy across 0%..100% cold!
// ============================================================================
static void run_decode_and_split_dispatch_tests(int sm_count) {
    namespace opt = ds41::decode_moe_opt;
    namespace lpt = ds41::decode_moe_lpt;
    namespace sp  = ds41::tp2_split_moe;

    // Use a representative subset of 64 active experts mapped into [0..63] (all 384 slots in tables)
    constexpr int kTestExperts = 64;
    constexpr int kMaxM = 64;
    std::mt19937 rng(20261223u);

    // Allocate hot `cudaMalloc` weights & scales for `kTestExperts`
    DevBuf<uint8_t> d_w1(kTestExperts * sp::kTp2W1Bytes);
    DevBuf<uint8_t> d_w3(kTestExperts * sp::kTp2W3Bytes);
    DevBuf<uint8_t> d_w2(kTestExperts * sp::kTp2W2Bytes);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w1.p, d_w1.n, 11u, 0xFFu);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w3.p, d_w3.n, 23u, 0xFFu);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w2.p, d_w2.n, 37u, 0xFFu);

    std::vector<uint8_t> s1_raw, s1_hyb, s3_raw, s3_hyb, s2_raw, s2_hyb;
    std::vector<uint32_t> o1_hyb, o3_hyb, o2_hyb;
    std::vector<size_t> b1_hyb, b3_hyb, b2_hyb;
    build_mixed_scales(kTestExperts, kI, kKbH, rng, s1_raw, s1_hyb, o1_hyb, b1_hyb);
    build_mixed_scales(kTestExperts, kI, kKbH, rng, s3_raw, s3_hyb, o3_hyb, b3_hyb);
    build_mixed_scales(kTestExperts, kH, kKbI, rng, s2_raw, s2_hyb, o2_hyb, b2_hyb);

    DevBuf<uint8_t>  d_s1_hyb(s1_hyb.size()), d_s3_hyb(s3_hyb.size()), d_s2_hyb(s2_hyb.size());
    DevBuf<uint32_t> d_o1_hyb(o1_hyb.size()), d_o3_hyb(o3_hyb.size()), d_o2_hyb(o2_hyb.size());
    DevBuf<uint8_t>  d_s1_raw(s1_raw.size()), d_s3_raw(s3_raw.size()), d_s2_raw(s2_raw.size());
    d_s1_hyb.upload(s1_hyb); d_s3_hyb.upload(s3_hyb); d_s2_hyb.upload(s2_hyb);
    d_o1_hyb.upload(o1_hyb); d_o3_hyb.upload(o3_hyb); d_o2_hyb.upload(o2_hyb);
    d_s1_raw.upload(s1_raw); d_s3_raw.upload(s3_raw); d_s2_raw.upload(s2_raw);

    // Populate zero-copy host-mapped 9.000 MiB streaming slots mirroring `HOST_NUMA` VMM!
    uint8_t* h_cold_pool = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_cold_pool, kTestExperts * sp::kTp2SlotStrideBytes, cudaHostAllocMapped));
    std::vector<uint8_t> h_w1(d_w1.n), h_w3(d_w3.n), h_w2(d_w2.n);
    CHECK_CUDA(cudaMemcpy(h_w1.data(), d_w1.p, d_w1.n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_w3.data(), d_w3.p, d_w3.n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_w2.data(), d_w2.p, d_w2.n, cudaMemcpyDeviceToHost));
    for (int e = 0; e < kTestExperts; ++e) {
        uint8_t* slot = h_cold_pool + static_cast<size_t>(e) * sp::kTp2SlotStrideBytes;
        std::memcpy(slot + sp::kTp2OffW1, h_w1.data() + static_cast<size_t>(e) * sp::kTp2W1Bytes, sp::kTp2W1Bytes);
        std::memcpy(slot + sp::kTp2OffW3, h_w3.data() + static_cast<size_t>(e) * sp::kTp2W3Bytes, sp::kTp2W3Bytes);
        std::memcpy(slot + sp::kTp2OffW2, h_w2.data() + static_cast<size_t>(e) * sp::kTp2W2Bytes, sp::kTp2W2Bytes);
        std::memcpy(slot + sp::kTp2OffS1, s1_raw.data() + static_cast<size_t>(e) * sp::kTp2S1Bytes, sp::kTp2S1Bytes);
        std::memcpy(slot + sp::kTp2OffS3, s3_raw.data() + static_cast<size_t>(e) * sp::kTp2S3Bytes, sp::kTp2S3Bytes);
        std::memcpy(slot + sp::kTp2OffS2, s2_raw.data() + static_cast<size_t>(e) * sp::kTp2S2Bytes, sp::kTp2S2Bytes);
    }

    // Build all-resident pointer tables (both raw and hybrid)
    std::vector<const uint8_t*>  hw1(kE, nullptr), hw3(kE, nullptr), hw2(kE, nullptr);
    std::vector<const uint8_t*>  hs1(kE, nullptr), hs3(kE, nullptr), hs2(kE, nullptr);
    std::vector<const uint8_t*>  hs1r(kE, nullptr), hs3r(kE, nullptr), hs2r(kE, nullptr);
    std::vector<const uint32_t*> ho1(kE, nullptr), ho3(kE, nullptr), ho2(kE, nullptr);
    for (int e = 0; e < kTestExperts; ++e) {
        hw1[e]  = d_w1.p + static_cast<size_t>(e) * sp::kTp2W1Bytes;
        hw3[e]  = d_w3.p + static_cast<size_t>(e) * sp::kTp2W3Bytes;
        hw2[e]  = d_w2.p + static_cast<size_t>(e) * sp::kTp2W2Bytes;
        hs1[e]  = d_s1_hyb.p + b1_hyb[e];
        hs3[e]  = d_s3_hyb.p + b3_hyb[e];
        hs2[e]  = d_s2_hyb.p + b2_hyb[e];
        hs1r[e] = d_s1_raw.p + static_cast<size_t>(e) * sp::kTp2S1Bytes;
        hs3r[e] = d_s3_raw.p + static_cast<size_t>(e) * sp::kTp2S3Bytes;
        hs2r[e] = d_s2_raw.p + static_cast<size_t>(e) * sp::kTp2S2Bytes;
        ho1[e]  = d_o1_hyb.p + static_cast<size_t>(e) * kI;
        ho3[e]  = d_o3_hyb.p + static_cast<size_t>(e) * kI;
        ho2[e]  = d_o2_hyb.p + static_cast<size_t>(e) * kH;
    }
    DevBuf<const uint8_t*>  dw1(kE), dw3(kE), dw2(kE), ds1(kE), ds3(kE), ds2(kE), ds1r(kE), ds3r(kE), ds2r(kE);
    DevBuf<const uint32_t*> do1(kE), do3(kE), do2(kE);
    dw1.upload(hw1); dw3.upload(hw3); dw2.upload(hw2);
    ds1.upload(hs1); ds3.upload(hs3); ds2.upload(hs2);
    ds1r.upload(hs1r); ds3r.upload(hs3r); ds2r.upload(hs2r);
    do1.upload(ho1); do3.upload(ho3); do2.upload(ho2);

    // Input activations & shared_out
    DevBuf<uint8_t> d_x(kMaxM * kH), d_xs(kMaxM * kKbH);
    DevBuf<float>   d_shared(kMaxM * kH);
    fill_pattern_u8_kernel<<<256, 256>>>(d_x.p, d_x.n, 51u, 0x3Fu);
    {
        std::vector<uint8_t> xs(kMaxM * kKbH);
        std::vector<float> sh(kMaxM * kH);
        for (auto& v : xs) v = static_cast<uint8_t>(122u + (rng() % 6u));
        for (auto& v : sh) v = (static_cast<float>(static_cast<int>(rng() % 200) - 100)) * 0.01f;
        d_xs.upload(xs);
        d_shared.upload(sh);
    }

    // Scratch & output buffers
    DevBuf<uint8_t>  d_act_ref(kMaxM * kTopK * kI), d_sc_ref(kMaxM * kTopK * kKbI);
    DevBuf<uint8_t>  d_act_tst(kMaxM * kTopK * kI), d_sc_tst(kMaxM * kTopK * kKbI);
    DevBuf<float>    d_pair(kMaxM * kTopK * kH), d_out_ref(kMaxM * kH), d_out_tst(kMaxM * kH);
    DevBuf<uint32_t> d_ticket(kMaxM * ((kH + 63) / 64)), d_ctr(16), d_lpt(lpt::kLptStateU32Count);

    for (int M : {1, 4, 8, 16, 17, 32, 64}) {
        const HostCsr csr = make_canonical_csr(M, kTestExperts, kTopK, rng);
        DevBuf<int32_t> d_act_e(csr.active_exp.size()), d_offs(csr.offs.size()), d_rows(csr.rows.size()), d_nact(1);
        DevBuf<uint8_t> d_slot(csr.slot.size());
        DevBuf<float>   d_rw(csr.rw.size());
        d_act_e.upload(csr.active_exp); d_offs.upload(csr.offs); d_rows.upload(csr.rows);
        d_slot.upload(csr.slot); d_rw.upload(csr.rw); d_nact.upload({csr.active});

        // 1A. Baseline `p13c<1152>` (raw scales) vs `p13c<1152>` (hybrid mode 0/1/2 scales)
        d_ctr.zero(); d_ticket.zero(); d_out_ref.fill_byte(0xFF);
        CHECK_CUDA(opt::launch_decode_w1w3_p13c(
            d_x.p, d_xs.p, d_rows.p, d_rw.p, d_offs.p, d_act_e.p,
            dw1.p, ds1r.p, nullptr, dw3.p, ds3r.p, nullptr,
            d_act_ref.p, d_sc_ref.p, M, kH, kI, sm_count, d_nact.p, d_ctr.p, nullptr));
        CHECK_CUDA(opt::launch_decode_w2_fused_combine_p13c(
            d_act_ref.p, d_sc_ref.p, d_offs.p, d_act_e.p, d_nact.p,
            dw2.p, ds2r.p, nullptr, d_rows.p, d_slot.p, d_shared.p,
            d_out_ref.p, d_ticket.p, d_ctr.p + 1, M, kI, kH, sm_count, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto ref_f32 = d_out_ref.download(static_cast<size_t>(M) * kH);

        d_ctr.zero(); d_ticket.zero(); d_out_tst.fill_byte(0xFF);
        CHECK_CUDA(opt::launch_decode_w1w3_p13c(
            d_x.p, d_xs.p, d_rows.p, d_rw.p, d_offs.p, d_act_e.p,
            dw1.p, ds1.p, do1.p, dw3.p, ds3.p, do3.p,
            d_act_tst.p, d_sc_tst.p, M, kH, kI, sm_count, d_nact.p, d_ctr.p, nullptr));
        CHECK_CUDA(opt::launch_decode_w2_fused_combine_p13c(
            d_act_tst.p, d_sc_tst.p, d_offs.p, d_act_e.p, d_nact.p,
            dw2.p, ds2.p, do2.p, d_rows.p, d_slot.p, d_shared.p,
            d_out_tst.p, d_ticket.p, d_ctr.p + 1, M, kI, kH, sm_count, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_TRUE(count_bit_diffs_f32(ref_f32, d_out_tst.download(static_cast<size_t>(M) * kH),
                                       static_cast<size_t>(M) * kH) == 0,
                   "p13c<1152> hybrid 36-block scales must match raw UE8M0 at 0-ULP");

        // 1B. `LPT<1152>` fused across ALL 6 modes {0, 1, 2, 3, 4, 5}
        for (int mode = 0; mode <= 5; ++mode) {
            d_lpt.zero(); d_ticket.zero(); d_out_tst.fill_byte(0xFF);
            CHECK_TRUE(lpt::launch_decode_moe_lpt_fused(
                d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p, d_nact.p,
                dw1.p, ds1.p, do1.p, dw3.p, ds3.p, do3.p, dw2.p, ds2.p, do2.p,
                d_act_tst.p, d_sc_tst.p, d_shared.p, d_pair.p, d_out_tst.p,
                d_ticket.p, d_lpt.p, M, kH, kI, sm_count, nullptr, 0, nullptr, mode),
                "launch_decode_moe_lpt_fused(1152) failed");
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_TRUE(count_bit_diffs_f32(ref_f32, d_out_tst.download(static_cast<size_t>(M) * kH),
                                           static_cast<size_t>(M) * kH) == 0,
                       "LPT<1152> fused mode must match p13c<1152> at 0-ULP");
        }

        // 3A. `0-ULP` Split-Dispatch Hybrid RAM (`cudaMalloc`) + Cold Zero-Copy across 0%..100% cold!
        DevBuf<int32_t>  d_hot_ei(kE), d_cold_ei(kE), d_cold_eids(kE), d_nhot(1), d_ncold(1), d_nmiss(1);
        DevBuf<uint32_t> d_wait_req(1), d_fault(1), d_ring_fault(1), d_wctrs(4), d_promo_ctr(sp::kTp2PromoCtrWords);
        DevBuf<uint64_t> d_seq(1);
        DevBuf<uint8_t>  d_tok_mask(kMaxM);
        sp::Tp2DoorbellAbi* h_db = nullptr;
        CHECK_CUDA(cudaHostAlloc(&h_db, sizeof(sp::Tp2DoorbellAbi), cudaHostAllocMapped));
        h_db->reset();

        const uint8_t** h_cold_slot_ptrs = nullptr;
        const uint8_t** h_hot_slot_ptrs = nullptr;
        CHECK_CUDA(cudaHostAlloc(&h_cold_slot_ptrs, kE * sizeof(const uint8_t*), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostAlloc(&h_hot_slot_ptrs, kE * sizeof(const uint8_t*), cudaHostAllocMapped));
        DevBuf<const uint8_t*> d_hot_w2_sub(kE);

        for (int cold_pct : {0, 25, 50, 75, 100}) {
            std::vector<const uint8_t*> sub_hw2(kE, nullptr);
            for (int e = 0; e < kE; ++e) h_cold_slot_ptrs[e] = nullptr;
            for (int e = 0; e < kTestExperts; ++e) {
                const bool is_cold = ((e * 100) / kTestExperts) < cold_pct;
                if (!is_cold) {
                    sub_hw2[e] = hw2[e];
                } else {
                    // Populate cold zero-copy slot pointer (simulating landed `HOST_NUMA` VMM slot)
                    h_cold_slot_ptrs[e] = h_cold_pool + static_cast<size_t>(e) * sp::kTp2SlotStrideBytes;
                }
            }
            d_hot_w2_sub.upload(sub_hw2);
            d_seq.zero(); d_fault.zero(); d_ring_fault.zero(); d_out_tst.fill_byte(0xFF); d_pair.fill_byte(0xFF);
            h_db->reset();
            h_db->done_seq = 1ull;

            CHECK_CUDA(sp::launch_tp2_split_hot_cold_csr(
                d_act_e.p, d_offs.p, d_rows.p, d_slot.p, d_nact.p,
                d_hot_w2_sub.p, h_cold_slot_ptrs,
                d_hot_ei.p, d_cold_ei.p, d_cold_eids.p,
                d_nhot.p, d_ncold.p, d_nmiss.p, d_wait_req.p, d_tok_mask.p, d_wctrs.p,
                h_db, d_seq.p, M, /*layer=*/0u, /*phase_kind=*/0u, /*bank_half=*/0u,
                /*step_id=*/static_cast<uint64_t>(cold_pct), /*always_notify_lru=*/true, nullptr,
                d_fault.p));
            CHECK_CUDA(sp::launch_tp2_decode_phase_a_hot(
                d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p,
                d_hot_ei.p, d_nhot.p,
                dw1.p, ds1.p, do1.p, dw3.p, ds3.p, do3.p, d_hot_w2_sub.p, ds2.p, do2.p,
                d_act_tst.p, d_sc_tst.p, d_pair.p, d_wctrs.p, M, kH, kI, sm_count, nullptr));
            CHECK_CUDA(sp::launch_tp2_wait_cold(
                h_db, d_seq.p, d_wait_req.p, d_ncold.p, d_fault.p, nullptr, 200000000u, d_ring_fault.p));
            // Pass `d_wctrs.p` directly — Phase B consumes `d_work_ctrs[2..3]` internally!
            CHECK_CUDA(sp::launch_tp2_decode_phase_b_cold(
                d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p,
                d_cold_ei.p, d_ncold.p, h_cold_slot_ptrs,
                d_act_tst.p, d_sc_tst.p, d_pair.p, d_wctrs.p, M, kH, kI, sm_count, nullptr));
            CHECK_CUDA(sp::launch_tp2_canonical_combine_f32(
                d_shared.p, d_pair.p, d_out_tst.p, M, kH, nullptr, true, d_fault.p));
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultNone, "split-dispatch fault unexpected");
            CHECK_TRUE(d_ring_fault.download(1)[0] == 0u, "ring fault should remain zero on healthy step");
            if (cold_pct == 0) {
                // Verify all-hot layer rings doorbell slot 1 with LRU-only flag and zero wait stall!
                CHECK_TRUE(h_db->req_seq == 1ull, "all-hot layer must ring doorbell for LRU lockstep");
                CHECK_TRUE((h_db->slots[1].flags & ds41::tp2::kTp2DoorbellFlagLruOnly) != 0u,
                           "all-hot doorbell slot must set kTp2DoorbellFlagLruOnly");
                CHECK_TRUE(d_wait_req.download(1)[0] == 0u, "all-hot layer must not stall GPU wait_cold");
            }
            CHECK_TRUE(count_bit_diffs_f32(ref_f32, d_out_tst.download(static_cast<size_t>(M) * kH),
                                           static_cast<size_t>(M) * kH) == 0,
                       "Split-dispatch hybrid RAM+cold combine must equal all-resident baseline at 0-ULP");
        }

        // Fail-closed fault, timeout, ring-poisoning, Phase-C zeroing & Mode A GPU D2D promotion tests
        if (M == 8) {
            // 1. IO fault -> latches d_fault, zeros d_ncold, poisons d_ring_fault, zeros d_out_tst in Phase C!
            d_wait_req.upload({1u});
            d_ncold.upload({5});
            d_fault.zero();
            d_ring_fault.zero();
            d_seq.upload({10ull});
            h_db->reset();
            h_db->done_seq = 10ull;
            h_db->fault = sp::kTp2FaultIoError;
            std::vector<float> poisoned_partials(static_cast<size_t>(M) * kTopK * kH, 42.0f);
            d_pair.upload(poisoned_partials);
            d_out_tst.fill_byte(0x3F);

            CHECK_CUDA(sp::launch_tp2_wait_cold(
                h_db, d_seq.p, d_wait_req.p, d_ncold.p, d_fault.p, nullptr, 1024u, d_ring_fault.p));
            CHECK_CUDA(sp::launch_tp2_canonical_combine_f32(
                d_shared.p, d_pair.p, d_out_tst.p, M, kH, nullptr, false, d_fault.p));
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultIoError, "wait_cold must latch IO fault");
            CHECK_TRUE(d_ncold.download(1)[0] == 0, "wait_cold must zero d_num_cold fail-closed");
            CHECK_TRUE(d_ring_fault.download(1)[0] == sp::kTp2RingStatusTransportFailed,
                       "wait_cold must poison d_ring_fault on fault");
            const auto zeroed = d_out_tst.download(static_cast<size_t>(M) * kH);
            const std::vector<float> all_zero(static_cast<size_t>(M) * kH, 0.0f);
            CHECK_TRUE(count_bit_diffs_f32(zeroed, all_zero, zeroed.size()) == 0,
                       "Phase C combine must zero d_moe_out fail-closed on fault (no stale partial leak)");

            // 2. Watchdog timeout -> latches kTp2FaultTimeout & poisons d_ring_fault
            d_wait_req.upload({1u});
            d_ncold.upload({3});
            d_fault.zero();
            d_ring_fault.zero();
            d_seq.upload({11ull});
            h_db->reset();
            h_db->done_seq = 10ull;
            CHECK_CUDA(sp::launch_tp2_wait_cold(
                h_db, d_seq.p, d_wait_req.p, d_ncold.p, d_fault.p, nullptr, 32u, d_ring_fault.p));
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultTimeout, "wait_cold must latch timeout");
            CHECK_TRUE(d_ncold.download(1)[0] == 0, "wait_cold timeout must zero d_num_cold");
            CHECK_TRUE(d_ring_fault.download(1)[0] == sp::kTp2RingStatusTransportFailed,
                       "wait_cold timeout must poison d_ring_fault");

            // 3. Mode A GPU D2D Promotion Kernel: staging -> cudaMalloc + hot publish + cold clear + promo_done_seq
            DevBuf<uint8_t> d_res_dst(sp::kTp2SlotStrideBytes);
            d_res_dst.fill_byte(0xAA);
            d_promo_ctr.zero();
            d_wait_req.upload({1u});
            d_fault.zero();
            d_seq.upload({12ull});
            for (int e = 0; e < kE; ++e) {
                h_hot_slot_ptrs[e] = nullptr;
                h_cold_slot_ptrs[e] = nullptr;
            }
            const uint16_t promo_eid = 7u;
            const uint8_t* src_slot = h_cold_pool + static_cast<size_t>(promo_eid) * sp::kTp2SlotStrideBytes;
            h_cold_slot_ptrs[promo_eid] = src_slot;
            h_cold_slot_ptrs[19]        = h_cold_pool + static_cast<size_t>(19) * sp::kTp2SlotStrideBytes;

            h_db->reset();
            h_db->req_seq            = 12ull;
            h_db->done_seq           = 12ull;
            h_db->out_promo_seq      = 12ull;
            h_db->out_num_promotions = 1u;
            h_db->out_promotions[0]  = sp::Tp2PromotionRecord{
                /*layer=*/0u, promo_eid, /*staging_slot=*/0, /*resident_slot_id=*/3,
                /*victim_eid=*/-1, src_slot, d_res_dst.p};

            DevBuf<sp::PromoOrders> d_orders(1);
            d_orders.zero();
            CHECK_CUDA(sp::launch_tp2_wait_cold(h_db, d_seq.p, d_wait_req.p, nullptr, d_fault.p, nullptr, 1024u,
                                                nullptr, nullptr, nullptr, nullptr, d_orders.p));
            CHECK_CUDA(sp::launch_tp2_promote_staging_to_resident(
                h_db, d_seq.p, d_wait_req.p, d_fault.p,
                h_hot_slot_ptrs, h_cold_slot_ptrs, d_promo_ctr.p,
                /*layer=*/0u, nullptr, sp::kTp2SlotStrideBytes, /*grid_ctas=*/16,
                nullptr, nullptr, nullptr, nullptr, nullptr, 0u, nullptr, 0u, false, d_orders.p));
            CHECK_CUDA(cudaDeviceSynchronize());

            const auto dst_bytes = d_res_dst.download();
            std::vector<uint8_t> src_bytes(src_slot, src_slot + sp::kTp2SlotStrideBytes);
            CHECK_TRUE(count_byte_diffs(src_bytes, dst_bytes, sp::kTp2SlotStrideBytes) == 0,
                       "Mode A GPU D2D promotion must copy 9.000 MiB slot bit-for-bit");
            CHECK_TRUE(h_hot_slot_ptrs[promo_eid] == d_res_dst.p,
                       "Mode A GPU D2D promotion must publish dst_resident_ptr into hot_slot_ptrs");
            CHECK_TRUE(h_cold_slot_ptrs[promo_eid] == nullptr && h_cold_slot_ptrs[19] == nullptr,
                       "Mode A GPU D2D promotion must clear all transient cold_staging_ptrs");
            CHECK_TRUE(h_db->promo_done_seq == 12ull,
                       "Mode A GPU D2D promotion must release promo_done_seq == target");
            CHECK_TRUE(d_promo_ctr.download(1)[0] == 0u,
                       "Mode A promotion barrier counter must self-reset to 0 for CUDA Graphs");
        }

        CHECK_CUDA(cudaFreeHost(h_hot_slot_ptrs));
        CHECK_CUDA(cudaFreeHost(h_cold_slot_ptrs));
        CHECK_CUDA(cudaFreeHost(h_db));
    }

    CHECK_CUDA(cudaFreeHost(h_cold_pool));
    std::printf("PASS [1/5 + 3A/5]: Decode p13c<1152>, LPT<1152> (modes 0..5), and 0-ULP Split-Dispatch (0%%..100%% cold)\n");
}

// ============================================================================
// Test 3C: compact resident slots. The promotion kernel packs raw staged experts, among them scale rows that span
//   more than 3, and the split kernels must compute the same bits from the compact slots as from the raw ones. `kI`: 1152 (W=2) or 2304 (W=1).
// ============================================================================
template <int kI>
static void run_compact_slot_tests(int sm_count) {
    namespace sp  = ds41::tp2_split_moe;
    namespace tp2 = ds41::tp2;
    constexpr tp2::CompactSlotLayout kSlot = tp2::compact_slot_layout(kI);
    constexpr size_t kRawBytes = kSlot.raw.slot_bytes;
    constexpr int kKbI   = kI / 32;
    constexpr int kTestE = 8;
    constexpr int kMaxM  = 64;
    std::mt19937 rng(20261224u);

    uint8_t* h_raw = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_raw, (kTestE + 1) * kRawBytes, cudaHostAllocMapped));
    auto raw_slot = [&](int e) { return h_raw + static_cast<size_t>(e) * kRawBytes; };
    for (size_t i = 0; i < (kTestE + 1) * kRawBytes; i += 4u) {
        const uint32_t v = rng();
        std::memcpy(h_raw + i, &v, 4u);
    }
    // Expert 0 fills the pool with S1 rows, expert `kTestE` needs one S1 row more. The others
    // have about one wide row in 60, in S1, S3 and S2.
    constexpr uint32_t kFullRows = kSlot.pool_bytes / tp2::kScaleBlksW13;
    for (int e = 0; e <= kTestE; ++e) {
        const uint32_t n_first = e == 0 ? kFullRows : e == kTestE ? kFullRows + 1u : 0u;
        for (uint32_t row = 0u; row < kSlot.scale_rows(); ++row) {
            const tp2::SlotScaleRow at = tp2::locate_slot_scale_row(kSlot, row);
            const bool     wide = n_first > 0u ? row < n_first : rng() % 60u == 0u;
            const uint32_t span = wide ? 4u + rng() % 5u : rng() % 4u;
            const uint32_t base = 116u + rng() % 8u;
            uint8_t* const p    = raw_slot(e) + at.raw;
            for (uint32_t k = 0u; k < at.blocks; ++k) p[k] = static_cast<uint8_t>(base + rng() % (span + 1u));
            const uint32_t lo = rng() % at.blocks;
            p[lo] = static_cast<uint8_t>(base);
            p[(lo + 1u + rng() % (at.blocks - 1u)) % at.blocks] = static_cast<uint8_t>(base + span);
        }
    }

    // Promote all experts, twice: the second run needs the counters that the first one reset.
    DevBuf<uint8_t>  d_compact((kTestE + 1) * static_cast<size_t>(kSlot.stride_bytes));
    DevBuf<uint32_t> d_wait_req(1), d_fault(1), d_promo_ctr(sp::kTp2PromoCtrWords);
    DevBuf<uint64_t> d_seq(1);
    DevBuf<sp::PromoOrders> d_orders(1);
    const uint8_t**  h_hot = nullptr;
    sp::Tp2DoorbellAbi* h_db = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_hot, kE * sizeof(uint8_t*), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_db, sizeof(sp::Tp2DoorbellAbi), cudaHostAllocMapped));
    auto compact_ref = [&](int e) {
        return tp2::make_slot_ref(d_compact.p + static_cast<size_t>(e) * kSlot.stride_bytes, true);
    };
    auto promote = [&](int e_begin, int e_end, uint64_t seq) {
        for (int e = 0; e < kE; ++e) h_hot[e] = nullptr;
        h_db->reset();
        h_db->req_seq = h_db->done_seq = h_db->out_promo_seq = seq;
        h_db->out_num_promotions = static_cast<uint32_t>(e_end - e_begin);
        for (int e = e_begin; e < e_end; ++e) {
            h_db->out_promotions[e - e_begin] = sp::Tp2PromotionRecord{
                /*layer=*/0u, static_cast<uint16_t>(e), /*staging_slot=*/static_cast<int16_t>(e), /*resident_slot_id=*/e,
                /*victim_eid=*/-1, raw_slot(e), compact_ref(e)};
        }
        d_seq.upload({seq});
        CHECK_CUDA(sp::launch_tp2_wait_cold(h_db, d_seq.p, d_wait_req.p, nullptr, d_fault.p, nullptr, 1024u,
                                            nullptr, nullptr, nullptr, nullptr, d_orders.p));
        CHECK_CUDA(sp::launch_tp2_promote_staging_to_resident(
            h_db, d_seq.p, d_wait_req.p, d_fault.p, h_hot, nullptr, d_promo_ctr.p, /*layer=*/0u, nullptr,
            kRawBytes, /*grid_ctas=*/16, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, nullptr, 0u, false, d_orders.p));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t c : d_promo_ctr.download()) CHECK_TRUE(c == 0u, "promotion counters must self-reset");
    };
    d_wait_req.upload({1u});
    d_fault.zero();
    d_promo_ctr.zero();
    d_orders.zero();
    d_compact.fill_byte(0xAA);
    for (uint64_t seq : {1ull, 2ull}) {
        promote(0, kTestE, seq);
        CHECK_TRUE(h_db->fault == sp::kTp2FaultNone && h_db->promo_done_seq == seq, "compact promotion must succeed");
        for (int e = 0; e < kTestE; ++e) {
            CHECK_TRUE(h_hot[e] == compact_ref(e), "compact promotion must publish the tagged reference");
        }
    }
    promote(kTestE, kTestE + 1, 3ull);
    CHECK_TRUE(h_db->fault == sp::kTp2FaultInvalid && h_db->promo_done_seq != 3ull && h_hot[kTestE] == nullptr,
               "an expert with more wide rows than the pool holds must latch the fault and stay unpublished");

    std::vector<const uint8_t*> refs_raw(kE, nullptr), refs_compact(kE, nullptr);
    for (int e = 0; e < kTestE; ++e) {
        refs_raw[e]     = raw_slot(e);
        refs_compact[e] = compact_ref(e);
    }
    DevBuf<const uint8_t*> d_refs_raw(kE), d_refs_compact(kE);
    d_refs_raw.upload(refs_raw);
    d_refs_compact.upload(refs_compact);

    DevBuf<uint8_t> d_x(kMaxM * kH), d_xs(kMaxM * kKbH);
    DevBuf<uint8_t> d_act(kMaxM * kTopK * kI), d_sc(kMaxM * kTopK * kKbI);
    DevBuf<float>   d_partials(kMaxM * kTopK * kH), d_out(kMaxM * kH);
    DevBuf<uint32_t> d_ctrs(4), d_strip_ctrs(ds41::split_strips::kCounterWords);
    d_strip_ctrs.zero();
    // For a decode pass with DS41_TP2_DECODE_STREAM. The CSR step clears the same words.
    auto clear_counters = [&] {
        d_ctrs.zero();
        CHECK_CUDA(cudaMemset(d_strip_ctrs.p, 0, ds41::split_strips::kMaxGroups * sizeof(uint32_t)));
    };
    std::vector<uint8_t> x(d_x.n), xs(d_xs.n);
    for (auto& v : x) v = static_cast<uint8_t>(rng() & 0xBFu);
    for (auto& v : xs) v = static_cast<uint8_t>(122u + rng() % 6u);
    d_x.upload(x);
    d_xs.upload(xs);

    // Up to 8 rows per expert, more than one tile of the strips, and the M32 kernels.
    for (int M : {4, 8, 23, 32, kMaxM}) {
        const HostCsr csr = make_canonical_csr(M, kTestE, kTopK, rng);
        DevBuf<int32_t> d_act_e(csr.active_exp.size()), d_offs(csr.offs.size()), d_rows(csr.rows.size()), d_nact(1);
        DevBuf<int32_t> d_ei(csr.active_exp.size());
        DevBuf<uint8_t> d_slot(csr.slot.size());
        DevBuf<float>   d_rw(csr.rw.size());
        std::vector<int32_t> ei(csr.active_exp.size());
        for (size_t i = 0; i < ei.size(); ++i) ei[i] = static_cast<int32_t>(i);
        d_act_e.upload(csr.active_exp); d_offs.upload(csr.offs); d_rows.upload(csr.rows); d_ei.upload(ei);
        d_slot.upload(csr.slot); d_rw.upload(csr.rw); d_nact.upload({csr.active});

        const size_t n_part = static_cast<size_t>(M) * kTopK * kH, n_out = static_cast<size_t>(M) * kH;
        std::vector<float> ref_partials, ref_out;
        for (int variant = 0; variant < 6; ++variant) {
            const int  form    = variant % 3; // raw, compact residents, staging slots of a compact file
            const bool stream  = variant >= 3, is_cold = form == 2;
            const uint8_t* const* slots = form != 0 ? d_refs_compact.p : d_refs_raw.p;
            clear_counters(); d_partials.fill_byte(0xFF); d_out.fill_byte(0xFF); d_act.fill_byte(0xFF); d_sc.fill_byte(0xFF);
            CHECK_CUDA(sp::launch_tp2_decode_phase_a_hot_slots(
                d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p, d_ei.p, d_nact.p, slots,
                d_act.p, d_sc.p, d_partials.p, d_ctrs.p, M, kH, kI, sm_count, nullptr, /*dev_ptr_table=*/true,
                is_cold, d_fault.p, stream, d_strip_ctrs.p));
            CHECK_CUDA(sp::launch_tp2_prefill_w2_wave_accum_slots(
                d_act.p, d_sc.p, d_offs.p, d_act_e.p, csr.active, slots, d_rows.p, d_slot.p, nullptr, d_out.p,
                M, kH, kI, sm_count, nullptr, /*dev_ptr_table=*/true, is_cold, d_fault.p));
            CHECK_CUDA(cudaDeviceSynchronize());
            const std::vector<float> partials = d_partials.download(n_part), out = d_out.download(n_out);
            if (variant == 0) {
                size_t n_live = 0;
                for (float v : partials) n_live += std::isfinite(v) && v != 0.0f;
                CHECK_TRUE(n_live > n_part / 2, "the raw reference must hold real values");
                ref_partials = partials;
                ref_out      = out;
            }
            CHECK_TRUE(count_bit_diffs_f32(ref_partials, partials, n_part) == 0,
                       "decode from raw and compact slots, staged and streamed, must match at 0-ULP");
            CHECK_TRUE(count_bit_diffs_f32(ref_out, out, n_out) == 0,
                       "prefill wave W2 from compact slots must match raw slots at 0-ULP");
        }
        CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultNone, "compact slot kernels must not fault");

        // Late blocks. No block may wait for one that has not started: number 95 comes long after the others would have
        // given up. The other two stretch the time between writing data and announcing it.
        std::vector<LateBlocks> lates = {{0, -1, 4u, 300u}, {1, -1, 8u, 100u}, {2, -1, 8u, 100u}};
        if (M == 4) lates.push_back({0, 95, 1u, 4000000u});
        for (const LateBlocks& late : lates) {
            CHECK_CUDA(cudaMemcpyToSymbol(g_late, &late, sizeof(late)));
            for (int rep = 0; rep < 5; ++rep) {
                clear_counters(); d_partials.fill_byte(0xFF); d_act.fill_byte(0xFF); d_sc.fill_byte(0xFF);
                CHECK_CUDA(sp::launch_tp2_decode_phase_a_hot_slots(
                    d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p, d_ei.p, d_nact.p, d_refs_compact.p,
                    d_act.p, d_sc.p, d_partials.p, d_ctrs.p, M, kH, kI, sm_count, nullptr, /*dev_ptr_table=*/true,
                    /*is_cold=*/false, d_fault.p, /*decode_stream=*/true, d_strip_ctrs.p));
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultNone, "a late block must not make the others give up");
                CHECK_TRUE(count_bit_diffs_f32(ref_partials, d_partials.download(n_part), n_part) == 0,
                           "late blocks must not change a bit");
                if (late.block >= 0) break;
            }
        }
        const LateBlocks none{-1, -1, 1u, 0u};
        CHECK_CUDA(cudaMemcpyToSymbol(g_late, &none, sizeof(none)));

        // A slot that is missing latches the fault, and the pass ends.
        std::vector<const uint8_t*> refs_hole = refs_compact;
        refs_hole[csr.active_exp[1]] = nullptr;
        DevBuf<const uint8_t*> d_refs_hole(kE);
        d_refs_hole.upload(refs_hole);
        for (bool stream : {false, true}) {
            clear_counters(); d_fault.zero();
            CHECK_CUDA(sp::launch_tp2_decode_phase_a_hot_slots(
                d_x.p, d_xs.p, d_rows.p, d_rw.p, d_slot.p, d_offs.p, d_act_e.p, d_ei.p, d_nact.p, d_refs_hole.p,
                d_act.p, d_sc.p, d_partials.p, d_ctrs.p, M, kH, kI, sm_count, nullptr, /*dev_ptr_table=*/true,
                /*is_cold=*/false, d_fault.p, stream, d_strip_ctrs.p));
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultIoError, "a missing slot must latch the fault");
        }
        d_fault.zero();
    }

    CHECK_CUDA(cudaFreeHost(h_db));
    CHECK_CUDA(cudaFreeHost(h_hot));
    CHECK_CUDA(cudaFreeHost(h_raw));
    std::printf("PASS [3C/5]: compact resident slots of width %d with wide scale rows match raw slots (0-ULP)\n", kI);
}

// ============================================================================
// Test 3E: the fault boundary of the combine kernel. The host latches a fault while the kernels are queued, after a
//   combine of the same stream has read the healthy word in every block. All blocks of the next one must write zeros.
// ============================================================================
static __global__ void wait_for_host_kernel(uint32_t* here, const uint32_t* go, uint32_t want, uint32_t* d_gave_up) {
    ds41::tp2::abi_dev_fence_acq_rel_sys();
    ds41::tp2::abi_dev_atomic_or_sys_u32(here, want);
    const long long since = clock64();
    while (ds41::tp2::abi_dev_ld_acquire_sys_u32(go) != want) {
        if (clock64() - since > 20'000'000'000LL) { *d_gave_up = 1u; return; } // about ten seconds
        __nanosleep(256);
    }
}

static void run_fault_boundary_tests() {
    namespace sp = ds41::tp2_split_moe;
    constexpr int kM = 5, kRounds = 1000;
    uint32_t* h = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h, 4096, cudaHostAllocMapped));
    std::memset(h, 0, 4096);
    uint32_t *const fault = h, *const here = h + 256, *const go = h + 512;
    DevBuf<float> d_part(kM * kTopK * kH), d_a(kM * kH), d_b(kM * kH);
    DevBuf<sp::Tp2CombineState> d_snap(1);
    DevBuf<uint32_t> d_gave_up(1);
    d_gave_up.zero();
    d_part.upload(std::vector<float>(d_part.n, 1.0f));
    cudaStream_t st;
    CHECK_CUDA(cudaStreamCreate(&st));
    // The host side of the gate has a thread of its own: a launch may block until the kernel ends.
    std::atomic<bool> host_gave_up{false};
    std::thread gate([&] {
        for (uint32_t r = 1; r <= kRounds; ++r) {
            const auto since = std::chrono::steady_clock::now();
            while (__atomic_load_n(here, __ATOMIC_ACQUIRE) != r) {
                if (std::chrono::steady_clock::now() - since > std::chrono::seconds(10)) { host_gave_up = true; return; }
            }
            __atomic_store_n(fault, sp::kTp2FaultIoError, __ATOMIC_RELEASE);
            __atomic_store_n(go, r, __ATOMIC_RELEASE);
        }
    });
    int with_values = 0, with_zeros = 0;
    for (uint32_t r = 1; r <= kRounds && !host_gave_up; ++r) {
        __atomic_store_n(fault, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(here, 0u, __ATOMIC_RELEASE);
        for (float* out : {d_a.p, d_b.p}) {
            if (out == d_b.p) wait_for_host_kernel<<<1, 1, 0, st>>>(here, go, r, d_gave_up.p);
            CHECK_CUDA(sp::launch_tp2_canonical_combine_f32(nullptr, d_part.p, out, kM, kH, st, /*discard_partials_l2=*/false,
                                                            fault, 0, 0, nullptr, d_snap.p));
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
        const auto a = d_a.download(d_a.n), b = d_b.download(d_b.n);
        with_values += std::all_of(a.begin(), a.end(), [](float v) { return v == 6.0f; });
        with_zeros  += std::all_of(b.begin(), b.end(), [](float v) { return v == 0.0f; });
    }
    gate.join();
    CHECK_TRUE(!host_gave_up && d_gave_up.download(1)[0] == 0u, "the gate between host and GPU must open in time");
    CHECK_TRUE(with_values == kRounds, "a fault after the combine of a layer must not reach that layer");
    CHECK_TRUE(with_zeros == kRounds, "every block of the combine must see a fault that the host latched before it");
    CHECK_CUDA(cudaStreamDestroy(st));
    CHECK_CUDA(cudaFreeHost(h));
    std::printf("PASS [3E/5]: a fault of the host reaches every block of the next combine (%d rounds)\n", kRounds);
}

// ============================================================================
// Test 3D: cold shield. The split kernel must cut the same rows and ring for the same experts as its host twin, over
//   several layers of one pass, and the combine kernel must never read a partial of a cut row.
// ============================================================================
static void run_cold_shield_tests() {
    namespace sp = ds41::tp2_split_moe;
    namespace cs = ds41::cold_shield;
    constexpr int kTestE = 96;
    constexpr int kFork  = 2; // fork siblings behind the rows of the stream
    std::mt19937 rng(20261225u);

    sp::Tp2DoorbellAbi* h_db = nullptr;
    const uint8_t** h_cold = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_db, sizeof(sp::Tp2DoorbellAbi), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_cold, kE * sizeof(uint8_t*), cudaHostAllocMapped));
    for (int e = 0; e < kE; ++e) h_cold[e] = nullptr;

    constexpr int kMaxM = cs::kMaxRows + kFork;
    DevBuf<cs::Rows> d_shield(1);
    DevBuf<const uint8_t*> d_hot(kE);
    DevBuf<int32_t>  d_hot_ei(kE), d_cold_ei(kE), d_cold_eids(kE), d_nhot(1), d_ncold(1), d_nmiss(1), d_nact(1);
    DevBuf<uint32_t> d_wait_req(1), d_fault(1), d_wctrs(4);
    DevBuf<uint64_t> d_seq(1);
    DevBuf<float>    d_shared(kMaxM * kH), d_partials(kMaxM * kTopK * kH), d_out(kMaxM * kH);
    int cut_layers = 0, whole_passes = 0;

    for (int pass = 0; pass < 60; ++pass) {
        const int rows = 2 + static_cast<int>(rng() % (cs::kMaxRows - 1));
        const int M    = rows + (pass % 3 == 0 ? kFork : 0);
        float conf[cs::kMaxRows];
        for (float& c : conf) c = 0.5f + 0.5f * static_cast<float>(rng() % 1000u) / 1000.0f;
        // Every fifth pass has the pointer but no shield: nothing may be cut.
        cs::Rows want = pass % 5 == 4 ? cs::Rows{} : cs::arm(rows, conf, rows - 1);
        d_shield.upload({want});
        d_seq.zero(); d_fault.zero();
        h_db->reset();

        for (int layer = 0; layer < 4; ++layer) {
            const HostCsr csr = make_canonical_csr(M, kTestE, kTopK, rng);
            const float tau = 0.02f * static_cast<float>(pass % 12);
            bool hot[kE]{};
            std::vector<const uint8_t*> hot_ptrs(kE, nullptr);
            for (int e = 0; e < kTestE; ++e) {
                hot[e] = rng() % 4u != 0u;
                if (hot[e]) hot_ptrs[e] = reinterpret_cast<const uint8_t*>(h_db); // only compared with null
            }
            d_hot.upload(hot_ptrs);
            DevBuf<int32_t> d_act_e(csr.active_exp.size()), d_offs(csr.offs.size()), d_rows(csr.rows.size());
            DevBuf<uint8_t> d_slot(csr.slot.size());
            d_act_e.upload(csr.active_exp); d_offs.upload(csr.offs); d_rows.upload(csr.rows);
            d_slot.upload(csr.slot); d_nact.upload({csr.active});

            const uint64_t seq = static_cast<uint64_t>(layer) + 1ull;
            h_db->done_seq = seq;
            CHECK_CUDA(sp::launch_tp2_split_hot_cold_csr(
                d_act_e.p, d_offs.p, d_rows.p, d_slot.p, d_nact.p, d_hot.p, h_cold,
                d_hot_ei.p, d_cold_ei.p, d_cold_eids.p, d_nhot.p, d_ncold.p, d_nmiss.p, d_wait_req.p,
                nullptr, d_wctrs.p, h_db, d_seq.p, M, static_cast<uint32_t>(layer), 0u, 0u, /*step_id=*/1ull,
                /*always_notify_lru=*/true, nullptr, d_fault.p, ds41::tp2::kTp2DoorbellFlagNone, 200000000u,
                nullptr, nullptr, d_shield.p, tau));

            const int before = want.live;
            const sp::Tp2SplitScheduleHost ref = sp::split_hot_cold_schedule_host(
                M, csr.active, csr.active_exp.data(), csr.offs.data(), csr.rows.data(), csr.slot.data(),
                hot, nullptr, want.armed() ? &want : nullptr, tau);
            cut_layers += want.live < before;

            // Partials of cut rows are NaN: nothing computes them in a real pass.
            std::vector<float> shared(d_shared.n), partials(d_partials.n), out_ref(static_cast<size_t>(M) * kH);
            for (auto& v : shared) v = 0.01f * static_cast<float>(static_cast<int>(rng() % 201u) - 100);
            for (auto& v : partials) v = 0.003f * static_cast<float>(static_cast<int>(rng() % 2001u) - 1000);
            for (int r = want.live; r < want.rows; ++r) {
                std::fill_n(partials.begin() + static_cast<ptrdiff_t>(r) * kTopK * kH, kTopK * kH, NAN);
            }
            d_shared.upload(shared); d_partials.upload(partials); d_out.fill_byte(0xFF);
            sp::canonical_combine_f32_host(shared.data(), partials.data(), out_ref.data(), M, kH,
                                           sp::kTp2FaultNone, 0, 0, want.armed() ? &want : nullptr);
            CHECK_CUDA(sp::launch_tp2_canonical_combine_f32(
                d_shared.p, d_partials.p, d_out.p, M, kH, nullptr, true, d_fault.p, 0, 0, d_shield.p));
            CHECK_CUDA(cudaDeviceSynchronize());

            const cs::Rows got = d_shield.download(1)[0];
            CHECK_TRUE(got.live == want.live && got.rows == want.rows, "cold shield must cut the rows that the host cuts");
            CHECK_TRUE(d_fault.download(1)[0] == sp::kTp2FaultNone, "cold shield must not fault");
            const size_t nh = ref.hot_ei_map.size(), nc = ref.cold_ei_map.size();
            CHECK_TRUE(d_nhot.download(1)[0] == static_cast<int32_t>(nh) && d_ncold.download(1)[0] == static_cast<int32_t>(nc),
                       "cold shield: number of hot and cold experts");
            const auto same = [](const DevBuf<int32_t>& got_ids, const std::vector<int32_t>& ids) {
                const std::vector<int32_t> all = got_ids.download();
                return std::equal(ids.begin(), ids.end(), all.begin());
            };
            CHECK_TRUE(same(d_hot_ei, ref.hot_ei_map) && same(d_cold_ei, ref.cold_ei_map) && same(d_cold_eids, ref.cold_eids),
                       "cold shield: hot and cold experts");
            const sp::Tp2DoorbellSlot& bell = h_db->slots[seq & 3u];
            for (int w = 0; w < sp::kTp2BitmapWords; ++w) {
                CHECK_TRUE(bell.cold_bm[w] == ref.cold_bm[static_cast<size_t>(w)] &&
                               bell.hot_bm[w] == ref.hot_bm[static_cast<size_t>(w)],
                           "cold shield: the doorbell must not name experts of cut rows");
            }
            CHECK_TRUE(count_bit_diffs_f32(out_ref, d_out.download(out_ref.size()), out_ref.size()) == 0,
                       "cold shield: combine must match its host twin at 0-ULP");
        }
        whole_passes += want.armed() && want.live == want.rows;
    }
    CHECK_TRUE(cut_layers > 10 && whole_passes > 5, "the cold shield cases must cover both outcomes");

    CHECK_CUDA(cudaFreeHost(h_cold));
    CHECK_CUDA(cudaFreeHost(h_db));
    std::printf("PASS [3D/5]: cold shield kernels match their host twins (%d layers cut rows)\n", cut_layers);
}

// ============================================================================
// Test 2 + Test 3B: Prefill `P43A<1152>`, `W1W3_PIPE<1152>`, `P24A<1152>`,
//   and Method 2 Prefill `Tp2PhysicalSlotTmaBank` Patcher -> 0-ULP!
// ============================================================================
static void run_prefill_1152_tests(int sm_count) {
    namespace opt  = ds41::decode_moe_opt;
    namespace p24d = ds41::prefill_w1w3_p24d;
    namespace ptma = ds41::prefill_moe_tma;
    namespace sp   = ds41::tp2_split_moe;

    constexpr int kTestE = 32;
    constexpr int M = 1024;
    std::mt19937 rng(20261224u);

    CHECK_TRUE(p24d::init_prefill_w1w3_p24d_kernel_attributes(), "init P24D kernel attributes failed");
    CHECK_CUDA(p24d::init_prefill_w1w3_pipe_kernel_attributes(kI));

    DevBuf<uint8_t> d_w1(kTestE * sp::kTp2W1Bytes), d_w3(kTestE * sp::kTp2W3Bytes), d_w2(kTestE * sp::kTp2W2Bytes);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w1.p, d_w1.n, 61u, 0xFFu);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w3.p, d_w3.n, 73u, 0xFFu);
    fill_pattern_u8_kernel<<<512, 256>>>(d_w2.p, d_w2.n, 89u, 0xFFu);

    std::vector<uint8_t> s1_raw, s1_hyb, s3_raw, s3_hyb, s2_raw, s2_hyb;
    std::vector<uint32_t> o1_hyb, o3_hyb, o2_hyb;
    std::vector<size_t> b1_hyb, b3_hyb, b2_hyb;
    build_mixed_scales(kTestE, kI, kKbH, rng, s1_raw, s1_hyb, o1_hyb, b1_hyb);
    build_mixed_scales(kTestE, kI, kKbH, rng, s3_raw, s3_hyb, o3_hyb, b3_hyb);
    build_mixed_scales(kTestE, kH, kKbI, rng, s2_raw, s2_hyb, o2_hyb, b2_hyb);

    DevBuf<uint8_t>  d_s1(s1_hyb.size()), d_s3(s3_hyb.size()), d_s2(s2_hyb.size());
    DevBuf<uint32_t> d_o1(o1_hyb.size()), d_o3(o3_hyb.size()), d_o2(o2_hyb.size());
    d_s1.upload(s1_hyb); d_s3.upload(s3_hyb); d_s2.upload(s2_hyb);
    d_o1.upload(o1_hyb); d_o3.upload(o3_hyb); d_o2.upload(o2_hyb);

    std::vector<const uint8_t*> hw1(kE, nullptr), hw3(kE, nullptr), hw2(kE, nullptr);
    std::vector<const uint8_t*> hs1(kE, nullptr), hs3(kE, nullptr), hs2(kE, nullptr);
    std::vector<const uint32_t*> ho1(kE, nullptr), ho3(kE, nullptr), ho2(kE, nullptr);
    std::vector<CUtensorMap> hm1_p24d(kE), hm3_p24d(kE), hm1_pipe(kE), hm3_pipe(kE);
    for (int e = 0; e < kTestE; ++e) {
        hw1[e] = d_w1.p + static_cast<size_t>(e) * sp::kTp2W1Bytes;
        hw3[e] = d_w3.p + static_cast<size_t>(e) * sp::kTp2W3Bytes;
        hw2[e] = d_w2.p + static_cast<size_t>(e) * sp::kTp2W2Bytes;
        hs1[e] = d_s1.p + b1_hyb[e]; hs3[e] = d_s3.p + b3_hyb[e]; hs2[e] = d_s2.p + b2_hyb[e];
        ho1[e] = d_o1.p + static_cast<size_t>(e) * kI;
        ho3[e] = d_o3.p + static_cast<size_t>(e) * kI;
        ho2[e] = d_o2.p + static_cast<size_t>(e) * kH;
        CHECK_TRUE(ptma::encode_tma_2d_u8_raw(hm1_p24d[e], hw1[e], kH / 2, kI, kH / 2, 64u, 96u,
                                              CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B), "p24d w1 map");
        CHECK_TRUE(ptma::encode_tma_2d_u8_raw(hm3_p24d[e], hw3[e], kH / 2, kI, kH / 2, 64u, 96u,
                                              CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B), "p24d w3 map");
        CHECK_TRUE(ptma::encode_tma_2d_u8_raw(hm1_pipe[e], hw1[e], kH / 2, kI, kH / 2, 32u, 96u,
                                              CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B), "pipe w1 map");
        CHECK_TRUE(ptma::encode_tma_2d_u8_raw(hm3_pipe[e], hw3[e], kH / 2, kI, kH / 2, 32u, 96u,
                                              CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B), "pipe w3 map");
    }
    DevBuf<const uint8_t*> dw1(kE), dw3(kE), dw2(kE), ds1(kE), ds3(kE), ds2(kE);
    DevBuf<const uint32_t*> do1(kE), do3(kE), do2(kE);
    DevBuf<CUtensorMap> d_tm1_p24d(kE), d_tm3_p24d(kE), d_tm1_pipe(kE), d_tm3_pipe(kE);
    dw1.upload(hw1); dw3.upload(hw3); dw2.upload(hw2);
    ds1.upload(hs1); ds3.upload(hs3); ds2.upload(hs2);
    do1.upload(ho1); do3.upload(ho3); do2.upload(ho2);
    d_tm1_p24d.upload(hm1_p24d); d_tm3_p24d.upload(hm3_p24d);
    d_tm1_pipe.upload(hm1_pipe); d_tm3_pipe.upload(hm3_pipe);

    // Packed activation rows [M, kStride] (first kH bytes = fp8, next kKbH bytes = ue8m0 scale)
    DevBuf<uint8_t> d_ag(M * kStride), d_x_contig(M * kH), d_xs_contig(M * kKbH);
    d_ag.zero();
    fill_pattern_u8_kernel<<<256, 256>>>(d_x_contig.p, d_x_contig.n, 101u, 0x3Fu);
    {
        std::vector<uint8_t> xs(M * kKbH);
        for (auto& v : xs) v = static_cast<uint8_t>(122u + (rng() % 5u));
        d_xs_contig.upload(xs);
    }
    CHECK_CUDA(cudaMemcpy2D(d_ag.p, kStride, d_x_contig.p, kH, kH, M, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy2D(d_ag.p + kH, kStride, d_xs_contig.p, kKbH, kKbH, M, cudaMemcpyDeviceToDevice));

    const HostCsr csr = make_canonical_csr(M, kTestE, kTopK, rng);
    DevBuf<int32_t> d_act_e(csr.active_exp.size()), d_offs(csr.offs.size()), d_rows(csr.rows.size()), d_nact(1);
    DevBuf<uint8_t> d_slot(csr.slot.size());
    DevBuf<float>   d_rw(csr.rw.size());
    d_act_e.upload(csr.active_exp); d_offs.upload(csr.offs); d_rows.upload(csr.rows);
    d_slot.upload(csr.slot); d_rw.upload(csr.rw); d_nact.upload({csr.active});

    const size_t n_pairs = static_cast<size_t>(M) * kTopK;
    DevBuf<uint8_t> d_act_ref(n_pairs * kI), d_sc_ref(n_pairs * kKbI);
    DevBuf<uint8_t> d_act_tst(n_pairs * kI), d_sc_tst(n_pairs * kKbI);
    DevBuf<uint32_t> d_ctr(32);
    d_ctr.zero();

    // Reference W1W3 via p13c<1152>
    CHECK_CUDA(opt::launch_decode_w1w3_p13c(
        d_x_contig.p, d_xs_contig.p, d_rows.p, d_rw.p, d_offs.p, d_act_e.p,
        dw1.p, ds1.p, do1.p, dw3.p, ds3.p, do3.p,
        d_act_ref.p, d_sc_ref.p, M, kH, kI, sm_count, d_nact.p, d_ctr.p, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto ref_act = d_act_ref.download();
    const auto ref_sc  = d_sc_ref.download();

    // P43A<1152> + P24D
    const int cap = 4096 * (kI / 96);
    DevBuf<p24d::P24dWorkItem> d_items(cap);
    DevBuf<int32_t> d_nwork(1);
    const uint8_t none[128]{};
    d_act_tst.fill_byte(0x55); d_sc_tst.fill_byte(0x55);
    p24d::rt_p24d_build_work_96_kernel<kI><<<1, kE>>>(
        d_offs.p, d_nact.p, kI / 192, cap, false, d_items.p, d_nwork.p, false, -1, nullptr, nullptr, nullptr, 1, true);
    p24d::launch_prefill_moe_w1w3_p24d(
        d_ag.p, d_ag.p + kH, d_rows.p, d_rw.p, d_offs.p, d_act_e.p, d_nact.p,
        d_items.p, d_nwork.p, cap, M,
        d_tm1_p24d.p, ds1.p, do1.p, d_tm3_p24d.p, ds3.p, do3.p,
        none, none, false, d_act_tst.p, d_sc_tst.p, kH, kI, nullptr,
        d_ag.p + (M / 2) * kStride, M / 2, kStride, -2, true, false, -1, false, true);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(count_byte_diffs(ref_act, d_act_tst.download(), ref_act.size()) == 0, "P43A<1152> act_fp8 0-ULP mismatch");
    CHECK_TRUE(count_byte_diffs(ref_sc, d_sc_tst.download(), ref_sc.size()) == 0, "P43A<1152> act_sc 0-ULP mismatch");

    // W1W3_PIPE<1152>
    d_act_tst.fill_byte(0x55); d_sc_tst.fill_byte(0x55);
    const auto ag4 = p24d::single_chunk_split(d_ag.p, d_ag.p + (M / 2) * kStride, M / 2, M, kStride);
    CHECK_CUDA(p24d::launch_prefill_moe_w1w3_pipe(
        ag4, d_rows.p, d_rw.p, d_offs.p, d_act_e.p, d_items.p, d_nwork.p, cap,
        dw1.p, dw3.p, ds1.p, do1.p, ds3.p, do3.p, d_tm1_pipe.p, d_tm3_pipe.p,
        d_act_tst.p, d_sc_tst.p, kI, sm_count, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(count_byte_diffs(ref_act, d_act_tst.download(), ref_act.size()) == 0, "W1W3_PIPE<1152> act_fp8 0-ULP mismatch");
    CHECK_TRUE(count_byte_diffs(ref_sc, d_sc_tst.download(), ref_sc.size()) == 0, "W1W3_PIPE<1152> act_sc 0-ULP mismatch");

    // P24A<1152> W2 vs p13c<1152> W2 (FUSE_SHARED=false)
    const int group = ds41::prefill_p16b::w2_accumulator_tiles(M);
    DevBuf<float> d_shared(M * kH), d_out_ref(M * kH), d_out_p24a(M * kH), d_band(static_cast<size_t>(M) * group * 256u);
    DevBuf<uint32_t> d_ticket(M * ((kH + 63) / 64));
    {
        std::vector<float> sh(M * kH);
        for (auto& v : sh) v = (static_cast<float>(static_cast<int>(rng() % 100) - 50)) * 0.02f;
        d_shared.upload(sh);
    }
    d_ctr.zero(); d_ticket.zero(); d_out_ref.fill_byte(0xFF);
    CHECK_CUDA(opt::launch_decode_w2_fused_combine_p13c(
        d_act_ref.p, d_sc_ref.p, d_offs.p, d_act_e.p, d_nact.p,
        dw2.p, ds2.p, do2.p, d_rows.p, d_slot.p, d_shared.p,
        d_out_ref.p, d_ticket.p, d_ctr.p, M, kI, kH, sm_count, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto w2_ref = d_out_ref.download();

    // Build M128 tiles for P24A<1152>
    std::vector<int32_t> t_ei, t_moff;
    for (int i = 0; i < csr.active; ++i) {
        const int cnt = csr.offs[static_cast<size_t>(i + 1)] - csr.offs[static_cast<size_t>(i)];
        for (int mo = 0; mo < cnt; mo += 128) { t_ei.push_back(i); t_moff.push_back(mo); }
    }
    DevBuf<int32_t> d_tei(t_ei.size()), d_tmo(t_moff.size()), d_ntiles(1);
    d_tei.upload(t_ei); d_tmo.upload(t_moff); d_ntiles.upload({static_cast<int32_t>(t_ei.size())});

    constexpr int kP24aSmem = 65536; // 64 KiB dynamic SMEM (+ 14.5 KiB static = 78.2 KiB <= 99 KiB)
    CHECK_CUDA(cudaFuncSetAttribute(
        ds41::runtime::rt_prefill_moe_w2_p24a_kernel<true, false, false, false, ds41::runtime::P24aRawTx, false, false, false, kI>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kP24aSmem));
    d_ctr.zero(); d_ticket.zero(); d_out_p24a.fill_byte(0xFF);
    for (int nt = 0, idx = 0; nt < kH / 256; nt += group, ++idx) {
        const int cur_grp = std::min(group, kH / 256 - nt);
        ds41::runtime::rt_prefill_moe_w2_p24a_kernel<true, false, false, false, ds41::runtime::P24aRawTx, false, false, false, kI>
            <<<sm_count, 512, kP24aSmem>>>(
                d_act_ref.p, d_sc_ref.p, d_rows.p, d_slot.p, d_offs.p, d_act_e.p,
                d_tei.p, d_tmo.p, d_ntiles.p, dw2.p, ds2.p, do2.p,
                d_shared.p, d_band.p, d_ticket.p, d_out_p24a.p, d_ctr.p + idx,
                kH, nt, cur_grp, kH, 0, false, cur_grp, nullptr, 0, M, 0, 0, 0,
                nullptr, 0, M, -1, 0, nullptr, nullptr, nullptr, nullptr, M, 0, false);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(count_bit_diffs_f32(w2_ref, d_out_p24a.download(), w2_ref.size()) == 0,
               "P24A<1152> must match p13c<1152> W2 at 0-ULP");

    // 3B. Method 2 Prefill `Tp2PhysicalSlotTmaBank` + `rt_tp2_prefill_patch_expert_tables_kernel` (50% hot, 50% cold)
    uint8_t* h_bank_pool = nullptr;
    constexpr int kColdCount = kTestE / 2;
    CHECK_CUDA(cudaHostAlloc(&h_bank_pool, kColdCount * sp::kTp2SlotStrideBytes, cudaHostAllocMapped));
    std::vector<uint8_t> h_w1(d_w1.n), h_w3(d_w3.n), h_w2(d_w2.n);
    CHECK_CUDA(cudaMemcpy(h_w1.data(), d_w1.p, d_w1.n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_w3.data(), d_w3.p, d_w3.n, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_w2.data(), d_w2.p, d_w2.n, cudaMemcpyDeviceToHost));
    std::vector<const uint8_t*> bank_bases(kColdCount);
    for (int s = 0; s < kColdCount; ++s) {
        uint8_t* slot = h_bank_pool + static_cast<size_t>(s) * sp::kTp2SlotStrideBytes;
        bank_bases[s] = slot;
        const int e = s; // experts 0..15 are cold, 16..31 are hot
        std::memcpy(slot + sp::kTp2OffW1, h_w1.data() + static_cast<size_t>(e) * sp::kTp2W1Bytes, sp::kTp2W1Bytes);
        std::memcpy(slot + sp::kTp2OffW3, h_w3.data() + static_cast<size_t>(e) * sp::kTp2W3Bytes, sp::kTp2W3Bytes);
        std::memcpy(slot + sp::kTp2OffW2, h_w2.data() + static_cast<size_t>(e) * sp::kTp2W2Bytes, sp::kTp2W2Bytes);
        std::memcpy(slot + sp::kTp2OffS1, s1_raw.data() + static_cast<size_t>(e) * sp::kTp2S1Bytes, sp::kTp2S1Bytes);
        std::memcpy(slot + sp::kTp2OffS3, s3_raw.data() + static_cast<size_t>(e) * sp::kTp2S3Bytes, sp::kTp2S3Bytes);
        std::memcpy(slot + sp::kTp2OffS2, s2_raw.data() + static_cast<size_t>(e) * sp::kTp2S2Bytes, sp::kTp2S2Bytes);
    }
    sp::Tp2PhysicalSlotTmaBank bank{};
    CHECK_TRUE(bank.init(bank_bases.data(), kColdCount, kH, kI), "Tp2PhysicalSlotTmaBank::init failed");

    std::vector<const uint8_t*> sub_hw2(kE, nullptr);
    std::vector<const uint8_t*> cold_ptrs(kE, nullptr);
    std::vector<int32_t> cold_idx(kE, -1);
    for (int e = 0; e < kTestE; ++e) {
        if (e < kColdCount) { cold_ptrs[e] = bank_bases[e]; cold_idx[e] = e; }
        else                { sub_hw2[e] = hw2[e]; }
    }
    DevBuf<const uint8_t*> d_sub_hw2(kE), d_cold_ptrs(kE);
    DevBuf<int32_t> d_cold_idx(kE);
    d_sub_hw2.upload(sub_hw2); d_cold_ptrs.upload(cold_ptrs); d_cold_idx.upload(cold_idx);

    DevBuf<const uint8_t*>  e_w1(kE), e_s1(kE), e_w3(kE), e_s3(kE), e_w2(kE), e_s2(kE);
    DevBuf<const uint32_t*> e_o1(kE), e_o3(kE), e_o2(kE);
    DevBuf<CUtensorMap> e_tm1_p24d(kE), e_tm3_p24d(kE), e_tm1_pipe(kE), e_tm3_pipe(kE);

    CHECK_CUDA(sp::launch_tp2_prefill_patch_expert_tables(
        dw1.p, ds1.p, do1.p, dw3.p, ds3.p, do3.p, d_sub_hw2.p, ds2.p, do2.p,
        d_tm1_p24d.p, d_tm3_p24d.p, d_tm1_pipe.p, d_tm3_pipe.p,
        d_cold_ptrs.p, d_cold_idx.p, &bank,
        e_w1.p, e_s1.p, e_o1.p, e_w3.p, e_s3.p, e_o3.p, e_w2.p, e_s2.p, e_o2.p,
        e_tm1_p24d.p, e_tm3_p24d.p, e_tm1_pipe.p, e_tm3_pipe.p, kI, nullptr));

    d_act_tst.fill_byte(0x55); d_sc_tst.fill_byte(0x55);
    p24d::launch_prefill_moe_w1w3_p24d(
        d_ag.p, d_ag.p + kH, d_rows.p, d_rw.p, d_offs.p, d_act_e.p, d_nact.p,
        d_items.p, d_nwork.p, cap, M,
        e_tm1_p24d.p, e_s1.p, e_o1.p, e_tm3_p24d.p, e_s3.p, e_o3.p,
        none, none, false, d_act_tst.p, d_sc_tst.p, kH, kI, nullptr,
        d_ag.p + (M / 2) * kStride, M / 2, kStride, -2, true, false, -1, false, true);
    d_ctr.zero(); d_ticket.zero(); d_out_p24a.fill_byte(0xFF);
    for (int nt = 0, idx = 0; nt < kH / 256; nt += group, ++idx) {
        const int cur_grp = std::min(group, kH / 256 - nt);
        ds41::runtime::rt_prefill_moe_w2_p24a_kernel<true, false, false, false, ds41::runtime::P24aRawTx, false, false, false, kI>
            <<<sm_count, 512, kP24aSmem>>>(
                d_act_tst.p, d_sc_tst.p, d_rows.p, d_slot.p, d_offs.p, d_act_e.p,
                d_tei.p, d_tmo.p, d_ntiles.p, e_w2.p, e_s2.p, e_o2.p,
                d_shared.p, d_band.p, d_ticket.p, d_out_p24a.p, d_ctr.p + idx,
                kH, nt, cur_grp, kH, 0, false, cur_grp, nullptr, 0, M, 0, 0, 0,
                nullptr, 0, M, -1, 0, nullptr, nullptr, nullptr, nullptr, M, 0, false);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(count_bit_diffs_f32(w2_ref, d_out_p24a.download(), w2_ref.size()) == 0,
               "Prefill Method 2 hybrid hot+cold TMA bank -> P43A+P24A<1152> must match at 0-ULP");

    bank.destroy();
    CHECK_CUDA(cudaFreeHost(h_bank_pool));
    std::printf("PASS [2/5 + 3B/5]: Prefill P43A<1152>, W1W3_PIPE<1152>, P24A<1152>, and Method 2 TMA Bank\n");
}

// ============================================================================
// Test 4: `W=2` `ds41_prefill_tma.cuh` Non-Deadlock + 0-ULP Verification
//   Exercises ALL THREE `wo_b` kernels at `W=2`:
//     - `rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<2>`
//     - `rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<2>`
//     - `rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<2>`
// ============================================================================
static void run_wob_w2_tma_tests() {
    namespace tma = ds41::prefill_tma;
    tma::init_prefill_tma_kernel_attributes();

    constexpr int N = kH;          // 5120
    constexpr int K_slice = 4096;  // 2 * 4096 = 8192 = 64 heads * 128 head_dim
    constexpr int K_tot = 2 * K_slice;
    constexpr int Kb_tot = K_tot / 32;
    std::mt19937 rng(20261225u);

    DevBuf<uint8_t> d_w(static_cast<size_t>(N) * K_tot);
    DevBuf<uint8_t> d_ws(static_cast<size_t>(N / 32) * Kb_tot);
    DevBuf<float>   d_scratch(tma::kTmaWob6MbScratchBytes / sizeof(float));
    fill_pattern_u8_kernel<<<512, 256>>>(d_w.p, d_w.n, 131u, 0x3Fu);
    {
        std::vector<uint8_t> ws(d_ws.n);
        for (auto& v : ws) v = static_cast<uint8_t>(123u + (rng() % 5u));
        d_ws.upload(ws);
    }

    for (int M : {512, 1024}) {
        DevBuf<uint8_t>       d_a(static_cast<size_t>(M) * K_tot);
        DevBuf<uint8_t>       d_as(static_cast<size_t>(M) * Kb_tot);
        DevBuf<__nv_bfloat16> d_out_ws(static_cast<size_t>(M) * N);
        DevBuf<__nv_bfloat16> d_out_zws(static_cast<size_t>(M) * N);
        DevBuf<__nv_bfloat16> d_out_reg(static_cast<size_t>(M) * N);
        DevBuf<__nv_bfloat16> d_out_api(static_cast<size_t>(M) * N);
        DevBuf<__nv_bfloat16> d_out_ref(static_cast<size_t>(M) * N);
        fill_pattern_u8_kernel<<<256, 256>>>(d_a.p, d_a.n, 149u + M, 0x3Fu);
        {
            std::vector<uint8_t> as(d_as.n);
            for (auto& v : as) v = static_cast<uint8_t>(123u + (rng() % 5u));
            d_as.upload(as);
        }

        const int a_sc_row_stride = Kb_tot;
        const size_t a_sc_rank_stride = static_cast<size_t>(K_slice >> 5);
        const dim3 grid((N + 127) / 128, (M + 127) / 128);

        // 1) Zero-workspace W=2 kernel (`rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<2>`)
        {
            CUtensorMap tmA{}, tmB{};
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmA, d_a.p, K_tot, M, K_tot, 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B), "zws tmA");
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmB, d_w.p, K_tot, N, K_tot, 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B), "zws tmB");
            constexpr size_t kSmem = sizeof(tma::SmemTmaWobZeroWS);
            tma::ensure_dyn_smem_attr(tma::rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<2>, kSmem);
            d_out_zws.fill_byte(0xFF);
            tma::rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<2><<<grid, 256, kSmem>>>(
                tmA, tmB, d_as.p, d_ws.p, d_out_zws.p, M, N, K_slice, a_sc_row_stride, a_sc_rank_stride, K_tot, N);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // 2) Warp-specialized 6 MiB scratch W=2 kernel (`rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<2>`)
        {
            CUtensorMap tmA{}, tmB{};
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmA, d_a.p, K_tot, M, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B), "ws tmA");
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmB, d_w.p, K_tot, N, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B), "ws tmB");
            constexpr size_t kSmem = sizeof(tma::SmemTmaWsWob128x128x128_S3);
            tma::ensure_dyn_smem_attr(tma::rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<2>, kSmem);
            const int n_ctas = std::min(48, ((N + 127) / 128) * ((M + 127) / 128));
            d_out_ws.fill_byte(0xFF);
            tma::rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<2><<<n_ctas, 288, kSmem>>>(
                tmA, tmB, d_as.p, d_ws.p, d_out_ws.p, d_scratch.p, M, N, K_slice, a_sc_row_stride, a_sc_rank_stride, K_tot, N);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // 3) Register-checkpoint W=2 kernel (`rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<2>`)
        {
            CUtensorMap tmA{}, tmB{};
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmA, d_a.p, K_tot, M, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B), "reg tmA");
            CHECK_TRUE(tma::encode_tma_2d_u8_cached(tmB, d_w.p, K_tot, N, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B), "reg tmB");
            constexpr size_t kSmem = sizeof(tma::SmemTmaDense<128, 128, 128, 2>);
            tma::ensure_dyn_smem_attr(tma::rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<2>, kSmem);
            d_out_reg.fill_byte(0xFF);
            tma::rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<2><<<grid, 256, kSmem>>>(
                tmA, tmB, d_as.p, d_ws.p, d_out_reg.p, M, N, K_slice, a_sc_row_stride, a_sc_rank_stride, K_tot, N);
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // 4) Public dispatcher `try_launch_wob_canon4_tma<2>`
        d_out_api.fill_byte(0xFF);
        CHECK_TRUE(tma::try_launch_wob_canon4_tma<2>(
            d_a.p, d_as.p, d_w.p, d_ws.p, d_out_api.p, M, N, K_slice,
            K_tot, K_slice, a_sc_row_stride, a_sc_rank_stride, K_tot, N,
            d_scratch.p, nullptr, /*mode_override=*/1),
            "try_launch_wob_canon4_tma<2> failed");
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto h_zws = d_out_zws.download();
        const auto h_ws  = d_out_ws.download();
        const auto h_reg = d_out_reg.download();
        const auto h_api = d_out_api.download();

        // All four W=2 TMA outputs must be 0-ULP bit-identical!
        CHECK_TRUE(count_bf16_bit_diffs(h_zws, h_ws, h_zws.size()) == 0, "W=2 ws_wob vs zerows mismatch");
        CHECK_TRUE(count_bf16_bit_diffs(h_zws, h_reg, h_zws.size()) == 0, "W=2 regckpt vs zerows mismatch");
        CHECK_TRUE(count_bf16_bit_diffs(h_zws, h_api, h_zws.size()) == 0, "W=2 try_launch_wob_canon4_tma vs zerows mismatch");

        // Spot-check against scalar FP8xFP8 reference (first 64 rows x 5120 cols) to prove non-zero exact math
        dim3 blk(16, 16), grd((N + 15) / 16, (64 + 15) / 16);
        ref_mxfp8_gemm_2slice_kernel<<<grd, blk>>>(d_a.p, d_as.p, d_w.p, d_ws.p, d_out_ref.p, 64, N, K_slice);
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto h_ref = d_out_ref.download(64u * N);
        float max_abs = 0.0f;
        float max_rel = 0.0f;
        int max_ulp = 0;
        size_t worst_i = 0;
        for (size_t i = 0; i < 64u * N; ++i) {
            const float v_reg = bf16_to_f32_host(h_reg[i]);
            const float v_ref = bf16_to_f32_host(h_ref[i]);
            const float diff = std::fabs(v_reg - v_ref);
            const float rel = diff / std::max(1.0f, std::fabs(v_ref));
            uint16_t b_reg = 0, b_ref = 0;
            std::memcpy(&b_reg, &h_reg[i], 2);
            std::memcpy(&b_ref, &h_ref[i], 2);
            const int ulp = std::abs(static_cast<int>(b_reg) - static_cast<int>(b_ref));
            if (diff > max_abs) { max_abs = diff; worst_i = i; }
            if (rel > max_rel) max_rel = rel;
            if (ulp > max_ulp) max_ulp = ulp;
        }
        std::printf("  W=2 TMA wo_b M=%d vs scalar ref: max_abs=%.4f max_rel=%.6f max_bf16_ulp=%d (sample reg=%.4f ref=%.4f)\n",
                    M, max_abs, max_rel, max_ulp, bf16_to_f32_host(h_reg[worst_i]), bf16_to_f32_host(h_ref[worst_i]));
        CHECK_TRUE(max_ulp <= 1 && max_rel < 1e-2f, "W=2 TMA wo_b output deviates from scalar MXFP8 reference");
    }
    std::printf("PASS [4/5]: ds41_prefill_tma.cuh W=2 (ws_wob_6mb, zerows, regckpt) zero deadlock + 0-ULP parity\n");
}

// ============================================================================
// Test 5: Width-1152 DSpark W2 Fused Combine & Compact PDL
// ============================================================================
static void run_dspark_1152_tests(int sm_count) {
    namespace ds = ds41::dspark_body_opt;
    namespace sp = ds41::tp2_split_moe;

    constexpr int kDsE = 32;
    constexpr int kDsTopK = 3;
    constexpr int kMaxM = 16;
    std::mt19937 rng(20261226u);

    DevBuf<uint8_t> d_w2(kDsE * sp::kTp2W2Bytes);
    fill_pattern_u8_kernel<<<256, 256>>>(d_w2.p, d_w2.n, 173u, 0xFFu);

    std::vector<uint8_t> s2_raw, s2_hyb;
    std::vector<uint32_t> o2_hyb;
    std::vector<size_t> b2_hyb;
    build_mixed_scales(kDsE, kH, kKbI, rng, s2_raw, s2_hyb, o2_hyb, b2_hyb);
    DevBuf<uint8_t> d_s2_raw(s2_raw.size()), d_s2_hyb(s2_hyb.size());
    DevBuf<uint32_t> d_o2_hyb(o2_hyb.size());
    d_s2_raw.upload(s2_raw); d_s2_hyb.upload(s2_hyb); d_o2_hyb.upload(o2_hyb);

    std::vector<const uint8_t*> hw2(kDsE), hs2_raw(kDsE), hs2_hyb(kDsE);
    std::vector<const uint32_t*> ho2_hyb(kDsE);
    for (int e = 0; e < kDsE; ++e) {
        hw2[e] = d_w2.p + static_cast<size_t>(e) * sp::kTp2W2Bytes;
        hs2_raw[e] = d_s2_raw.p + static_cast<size_t>(e) * sp::kTp2S2Bytes;
        hs2_hyb[e] = d_s2_hyb.p + b2_hyb[e];
        ho2_hyb[e] = d_o2_hyb.p + static_cast<size_t>(e) * kH;
    }
    DevBuf<const uint8_t*> dw2(kDsE), ds2r(kDsE), ds2h(kDsE);
    DevBuf<const uint32_t*> do2h(kDsE);
    dw2.upload(hw2); ds2r.upload(hs2_raw); ds2h.upload(hs2_hyb); do2h.upload(ho2_hyb);

    DevBuf<uint8_t> d_act(kMaxM * kDsTopK * kI), d_sc(kMaxM * kDsTopK * kKbI);
    DevBuf<uint8_t> d_sh_act(kMaxM * kI), d_sh_sc(kMaxM * kKbI);
    DevBuf<uint8_t> d_sh_w2(kH * kI), d_sh_w2_sc((kH / 32) * kKbI);
    fill_pattern_u8_kernel<<<256, 256>>>(d_act.p, d_act.n, 181u, 0x3Fu);
    fill_pattern_u8_kernel<<<256, 256>>>(d_sh_act.p, d_sh_act.n, 191u, 0x3Fu);
    fill_pattern_u8_kernel<<<512, 256>>>(d_sh_w2.p, d_sh_w2.n, 199u, 0x3Fu);
    {
        std::vector<uint8_t> sc(d_sc.n), shsc(d_sh_sc.n), shwsc(d_sh_w2_sc.n);
        for (auto& v : sc) v = static_cast<uint8_t>(122u + (rng() % 5u));
        for (auto& v : shsc) v = static_cast<uint8_t>(122u + (rng() % 5u));
        for (auto& v : shwsc) v = static_cast<uint8_t>(122u + (rng() % 5u));
        d_sc.upload(sc); d_sh_sc.upload(shsc); d_sh_w2_sc.upload(shwsc);
    }

    DevBuf<float> d_sh_out(kMaxM * kH), d_out_ref(kMaxM * kH), d_out_hyb(kMaxM * kH), d_out_cmp(kMaxM * kH);
    DevBuf<uint32_t> d_ticket(kMaxM * ((kH + 63) / 64)), d_ctr(4);

    for (int M : {1, 6, 8, 12, 16}) {
        const HostCsr csr = make_canonical_csr(M, kDsE, kDsTopK, rng);
        DevBuf<int32_t> d_act_e(csr.active_exp.size()), d_offs(csr.offs.size()), d_rows(csr.rows.size()), d_nact(1);
        DevBuf<uint8_t> d_slot(csr.slot.size());
        d_act_e.upload(csr.active_exp); d_offs.upload(csr.offs); d_rows.upload(csr.rows);
        d_slot.upload(csr.slot); d_nact.upload({csr.active});

        // Compute exact shared W2 output via existing `launch_dspark_shared_w2`
        CHECK_CUDA(ds::launch_dspark_shared_w2(
            d_sh_act.p, d_sh_sc.p, d_sh_w2.p, d_sh_w2_sc.p, d_sh_out.p, M, kH, kI, nullptr));

        // 5A. DSpark fused combine (raw vs hybrid 36-block scales)
        d_ctr.zero(); d_ticket.zero(); d_out_ref.fill_byte(0xFF);
        CHECK_CUDA(ds::launch_dspark_moe_w2_fused_combine(
            d_act.p, d_sc.p, d_offs.p, d_act_e.p, d_nact.p,
            dw2.p, ds2r.p, nullptr, d_rows.p, d_slot.p, d_sh_out.p,
            d_out_ref.p, d_ticket.p, d_ctr.p, M, kDsE, kDsTopK, kI, kH, sm_count, nullptr));
        d_ctr.zero(); d_ticket.zero(); d_out_hyb.fill_byte(0xFF);
        CHECK_CUDA(ds::launch_dspark_moe_w2_fused_combine(
            d_act.p, d_sc.p, d_offs.p, d_act_e.p, d_nact.p,
            dw2.p, ds2h.p, do2h.p, d_rows.p, d_slot.p, d_sh_out.p,
            d_out_hyb.p, d_ticket.p, d_ctr.p, M, kDsE, kDsTopK, kI, kH, sm_count, nullptr));

        // 5B. DSpark M3 compact PDL kernel at width 1152
        d_out_cmp.fill_byte(0xFF);
        const int grid_w2 = ds41::dspark_moe_m3::compact_w2_grid_ctas(kH);
        if (M <= 8) {
            ds::dspark_moe_w2_compact_pdl_kernel<false, false, 8, kI><<<grid_w2, 128>>>(
                d_act.p, d_sc.p, d_offs.p, d_act_e.p, d_nact.p,
                dw2.p, ds2h.p, do2h.p, d_rows.p, d_slot.p,
                d_sh_act.p, d_sh_sc.p, d_sh_w2.p, d_sh_w2_sc.p, d_out_cmp.p, M, kH);
        } else {
            ds::dspark_moe_w2_compact_pdl_kernel<false, false, 16, kI><<<grid_w2, 128>>>(
                d_act.p, d_sc.p, d_offs.p, d_act_e.p, d_nact.p,
                dw2.p, ds2h.p, do2h.p, d_rows.p, d_slot.p,
                d_sh_act.p, d_sh_sc.p, d_sh_w2.p, d_sh_w2_sc.p, d_out_cmp.p, M, kH);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto h_ref = d_out_ref.download(static_cast<size_t>(M) * kH);
        CHECK_TRUE(count_bit_diffs_f32(h_ref, d_out_hyb.download(static_cast<size_t>(M) * kH),
                                       static_cast<size_t>(M) * kH) == 0,
                   "DSpark<1152> fused combine hybrid scales must match raw at 0-ULP");
        CHECK_TRUE(count_bit_diffs_f32(h_ref, d_out_cmp.download(static_cast<size_t>(M) * kH),
                                       static_cast<size_t>(M) * kH) == 0,
                   "DSpark<1152> compact PDL must match fused combine at 0-ULP");
    }
    std::printf("PASS [5/5]: DSpark<1152> W2 fused combine & compact PDL (M=1..16, 0-ULP)\n");
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 12) {
        std::fprintf(stderr, "SKIP/FAIL: requires Blackwell sm_12x (found sm_%d%d)\n", prop.major, prop.minor);
        return 2;
    }
    std::printf("Running TP=2 width-1152 + W=2 CUDA kernel oracle on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    run_decode_and_split_dispatch_tests(prop.multiProcessorCount);
    run_compact_slot_tests<ds41::moe_w2::kTp2InterPerRank>(prop.multiProcessorCount);
    run_compact_slot_tests<ds41::moe_w2::kTp1InterPerRank>(prop.multiProcessorCount);
    run_cold_shield_tests();
    run_fault_boundary_tests();
    run_prefill_1152_tests(prop.multiProcessorCount);
    run_wob_w2_tma_tests();
    run_dspark_1152_tests(prop.multiProcessorCount);

    std::printf("ALL TP=2 GPU ORACLE CHECKS PASSED (0 differing bits across all kernels!)\n");
    return 0;
}
