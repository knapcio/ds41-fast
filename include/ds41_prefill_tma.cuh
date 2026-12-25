#pragma once
// ============================================================================
// include/ds41_prefill_tma.cuh — Pass 16I Blackwell sm_121a (GB10)
//   Hardware TMA (`cp.async.bulk.tensor.2d` + `mbarrier`) Prefill Dense
//   MXFP8 GEMM Kernels (0-ULP Bit-Exact, Zero Register Spills, Zero -lcuda!)
//
// Self-contained header in `namespace ds41::prefill_tma` (zero circular
// dependency with `ds41_prefill_attn_opt.cuh` or `ds41_prefill_wob_canon4.cuh`,
// and host-compilable by `clang++` for policy unit tests).
//
// GB10 sm_121a Silicon-Verified Winners (Cold-L2, 64 MiB flush, 0 BIT DIFFS):
//   1. `wq_b + RoPE` (N >= 8192, K % 64 == 0, M >= 512):
//        256T 1-Sync TMA `128x128x64` 3-Stage 2-CTA/SM (`N_MAJOR + W_evict_first`)
//        -> 140.4-143.6 TF (vs 121-126 TF baseline: -3.2..-9.5 ms/20L, 1.11-1.19x)
//   2. `wo_a + MXFP8 quant` (N_grp >= 256, N_grp % 256 == 0, K_grp % 128 == 0, M >= 512):
//        256T 1-Sync TMA `128x256x128` 2-Stage 1-CTA/SM (`SWIZZLE_128B`, 0.25 ldmat/MMA)
//        -> 140.2-146.7 TF (vs 109-131 TF baseline: -3.3..-6.2 ms/20L, 1.08-1.29x)
//   3. `wo_b canon4` (Contig [M_sp, 4*K_slice], M >= 512):
//        - With >= 6 MiB L2 scratch (`K_slice % 128 == 0`):
//          288T Warp-Specialized Persistent TMA `128x128x128` 3-Stage (1 prod + 8 cons,
//          0 `__syncthreads()` in K-loop, 6.0 MiB L2 scratch, continuous 4-slice stream)
//          -> 109-120.5 TF (vs 92-96 TF baseline: -3.0..-17.7 ms/20L, 1.14-1.31x)
//        - Zero-workspace fallback (`d_l2_scratch == nullptr`, `K_slice % 64 == 0`):
//          256T 1-Sync TMA `128x128x64` 2-Stage + 64 KiB `smS01` (0 B global scratch)
//          -> 105-109 TF (vs 95 TF baseline: -3.3..-8.7 ms/20L, 1.10-1.14x)
//   4. `shared_w1w3 + SwiGLU + quant` (N >= 1024, N % 128 == 0, K % 128 == 0, M >= 2048):
//        256T 1-Sync TMA `128x128x128` 2-Stage 1-CTA/SM (`SWIZZLE_128B`, 2x less A!)
//        -> 134.2-140.0 TF (vs 128.7-130.2 TF baseline: -1.7..-8.6 ms/20L, 1.03-1.09x)
//        (N=576 stays on baseline `p13d 128x64x64` 3S 2CTA where p13d is faster!)
//   5. `shared_w2` / Dense FP32-out (K >= 1024, K % 64 == 0, M >= 1024):
//        256T 1-Sync TMA `128x128x64` 3-Stage 2-CTA/SM
//        -> 125.4-136.7 TF (vs 106.8-119 TF baseline: -2.8..-7.9 ms/20L, 1.10-1.18x)
//        (K=576 is DRAM-bandwidth bound at ~52 TF; stays conservative unless forced!)
//   6. `wq_a + wkv` fused dual-output (N_qa % 128 == 0, N_kv % 128 == 0, K % 64 == 0, M >= 512):
//        - M >= 2048 (and N_qa,N_kv % 256 == 0, K % 128 == 0): 256T 1-Sync TMA `128x256x128` 2S-1CTA M-Major
//          -> 114.9 TF (M=2048), 138.4 TF (M=4096, -0.051 ms/L), 147.0 TF (M=16384, -0.129 ms/L), 0 BIT DIFFS
//        - 512 <= M < 2048: 256T 1-Sync TMA `128x128x64` 3S-2CTA M-Major
//          -> 93.5 TF (M=1024, -0.017 ms/L), 0 BIT DIFFS
//
// Runtime Control:
//   DS41_PREFILL_TMA=0  -> disable all Pass 16I TMA kernels (baseline fallback)
//   DS41_PREFILL_TMA=1  -> default / auto (enable ONLY silicon-verified faster shapes)
//   DS41_PREFILL_TMA=2  -> force TMA on eligible shapes including marginal K=576
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace ds41::prefill_tma {

static constexpr size_t kTmaWob6MbScratchBytes = 48ull * 2ull * 128ull * 128ull * sizeof(float); // 6.0 MiB

// ============================================================================
// 1. Pure Host Dispatch Policy & Descriptor Key (100% host-testable!)
// ============================================================================
enum class TmaShapeKind : int {
    WqBRope    = 0,
    WoAQuant   = 1,
    WoBCanon4  = 2,
    SharedW1W3 = 3,
    DenseFp32  = 4,
    WqAWkv     = 5,
};

inline int parse_prefill_tma_env(const char* env_val) noexcept {
    if (!env_val || env_val[0] == '\0') return 1; // default = 1 (auto silicon-verified shapes)
    return std::atoi(env_val);
}

inline int env_prefill_tma_mode() noexcept {
    static const int s_mode = parse_prefill_tma_env(std::getenv("DS41_PREFILL_TMA"));
    return s_mode;
}

// Pass 24C: Zero-scratch 256T 1-Sync TMA 128x128x128 2-Stage Register-Checkpoint wo_b_c4
// (holds s01 + p2 + active slice in 192 FP32 regs -> 0 B L2 scratch, 0 spills, 123.5 TF, -9.28 ms/20L!).
inline bool parse_prefill_wob_regckpt_env(const char* env_val, bool default_on = true) noexcept {
    if (!env_val || env_val[0] == '\0') return default_on;
    return !(env_val[0] == '0' || env_val[0] == 'f' || env_val[0] == 'F' ||
             env_val[0] == 'n' || env_val[0] == 'N');
}

inline bool env_prefill_wob_regckpt() noexcept {
    static const bool s_on = parse_prefill_wob_regckpt_env(std::getenv("DS41_PREFILL_WOB_REGCKPT"), true);
    return s_on;
}

inline constexpr bool ptr_and_stride_tma_aligned(uintptr_t ptr_a, int stride_a, uintptr_t ptr_b, int stride_b) noexcept {
    return (ptr_a != 0u) && (ptr_b != 0u) &&
           ((ptr_a & 15u) == 0u) && ((ptr_b & 15u) == 0u) &&
           (stride_a > 0) && (stride_b > 0) &&
           ((stride_a & 15) == 0) && ((stride_b & 15) == 0);
}

// Pure silicon-verified dispatch gate for each dense prefill GEMM shape.
inline constexpr bool should_use_tma_for_shape(
    TmaShapeKind kind, int mode, int M, int N, int K,
    bool extra_ok = true
) noexcept {
    if (mode <= 0 || !extra_ok) return false;
    switch (kind) {
        case TmaShapeKind::WqBRope:
            // Verified +8..19% (140-143.6 TF) on N >= 8192 (CQSP-64 N=32768 & TP4 N=8192)
            return (M >= 512) && (N >= 8192) && ((N & 127) == 0) && (K >= 64) && ((K & 63) == 0);
        case TmaShapeKind::WoAQuant:
            // Verified +8..29% (140-146.7 TF) on grouped wo_a (N_per_grp=1024, K=4096)
            return (M >= 512) && (N >= 256) && ((N & 255) == 0) && (K >= 128) && ((K & 127) == 0);
        case TmaShapeKind::WoBCanon4:
            // Verified +14..31% (109-120.5 TF) across M_sp=512..4096 (K = K_slice = 2048)
            return (M >= 512) && (N >= 128) && ((N & 127) == 0) && (K >= 64) && ((K & 63) == 0);
        case TmaShapeKind::SharedW1W3:
            // Verified +3..9% (134-140 TF) for N >= 1024 (N=2048/2304); N=576 stays on faster p13d!
            return (M >= 2048) && (N >= 1024) && ((N & 127) == 0) && (K >= 128) && ((K & 127) == 0);
        case TmaShapeKind::DenseFp32:
            // Verified +10..18% (125-136.7 TF) for K >= 1024 (shared_w2 K=2048/2304).
            // K=576 is DRAM-bound (~52 TF tie), so only enabled when mode >= 2.
            if (mode >= 2) {
                return (M >= 512) && (N >= 128) && ((N & 127) == 0) && (K >= 64) && ((K & 63) == 0);
            }
            return (M >= 1024) && (N >= 128) && ((N & 127) == 0) && (K >= 1024) && ((K & 63) == 0);
        case TmaShapeKind::WqAWkv:
            // Pass 18D GB10 silicon-verified winner across M=1024..16384 (N_qa=1280, N_kv=512, K=5120):
            //   M=1024: 93.5 vs 86.3 TF (-0.017 ms/L); M=2048: 114.9 vs 111.7 TF;
            //   M=4096: 138.4 vs 126.6 TF (-0.051 ms/L); M=16384: 147.0 vs 138.3 TF (-0.129 ms/L), 0 bit diffs!
            return (M >= 512) && (N >= 256) && ((N & 127) == 0) && (K >= 64) && ((K & 63) == 0);
    }
    return false;
}

inline constexpr bool should_use_wob_regckpt_2s(
    bool enabled, int mode, int M, int N, int K_slice, bool is_contig
) noexcept {
    return enabled && is_contig &&
           should_use_tma_for_shape(TmaShapeKind::WoBCanon4, mode, M, N, K_slice, true) &&
           (K_slice >= 128) && ((K_slice & 127) == 0);
}

struct TmaDescKey {
    uintptr_t ptr;
    uint64_t  dim0;
    uint64_t  dim1;
    uint64_t  stride0;
    uint32_t  box0;
    uint32_t  box1;
    uint32_t  swz;
    uint32_t  l2_promo;

    bool operator==(const TmaDescKey& o) const noexcept {
        return ptr == o.ptr && dim0 == o.dim0 && dim1 == o.dim1 &&
               stride0 == o.stride0 && box0 == o.box0 && box1 == o.box1 &&
               swz == o.swz && l2_promo == o.l2_promo;
    }
};

inline size_t tma_key_hash(const TmaDescKey& k) noexcept {
    uint64_t h = static_cast<uint64_t>(k.ptr) ^ (k.dim0 * 0x9E3779B97F4A7C15ull);
    h ^= (k.dim1 * 0xBF58476D1CE4E5B9ull) + (k.stride0 * 0x94D049BB133111EBull);
    h ^= (static_cast<uint64_t>(k.box0) << 32) | k.box1;
    h ^= (static_cast<uint64_t>(k.swz) << 8) | k.l2_promo;
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDull;
    h ^= (h >> 33);
    return static_cast<size_t>(h);
}

#if defined(__CUDACC__)

} // namespace ds41::prefill_tma

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace ds41::prefill_tma {

// ============================================================================
// 2. Zero-Link-Dep `cuTensorMapEncodeTiled` Loader & Pure-Value Cache
// ============================================================================
inline PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() noexcept {
    static PFN_cuTensorMapEncodeTiled_v12000 s_fn = []() noexcept -> PFN_cuTensorMapEncodeTiled_v12000 {
        void* sym = nullptr;
        cudaDriverEntryPointQueryResult res{};
        cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &res);
        if (err == cudaSuccess && sym != nullptr) {
            return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
        }
        return nullptr;
    }();
    return s_fn;
}

inline bool encode_tma_2d_u8_cached(
    CUtensorMap& out_map,
    const void* global_ptr,
    uint64_t dim0_cols,
    uint64_t dim1_rows,
    uint64_t stride0_bytes,
    uint32_t box0_cols,
    uint32_t box1_rows,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B
) noexcept {
    if (!global_ptr || dim0_cols == 0 || dim1_rows == 0) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(global_ptr);
    if ((addr & 15u) != 0u || (stride0_bytes & 15u) != 0u) return false;

    const TmaDescKey key{
        addr, dim0_cols, dim1_rows, stride0_bytes,
        box0_cols, box1_rows,
        static_cast<uint32_t>(swizzle),
        static_cast<uint32_t>(l2_promo)
    };

    constexpr size_t kSlots = 512;
    struct Slot {
        bool valid = false;
        TmaDescKey key{};
        CUtensorMap map{};
    };
    static std::mutex s_mu;
    static std::array<Slot, kSlots> s_cache{};

    const size_t idx = tma_key_hash(key) & (kSlots - 1);
    {
        std::lock_guard<std::mutex> lk(s_mu);
        if (s_cache[idx].valid && s_cache[idx].key == key) {
            out_map = s_cache[idx].map;
            return true;
        }
    }

    auto fn = get_tma_encode_fn();
    if (!fn) return false;

    CUtensorMap tmap{};
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(dim0_cols), static_cast<cuuint64_t>(dim1_rows)};
    cuuint64_t gstr[1] = {static_cast<cuuint64_t>(stride0_bytes)};
    cuuint32_t bdim[2] = {static_cast<cuuint32_t>(box0_cols), static_cast<cuuint32_t>(box1_rows)};
    cuuint32_t estr[2] = {1u, 1u};
    CUresult cr = fn(
        &tmap,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2u,
        const_cast<void*>(global_ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        l2_promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (cr != CUDA_SUCCESS) return false;

    {
        std::lock_guard<std::mutex> lk(s_mu);
        s_cache[idx].valid = true;
        s_cache[idx].key = key;
        s_cache[idx].map = tmap;
    }
    out_map = tmap;
    return true;
}

template <typename KernelFn>
inline void ensure_dyn_smem_attr(KernelFn fn, size_t bytes) noexcept {
    static std::mutex s_mu;
    static const void* s_ptrs[64] = {};
    static std::atomic<size_t> s_count{0};
    const void* key = reinterpret_cast<const void*>(fn);
    const size_t n = s_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        if (s_ptrs[i] == key) return;
    }
    std::lock_guard<std::mutex> lk(s_mu);
    const size_t n2 = s_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n2; ++i) {
        if (s_ptrs[i] == key) return;
    }
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (n2 < 64) {
        s_ptrs[n2] = key;
        s_count.store(n2 + 1, std::memory_order_release);
    }
}

// ============================================================================
// 3. Self-Contained Blackwell sm_121a Device Primitives
// ============================================================================
__device__ __forceinline__ float tma_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t tma_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t tma_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }
__device__ __forceinline__ uint64_t tma_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t tma_evict_last_pol() { return ds41::prim::evict_last_pol(); }

// Local variant: keeps "memory" clobber for TMA epilogue ordering parity.
__device__ __forceinline__ void tma_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol; *ptr = v;
#endif
}

__device__ __forceinline__ void tma_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) { ds41::prim::st_f4_cg_pol(ptr, v, pol); }
__device__ __forceinline__ void tma_st_f2_el(float2* ptr, float2 v, uint64_t pol) { ds41::prim::st_f2_wb_pol(ptr, v, pol); }

// Local variant: keeps "memory" clobber for TMA L2::evict_last float2 load ordering parity.
__device__ __forceinline__ float2 tma_ld_f2_el(const float2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float2 v;
    asm volatile("ld.global.ca.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
                 : "=f"(v.x), "=f"(v.y) : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol; return *ptr;
#endif
}

__device__ __forceinline__ uint32_t tma_load_u32_scale(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)))
         | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) << 16);
}

__device__ __forceinline__ void tma_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

template <int BYTE_ID>
__device__ __forceinline__ void tma_mma_m16n8k32_e4m3_e4m3_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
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
          "r"(sfa_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0),
          "r"(sfb_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

__device__ __forceinline__ void tma_mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
#else
    (void)mbar; (void)count;
#endif
}

__device__ __forceinline__ void tma_mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
#else
    (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void tma_fence_proxy_async_shared() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tma_mbar_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                 :: "r"(addr) : "memory");
#else
    (void)mbar;
#endif
}

__device__ __forceinline__ void tma_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
#else
    (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void tma_mbar_wait(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "TMA_MBAR_WAIT_LOOP_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra TMA_MBAR_WAIT_LOOP_%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory");
#else
    (void)mbar; (void)parity;
#endif
}

__device__ __forceinline__ void tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar, uint64_t cache_hint
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t maddr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(saddr), "l"(tmap), "r"(c0), "r"(c1), "r"(maddr), "l"(cache_hint) : "memory");
#else
    (void)smem_dst; (void)tmap; (void)c0; (void)c1; (void)mbar; (void)cache_hint;
#endif
}

template <int BAR_ID, int NUM_THREADS>
__device__ __forceinline__ void tma_named_bar_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(NUM_THREADS) : "memory");
#endif
}

template <int K_STEP>
__device__ __forceinline__ int tma_swz_c(int r, int c) {
    if constexpr (K_STEP == 128) return c ^ (r & 7);
    else                         return c ^ ((r >> 1) & 3);
}

// ============================================================================
// 4. Unified Zero-Spill 256T 1-Sync TMA Dense MXFP8 GEMM
//    Used for:
//      - `wq_b + RoPE`     : (128, 128,  64, 3, 2CTA, BF16, ROPE, N_MAJOR, W_ef)
//      - `wo_a + quant`    : (128, 256, 128, 2, 1CTA, BF16, QUANT)
//      - `shared_w2` / FP32: (128, 128,  64, 3, 2CTA, FP32)
// ============================================================================
template <int M_TILE, int N_TILE, int K_STEP, int STAGES>
struct alignas(128) SmemTmaDense {
    static constexpr int K_U4   = K_STEP / 16;
    static constexpr int N_BLKS = N_TILE / 32;
    using ScaleT = std::conditional_t<(K_STEP == 128), uint32_t, uint16_t>;
    static constexpr int EPI_F32_ROWS = 64;

    struct PipelineBuf {
        uint4 smA[STAGES][M_TILE][K_U4];
        uint4 smB[STAGES][N_TILE][K_U4];
    };
    union SharedBuf {
        PipelineBuf   p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
        float         smC_f32[EPI_F32_ROWS][N_TILE];
    };
    alignas(128) SharedBuf u;
    alignas(16)  ScaleT    smSFA[STAGES][M_TILE];
    alignas(16)  ScaleT    smSFB[STAGES][N_BLKS];
    alignas(8)   uint64_t  mbar[STAGES];
};

template <int M_TILE, int N_TILE, int K_STEP, int STAGES, int N_SUB, int KB_IN>
__device__ __forceinline__ void tma_compute_kb_dense(
    const SmemTmaDense<M_TILE, N_TILE, K_STEP, STAGES>& sm,
    int st, int wm, int wn, int a_lane_r, int a_lane_c, int b_lane_r, int b_lane_c,
    const uint32_t (&sfa_pk)[4], uint32_t sfb0, uint32_t sfb1,
    float (&d0)[4][N_SUB], float (&d1)[4][N_SUB], float (&d2)[4][N_SUB], float (&d3)[4][N_SUB]
) {
    if constexpr (N_SUB == 8) {
        uint32_t a0[4], a1[4], a2[4], a3[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int ar = wm + mi * 16 + a_lane_r, ac = KB_IN * 2 + a_lane_c;
            tma_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.u.p.smA[st][ar][tma_swz_c<K_STEP>(ar, ac)]);
        }
        uint32_t b0, b1, b2, b3;
        {
            const int br = wn + b_lane_r, bc = KB_IN * 2 + b_lane_c;
            tma_ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.smB[st][br][tma_swz_c<K_STEP>(br, bc)]);
        }
        #pragma unroll
        for (int nb2 = 0; nb2 < 4; ++nb2) {
            uint32_t nb0, nb1, nb2_r, nb3;
            if (nb2 + 1 < 4) {
                const int br = wn + (nb2 + 1) * 16 + b_lane_r, bc = KB_IN * 2 + b_lane_c;
                tma_ldmatrix_x4(nb0, nb1, nb2_r, nb3, &sm.u.p.smB[st][br][tma_swz_c<K_STEP>(br, bc)]);
            }
            const uint32_t sfb_pk = (nb2 < 2) ? sfb0 : sfb1;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][nb2 * 2 + 0], d1[mi][nb2 * 2 + 0], d2[mi][nb2 * 2 + 0], d3[mi][nb2 * 2 + 0],
                                                      a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_pk[mi], sfb_pk);
                tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][nb2 * 2 + 1], d1[mi][nb2 * 2 + 1], d2[mi][nb2 * 2 + 1], d3[mi][nb2 * 2 + 1],
                                                      a0[mi], a1[mi], a2[mi], a3[mi], b2, b3, sfa_pk[mi], sfb_pk);
            }
            if (nb2 + 1 < 4) { b0 = nb0; b1 = nb1; b2 = nb2_r; b3 = nb3; }
        }
    } else {
        uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
        {
            const int br = wn + b_lane_r, bc = KB_IN * 2 + b_lane_c;
            tma_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.smB[st][br][tma_swz_c<K_STEP>(br, bc)]);
        }
        {
            const int br = wn + 16 + b_lane_r, bc = KB_IN * 2 + b_lane_c;
            tma_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.smB[st][br][tma_swz_c<K_STEP>(br, bc)]);
        }
        uint32_t a0, a1, a2, a3;
        {
            const int ar = wm + a_lane_r, ac = KB_IN * 2 + a_lane_c;
            tma_ldmatrix_x4(a0, a1, a2, a3, &sm.u.p.smA[st][ar][tma_swz_c<K_STEP>(ar, ac)]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t na0, na1, na2, na3;
            if (mi + 1 < 4) {
                const int nar = wm + (mi + 1) * 16 + a_lane_r, nac = KB_IN * 2 + a_lane_c;
                tma_ldmatrix_x4(na0, na1, na2, na3, &sm.u.p.smA[st][nar][tma_swz_c<K_STEP>(nar, nac)]);
            }
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb0);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb0);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb0);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb0);
            if (mi + 1 < 4) { a0 = na0; a1 = na1; a2 = na2; a3 = na3; }
        }
    }
}

template <int M_TILE, int N_TILE, int K_STEP, int STAGES, int MIN_CTAS_PER_SM,
          bool OUT_BF16, bool FUSE_QUANT, bool FUSE_ROPE_TAIL64, bool N_MAJOR, bool W_EVICT_FIRST>
__global__ __launch_bounds__(256, MIN_CTAS_PER_SM) void rt_tma_256t_dense_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out = nullptr,
    bool c_evict_last = false,
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32 = nullptr
) {
    using SmemT = SmemTmaDense<M_TILE, N_TILE, K_STEP, STAGES>;
    static_assert(sizeof(SmemT) <= (MIN_CTAS_PER_SM >= 2 ? 50176u : 101376u), "SMEM overflow");
    static_assert(M_TILE == 128, "rt_tma_256t_dense_kernel requires M_TILE == 128");
    static_assert(!FUSE_ROPE_TAIL64 || (OUT_BF16 && N_TILE == 128),
                  "FUSE_ROPE_TAIL64 requires OUT_BF16 && N_TILE == 128");

    constexpr int WM_SIZE = 64;
    constexpr int WN_SIZE = N_TILE / 4; // 32 (128x128) or 64 (128x256)
    constexpr int M_SUB   = 4;
    constexpr int N_SUB   = WN_SIZE / 8; // 4 or 8
    constexpr int N_BLKS  = N_TILE / 32;
    constexpr int K_BLKS_STEP = K_STEP / 32;
    constexpr uint32_t kTxBytes = static_cast<uint32_t>(M_TILE * K_STEP + N_TILE * K_STEP);

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemT*>(dyn_smem);

    const int grp_id = static_cast<int>(blockIdx.z);
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);

    int m_cta, n_cta;
    if constexpr (N_MAJOR) {
        constexpr int GROUP_N = (N_TILE == 256) ? 2 : 4;
        const int group_size = GROUP_N * grid_m;
        const int grp = lin / group_size;
        const int first_n = grp * GROUP_N;
        const int cur_gn = min(GROUP_N, grid_n - first_n);
        const int rem = lin - grp * group_size;
        n_cta = (first_n + (rem % cur_gn)) * N_TILE;
        m_cta = (rem / cur_gn) * M_TILE;
    } else {
        constexpr int GROUP_M = 8;
        const int group_size = GROUP_M * grid_n;
        const int grp = lin / group_size;
        const int first_m = grp * GROUP_M;
        const int cur_gm = min(GROUP_M, grid_m - first_m);
        const int rem = lin - grp * group_size;
        m_cta = (first_m + (rem % cur_gm)) * M_TILE;
        n_cta = (rem / cur_gm) * N_TILE;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * WM_SIZE;
    const int wn = nw * WN_SIZE;

    const int k_steps = (K + K_STEP - 1) / K_STEP;
    const int k_blocks_total = K >> 5;
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off = w_col_off >> 5;
    const int g_a_col_off = grp_id * a_group_off;
    const int g_a_kb_off = g_a_col_off >> 5;
    const int g_c_col_off = grp_id * c_group_off;
    const int g_w_row_off = w_row_off + grp_id * w_group_row_stride;

    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();
    const uint64_t a_pol = el;
    const uint64_t b_pol = W_EVICT_FIRST ? ef : el;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) tma_mbar_init(&sm.mbar[s], 1u);
    }
    __syncthreads();

    float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * K_BLKS_STEP;
        const int k_off = ks_step * K_STEP;
        if (tid == 0) {
            tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            tma_load_2d_hint(&sm.u.p.smA[st][0][0], &tmapA, g_a_col_off + k_off, m_cta, &sm.mbar[st], a_pol);
            tma_load_2d_hint(&sm.u.p.smB[st][0][0], &tmapB, w_col_off + k_off, g_w_row_off + n_cta, &sm.mbar[st], b_pol);
        }
        if constexpr (K_STEP == 128) {
            const bool full_k4 = (kb0 + 4 <= k_blocks_total);
            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                uint32_t v = 0x7F7F7F7Fu;
                if (gm < M) {
                    const uint8_t* p = A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0;
                    v = full_k4 ? tma_load_u32_scale(p) : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u);
                }
                sm.smSFA[st][tid] = v;
            }
            if (tid < N_BLKS) {
                const int gn = n_cta + tid * 32;
                uint32_t v = 0x7F7F7F7Fu;
                if (gn < N) {
                    const uint8_t* p = W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0;
                    v = full_k4 ? tma_load_u32_scale(p) : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u);
                }
                sm.smSFB[st][tid] = v;
            }
        } else {
            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                sm.smSFA[st][tid] = (gm < M)
                    ? __ldg(reinterpret_cast<const uint16_t*>(A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
            if (tid < N_BLKS) {
                const int gn = n_cta + tid * 32;
                sm.smSFB[st][tid] = (gn < N)
                    ? __ldg(reinterpret_cast<const uint16_t*>(W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_steps) issue_step(s, s);
    }
    __syncthreads();

    static_assert(STAGES >= 2 && STAGES <= 32, "STAGES must fit in uint32_t phase_mask");
    uint32_t phase_mask = 0u;

    int cur_st = 0;
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        const int issue_st = (cur_st == 0) ? (STAGES - 1) : (cur_st - 1);
        if (ks + STAGES - 1 < k_steps) issue_step(issue_st, ks + STAGES - 1);
        tma_mbar_wait(&sm.mbar[cur_st], (phase_mask >> cur_st) & 1u);
        phase_mask ^= (1u << cur_st);

        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0_s = wm + mi * 16 + g;
            sfa_pk[mi] = static_cast<uint32_t>(sm.smSFA[cur_st][(t & 1) ? (r0_s + 8) : r0_s]);
        }
        const uint32_t sfb0 = static_cast<uint32_t>(sm.smSFB[cur_st][(N_SUB == 8) ? (nw * 2 + 0) : nw]);
        const uint32_t sfb1 = (N_SUB == 8) ? static_cast<uint32_t>(sm.smSFB[cur_st][nw * 2 + 1]) : sfb0;
        tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 0>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
        tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 1>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
        if constexpr (K_STEP == 128) {
            if (ks * 4 + 2 < k_blocks_total) {
                tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 2>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
                tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 3>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
            }
        }
        tma_fence_proxy_async_shared();
        __syncthreads();
        if (++cur_st == STAGES) cur_st = 0;
    }

    if constexpr (OUT_BF16) {
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int lc0 = wn + ni * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
            }
        }
        __syncthreads();

        if constexpr (FUSE_ROPE_TAIL64) {
            if (positions != nullptr && freqs32 != nullptr && ((n_cta & 511) == 384)) {
                const int pair = tid & 31;
                const float freq = __ldg(freqs32 + pair);
                const int col_off = 64 + pair * 2;
                #pragma unroll 1
                for (int r = (tid >> 5); r < M_TILE; r += 8) {
                    const int gm = m_cta + r;
                    if (gm < M) {
                        const float pos = static_cast<float>(__ldg(positions + gm));
                        const float2 v = __bfloat1622float2(
                            *reinterpret_cast<const __nv_bfloat162*>(&sm.u.smC_bf[r][col_off]));
                        float sn, cs;
                        ds41::prim::sincosf_exact_nostack(pos * freq, &sn, &cs);
                        *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[r][col_off]) = __floats2bfloat162_rn(
                            __fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y)),
                            __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x)));
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (FUSE_QUANT) {
            const int c_k_blocks = c_row_stride >> 5;
            const int g_c_kb_off = g_c_col_off >> 5;
            const int q_sub = tid & 7;
            const int q_unit = tid >> 3;
            constexpr int N_BLKS_SHIFT = (N_BLKS == 8) ? 3 : 2;
            #pragma unroll
            for (int it = 0; it < (M_TILE * N_BLKS) / 32; ++it) {
                const int u = it * 32 + q_unit;
                const int r = u >> N_BLKS_SHIFT;
                const int nb = u & (N_BLKS - 1);
                const int gm = m_cta + r, gn_blk = n_cta + nb * 32;
                if (gm < M && gn_blk < N) {
                    const uint2 v2 = *reinterpret_cast<const uint2*>(&sm.u.smC_bf[r][nb * 32 + q_sub * 4]);
#if DS41_HAS_PTX92_DEQUANT
                    const __nv_bfloat162 amax_b2 = __hmax2(
                        __habs2(ds41::prim::u32_to_bf16x2(v2.x)),
                        __habs2(ds41::prim::u32_to_bf16x2(v2.y)));
                    const float2 af = __bfloat1622float2(amax_b2);
                    float amax = fmaxf(af.x, af.y);
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    const uint8_t s = tma_ue8m0_from_amax_fp8(amax);
                    const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
                    const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(v2.x, v2.y, inv_bf2);
                    ds41::prim::st_global_u32(
                        C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn_blk + q_sub * 4,
                        pk4);
#else
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    const uint8_t s = tma_ue8m0_from_amax_fp8(amax);
                    const float inv_s = tma_ue8m0_to_inv_float(s);
                    const uint32_t q0 = tma_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
                    const uint32_t q1 = tma_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
                    const uint32_t q2 = tma_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
                    const uint32_t q3 = tma_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
                    *reinterpret_cast<uint32_t*>(
                        C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn_blk + q_sub * 4) =
                        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
#endif
                    if (q_sub == 0) {
                        C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (gn_blk >> 5)] = s;
                    }
                }
            }
        } else {
            const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.u.smC_bf[0][0]);
            constexpr int ROW_U4 = N_TILE / 8;
            constexpr int ROW_U4_SH = (ROW_U4 == 32) ? 5 : 4;
            #pragma unroll
            for (int u = tid; u < M_TILE * ROW_U4; u += 256) {
                const int r = u >> ROW_U4_SH, c8 = u & (ROW_U4 - 1);
                const int gm = m_cta + r, gn = n_cta + c8 * 8;
                if (gm < M && gn + 7 < N) {
                    tma_st_u4_pol(reinterpret_cast<uint4*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                        smC4[u], ef);
                } else if (gm < M && gn < N) {
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                    for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.u.smC_bf[r][c8 * 8 + k];
                }
            }
        }
    } else {
        const uint64_t c_pol = c_evict_last ? el : ef;
        const float4* smF4 = reinterpret_cast<const float4*>(&sm.u.smC_f32[0][0]);
        constexpr int ROW_F4 = N_TILE / 4;
        constexpr int ROW_F4_SH = (ROW_F4 == 64) ? 6 : 5;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (mw == half) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        const int c4 = lc >> 2, sub = lc & 3;
                        *reinterpret_cast<float2*>(&sm.u.smC_f32[lr0][(c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        *reinterpret_cast<float2*>(&sm.u.smC_f32[lr1][(c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int u = tid; u < 64 * ROW_F4; u += 256) {
                const int r = u >> ROW_F4_SH, c4 = u & (ROW_F4 - 1);
                const int gm = m_cta + half * 64 + r, gn = n_cta + c4 * 4;
                const float4 v = smF4[r * ROW_F4 + (c4 ^ (r & 7))];
                if (gm < M && gn + 3 < N) {
                    tma_st_f4_cg_pol(reinterpret_cast<float4*>(
                        static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                        v, c_pol);
                } else if (gm < M && gn < N) {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                    const float arr[4] = {v.x, v.y, v.z, v.w};
                    for (int k = 0; k < 4 && gn + k < N; ++k) dst[k] = arr[k];
                }
            }
            if (half == 0) __syncthreads();
        }
    }
}

// ============================================================================
// 5. `wo_b canon4` TMA Kernels (Warp-Specialized 6MiB + Zero-Workspace Fallback)
//    `W = 3`: slices of K_slice, K_slice and the remaining columns, summed as (p0 + p1) + p2.
// ============================================================================
struct alignas(128) SmemTmaWsWob128x128x128_S3 {
    struct PipelineBuf {
        uint4 smA[3][128][8]; // 49,152 B
        uint4 smB[3][128][8]; // 49,152 B
    };
    union SharedBuf {
        PipelineBuf   p;
        __nv_bfloat16 smC_bf[128][128]; // 32,768 B
    };
    alignas(128) SharedBuf u;
    alignas(16)  uint32_t  smSFA[3][128]; // 1,536 B
    alignas(16)  uint32_t  smSFB[3][4];   //    48 B
    alignas(8)   uint64_t  full_mbar[3];  //    24 B
    alignas(8)   uint64_t  empty_mbar[3]; //    24 B
    alignas(8)   uint64_t  epi_done_mbar; //     8 B
};
static_assert(sizeof(SmemTmaWsWob128x128x128_S3) <= 101376u, "SmemTmaWsWob128x128x128_S3 exceeds 99 KiB");

// Last step of the canonical reduction. Three ranks have no fourth partial, and adding +0.0f instead
// would turn a -0.0f sum into +0.0f.
template <int W>
__device__ __forceinline__ float wob_final_sum(float s01, float p2, float last) {
    if constexpr (W == 4) return __fadd_rn(s01, __fadd_rn(p2, last));
    else return __fadd_rn(s01, last);
}
// Three ranks pass the unused p2 by value, so it must hold a value. Call it only for W != 4: four ranks fill p2.
__device__ __forceinline__ void wob_clear_p2(float (&a)[4][4], float (&b)[4][4], float (&c)[4][4], float (&d)[4][4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[i][j] = b[i][j] = c[i][j] = d[i][j] = 0.0f;
}

template <int KB_IN>
__device__ __forceinline__ void tma_ws_wob_kb(
    const SmemTmaWsWob128x128x128_S3& sm, int cur_st, int wm, int wn,
    int a_lane_r, int a_lane_c, int b_lane_r, int b_lane_c,
    const uint32_t (&sfa_pk)[4], uint32_t sfb_pk,
    float (&d0)[4][4], float (&d1)[4][4], float (&d2)[4][4], float (&d3)[4][4]
) {
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1, a0, a1, a2, a3;
    { const int br = wn + b_lane_r, bc = KB_IN * 2 + b_lane_c; tma_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.smB[cur_st][br][bc ^ (br & 7)]); }
    { const int br = wn + 16 + b_lane_r, bc = KB_IN * 2 + b_lane_c; tma_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.smB[cur_st][br][bc ^ (br & 7)]); }
    { const int ar = wm + a_lane_r, ac = KB_IN * 2 + a_lane_c; tma_ldmatrix_x4(a0, a1, a2, a3, &sm.u.p.smA[cur_st][ar][ac ^ (ar & 7)]); }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        uint32_t na0, na1, na2, na3;
        if (mi + 1 < 4) { const int nar = wm + (mi + 1) * 16 + a_lane_r, nac = KB_IN * 2 + a_lane_c; tma_ldmatrix_x4(na0, na1, na2, na3, &sm.u.p.smA[cur_st][nar][nac ^ (nar & 7)]); }
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb_pk);
        if (mi + 1 < 4) { a0 = na0; a1 = na1; a2 = na2; a3 = na3; }
    }
}

template <int W = 4>
__global__ __launch_bounds__(288, 1) void rt_tma_ws_wob_128x128_k128_s3_6mb_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ l2_scratch_6mb, // [48, 2, 16384] FP32 = 6.0 MiB
    int M, int N, int K_slice,
    int a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride,
    int c_row_stride
) {
    constexpr int M_TILE = 128, N_TILE = 128, K_STEP = 128, STAGES = 3, N_BLKS = 4, GROUP_M = 8;
    constexpr uint32_t kTxBytes = 32768u;
    constexpr size_t kSlot1F2Off = 8192u;

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemTmaWsWob128x128x128_S3*>(dyn_smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            tma_mbar_init(&sm.full_mbar[s], 32u);
            tma_mbar_init(&sm.empty_mbar[s], 8u);
        }
        tma_mbar_init(&sm.epi_done_mbar, 8u);
    }
    __syncthreads();

    const int grid_n = (N + 127) / 128, grid_m = (M + 127) / 128;
    const int total_tiles = grid_m * grid_n;
    const int cta_id = static_cast<int>(blockIdx.x), num_ctas = static_cast<int>(gridDim.x);
    const int k_steps_full = K_slice >> 7;
    const int k_blocks_slice = K_slice >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();
    const int group_size = GROUP_M * grid_n;

    auto decode_tile = [&](int tile_idx, int& m_cta, int& n_cta) {
        const int grp = tile_idx / group_size;
        const int first_m = grp * GROUP_M;
        const int cur_gm = min(GROUP_M, grid_m - first_m);
        const int rem = tile_idx - grp * group_size;
        m_cta = (first_m + (rem % cur_gm)) * M_TILE;
        n_cta = (rem / cur_gm) * N_TILE;
    };

    if (warp_id == 8) {
        int st = 0;
        uint32_t empty_phase = 1u, epi_phase = 0u;
        bool first_tile = true;

        #pragma unroll 1
        for (int tile_idx = cta_id; tile_idx < total_tiles; tile_idx += num_ctas) {
            if (!first_tile) {
                tma_mbar_wait(&sm.epi_done_mbar, epi_phase);
                epi_phase ^= 1u;
            }
            first_tile = false;
            int m_cta, n_cta;
            decode_tile(tile_idx, m_cta, n_cta);

            #pragma unroll 1
            for (int slice_r = 0; slice_r < W; ++slice_r) {
                const int k_steps_slice = W != 3 ? k_steps_full : tp::wob_slice_cols<W>(slice_r, K_slice, w_cols_stride) >> 7;
                const int k_slice_off = slice_r * K_slice;
                const uint8_t* AS_sl = A_scale + static_cast<size_t>(slice_r) * a_sc_rank_stride;
                const uint8_t* WS_sl = W_scale + slice_r * k_blocks_slice;

                #pragma unroll 1
                for (int ks = 0; ks < k_steps_slice; ++ks) {
                    tma_mbar_wait(&sm.empty_mbar[st], empty_phase);
                    const int k_in = k_slice_off + ks * K_STEP;
                    const int kb0 = ks * 4;
                    if (lane == 0) {
                        tma_mbar_expect_tx(&sm.full_mbar[st], kTxBytes);
                        tma_load_2d_hint(&sm.u.p.smA[st][0][0], &tmapA, k_in, m_cta, &sm.full_mbar[st], el);
                        tma_load_2d_hint(&sm.u.p.smB[st][0][0], &tmapB, k_in, n_cta, &sm.full_mbar[st], el);
                    }
                    #pragma unroll
                    for (int r_it = 0; r_it < 4; ++r_it) {
                        const int lr = r_it * 32 + lane;
                        const int gm = m_cta + lr;
                        sm.smSFA[st][lr] = (gm < M)
                            ? tma_load_u32_scale(AS_sl + static_cast<size_t>(gm) * a_sc_row_stride + kb0)
                            : 0x7F7F7F7Fu;
                    }
                    if (lane < N_BLKS) {
                        const int gn = n_cta + lane * 32;
                        sm.smSFB[st][lane] = (gn < N)
                            ? tma_load_u32_scale(WS_sl + static_cast<size_t>(gn >> 5) * w_k_blocks + kb0)
                            : 0x7F7F7F7Fu;
                    }
                    tma_mbar_arrive(&sm.full_mbar[st]);
                    if (++st == STAGES) { st = 0; empty_phase ^= 1u; }
                }
            }
        }
    } else {
        const int g = lane >> 2, t = lane & 3;
        const int mw = warp_id >> 2, nw = warp_id & 3, wm = mw * 64, wn = nw * 32;
        const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
        const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

        int st = 0;
        uint32_t full_phase = 0u;
        float2* slot_base = reinterpret_cast<float2*>(l2_scratch_6mb + static_cast<size_t>(cta_id) * 32768u)
                          + warp_id * (32 * 32) + lane;

        #pragma unroll 1
        for (int tile_idx = cta_id; tile_idx < total_tiles; tile_idx += num_ctas) {
            int m_cta, n_cta;
            decode_tile(tile_idx, m_cta, n_cta);
            float d0[4][4], d1[4][4], d2[4][4], d3[4][4];

            #pragma unroll 1
            for (int slice_r = 0; slice_r < W; ++slice_r) {
                const int k_steps_slice = W != 3 ? k_steps_full : tp::wob_slice_cols<W>(slice_r, K_slice, w_cols_stride) >> 7;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

                #pragma unroll 1
                for (int ks = 0; ks < k_steps_slice; ++ks) {
                    tma_mbar_wait(&sm.full_mbar[st], full_phase);
                    uint32_t sfa_pk[4];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int r0_s = wm + mi * 16 + g;
                        sfa_pk[mi] = sm.smSFA[st][(t & 1) ? (r0_s + 8) : r0_s];
                    }
                    const uint32_t sfb_pk = sm.smSFB[st][nw];
                    tma_ws_wob_kb<0>(sm, st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
                    tma_ws_wob_kb<1>(sm, st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
                    tma_ws_wob_kb<2>(sm, st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
                    tma_ws_wob_kb<3>(sm, st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
                    // Pass 24B Blackwell sm_121a async-proxy ordering fix:
                    // Generic-proxy SMEM reads (LDS/LDSM) must be fenced via `fence.proxy.async.shared::cta`
                    // before arriving on `empty_mbar`, or Warp 8's async-proxy TMA (`cp.async.bulk.tensor.2d`)
                    // can overwrite `smA/smB/smSFA/smSFB` while a consumer lane's LDSM/LDS is still in flight!
                    tma_fence_proxy_async_shared();
                    asm volatile("bar.warp.sync 0xffffffff;\n"
                                 :: "f"(d0[3][3]), "f"(d1[3][3]), "f"(d2[3][3]), "f"(d3[3][3]) : "memory");
                    if (lane == 0) tma_mbar_arrive(&sm.empty_mbar[st]);
                    if (++st == STAGES) { st = 0; full_phase ^= 1u; }
                }

                if (slice_r == 0) {
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int idx = (mi * 4 + ni) * 2;
                            tma_st_f2_el(&slot_base[(idx + 0) * 32], make_float2(d0[mi][ni], d1[mi][ni]), el);
                            tma_st_f2_el(&slot_base[(idx + 1) * 32], make_float2(d2[mi][ni], d3[mi][ni]), el);
                        }
                } else if (W > 2 && slice_r == 1) {
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int idx = (mi * 4 + ni) * 2;
                            const float2 p0a = tma_ld_f2_el(&slot_base[(idx + 0) * 32], el);
                            const float2 p0b = tma_ld_f2_el(&slot_base[(idx + 1) * 32], el);
                            tma_st_f2_el(&slot_base[(idx + 0) * 32], make_float2(__fadd_rn(p0a.x, d0[mi][ni]), __fadd_rn(p0a.y, d1[mi][ni])), el);
                            tma_st_f2_el(&slot_base[(idx + 1) * 32], make_float2(__fadd_rn(p0b.x, d2[mi][ni]), __fadd_rn(p0b.y, d3[mi][ni])), el);
                        }
                } else if (W == 4 && slice_r == 2) {
                    float2* slot1 = slot_base + kSlot1F2Off;
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi)
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int idx = (mi * 4 + ni) * 2;
                            tma_st_f2_el(&slot1[(idx + 0) * 32], make_float2(d0[mi][ni], d1[mi][ni]), el);
                            tma_st_f2_el(&slot1[(idx + 1) * 32], make_float2(d2[mi][ni], d3[mi][ni]), el);
                        }
                } else {
                    tma_named_bar_sync<1, 256>();
                    float2* slot1 = slot_base + kSlot1F2Off;
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int idx = (mi * 4 + ni) * 2;
                            const float2 s01a = tma_ld_f2_el(&slot_base[(idx + 0) * 32], ef);
                            const float2 s01b = tma_ld_f2_el(&slot_base[(idx + 1) * 32], ef);
                            float2 p2a{}, p2b{};
                            if constexpr (W == 4) {
                                p2a = tma_ld_f2_el(&slot1[(idx + 0) * 32], ef);
                                p2b = tma_ld_f2_el(&slot1[(idx + 1) * 32], ef);
                            }
                            const float f0 = wob_final_sum<W>(s01a.x, p2a.x, d0[mi][ni]);
                            const float f1 = wob_final_sum<W>(s01a.y, p2a.y, d1[mi][ni]);
                            const float f2 = wob_final_sum<W>(s01b.x, p2b.x, d2[mi][ni]);
                            const float f3 = wob_final_sum<W>(s01b.y, p2b.y, d3[mi][ni]);
                            const int lc0 = wn + ni * 8 + t * 2;
                            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(f0, f1);
                            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(f2, f3);
                        }
                    }
                    tma_named_bar_sync<1, 256>();
                    const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.u.smC_bf[0][0]);
                    #pragma unroll
                    for (int u = tid; u < M_TILE * 16; u += 256) {
                        const int r = u >> 4, c8 = u & 15;
                        const int gm = m_cta + r, gn = n_cta + c8 * 8;
                        if (gm < M && gn + 7 < N) {
                            tma_st_u4_pol(reinterpret_cast<uint4*>(
                                C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn), smC4[u], ef);
                        } else if (gm < M && gn < N) {
                            __nv_bfloat16* dst = C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn;
                            for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.u.smC_bf[r][c8 * 8 + k];
                        }
                    }
                    tma_fence_proxy_async_shared();
                    asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
                    if (lane == 0) tma_mbar_arrive(&sm.epi_done_mbar);
                }
            }
        }
    }
}

struct alignas(128) SmemTmaWobZeroWS {
    alignas(128) uint4    smA[2][128][4];   // 16,384 B
    alignas(128) uint4    smB[2][128][4];   // 16,384 B
    alignas(16)  uint16_t smSFA[2][128];    //    512 B
    alignas(16)  uint16_t smSFB[2][4];      //     16 B
    alignas(8)   uint64_t mbar[2];          //     16 B
    alignas(128) float    smS01[128][128];  // 65,536 B
};
static_assert(sizeof(SmemTmaWobZeroWS) <= 101376u, "SmemTmaWobZeroWS exceeds 99 KiB");

template <int KB_IN>
__device__ __forceinline__ void tma_wob_zerows_kb(
    const SmemTmaWobZeroWS& sm, int cur_st, int wm, int wn,
    int a_lane_r, int a_lane_c, int b_lane_r, int b_lane_c,
    const uint32_t (&sfa_pk)[4], uint32_t sfb_pk,
    float (&d0)[4][4], float (&d1)[4][4], float (&d2)[4][4], float (&d3)[4][4]
) {
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1, a0, a1, a2, a3;
    { const int br = wn + b_lane_r, bc = KB_IN * 2 + b_lane_c; tma_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.smB[cur_st][br][bc ^ ((br >> 1) & 3)]); }
    { const int br = wn + 16 + b_lane_r, bc = KB_IN * 2 + b_lane_c; tma_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.smB[cur_st][br][bc ^ ((br >> 1) & 3)]); }
    { const int ar = wm + a_lane_r, ac = KB_IN * 2 + a_lane_c; tma_ldmatrix_x4(a0, a1, a2, a3, &sm.smA[cur_st][ar][ac ^ ((ar >> 1) & 3)]); }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        uint32_t na0, na1, na2, na3;
        if (mi + 1 < 4) { const int nar = wm + (mi + 1) * 16 + a_lane_r, nac = KB_IN * 2 + a_lane_c; tma_ldmatrix_x4(na0, na1, na2, na3, &sm.smA[cur_st][nar][nac ^ ((nar >> 1) & 3)]); }
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0, b1_0, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1, b1_1, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_pk[mi], sfb_pk);
        tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_pk[mi], sfb_pk);
        if (mi + 1 < 4) { a0 = na0; a1 = na1; a2 = na2; a3 = na3; }
    }
}

template <int W = 4>
__global__ __launch_bounds__(256, 1) void rt_tma_256t_wob_128x128_k64_s2_zerows_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    int M, int N, int K_slice,
    int a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride,
    int c_row_stride
) {
    constexpr int M_TILE = 128, N_TILE = 128, K_STEP = 64, N_BLKS = 4, GROUP_M = 8;
    constexpr uint32_t kTxBytes = 16384u;

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemTmaWobZeroWS*>(dyn_smem);
    __nv_bfloat16 (*smC_bf)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(sm.smS01);

    const int grid_n = static_cast<int>(gridDim.x), grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = warp_id >> 2, nw = warp_id & 3, wm = mw * 64, wn = nw * 32;
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    if (tid == 0) { tma_mbar_init(&sm.mbar[0], 1u); tma_mbar_init(&sm.mbar[1], 1u); }
    __syncthreads();

    const int k_steps_slice = K_slice >> 6;
    const int total_k_steps = W != 3 ? k_steps_slice * W : w_cols_stride >> 6;
    const int k_blocks_slice = K_slice >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();

    auto issue_global_ks = [&](int st, int gks) {
        const int sr = gks / k_steps_slice;
        const int lks = gks - sr * k_steps_slice;
        const int k_in = gks * K_STEP;
        const int kb0 = lks * 2;
        if (tid == 0) {
            tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            tma_load_2d_hint(&sm.smA[st][0][0], &tmapA, k_in, m_cta, &sm.mbar[st], el);
            tma_load_2d_hint(&sm.smB[st][0][0], &tmapB, k_in, n_cta, &sm.mbar[st], el);
        }
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            sm.smSFA[st][tid] = (gm < M)
                ? __ldg(reinterpret_cast<const uint16_t*>(A_scale + static_cast<size_t>(sr) * a_sc_rank_stride + static_cast<size_t>(gm) * a_sc_row_stride + kb0))
                : static_cast<uint16_t>(0x7F7Fu);
        }
        if (tid < N_BLKS) {
            const int gn = n_cta + tid * 32;
            sm.smSFB[st][tid] = (gn < N)
                ? __ldg(reinterpret_cast<const uint16_t*>(W_scale + sr * k_blocks_slice + static_cast<size_t>(gn >> 5) * w_k_blocks + kb0))
                : static_cast<uint16_t>(0x7F7Fu);
        }
    };

    if (total_k_steps > 0) issue_global_ks(0, 0);
    __syncthreads();

    uint32_t phase_mask = 0u;
    int cur_st = 0;
    float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
    float p2_0[4][4], p2_1[4][4], p2_2[4][4], p2_3[4][4];
    if constexpr (W != 4) wob_clear_p2(p2_0, p2_1, p2_2, p2_3);

    #pragma unroll 1
    for (int slice_r = 0; slice_r < W; ++slice_r) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int gks_base = slice_r * k_steps_slice;
        const int k_steps_cur = W != 3 ? k_steps_slice : tp::wob_slice_cols<W>(slice_r, K_slice, w_cols_stride) >> 6;
        #pragma unroll 1
        for (int lks = 0; lks < k_steps_cur; ++lks) {
            const int gks = gks_base + lks;
            const int nxt_st = cur_st ^ 1;
            if (gks + 1 < total_k_steps) issue_global_ks(nxt_st, gks + 1);
            tma_mbar_wait(&sm.mbar[cur_st], (phase_mask >> cur_st) & 1u);
            phase_mask ^= (1u << cur_st);

            uint32_t sfa_pk[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0_s = wm + mi * 16 + g;
                sfa_pk[mi] = static_cast<uint32_t>(sm.smSFA[cur_st][(t & 1) ? (r0_s + 8) : r0_s]);
            }
            const uint32_t sfb_pk = static_cast<uint32_t>(sm.smSFB[cur_st][nw]);
            tma_wob_zerows_kb<0>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
            tma_wob_zerows_kb<1>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb_pk, d0, d1, d2, d3);
            tma_fence_proxy_async_shared();
            __syncthreads();
            cur_st = nxt_st;
        }

        if (slice_r == 0) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    *reinterpret_cast<float2*>(&sm.smS01[lr0][lc]) = make_float2(d0[mi][ni], d1[mi][ni]);
                    *reinterpret_cast<float2*>(&sm.smS01[lr1][lc]) = make_float2(d2[mi][ni], d3[mi][ni]);
                }
            }
        } else if (W > 2 && slice_r == 1) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    const float2 prev0 = *reinterpret_cast<const float2*>(&sm.smS01[lr0][lc]);
                    const float2 prev1 = *reinterpret_cast<const float2*>(&sm.smS01[lr1][lc]);
                    *reinterpret_cast<float2*>(&sm.smS01[lr0][lc]) = make_float2(__fadd_rn(prev0.x, d0[mi][ni]), __fadd_rn(prev0.y, d1[mi][ni]));
                    *reinterpret_cast<float2*>(&sm.smS01[lr1][lc]) = make_float2(__fadd_rn(prev1.x, d2[mi][ni]), __fadd_rn(prev1.y, d3[mi][ni]));
                }
            }
        } else if (W == 4 && slice_r == 2) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    p2_0[mi][ni] = d0[mi][ni]; p2_1[mi][ni] = d1[mi][ni];
                    p2_2[mi][ni] = d2[mi][ni]; p2_3[mi][ni] = d3[mi][ni];
                }
        } else {
            __nv_bfloat162 bf01[4][4], bf23[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    const float2 s01_0 = *reinterpret_cast<const float2*>(&sm.smS01[lr0][lc]);
                    const float2 s01_1 = *reinterpret_cast<const float2*>(&sm.smS01[lr1][lc]);
                    bf01[mi][ni] = __floats2bfloat162_rn(wob_final_sum<W>(s01_0.x, p2_0[mi][ni], d0[mi][ni]),
                                                         wob_final_sum<W>(s01_0.y, p2_1[mi][ni], d1[mi][ni]));
                    bf23[mi][ni] = __floats2bfloat162_rn(wob_final_sum<W>(s01_1.x, p2_2[mi][ni], d2[mi][ni]),
                                                         wob_final_sum<W>(s01_1.y, p2_3[mi][ni], d3[mi][ni]));
                }
            }
            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int lc = wn + ni * 8 + t * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&smC_bf[lr0][lc]) = bf01[mi][ni];
                    *reinterpret_cast<__nv_bfloat162*>(&smC_bf[lr1][lc]) = bf23[mi][ni];
                }
            }
            __syncthreads();
            const uint4* smC4 = reinterpret_cast<const uint4*>(&smC_bf[0][0]);
            #pragma unroll
            for (int u = tid; u < M_TILE * 16; u += 256) {
                const int r = u >> 4, c8 = u & 15;
                const int gm = m_cta + r, gn = n_cta + c8 * 8;
                if (gm < M && gn + 7 < N) {
                    tma_st_u4_pol(reinterpret_cast<uint4*>(
                        C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn), smC4[u], ef);
                } else if (gm < M && gn < N) {
                    __nv_bfloat16* dst = C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn;
                    for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = smC_bf[r][c8 * 8 + k];
                }
            }
        }
    }
}

// ============================================================================
// 6. Zero-Spill 256T 1-Sync TMA Fused `shared_w1w3 + SwiGLU + MXFP8 Quant`
//    `128x128x128` 2-Stage 1-CTA/SM (`SWIZZLE_128B`, 2x less A traffic!)
// ============================================================================
struct alignas(128) SmemTmaSharedW1W3_128x128x128_S2 {
    struct PipelineBuf {
        uint4 smA[2][128][8];  // 32,768 B
        uint4 smB1[2][128][8]; // 32,768 B
        uint4 smB3[2][128][8]; // 32,768 B
    };
    union SharedBuf {
        PipelineBuf p;
        uint8_t     smOut[128][128]; // 16,384 B
    };
    alignas(128) SharedBuf u;
    alignas(16)  uint32_t  smSFA[2][128]; // 1,024 B
    alignas(16)  uint32_t  smSFB1[2][4];  //    32 B
    alignas(16)  uint32_t  smSFB3[2][4];  //    32 B
    alignas(8)   uint64_t  mbar[2];       //    16 B
};
static_assert(sizeof(SmemTmaSharedW1W3_128x128x128_S2) <= 101376u, "SharedW1W3 SMEM exceeds 99 KiB");

template <int KB_IN>
__device__ __forceinline__ void tma_compute_kb_shared_w1w3(
    const SmemTmaSharedW1W3_128x128x128_S2& sm,
    int st, int wm, int wn, int a_lane_r, int a_lane_c, int b_lane_r, int b_lane_c,
    const uint32_t (&sfa_pk)[4], uint32_t sfb1_pk, uint32_t sfb3_pk,
    float (&g0)[4][4], float (&g1)[4][4], float (&g2)[4][4], float (&g3)[4][4],
    float (&u0)[4][4], float (&u1)[4][4], float (&u2)[4][4], float (&u3)[4][4]
) {
    uint32_t a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int ar = wm + mi * 16 + a_lane_r, ac = KB_IN * 2 + a_lane_c;
        tma_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.u.p.smA[st][ar][ac ^ (ar & 7)]);
    }
    #pragma unroll
    for (int ni2 = 0; ni2 < 2; ++ni2) {
        const int br = wn + ni2 * 16 + b_lane_r, bc = KB_IN * 2 + b_lane_c;
        const int swb = bc ^ (br & 7);
        uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
        tma_ldmatrix_x4(b1_0, b1_1, b1_2, b1_3, &sm.u.p.smB1[st][br][swb]);
        tma_ldmatrix_x4(b3_0, b3_1, b3_2, b3_3, &sm.u.p.smB3[st][br][swb]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(g0[mi][ni2*2+0], g1[mi][ni2*2+0], g2[mi][ni2*2+0], g3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_pk[mi], sfb1_pk);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(g0[mi][ni2*2+1], g1[mi][ni2*2+1], g2[mi][ni2*2+1], g3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b1_2, b1_3, sfa_pk[mi], sfb1_pk);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(u0[mi][ni2*2+0], u1[mi][ni2*2+0], u2[mi][ni2*2+0], u3[mi][ni2*2+0], a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_pk[mi], sfb3_pk);
            tma_mma_m16n8k32_e4m3_e4m3_bid<KB_IN>(u0[mi][ni2*2+1], u1[mi][ni2*2+1], u2[mi][ni2*2+1], u3[mi][ni2*2+1], a0[mi], a1[mi], a2[mi], a3[mi], b3_2, b3_3, sfa_pk[mi], sfb3_pk);
        }
    }
}

// ============================================================================
// 5c. Pass 24C: Zero-Scratch 256T 1-Sync TMA `128x128x128` 2-Stage Register-
//     Checkpoint Canonical-4 `wo_b` Kernel (0 B L2 scratch, 0 spills, 0-ULP!)
//
// Holds canonical binary-tree partials (`s01 = s0 + s1`, `p2 = s2`, active `d`)
// across 192 FP32 registers (~253 regs total, 0 spills) with 65 KiB 2-stage
// SWIZZLE_128B SMEM -> deletes the 6.0 MiB global L2 scratch & ~0.5 GB/L
// checkpoint traffic while keeping 100% 0-ULP bit-exact `((s0+s1)+(s2+s3))`!
// ============================================================================
template <int W = 4>
__global__ __launch_bounds__(256, 1) void rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_bf16,
    int M, int N, int K_slice,
    int a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride, int c_row_stride
) {
    constexpr int M_TILE = 128, N_TILE = 128, K_STEP = 128, STAGES = 2, N_BLKS = 4, GROUP_SZ = 10;
    constexpr uint32_t kTxBytes = 32768u;
    using SmemT = SmemTmaDense<128, 128, 128, STAGES>;
    static_assert(sizeof(SmemT) <= 101376u, "RegCkpt wo_b SMEM exceeds 99 KiB");

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemT*>(dyn_smem);

    const int grid_n = static_cast<int>(gridDim.x), grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int n_mgrp = (grid_m + GROUP_SZ - 1) / GROUP_SZ;
    const int gm_bal = (grid_m + n_mgrp - 1) / n_mgrp;
    const int group_size = gm_bal * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * gm_bal;
    const int cur_gm = min(gm_bal, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = warp_id >> 2, nw = warp_id & 3, wm = mw * 64, wn = nw * 32;
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    const int k_steps_full = K_slice >> 7;
    // Steps of slice `r`. At W == 2 or W == 4 every slice has the same length.
    auto slice_steps = [&](int r) -> int {
        if constexpr (W != 3) return k_steps_full;
        else return tp::wob_slice_cols<W>(r, K_slice, w_cols_stride) >> 7;
    };
    const int k_blocks_slice = K_slice >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();

    if (tid == 0) {
        tma_mbar_init(&sm.mbar[0], 1u);
        tma_mbar_init(&sm.mbar[1], 1u);
    }
    __syncthreads();

    auto issue_sl = [&](int st, int slice_r, int ks) {
        const int k_in = slice_r * K_slice + ks * K_STEP;
        const int kb0 = ks * 4;
        const uint8_t* AS_sl = A_scale + static_cast<size_t>(slice_r) * a_sc_rank_stride;
        const uint8_t* WS_sl = W_scale + slice_r * k_blocks_slice;
        if (tid == 0) {
            tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            tma_load_2d_hint(&sm.u.p.smA[st][0][0], &tmapA, k_in, m_cta, &sm.mbar[st], el);
            tma_load_2d_hint(&sm.u.p.smB[st][0][0], &tmapB, k_in, n_cta, &sm.mbar[st], ef);
        }
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            sm.smSFA[st][tid] = (gm < M)
                ? tma_load_u32_scale(AS_sl + static_cast<size_t>(gm) * a_sc_row_stride + kb0)
                : 0x7F7F7F7Fu;
        }
        if (tid < N_BLKS) {
            const int gn = n_cta + tid * 32;
            sm.smSFB[st][tid] = (gn < N)
                ? tma_load_u32_scale(WS_sl + static_cast<size_t>(gn >> 5) * w_k_blocks + kb0)
                : 0x7F7F7F7Fu;
        }
    };

    int next_sl = 0, next_ks = 0;
    auto advance_next = [&]() {
        if (++next_ks == slice_steps(next_sl)) { next_ks = 0; ++next_sl; }
    };
    if (k_steps_full > 0) {
        issue_sl(0, 0, 0);
        advance_next();
    }
    __syncthreads();

    static_assert(STAGES >= 2 && STAGES <= 32, "STAGES must fit in uint32_t phase_mask");
    uint32_t phase_mask = 0u;
    int cur_st = 0;

    float s01_0[4][4], s01_1[4][4], s01_2[4][4], s01_3[4][4];
    float p2_0[4][4],  p2_1[4][4],  p2_2[4][4],  p2_3[4][4];
    float d0[4][4],    d1[4][4],    d2[4][4],    d3[4][4];

    auto run_slice = [&](int slice_r, float (&o0)[4][4], float (&o1)[4][4], float (&o2)[4][4], float (&o3)[4][4]) {
        const int k_steps_slice = slice_steps(slice_r);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) o0[mi][ni] = o1[mi][ni] = o2[mi][ni] = o3[mi][ni] = 0.0f;
        #pragma unroll 1
        for (int ks = 0; ks < k_steps_slice; ++ks) {
            const int issue_st = cur_st ^ 1;
            if (next_sl < W) { issue_sl(issue_st, next_sl, next_ks); advance_next(); }
            tma_mbar_wait(&sm.mbar[cur_st], (phase_mask >> cur_st) & 1u);
            phase_mask ^= (1u << cur_st);

            uint32_t sfa_pk[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                sfa_pk[mi] = sm.smSFA[cur_st][wm + mi * 16 + g + ((t & 1) ? 8 : 0)];
            }
            const uint32_t sfb = sm.smSFB[cur_st][nw];
            tma_compute_kb_dense<128, 128, 128, STAGES, 4, 0>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb, sfb, o0, o1, o2, o3);
            tma_compute_kb_dense<128, 128, 128, STAGES, 4, 1>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb, sfb, o0, o1, o2, o3);
            tma_compute_kb_dense<128, 128, 128, STAGES, 4, 2>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb, sfb, o0, o1, o2, o3);
            tma_compute_kb_dense<128, 128, 128, STAGES, 4, 3>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb, sfb, o0, o1, o2, o3);
            tma_fence_proxy_async_shared();
            __syncthreads();
            cur_st ^= 1;
        }
    };

    run_slice(0, s01_0, s01_1, s01_2, s01_3);
    if constexpr (W > 2) {
        run_slice(1, d0, d1, d2, d3);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                s01_0[mi][ni] = __fadd_rn(s01_0[mi][ni], d0[mi][ni]);
                s01_1[mi][ni] = __fadd_rn(s01_1[mi][ni], d1[mi][ni]);
                s01_2[mi][ni] = __fadd_rn(s01_2[mi][ni], d2[mi][ni]);
                s01_3[mi][ni] = __fadd_rn(s01_3[mi][ni], d3[mi][ni]);
            }
    }
    if constexpr (W == 4) run_slice(2, p2_0, p2_1, p2_2, p2_3);
    else wob_clear_p2(p2_0, p2_1, p2_2, p2_3);
    run_slice(W - 1, d0, d1, d2, d3);

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc0 = wn + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(
                wob_final_sum<W>(s01_0[mi][ni], p2_0[mi][ni], d0[mi][ni]),
                wob_final_sum<W>(s01_1[mi][ni], p2_1[mi][ni], d1[mi][ni]));
            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(
                wob_final_sum<W>(s01_2[mi][ni], p2_2[mi][ni], d2[mi][ni]),
                wob_final_sum<W>(s01_3[mi][ni], p2_3[mi][ni], d3[mi][ni]));
        }
    }
    __syncthreads();

    const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.u.smC_bf[0][0]);
    #pragma unroll
    for (int u = tid; u < M_TILE * 16; u += 256) {
        const int r = u >> 4, c8 = u & 15;
        const int gm = m_cta + r, gn = n_cta + c8 * 8;
        if (gm < M && gn + 7 < N) {
            tma_st_u4_pol(reinterpret_cast<uint4*>(C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn), smC4[u], ef);
        } else if (gm < M && gn < N) {
            __nv_bfloat16* dst = C_bf16 + static_cast<size_t>(gm) * c_row_stride + gn;
            for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.u.smC_bf[r][c8 * 8 + k];
        }
    }
}

__global__ __launch_bounds__(256, 1) void rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapW1,
    const __grid_constant__ CUtensorMap tmapW3,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W1_scale,
    const uint8_t* __restrict__ W3_scale,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int M, int N, int K,
    int a_sc_row_stride = 0
) {
    constexpr int M_TILE = 128, N_TILE = 128, K_STEP = 128, N_BLKS = 4, GROUP_M = 8;
    constexpr uint32_t kTxBytes = 49152u;

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemTmaSharedW1W3_128x128x128_S2*>(dyn_smem);

    const int grid_n = static_cast<int>(gridDim.x), grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta = (rem / cur_gm) * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mw = warp_id >> 2, nw = warp_id & 3, wm = mw * 64, wn = nw * 32;
    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    const int k_blocks = K >> 5, k_steps = K >> 7, n_blocks = N >> 5;
    const int a_sstride = (a_sc_row_stride > 0) ? a_sc_row_stride : k_blocks;
    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();

    if (tid == 0) { tma_mbar_init(&sm.mbar[0], 1u); tma_mbar_init(&sm.mbar[1], 1u); }
    __syncthreads();

    float g0[4][4], g1[4][4], g2[4][4], g3[4][4];
    float u0[4][4], u1[4][4], u2[4][4], u3[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
            u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
        }

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * 4;
        const int k_off = ks_step * K_STEP;
        if (tid == 0) {
            tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            tma_load_2d_hint(&sm.u.p.smA[st][0][0],  &tmapA,  k_off, m_cta, &sm.mbar[st], el);
            tma_load_2d_hint(&sm.u.p.smB1[st][0][0], &tmapW1, k_off, n_cta, &sm.mbar[st], el);
            tma_load_2d_hint(&sm.u.p.smB3[st][0][0], &tmapW3, k_off, n_cta, &sm.mbar[st], el);
        }
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            sm.smSFA[st][tid] = (gm < M)
                ? tma_load_u32_scale(A_scale + static_cast<size_t>(gm) * a_sstride + kb0)
                : 0x7F7F7F7Fu;
        }
        if (tid < N_BLKS) {
            const int nb = (n_cta >> 5) + tid;
            if (nb < n_blocks) {
                sm.smSFB1[st][tid] = tma_load_u32_scale(W1_scale + static_cast<size_t>(nb) * k_blocks + kb0);
                sm.smSFB3[st][tid] = tma_load_u32_scale(W3_scale + static_cast<size_t>(nb) * k_blocks + kb0);
            } else {
                sm.smSFB1[st][tid] = 0x7F7F7F7Fu;
                sm.smSFB3[st][tid] = 0x7F7F7F7Fu;
            }
        }
    };

    if (k_steps > 0) issue_step(0, 0);
    __syncthreads();

    uint32_t phase_mask = 0u;
    int cur_st = 0;
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        const int nxt_st = cur_st ^ 1;
        if (ks + 1 < k_steps) issue_step(nxt_st, ks + 1);
        tma_mbar_wait(&sm.mbar[cur_st], (phase_mask >> cur_st) & 1u);
        phase_mask ^= (1u << cur_st);

        uint32_t sfa_pk[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_sfa = wm + mi * 16 + g + ((t & 1) ? 8 : 0);
            sfa_pk[mi] = sm.smSFA[cur_st][r_sfa];
        }
        const uint32_t sfb1_pk = sm.smSFB1[cur_st][nw];
        const uint32_t sfb3_pk = sm.smSFB3[cur_st][nw];
        tma_compute_kb_shared_w1w3<0>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb1_pk, sfb3_pk, g0, g1, g2, g3, u0, u1, u2, u3);
        tma_compute_kb_shared_w1w3<1>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb1_pk, sfb3_pk, g0, g1, g2, g3, u0, u1, u2, u3);
        tma_compute_kb_shared_w1w3<2>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb1_pk, sfb3_pk, g0, g1, g2, g3, u0, u1, u2, u3);
        tma_compute_kb_shared_w1w3<3>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb1_pk, sfb3_pk, g0, g1, g2, g3, u0, u1, u2, u3);
        tma_fence_proxy_async_shared();
        __syncthreads();
        cur_st = nxt_st;
    }

    auto swiglu_bf16 = [](float ga, float ua) -> float {
        float g_bf = __bfloat162float(__float2bfloat16_rn(ga));
        float u_bf = __bfloat162float(__float2bfloat16_rn(ua));
        float g_c = fminf(g_bf, ds41::kSwiGluLimit);
        float u_c = fmaxf(-ds41::kSwiGluLimit, fminf(u_bf, ds41::kSwiGluLimit));
        float silu_g = g_c / (1.0f + expf(-g_c));
        return __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu_g, u_c)));
    };
    auto emit_row = [&](int mi, int lr, bool hi) {
        const int gm = m_cta + lr, gn_blk = n_cta + wn;
        float h[8]; float amax = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            h[ni * 2 + 0] = swiglu_bf16(hi ? g2[mi][ni] : g0[mi][ni], hi ? u2[mi][ni] : u0[mi][ni]);
            h[ni * 2 + 1] = swiglu_bf16(hi ? g3[mi][ni] : g1[mi][ni], hi ? u3[mi][ni] : u1[mi][ni]);
            amax = fmaxf(amax, fmaxf(fabsf(h[ni * 2 + 0]), fabsf(h[ni * 2 + 1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s_u8 = tma_ue8m0_from_amax_fp8(amax);
        const float inv_s = tma_ue8m0_to_inv_float(s_u8);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint16_t pk = ds41::prim::float2_to_fp8_e4m3x2_clamped(
                h[ni * 2 + 0] * inv_s, h[ni * 2 + 1] * inv_s);
            std::memcpy(&sm.u.smOut[lr][wn + ni * 8 + t * 2], &pk, sizeof(pk));
        }
        if (t == 0 && gm < M && gn_blk < N) {
            out_scale[static_cast<size_t>(gm) * n_blocks + (gn_blk >> 5)] = s_u8;
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        emit_row(mi, wm + mi * 16 + g, false);
        emit_row(mi, wm + mi * 16 + g + 8, true);
    }
    __syncthreads();

    const uint4* smO4 = reinterpret_cast<const uint4*>(&sm.u.smOut[0][0]);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u = it * 256 + tid;
        const int r = u >> 3, c16 = u & 7;
        const int gm = m_cta + r, gn = n_cta + c16 * 16;
        if (gm < M && gn < N) {
            tma_st_u4_pol(reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(gm) * N + gn), smO4[u], ef);
        }
    }
}

// ============================================================================
// 6b. Pass 18D: 256T 1-Sync TMA Fused `wq_a + wkv` Dual-Output BF16 GEMM (0-ULP!)
//     - N_qa and N_kv must be multiples of N_TILE so each CTA belongs cleanly to
//       either Wqa (n_cta < N_qa) or Wkv (n_cta >= N_qa).
//     - M-Major GROUP_M=8 swizzle keeps A_fp8 L2-hot across both projections!
// ============================================================================
template <int N_TILE, int K_STEP, int STAGES, int MIN_CTAS_PER_SM>
__global__ __launch_bounds__(256, MIN_CTAS_PER_SM) void rt_tma_256t_wq_a_wkv_kernel(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB_qa,
    const __grid_constant__ CUtensorMap tmapB_kv,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ Wqa_scale,
    const uint8_t* __restrict__ Wkv_scale,
    __nv_bfloat16* __restrict__ C_qa_out,
    __nv_bfloat16* __restrict__ C_kv_out,
    int M, int N_qa, int N_kv, int K
) {
    constexpr int M_TILE = 128;
    using SmemT = SmemTmaDense<M_TILE, N_TILE, K_STEP, STAGES>;
    static_assert(sizeof(SmemT) <= (MIN_CTAS_PER_SM >= 2 ? 50176u : 101376u), "SMEM overflow");

    constexpr int WM_SIZE = 64;
    constexpr int WN_SIZE = N_TILE / 4;
    constexpr int M_SUB   = 4;
    constexpr int N_SUB   = WN_SIZE / 8;
    constexpr int N_BLKS  = N_TILE / 32;
    constexpr int K_BLKS_STEP = K_STEP / 32;
    constexpr uint32_t kTxBytes = static_cast<uint32_t>(M_TILE * K_STEP + N_TILE * K_STEP);

    extern __shared__ uint8_t dyn_smem[];
    auto& sm = *reinterpret_cast<SmemT*>(dyn_smem);

    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int m_cta = (first_m + (rem % cur_gm)) * M_TILE;
    const int n_cta_tot = (rem / cur_gm) * N_TILE;

    const bool is_kv = (n_cta_tot >= N_qa);
    const int n_cta = is_kv ? (n_cta_tot - N_qa) : n_cta_tot;
    const int N_loc = is_kv ? N_kv : N_qa;
    const CUtensorMap* tmapB_ptr = is_kv ? &tmapB_kv : &tmapB_qa;
    const uint8_t* W_scale = is_kv ? Wkv_scale : Wqa_scale;
    __nv_bfloat16* C_out = is_kv ? C_kv_out : C_qa_out;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2;
    const int nw = warp_id & 3;
    const int wm = mw * WM_SIZE;
    const int wn = nw * WN_SIZE;

    const int k_steps = (K + K_STEP - 1) / K_STEP;
    const int k_blocks_total = K >> 5;
    const uint64_t ef = tma_evict_first_pol();
    const uint64_t el = tma_evict_last_pol();

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) tma_mbar_init(&sm.mbar[s], 1u);
    }
    __syncthreads();

    float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    const int a_lane_r = lane & 15, a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7), b_lane_c = (lane >> 3) & 1;

    auto issue_step = [&](int st, int ks_step) {
        const int kb0 = ks_step * K_BLKS_STEP;
        const int k_off = ks_step * K_STEP;
        if (tid == 0) {
            tma_mbar_arrive_expect_tx(&sm.mbar[st], kTxBytes);
            tma_load_2d_hint(&sm.u.p.smA[st][0][0], &tmapA,    k_off, m_cta, &sm.mbar[st], el);
            tma_load_2d_hint(&sm.u.p.smB[st][0][0], tmapB_ptr, k_off, n_cta, &sm.mbar[st], el);
        }
        if constexpr (K_STEP == 128) {
            const bool full_k4 = (kb0 + 4 <= k_blocks_total);
            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                uint32_t v = 0x7F7F7F7Fu;
                if (gm < M) {
                    const uint8_t* p = A_scale + static_cast<size_t>(gm) * k_blocks_total + kb0;
                    v = full_k4 ? tma_load_u32_scale(p) : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u);
                }
                sm.smSFA[st][tid] = v;
            }
            if (tid < N_BLKS) {
                const int gn = n_cta + tid * 32;
                uint32_t v = 0x7F7F7F7Fu;
                if (gn < N_loc) {
                    const uint8_t* p = W_scale + static_cast<size_t>(gn >> 5) * k_blocks_total + kb0;
                    v = full_k4 ? tma_load_u32_scale(p) : (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))) | 0x7F7F0000u);
                }
                sm.smSFB[st][tid] = v;
            }
        } else {
            if (tid < M_TILE) {
                const int gm = m_cta + tid;
                sm.smSFA[st][tid] = (gm < M)
                    ? __ldg(reinterpret_cast<const uint16_t*>(A_scale + static_cast<size_t>(gm) * k_blocks_total + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
            if (tid < N_BLKS) {
                const int gn = n_cta + tid * 32;
                sm.smSFB[st][tid] = (gn < N_loc)
                    ? __ldg(reinterpret_cast<const uint16_t*>(W_scale + static_cast<size_t>(gn >> 5) * k_blocks_total + kb0))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_steps) issue_step(s, s);
    }
    __syncthreads();

    static_assert(STAGES >= 2 && STAGES <= 32, "STAGES must fit in uint32_t phase_mask");
    uint32_t phase_mask = 0u;

    int cur_st = 0;
    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        const int issue_st = (cur_st == 0) ? (STAGES - 1) : (cur_st - 1);
        if (ks + STAGES - 1 < k_steps) issue_step(issue_st, ks + STAGES - 1);
        tma_mbar_wait(&sm.mbar[cur_st], (phase_mask >> cur_st) & 1u);
        phase_mask ^= (1u << cur_st);

        uint32_t sfa_pk[M_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi) {
            const int r0_s = wm + mi * 16 + g;
            sfa_pk[mi] = static_cast<uint32_t>(sm.smSFA[cur_st][(t & 1) ? (r0_s + 8) : r0_s]);
        }
        const uint32_t sfb0 = static_cast<uint32_t>(sm.smSFB[cur_st][(N_SUB == 8) ? (nw * 2 + 0) : nw]);
        const uint32_t sfb1 = (N_SUB == 8) ? static_cast<uint32_t>(sm.smSFB[cur_st][nw * 2 + 1]) : sfb0;
        tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 0>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
        tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 1>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
        if constexpr (K_STEP == 128) {
            if (ks * 4 + 2 < k_blocks_total) {
                tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 2>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
                tma_compute_kb_dense<M_TILE, N_TILE, K_STEP, STAGES, N_SUB, 3>(sm, cur_st, wm, wn, a_lane_r, a_lane_c, b_lane_r, b_lane_c, sfa_pk, sfb0, sfb1, d0, d1, d2, d3);
            }
        }
        tma_fence_proxy_async_shared();
        __syncthreads();
        if (++cur_st == STAGES) cur_st = 0;
    }

    #pragma unroll
    for (int mi = 0; mi < M_SUB; ++mi) {
        const int lr0 = wm + mi * 16 + g, lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_SUB; ++ni) {
            const int lc0 = wn + ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
            *reinterpret_cast<__nv_bfloat162*>(&sm.u.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
        }
    }
    __syncthreads();

    const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.u.smC_bf[0][0]);
    constexpr int ROW_U4 = N_TILE / 8;
    constexpr int ROW_U4_SH = (ROW_U4 == 32) ? 5 : 4;
    #pragma unroll
    for (int u = tid; u < M_TILE * ROW_U4; u += 256) {
        const int r = u >> ROW_U4_SH, c8 = u & (ROW_U4 - 1);
        const int gm = m_cta + r, gn = n_cta + c8 * 8;
        if (gm < M && gn + 7 < N_loc) {
            tma_st_u4_pol(reinterpret_cast<uint4*>(C_out + static_cast<size_t>(gm) * N_loc + gn), smC4[u], ef);
        } else if (gm < M && gn < N_loc) {
            __nv_bfloat16* dst = C_out + static_cast<size_t>(gm) * N_loc + gn;
            for (int k = 0; k < 8 && gn + k < N_loc; ++k) dst[k] = sm.u.smC_bf[r][c8 * 8 + k];
        }
    }
}

// ============================================================================
// 7. Startup Dynamic SMEM Registration (Call once outside CUDA Graph capture!)
// ============================================================================
inline void init_prefill_tma_kernel_attributes() noexcept {
    ensure_dyn_smem_attr(
        rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, true, false, true, true, true>,
        sizeof(SmemTmaDense<128, 128, 64, 3>));
    ensure_dyn_smem_attr(
        rt_tma_256t_dense_kernel<128, 256, 128, 2, 1, true, true, false, false, false>,
        sizeof(SmemTmaDense<128, 256, 128, 2>));
    ensure_dyn_smem_attr(
        rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, false, false, false, false, false>,
        sizeof(SmemTmaDense<128, 128, 64, 3>));
    ensure_dyn_smem_attr(
        rt_tma_256t_wq_a_wkv_kernel<128, 64, 3, 2>,
        sizeof(SmemTmaDense<128, 128, 64, 3>));
    ensure_dyn_smem_attr(
        rt_tma_256t_wq_a_wkv_kernel<256, 128, 2, 1>,
        sizeof(SmemTmaDense<128, 256, 128, 2>));
    ensure_dyn_smem_attr(
        rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<>,
        sizeof(SmemTmaDense<128, 128, 128, 2>));
    ensure_dyn_smem_attr(
        rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<>,
        sizeof(SmemTmaWsWob128x128x128_S3));
    ensure_dyn_smem_attr(
        rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<>,
        sizeof(SmemTmaWobZeroWS));
    ensure_dyn_smem_attr(
        rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<2>,
        sizeof(SmemTmaDense<128, 128, 128, 2>));
    ensure_dyn_smem_attr(
        rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<2>,
        sizeof(SmemTmaWsWob128x128x128_S3));
    ensure_dyn_smem_attr(
        rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<2>,
        sizeof(SmemTmaWobZeroWS));
    ensure_dyn_smem_attr(
        rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel,
        sizeof(SmemTmaSharedW1W3_128x128x128_S2));
}

// ============================================================================
// 8. Production Drop-In Try-Launchers (Return false -> caller runs baseline)
// ============================================================================
inline bool try_launch_wq_b_rope_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* Q_out,
    const int32_t* positions, const float* freqs32,
    int M, int N, int K, int w_row_off, cudaStream_t stream,
    int mode_override = -999
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    if (!should_use_tma_for_shape(TmaShapeKind::WqBRope, mode, M, N, K, (w_row_off & 31) == 0)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), K, reinterpret_cast<uintptr_t>(W_fp8), K)) return false;

    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(K), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(w_row_off + N), static_cast<uint64_t>(K), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;

    constexpr size_t kSmem = sizeof(SmemTmaDense<128, 128, 64, 3>);
    auto* kfn = rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, true, false, true, true, true>;
    ensure_dyn_smem_attr(kfn, kSmem);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    kfn<<<grid, 256, kSmem, stream>>>(
        tmapA, tmapB, A_scale, W_scale, Q_out, M, N, K,
        w_row_off, 0, K, K, 0, N, 0, 0, nullptr, nullptr, false, positions, freqs32);
    return true;
}

inline bool try_launch_wo_a_quant_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    uint8_t* C_fp8_out, uint8_t* C_sc_out,
    int M, int N_per_grp, int K_per_grp, int num_groups,
    int a_row_stride, int a_group_off, int c_row_stride, int c_group_off,
    int w_row_off, int w_group_row_stride, cudaStream_t stream,
    bool a_evict_first = false,
    int mode_override = -999
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    const bool extra = !a_evict_first && num_groups >= 1 &&
                       ((a_group_off & 127) == 0) && ((w_row_off & 31) == 0) && ((w_group_row_stride & 31) == 0);
    if (!should_use_tma_for_shape(TmaShapeKind::WoAQuant, mode, M, N_per_grp, K_per_grp, extra)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), a_row_stride, reinterpret_cast<uintptr_t>(W_fp8), K_per_grp)) return false;

    const uint64_t w_rows = static_cast<uint64_t>(w_row_off + (num_groups - 1) * w_group_row_stride + N_per_grp);
    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(a_row_stride), static_cast<uint64_t>(M), static_cast<uint64_t>(a_row_stride), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(K_per_grp),    w_rows,                   static_cast<uint64_t>(K_per_grp),    128u, 256u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;

    constexpr size_t kSmem = sizeof(SmemTmaDense<128, 256, 128, 2>);
    auto* kfn = rt_tma_256t_dense_kernel<128, 256, 128, 2, 1, true, true, false, false, false>;
    ensure_dyn_smem_attr(kfn, kSmem);
    const dim3 grid((N_per_grp + 255) / 256, (M + 127) / 128, num_groups);
    kfn<<<grid, 256, kSmem, stream>>>(
        tmapA, tmapB, A_scale, W_scale, nullptr, M, N_per_grp, K_per_grp,
        w_row_off, 0, K_per_grp, a_row_stride, a_group_off, c_row_stride, c_group_off,
        w_group_row_stride, C_fp8_out, C_sc_out, false, nullptr, nullptr);
    return true;
}

// W = 3 takes contiguous input only: A and `wo_b` both hold all `w_cols_stride` columns per row.
template <int W = 4>
inline bool try_launch_wob_canon4_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    __nv_bfloat16* C_bf16,
    int M, int N, int K_slice,
    size_t a_row_stride, size_t a_rank_stride,
    size_t a_sc_row_stride, size_t a_sc_rank_stride,
    int w_cols_stride, int c_row_stride,
    float* d_l2_scratch_6mb,
    cudaStream_t stream,
    int mode_override = -999
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    const size_t k_tot = W != 3 ? static_cast<size_t>(K_slice) * static_cast<size_t>(W) : static_cast<size_t>(w_cols_stride);
    if (W == 3 && (w_cols_stride <= 2 * K_slice || (w_cols_stride & 127) != 0 || (K_slice & 127) != 0)) return false;
    if (W == 2 && (w_cols_stride != 2 * K_slice || (K_slice & 63) != 0)) return false;
    const bool is_contig = (a_row_stride == k_tot) && (a_rank_stride == static_cast<size_t>(K_slice)) &&
                           (static_cast<size_t>(w_cols_stride) == k_tot);
    if (!should_use_tma_for_shape(TmaShapeKind::WoBCanon4, mode, M, N, K_slice, is_contig)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), static_cast<int>(k_tot),
                                    reinterpret_cast<uintptr_t>(W_fp8), w_cols_stride)) return false;

    CUtensorMap tmapA{}, tmapB{};
    if (should_use_wob_regckpt_2s(env_prefill_wob_regckpt(), mode, M, N, K_slice, is_contig)) {
        if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(M), static_cast<uint64_t>(k_tot), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(N), static_cast<uint64_t>(k_tot), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        constexpr size_t kSmem = sizeof(SmemTmaDense<128, 128, 128, 2>);
        ensure_dyn_smem_attr(rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<W>, kSmem);
        const dim3 grid((N + 127) / 128, (M + 127) / 128);
        rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<W><<<grid, 256, kSmem, stream>>>(
            tmapA, tmapB, A_scale, W_scale, C_bf16,
            M, N, K_slice, static_cast<int>(a_sc_row_stride), a_sc_rank_stride,
            w_cols_stride, c_row_stride);
        return true;
    }
    if (d_l2_scratch_6mb != nullptr && (K_slice & 127) == 0) {
        if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(M), static_cast<uint64_t>(k_tot), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(N), static_cast<uint64_t>(k_tot), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
        constexpr size_t kSmem = sizeof(SmemTmaWsWob128x128x128_S3);
        ensure_dyn_smem_attr(rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<W>, kSmem);
        const int total_tiles = ((N + 127) / 128) * ((M + 127) / 128);
        const int n_ctas = std::min(48, total_tiles);
        rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<W><<<n_ctas, 288, kSmem, stream>>>(
            tmapA, tmapB, A_scale, W_scale, C_bf16, d_l2_scratch_6mb,
            M, N, K_slice, static_cast<int>(a_sc_row_stride), a_sc_rank_stride,
            w_cols_stride, c_row_stride);
        return true;
    }

    if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(M), static_cast<uint64_t>(k_tot), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(k_tot), static_cast<uint64_t>(N), static_cast<uint64_t>(k_tot), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    constexpr size_t kSmem = sizeof(SmemTmaWobZeroWS);
    ensure_dyn_smem_attr(rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<W>, kSmem);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<W><<<grid, 256, kSmem, stream>>>(
        tmapA, tmapB, A_scale, W_scale, C_bf16,
        M, N, K_slice, static_cast<int>(a_sc_row_stride), a_sc_rank_stride,
        w_cols_stride, c_row_stride);
    return true;
}

inline bool try_launch_shared_w1w3_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W1_fp8, const uint8_t* W1_scale,
    const uint8_t* W3_fp8, const uint8_t* W3_scale,
    uint8_t* out_fp8, uint8_t* out_scale,
    int M, int N, int K, cudaStream_t stream,
    int mode_override = -999,
    int a_row_stride = 0,
    int a_sc_row_stride = 0
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    const int a_rstride = (a_row_stride > 0) ? a_row_stride : K;
    const int a_sstride = (a_sc_row_stride > 0) ? a_sc_row_stride : (K >> 5);
    if (!should_use_tma_for_shape(TmaShapeKind::SharedW1W3, mode, M, N, K)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), a_rstride, reinterpret_cast<uintptr_t>(W1_fp8), K)) return false;
    if ((reinterpret_cast<uintptr_t>(W3_fp8) & 15u) != 0u) return false;

    CUtensorMap tmapA{}, tmapW1{}, tmapW3{};
    if (!encode_tma_2d_u8_cached(tmapA,  A_fp8,  static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(a_rstride), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapW1, W1_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<uint64_t>(K),         128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapW3, W3_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<uint64_t>(K),         128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;

    constexpr size_t kSmem = sizeof(SmemTmaSharedW1W3_128x128x128_S2);
    ensure_dyn_smem_attr(rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel, kSmem);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    rt_tma_256t_shared_w1w3_128x128_k128_s2_kernel<<<grid, 256, kSmem, stream>>>(
        tmapA, tmapW1, tmapW3, A_scale, W1_scale, W3_scale, out_fp8, out_scale, M, N, K, a_sstride);
    return true;
}

inline bool try_launch_dense_fp32_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* W_fp8, const uint8_t* W_scale,
    void* C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int c_row_stride,
    bool c_evict_last, cudaStream_t stream,
    int mode_override = -999,
    bool out_bf16 = false // rounds the same sums to BF16
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    const bool extra = ((w_row_off & 31) == 0) && ((w_col_off & 63) == 0) && ((a_row_stride & 63) == 0);
    if (!should_use_tma_for_shape(TmaShapeKind::DenseFp32, mode, M, N, K, extra)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), a_row_stride, reinterpret_cast<uintptr_t>(W_fp8), w_cols_stride)) return false;

    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, A_fp8, static_cast<uint64_t>(a_row_stride),  static_cast<uint64_t>(M),           static_cast<uint64_t>(a_row_stride),  64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, static_cast<uint64_t>(w_cols_stride), static_cast<uint64_t>(w_row_off+N), static_cast<uint64_t>(w_cols_stride), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;

    constexpr size_t kSmem = sizeof(SmemTmaDense<128, 128, 64, 3>);
    auto* kfn = out_bf16 ? rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, true, false, false, false, false>
                         : rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, false, false, false, false, false>;
    ensure_dyn_smem_attr(kfn, kSmem);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    kfn<<<grid, 256, kSmem, stream>>>(
        tmapA, tmapB, A_scale, W_scale, C_out, M, N, K,
        w_row_off, w_col_off, w_cols_stride, a_row_stride, 0, c_row_stride, 0, 0,
        nullptr, nullptr, c_evict_last, nullptr, nullptr);
    return true;
}

inline bool try_launch_wq_a_wkv_tma(
    const uint8_t* A_fp8, const uint8_t* A_scale,
    const uint8_t* Wqa_fp8, const uint8_t* Wqa_scale, __nv_bfloat16* C_qa_out, int N_qa,
    const uint8_t* Wkv_fp8, const uint8_t* Wkv_scale, __nv_bfloat16* C_kv_out, int N_kv,
    int M, int K, cudaStream_t stream,
    int mode_override = -999
) {
    const int mode = (mode_override == -999) ? env_prefill_tma_mode() : mode_override;
    const bool extra = (N_qa > 0) && (N_kv > 0) && ((N_qa & 127) == 0) && ((N_kv & 127) == 0);
    if (!should_use_tma_for_shape(TmaShapeKind::WqAWkv, mode, M, N_qa + N_kv, K, extra)) return false;
    if (!ptr_and_stride_tma_aligned(reinterpret_cast<uintptr_t>(A_fp8), K, reinterpret_cast<uintptr_t>(Wqa_fp8), K)) return false;
    if ((reinterpret_cast<uintptr_t>(Wkv_fp8) & 15u) != 0u) return false;

    const bool use_256x128 = (M >= 2048) && ((N_qa & 255) == 0) && ((N_kv & 255) == 0) && ((K & 127) == 0);
    CUtensorMap tmapA{}, tmapB_qa{}, tmapB_kv{};
    if (use_256x128) {
        if (!encode_tma_2d_u8_cached(tmapA,    A_fp8,   static_cast<uint64_t>(K), static_cast<uint64_t>(M),    static_cast<uint64_t>(K), 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB_qa, Wqa_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N_qa), static_cast<uint64_t>(K), 128u, 256u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB_kv, Wkv_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N_kv), static_cast<uint64_t>(K), 128u, 256u, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
        constexpr size_t kSmem = sizeof(SmemTmaDense<128, 256, 128, 2>);
        auto* kfn = rt_tma_256t_wq_a_wkv_kernel<256, 128, 2, 1>;
        ensure_dyn_smem_attr(kfn, kSmem);
        const dim3 grid((N_qa + N_kv) / 256, (M + 127) / 128);
        kfn<<<grid, 256, kSmem, stream>>>(
            tmapA, tmapB_qa, tmapB_kv, A_scale, Wqa_scale, Wkv_scale, C_qa_out, C_kv_out, M, N_qa, N_kv, K);
        return true;
    }

    if (!encode_tma_2d_u8_cached(tmapA,    A_fp8,   static_cast<uint64_t>(K), static_cast<uint64_t>(M),    static_cast<uint64_t>(K), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB_qa, Wqa_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N_qa), static_cast<uint64_t>(K), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB_kv, Wkv_fp8, static_cast<uint64_t>(K), static_cast<uint64_t>(N_kv), static_cast<uint64_t>(K), 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
    constexpr size_t kSmem = sizeof(SmemTmaDense<128, 128, 64, 3>);
    auto* kfn = rt_tma_256t_wq_a_wkv_kernel<128, 64, 3, 2>;
    ensure_dyn_smem_attr(kfn, kSmem);
    const dim3 grid((N_qa + N_kv) / 128, (M + 127) / 128);
    kfn<<<grid, 256, kSmem, stream>>>(
        tmapA, tmapB_qa, tmapB_kv, A_scale, Wqa_scale, Wkv_scale, C_qa_out, C_kv_out, M, N_qa, N_kv, K);
    return true;
}

#endif // defined(__CUDACC__)

} // namespace ds41::prefill_tma
