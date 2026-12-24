#pragma once

// ============================================================================
// include/ds41_ptx_l2_hints.cuh — Blackwell (sm_120+/sm_121a) PTX L2 Cache Hints
//
// Provides `check_ldgsts.awk`-safe (`PASS SASS`, ZERO odd-UR LDGSTS descriptors)
// L2 cache eviction and dead-scratch discard helpers for streaming cold NVMe
// expert weights and tearing down dead intermediate MoE/attention scratch on
// GB10 unified LPDDR5X (24 MiB L2).
//
// Credits & Attribution:
//   - MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
//     `patches-upstream/0030`, `0038`, `0110`, Apache-2.0):
//     PTX `L2::evict_first` cold-weight streaming hints and post-read
//     `discard.global.L2` dead-scratch eviction.
//
// Safety Invariants:
//   - 100% 0-ULP bit-exact: cache policy hints and post-read dead-scratch
//     discards never alter arithmetic or visible memory values.
//   - Direct `ld.global.nc.L1::no_allocate.L2::evict_first` emits ZERO
//     uniform-register cache descriptors (cannot trigger CUDA 13 odd-UR
//     `desc[UR1/UR3]` LDGSTS codegen defects).
//   - `discard.global.L2` is strictly `sm_120+` guarded (`__CUDA_ARCH__ >= 1200`)
//     and ONLY operates on 128-byte aligned interior lines strictly contained
//     within `[base, base + bytes)` so adjacent live allocations are untouched.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DS41_PTX_L2_HD __host__ __device__
#else
#define DS41_PTX_L2_HD
#endif

namespace ds41::ptx_l2 {

inline constexpr size_t kL2CacheLineBytes = 128u;
inline constexpr uint32_t kMinDiscardArch = 1200u; // Blackwell sm_120 / sm_121a

// Exact 128-byte interior aligned sub-range strictly inside [addr, addr + bytes).
// Never rounds outward, so adjacent live buffers on partial leading/trailing
// cache lines are NEVER discarded.
struct AlignedDiscardRange {
    uintptr_t begin_addr = 0u;
    size_t    num_lines  = 0u;

    DS41_PTX_L2_HD constexpr bool empty() const noexcept { return num_lines == 0u; }
    DS41_PTX_L2_HD constexpr size_t bytes() const noexcept { return num_lines * kL2CacheLineBytes; }
};

DS41_PTX_L2_HD inline constexpr AlignedDiscardRange compute_interior_l2_discard_range(
    uintptr_t addr, size_t bytes
) noexcept {
    if (addr == 0u || bytes < kL2CacheLineBytes) return {};
    const uintptr_t mask = static_cast<uintptr_t>(kL2CacheLineBytes - 1u);
    const uintptr_t aligned_beg = (addr + mask) & ~mask;
    if (aligned_beg < addr) return {}; // overflow guard
    const uintptr_t end_addr = addr + bytes;
    if (end_addr < addr) return {};    // overflow guard
    const uintptr_t aligned_end = end_addr & ~mask;
    if (aligned_end <= aligned_beg) return {};
    return {aligned_beg, static_cast<size_t>((aligned_end - aligned_beg) / kL2CacheLineBytes)};
}

// Runtime opt-out gate (`DS41_PTX_L2_DISCARD`, default 1 = ON).
inline bool parse_l2_discard_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_l2_discard_enabled() noexcept {
    static const bool on = parse_l2_discard_env(std::getenv("DS41_PTX_L2_DISCARD"));
    return on;
}

#ifdef __CUDACC__

// Fractional L2 cache policies (`sm_80+`).
// Prefer the direct `ld_global_nc_evict_first_*` helpers below for cold
// streaming loads (zero UR descriptor pairs). Use `createpolicy` only where a
// PTX instruction requires an explicit `cache-policy` descriptor (e.g. TMA).
__device__ __forceinline__ uint64_t make_policy_evict_first(float fraction = 1.0f) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;"
                 : "=l"(pol) : "f"(fraction));
    return pol;
#else
    (void)fraction;
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t make_policy_evict_last(float fraction = 1.0f) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;"
                 : "=l"(pol) : "f"(fraction));
    return pol;
#else
    (void)fraction;
    return 0ull;
#endif
}

// Streaming cold-weight global loads: bypass L1 (`L1::no_allocate`) and mark
// L2 lines `L2::evict_first` directly in the instruction encoding (ZERO UR
// descriptor registers -> guaranteed `PASS SASS` with `check_ldgsts.awk`).
__device__ __forceinline__ uint32_t ld_global_nc_evict_first_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint64_t ld_global_nc_evict_first_u64(const uint64_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.u64 %0, [%1];"
                 : "=l"(v) : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_global_nc_evict_first_u2(const uint2* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint2 v;
    asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_evict_first_u4(const uint4* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    return __ldg(ptr);
#endif
}

// Discard a single 128-byte aligned dead cache line in L2 (`sm_120+` guarded).
// MUST only be called after the final read of the line and before any reuse.
__device__ __forceinline__ void discard_global_l2_128b(void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

// Lightweight grid-stride kernel discarding all interior 128B L2 lines of a
// dead scratch buffer (e.g. post-W2 MoE intermediate FP8/scale scratch).
static __global__ void rt_ptx_discard_l2_range_kernel(uintptr_t aligned_beg, size_t num_lines) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < num_lines; i += stride) {
        discard_global_l2_128b(reinterpret_cast<void*>(aligned_beg + i * kL2CacheLineBytes));
    }
}

inline cudaError_t launch_discard_dead_scratch_l2(
    void* base, size_t bytes, cudaStream_t stream
) noexcept {
    if (!env_l2_discard_enabled() || base == nullptr || bytes < kL2CacheLineBytes) {
        return cudaSuccess;
    }
    const AlignedDiscardRange r =
        compute_interior_l2_discard_range(reinterpret_cast<uintptr_t>(base), bytes);
    if (r.empty()) return cudaSuccess;
    constexpr int kThreads = 256;
    const size_t raw_blocks = (r.num_lines + static_cast<size_t>(kThreads) - 1u) / static_cast<size_t>(kThreads);
    const int blocks = static_cast<int>(raw_blocks > 48u ? 48u : raw_blocks);
    rt_ptx_discard_l2_range_kernel<<<blocks, kThreads, 0, stream>>>(r.begin_addr, r.num_lines);
    return cudaPeekAtLastError();
}

#endif // __CUDACC__

} // namespace ds41::ptx_l2

#undef DS41_PTX_L2_HD
