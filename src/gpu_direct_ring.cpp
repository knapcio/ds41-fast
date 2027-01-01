#include "ds41_gpu_direct_ring.hpp"
#include "ds41_roce_td_verbs.hpp"
#include "ds41_ring4_paired_rs.hpp"
#include "ds41_arm64_wfet.hpp"
#include "ds41_gb10_affinity.hpp"
#include "ds41_pinned_mlock.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_tp3_moe_2wave.hpp"

#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#if defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#if defined(__has_include)
#if __has_include(<cuda.h>)
#include <cuda.h>
#define DS41_RING_HAS_CUDA_H 1
#endif
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>
#define DS41_RING_HAS_CUDART_H 1
#endif
#endif
#endif

namespace ds41::comm {

namespace {

inline size_t align_up(size_t val, size_t align) noexcept {
    if (align == 0u) return val;
    const size_t rem = val % align;
    return (rem == 0u) ? val : (val + (align - rem));
}

inline bool safe_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool safe_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool pin_proxy_thread(int core_id, int sched_fifo_prio) noexcept {
    if (core_id < 0) return false;
#if defined(__linux__)
    if (core_id >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
        return false;
    }
    if (sched_fifo_prio > 0) {
        (void)ds41::sched_guard::elevate_current_thread_sched_fifo_guarded(
            "ds41_ring", core_id, sched_fifo_prio);
    }
    return true;
#else
    (void)sched_fifo_prio;
    return false;
#endif
}

#if defined(__linux__) && defined(DS41_RING_HAS_CUDA_H) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12020)
struct CudaVmmApi {
    void* lib = nullptr;
    using FnInit             = CUresult (*)(unsigned int);
    using FnPrimaryCtxRetain = CUresult (*)(CUcontext*, CUdevice);
    using FnCtxGetCurrent    = CUresult (*)(CUcontext*);
    using FnCtxSetCurrent    = CUresult (*)(CUcontext);
    using FnGetGranularity   = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnCreate           = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnAddrReserve      = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnMap              = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnSetAccess        = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using FnUnmap            = CUresult (*)(CUdeviceptr, size_t);
    using FnRelease          = CUresult (*)(CUmemGenericAllocationHandle);
    using FnAddrFree         = CUresult (*)(CUdeviceptr, size_t);

    FnInit             cuInit_fn                   = nullptr;
    FnPrimaryCtxRetain cuDevicePrimaryCtxRetain_fn = nullptr;
    FnCtxGetCurrent    cuCtxGetCurrent_fn          = nullptr;
    FnCtxSetCurrent    cuCtxSetCurrent_fn          = nullptr;
    FnGetGranularity   cuMemGetGran_fn             = nullptr;
    FnCreate           cuMemCreate_fn              = nullptr;
    FnAddrReserve      cuMemAddrReserve_fn         = nullptr;
    FnMap              cuMemMap_fn                 = nullptr;
    FnSetAccess        cuMemSetAccess_fn           = nullptr;
    FnUnmap            cuMemUnmap_fn               = nullptr;
    FnRelease          cuMemRelease_fn             = nullptr;
    FnAddrFree         cuMemAddrFree_fn            = nullptr;
    bool               ready                       = false;

    CudaVmmApi() {
        lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        cuInit_fn                   = reinterpret_cast<FnInit>(::dlsym(lib, "cuInit"));
        cuDevicePrimaryCtxRetain_fn = reinterpret_cast<FnPrimaryCtxRetain>(::dlsym(lib, "cuDevicePrimaryCtxRetain"));
        cuCtxGetCurrent_fn          = reinterpret_cast<FnCtxGetCurrent>(::dlsym(lib, "cuCtxGetCurrent"));
        cuCtxSetCurrent_fn          = reinterpret_cast<FnCtxSetCurrent>(::dlsym(lib, "cuCtxSetCurrent"));
        cuMemGetGran_fn             = reinterpret_cast<FnGetGranularity>(::dlsym(lib, "cuMemGetAllocationGranularity"));
        cuMemCreate_fn              = reinterpret_cast<FnCreate>(::dlsym(lib, "cuMemCreate"));
        cuMemAddrReserve_fn         = reinterpret_cast<FnAddrReserve>(::dlsym(lib, "cuMemAddressReserve"));
        cuMemMap_fn                 = reinterpret_cast<FnMap>(::dlsym(lib, "cuMemMap"));
        cuMemSetAccess_fn           = reinterpret_cast<FnSetAccess>(::dlsym(lib, "cuMemSetAccess"));
        cuMemUnmap_fn               = reinterpret_cast<FnUnmap>(::dlsym(lib, "cuMemUnmap"));
        cuMemRelease_fn             = reinterpret_cast<FnRelease>(::dlsym(lib, "cuMemRelease"));
        cuMemAddrFree_fn            = reinterpret_cast<FnAddrFree>(::dlsym(lib, "cuMemAddressFree"));
        ready = (cuCtxGetCurrent_fn && cuMemGetGran_fn && cuMemCreate_fn &&
                 cuMemAddrReserve_fn && cuMemMap_fn && cuMemSetAccess_fn &&
                 cuMemUnmap_fn && cuMemRelease_fn && cuMemAddrFree_fn);
    }

    static const CudaVmmApi& instance() {
        static const CudaVmmApi api;
        return api;
    }
};
#endif

inline uint64_t fnv1a_mix_u64(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t encode_direct_wr_id(uint32_t slot_idx, uint64_t seq) noexcept {
    return (static_cast<uint64_t>(slot_idx & 0x3u) << 60) | (seq & 0x0FFFFFFFFFFFFFFFull);
}

inline uint32_t decode_direct_wr_slot(uint64_t wr_id) noexcept {
    return static_cast<uint32_t>((wr_id >> 60) & 0x3ull);
}

} // namespace

// ============================================================================
// Single-Pass Fused 0-ULP Bit-Exact 4-Way FP32 Sum -> RNE BF16 Pack
//
// Computes `dst[i] = float_to_bf16_rn((r0[i] + r1[i]) + (r2[i] + r3[i]))` in
// registers with ZERO intermediate `rs_own_f32_scratch_` write/read traffic:
//   - Preserves exact canonical FP32 parenthesization `((r0 + r1) + (r2 + r3))`
//   - Bit-exact IEEE-754 RNE BF16 rounding across ALL 2^32 FP32 bit patterns
//     (+-0, subnormals, exact ties-to-even, max-finite->Inf, +-Inf, sNaN/qNaN
//     -> canonical 0x7FFF matching `float_to_bf16_rn` and CUDA `__float2bfloat16_rn`)
//   - 16-element ARM64 NEON loop, rounding eight independent sums at once
// ============================================================================
namespace {
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
inline uint16x8_t pack_f32_sums_to_bf16_neon(uint16x8_t a, uint16x8_t b) noexcept {
    const uint16x8_t hi = vuzp2q_u16(a, b);
    const uint16x8_t lo = vuzp1q_u16(a, b);
    // RNE increments for lo > half, or lo == half with an odd retained
    // bit. ORing that bit into lo only changes the comparison at a tie.
    // Subtracting a true comparison mask (0xffff) increments by one.
    const uint16x8_t odd = vandq_u16(hi, vdupq_n_u16(1));
    const uint16x8_t up = vcgtq_u16(vorrq_u16(lo, odd), vdupq_n_u16(0x8000));
    // These are FADD results. Even a signaling NaN with only low
    // payload bits is quiet here, so its high half distinguishes it
    // from infinity. Test before rounding (a NaN can carry out).
    const uint16x8_t qnan = vdupq_n_u16(0x7fff);
    const uint16x8_t nan = vcgtq_u16(vandq_u16(hi, qnan), vdupq_n_u16(0x7f80));
    return vbslq_u16(nan, qnan, vsubq_u16(hi, up));
}
#endif

// Exact IEEE-754 RNE FP32 pair sum `dst[i] = a[i] + b[i]` (supports in-place `dst == a` or `dst == b`).
// Preserves exact canonical (r0 + r1) / (r2 + r3) operand order including NaN payloads.
inline void add2_f32_rn(const float* a, const float* b, float* dst, size_t n) noexcept {
    size_t i = 0u;
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    for (; i + 16u <= n; i += 16u) {
        const float32x4_t s0 = vaddq_f32(vld1q_f32(a + i),       vld1q_f32(b + i));
        const float32x4_t s1 = vaddq_f32(vld1q_f32(a + i + 4u),  vld1q_f32(b + i + 4u));
        const float32x4_t s2 = vaddq_f32(vld1q_f32(a + i + 8u),  vld1q_f32(b + i + 8u));
        const float32x4_t s3 = vaddq_f32(vld1q_f32(a + i + 12u), vld1q_f32(b + i + 12u));
        vst1q_f32(dst + i,       s0);
        vst1q_f32(dst + i + 4u,  s1);
        vst1q_f32(dst + i + 8u,  s2);
        vst1q_f32(dst + i + 12u, s3);
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

// Final step of relay-free Paired-RS: forms exact canonical `((r0 + r1) + (r2 + r3))` -> RNE BF16
// from own pair `(own_lo, own_hi)` and pre-summed opposite pair `cross_sum`.
inline void add_pair_and_cross_f32_to_bf16_rn(
    const float* own_lo, const float* own_hi, const float* cross_sum,
    bool own_is_01, uint16_t* __restrict__ dst, size_t n
) noexcept {
    size_t i = 0u;
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    const auto sum = [&](size_t j) {
        const float32x4_t s_own = vaddq_f32(vld1q_f32(own_lo + j), vld1q_f32(own_hi + j));
        const float32x4_t s_crs = vld1q_f32(cross_sum + j);
        const float32x4_t tot   = own_is_01 ? vaddq_f32(s_own, s_crs) : vaddq_f32(s_crs, s_own);
        return vreinterpretq_u16_f32(tot);
    };
    for (; i + 16u <= n; i += 16u) {
        vst1q_u16(dst + i,      pack_f32_sums_to_bf16_neon(sum(i),      sum(i + 4u)));
        vst1q_u16(dst + i + 8u, pack_f32_sums_to_bf16_neon(sum(i + 8u), sum(i + 12u)));
    }
    if (i + 8u <= n) {
        vst1q_u16(dst + i, pack_f32_sums_to_bf16_neon(sum(i), sum(i + 4u)));
        i += 8u;
    }
    if (i + 4u <= n) {
        const uint16x8_t a = sum(i);
        vst1_u16(dst + i, vget_low_u16(pack_f32_sums_to_bf16_neon(a, a)));
        i += 4u;
    }
#endif
    for (; i < n; ++i) {
        const float s_own = own_lo[i] + own_hi[i];
        const float tot   = own_is_01 ? (s_own + cross_sum[i]) : (cross_sum[i] + s_own);
        dst[i] = float_to_bf16_rn(tot);
    }
}

template <int World>
void add_ranks_f32_to_bf16_rn(
    const float* r0, const float* r1, [[maybe_unused]] const float* r2, [[maybe_unused]] const float* r3,
    uint16_t* __restrict__ dst, size_t n
) noexcept {
    static_assert(World == 4 || World == 3 || World == 2);
    size_t i = 0u;
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    const auto sum = [&](size_t j) {
        const float32x4_t s01 = vaddq_f32(vld1q_f32(r0 + j), vld1q_f32(r1 + j));
        if constexpr (World == 2) {
            return vreinterpretq_u16_f32(s01);
        } else {
            float32x4_t rest = vld1q_f32(r2 + j);
            if constexpr (World == 4) rest = vaddq_f32(rest, vld1q_f32(r3 + j));
            return vreinterpretq_u16_f32(vaddq_f32(s01, rest));
        }
    };
    for (; i + 16u <= n; i += 16u) {
        vst1q_u16(dst + i, pack_f32_sums_to_bf16_neon(sum(i), sum(i + 4u)));
        vst1q_u16(dst + i + 8u, pack_f32_sums_to_bf16_neon(sum(i + 8u), sum(i + 12u)));
    }
    if (i + 8u <= n) {
        vst1q_u16(dst + i, pack_f32_sums_to_bf16_neon(sum(i), sum(i + 4u)));
        i += 8u;
    }
    if (i + 4u <= n) {
        const uint16x8_t a = sum(i);
        vst1_u16(dst + i, vget_low_u16(pack_f32_sums_to_bf16_neon(a, a)));
        i += 4u;
    }
#endif
    for (; i < n; ++i) {
        const float s01 = r0[i] + r1[i];
        if constexpr (World == 2) dst[i] = float_to_bf16_rn(s01);
        else if constexpr (World == 4) dst[i] = float_to_bf16_rn(s01 + (r2[i] + r3[i]));
        else dst[i] = float_to_bf16_rn(s01 + r2[i]);
    }
}
} // namespace

void ds41_ring_add_ranks_f32_to_bf16_rn(
    const float* const r[4], int world, size_t off, uint16_t* dst, size_t n
) noexcept {
    if (world == 2) add_ranks_f32_to_bf16_rn<2>(r[0] + off, r[1] + off, nullptr, nullptr, dst + off, n);
    else if (world == 3) add_ranks_f32_to_bf16_rn<3>(r[0] + off, r[1] + off, r[2] + off, nullptr, dst + off, n);
    else add_ranks_f32_to_bf16_rn<4>(r[0] + off, r[1] + off, r[2] + off, r[3] + off, dst + off, n);
}

void ds41_ring_add4_f32_to_bf16_rn(
    const float* r0, const float* r1, const float* r2, const float* r3, uint16_t* __restrict__ dst, size_t n
) noexcept {
    add_ranks_f32_to_bf16_rn<4>(r0, r1, r2, r3, dst, n);
}

// ============================================================================
// GpuDirectRingAllocator
// ============================================================================
GpuDirectRingAllocator::~GpuDirectRingAllocator() {
    release();
}

const char* GpuDirectRingAllocator::backend_name(RingAllocBackend b) noexcept {
    switch (b) {
        case RingAllocBackend::CU_MEM_HOST_NUMA: return "cuMemCreate(HOST_NUMA)";
        case RingAllocBackend::CUDA_HOST_MAPPED: return "cudaHostAllocMapped";
        case RingAllocBackend::POSIX_MEMALIGN:   return "posix_memalign";
        case RingAllocBackend::NONE:
        default:                                 return "none";
    }
}

bool GpuDirectRingAllocator::allocate_raw(
    size_t bytes,
    int gpu_device_id,
    int host_numa_id,
    bool prefer_vmm,
    bool allow_cuda_mapped,
    bool allow_posix,
    GpuDirectRingAllocation& out
) {
    out = GpuDirectRingAllocation{};
    if (bytes == 0u) return false;

    const size_t page_bytes = align_up(bytes, kGpuDirectRingPageAlign);

    // 1. Primary GB10 path: cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)
#if defined(__linux__) && defined(DS41_RING_HAS_CUDA_H) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12020)
    if (prefer_vmm) {
        const CudaVmmApi& api = CudaVmmApi::instance();
        if (api.ready) {
            static std::once_flag cu_init_once;
            std::call_once(cu_init_once, [&api]() {
#if defined(__CUDACC__) || (defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
                (void)cudaFree(0);
#endif
                if (api.cuInit_fn) {
                    (void)api.cuInit_fn(0u);
                }
            });

            CUcontext cur_ctx = nullptr;
            if (api.cuCtxGetCurrent_fn(&cur_ctx) != CUDA_SUCCESS || cur_ctx == nullptr) {
                if (api.cuDevicePrimaryCtxRetain_fn && api.cuCtxSetCurrent_fn) {
                    CUcontext prim_ctx = nullptr;
                    if (api.cuDevicePrimaryCtxRetain_fn(&prim_ctx, static_cast<CUdevice>(gpu_device_id)) == CUDA_SUCCESS &&
                        prim_ctx != nullptr &&
                        api.cuCtxSetCurrent_fn(prim_ctx) == CUDA_SUCCESS) {
                        cur_ctx = prim_ctx;
                    }
                }
            }

            if (cur_ctx != nullptr) {
                int resolved_numa = host_numa_id;
#if (defined(__CUDACC__) || (defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12020)
                if (resolved_numa <= 0) {
                    int queried_numa = -1;
                    if (cudaDeviceGetAttribute(&queried_numa, cudaDevAttrHostNumaId, gpu_device_id) == cudaSuccess &&
                        queried_numa >= 0) {
                        resolved_numa = queried_numa;
                    }
                }
#endif
                CUmemAllocationProp prop{};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
                prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                prop.location.id = resolved_numa;

                size_t gran = 0u;
                if (api.cuMemGetGran_fn(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
                    gran > 0u) {
                    const size_t aligned = align_up(page_bytes, gran);
                    CUmemGenericAllocationHandle handle = 0;
                    CUdeviceptr dptr = 0;
                    if (api.cuMemCreate_fn(&handle, aligned, &prop, 0ull) == CUDA_SUCCESS) {
                        if (api.cuMemAddrReserve_fn(&dptr, aligned, gran, 0, 0ull) == CUDA_SUCCESS) {
                            if (api.cuMemMap_fn(dptr, aligned, 0u, handle, 0ull) == CUDA_SUCCESS) {
                                CUmemAccessDesc descs[2]{};
                                descs[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                                descs[0].location.id   = resolved_numa;
                                descs[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                                descs[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                                descs[1].location.id   = gpu_device_id;
                                descs[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                                CUresult sr = api.cuMemSetAccess_fn(dptr, aligned, descs, 2u);
                                if (sr != CUDA_SUCCESS) {
                                    descs[0].location.type = CU_MEM_LOCATION_TYPE_HOST;
                                    descs[0].location.id   = 0;
                                    sr = api.cuMemSetAccess_fn(dptr, aligned, descs, 2u);
                                }
                                if (sr == CUDA_SUCCESS) {
                                    void* ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
                                    out.host_ptr      = ptr;
                                    out.dev_ptr       = ptr;
                                    out.total_bytes   = bytes;
                                    out.aligned_bytes = aligned;
                                    out.vmm_handle    = static_cast<uint64_t>(handle);
                                    out.backend       = RingAllocBackend::CU_MEM_HOST_NUMA;
                                    return true;
                                }
                                (void)api.cuMemUnmap_fn(dptr, aligned);
                            }
                            (void)api.cuMemAddrFree_fn(dptr, aligned);
                        }
                        (void)api.cuMemRelease_fn(handle);
                    }
                }
            }
        }
    }
#else
    (void)gpu_device_id;
    (void)host_numa_id;
    (void)prefer_vmm;
#endif

    // 2. Fallback 1: cudaHostAlloc(..., cudaHostAllocMapped) when CUDA runtime is linked
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
    if (allow_cuda_mapped) {
        void* hptr = nullptr;
        void* dptr = nullptr;
        if (cudaHostAlloc(&hptr, page_bytes, cudaHostAllocMapped) == cudaSuccess && hptr != nullptr) {
            if (cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess && dptr != nullptr) {
                out.host_ptr      = hptr;
                out.dev_ptr       = dptr;
                out.total_bytes   = bytes;
                out.aligned_bytes = page_bytes;
                out.vmm_handle    = 0ull;
                out.backend       = RingAllocBackend::CUDA_HOST_MAPPED;
                (void)ds41::pinned_mlock::maybe_mlock_before_register(
                    hptr, page_bytes, "gpu_direct_ring_cuda", /*read_only=*/false);
                return true;
            }
            (void)cudaFreeHost(hptr);
        }
    }
#else
    (void)allow_cuda_mapped;
#endif

    // 3. Fallback 2: 4096-byte aligned posix_memalign (host-only / macOS / CI)
    if (allow_posix) {
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kGpuDirectRingPageAlign, page_bytes) == 0 && ptr != nullptr) {
            out.host_ptr      = ptr;
            out.dev_ptr       = ptr;
            out.total_bytes   = bytes;
            out.aligned_bytes = page_bytes;
            out.vmm_handle    = 0ull;
            out.backend       = RingAllocBackend::POSIX_MEMALIGN;
            (void)ds41::pinned_mlock::maybe_mlock_before_register(
                ptr, page_bytes, "gpu_direct_ring_posix", /*read_only=*/false);
            return true;
        }
    }

    return false;
}

void GpuDirectRingAllocator::free_raw(GpuDirectRingAllocation& alloc) noexcept {
    if (!alloc.host_ptr) {
        alloc = GpuDirectRingAllocation{};
        return;
    }
    switch (alloc.backend) {
        case RingAllocBackend::CU_MEM_HOST_NUMA:
#if defined(__linux__) && defined(DS41_RING_HAS_CUDA_H) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12020)
        {
            const CudaVmmApi& api = CudaVmmApi::instance();
            if (api.ready) {
                const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(alloc.host_ptr));
                (void)api.cuMemUnmap_fn(dptr, alloc.aligned_bytes);
                (void)api.cuMemAddrFree_fn(dptr, alloc.aligned_bytes);
                (void)api.cuMemRelease_fn(static_cast<CUmemGenericAllocationHandle>(alloc.vmm_handle));
            }
        }
#endif
            break;
        case RingAllocBackend::CUDA_HOST_MAPPED:
            if (ds41::pinned_mlock::pinned_mlock_enabled_from_env()) {
                ds41::pinned_mlock::best_effort_munlock_range(alloc.host_ptr, alloc.aligned_bytes);
            }
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
            (void)cudaFreeHost(alloc.host_ptr);
#endif
            break;
        case RingAllocBackend::POSIX_MEMALIGN:
            if (ds41::pinned_mlock::pinned_mlock_enabled_from_env()) {
                ds41::pinned_mlock::best_effort_munlock_range(alloc.host_ptr, alloc.aligned_bytes);
            }
            std::free(alloc.host_ptr);
            break;
        case RingAllocBackend::NONE:
        default:
            break;
    }
    alloc = GpuDirectRingAllocation{};
}

bool GpuDirectRingAllocator::allocate_ring_slab(const GpuDirectRingSlabConfig& cfg) {
    release();
    if (!ring_world_supported(cfg.world_size) ||
        cfg.rank < 0 || cfg.rank >= cfg.world_size ||
        cfg.slot_tx_bytes == 0u || cfg.slot_rx_bytes == 0u) {
        return false;
    }
    const uint32_t num_peers = static_cast<uint32_t>(cfg.world_size) - 1u;

    const size_t ctrl_bytes = align_up(sizeof(GpuDirectRingControl), kGpuDirectRingPageAlign);
    const size_t tx_stride  = align_up(cfg.slot_tx_bytes, kGpuDirectRingPageAlign);
    const size_t rx_stride  = align_up(cfg.slot_rx_bytes, kGpuDirectRingPageAlign);
    const size_t aux_stride = (cfg.slot_aux_bytes > 0u)
        ? align_up(cfg.slot_aux_bytes, kGpuDirectRingPageAlign)
        : 0u;

    size_t rx_all_peers = 0u;
    size_t per_slot = 0u;
    size_t all_slots = 0u;
    size_t total_bytes = 0u;
    if (!safe_mul_size(rx_stride, num_peers, rx_all_peers) ||
        !safe_add_size(tx_stride, rx_all_peers, per_slot) ||
        !safe_add_size(per_slot, aux_stride, per_slot) ||
        !safe_mul_size(per_slot, kGpuDirectRingSlots, all_slots) ||
        !safe_add_size(ctrl_bytes, all_slots, total_bytes)) {
        return false;
    }

    if (!allocate_raw(total_bytes, cfg.gpu_device_id, cfg.host_numa_id,
                      cfg.prefer_cu_mem_host_numa, cfg.allow_cuda_mapped_fallback,
                      cfg.allow_posix_fallback, slab_)) {
        return false;
    }

    std::memset(slab_.host_ptr, 0, total_bytes);

    auto* base_host = static_cast<uint8_t*>(slab_.host_ptr);
    auto* base_dev  = static_cast<uint8_t*>(slab_.dev_ptr);

    ctrl_host_ = reinterpret_cast<GpuDirectRingControl*>(base_host);
    ctrl_dev_  = reinterpret_cast<GpuDirectRingControl*>(base_dev);

    uint64_t checksum = 14695981039346656037ull;
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(sizeof(GpuDirectRingControl)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(sizeof(GpuDirectRingSlot)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, local_aux_ready_seq)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, peer_rx_flag)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, peer_rx_flag_r1)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, phase_ready_flag)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, gpu_wave_ready_seq)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, local_wave_aux_ready_seq)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, peer_wave_rx_flag)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(offsetof(GpuDirectRingSlot, peer_wave_rx_flag_r1)));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(tx_stride));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(rx_stride));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(aux_stride));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(total_bytes));
    // Strides are page-rounded, but the exact capacities decide per op between Direct-MR and two-sided
    // and place RSAG round 1 in rx_buf. Ranks that differ only there must not bind each other's slab.
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_tx_bytes));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_rx_bytes));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_aux_bytes));
    checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.world_size));

    ctrl_host_->gpu_seq_counter   = cfg.initial_seq;
    ctrl_host_->initial_seq       = cfg.initial_seq;
    ctrl_host_->self_rank         = static_cast<uint32_t>(cfg.rank);
    ctrl_host_->world_size        = static_cast<uint32_t>(cfg.world_size);
    ctrl_host_->num_slots         = kGpuDirectRingSlots;
    ctrl_host_->fault             = 0u;
    ctrl_host_->direct_mr_enabled = 0u;
    ctrl_host_->rsbal_enabled     = 1u;
    ctrl_host_->rsbal_min_bytes   = static_cast<uint64_t>(ring_default_rsbal_min_bytes(cfg.world_size));
    ctrl_host_->slab_bytes        = static_cast<uint64_t>(total_bytes);
    ctrl_host_->layout_checksum   = checksum;

    size_t off = ctrl_bytes;
    for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
        GpuDirectRingSlot& slot = ctrl_host_->slots[s];
        slot.gpu_ready_seq       = cfg.initial_seq;
        slot.rx_consumed_seq     = cfg.initial_seq;
        slot.cpu_done_seq        = cfg.initial_seq;
        slot.send_done_seq       = cfg.initial_seq;
        slot.local_aux_ready_seq = cfg.initial_seq;
        slot.status           = kRingStatusOk;
        slot.last_wire_rounds = 0u;
        slot.op               = GpuDirectRingOp::NONE;
        slot.flags            = kRingFlagNone;
        slot.elem_count       = 0ull;
        slot.dtype_bytes      = 0u;
        slot.reserved0        = 0u;
        for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
            slot.peer_rx_flag[k][0].seq    = cfg.initial_seq;
            slot.peer_rx_flag[k][1].seq    = cfg.initial_seq;
            slot.peer_rx_flag_r1[k][0].seq = cfg.initial_seq;
            slot.peer_rx_flag_r1[k][1].seq = cfg.initial_seq;
            slot.phase_ready_flag[k].seq   = cfg.initial_seq;
            for (uint32_t w = 0u; w < kRingWormholeNumWaves; ++w) {
                slot.peer_wave_rx_flag[k][w][0].seq    = cfg.initial_seq;
                slot.peer_wave_rx_flag[k][w][1].seq    = cfg.initial_seq;
                slot.peer_wave_rx_flag_r1[k][w][0].seq = cfg.initial_seq;
                slot.peer_wave_rx_flag_r1[k][w][1].seq = cfg.initial_seq;
            }
        }
        for (uint32_t w = 0u; w < kRingWormholeNumWaves; ++w) {
            slot.gpu_wave_ready_seq[w].seq       = cfg.initial_seq;
            slot.local_wave_aux_ready_seq[w].seq = cfg.initial_seq;
        }

        slot.tx_buf            = base_host + off;
        slot.dev_tx_buf        = base_dev  + off;
        slot.tx_capacity_bytes = cfg.slot_tx_bytes;
        off += tx_stride;

        for (uint32_t k = 0u; k < num_peers; ++k) { // world 3: rx_buf[2] stays null
            slot.rx_buf[k]     = base_host + off;
            slot.dev_rx_buf[k] = base_dev  + off;
            off += rx_stride;
        }
        slot.rx_capacity_bytes = cfg.slot_rx_bytes;

        if (aux_stride > 0u) {
            slot.aux_buf            = base_host + off;
            slot.dev_aux_buf        = base_dev  + off;
            slot.aux_capacity_bytes = cfg.slot_aux_bytes;
            off += aux_stride;
        } else {
            slot.aux_buf            = nullptr;
            slot.dev_aux_buf        = nullptr;
            slot.aux_capacity_bytes = 0u;
        }
    }

    // Allocate GPU-HBM `GpuRingDevState` mirror via `cudaMalloc` when CUDA runtime
    // is available so all multi-CTA ring kernels read ONLY GPU-L2-cached HBM (zero HOST_NUMA!).
    // Fail closed if GPU device-state allocation/sync fails on a GPU-visible slab so no rank
    // can silently advertise Direct-MR capability while lacking `dev_state_`.
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
    if (!cfg.allow_posix_fallback || slab_.backend != RingAllocBackend::POSIX_MEMALIGN) {
        GpuRingDevState* d_state = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_state), sizeof(GpuRingDevState)) != cudaSuccess ||
            d_state == nullptr) {
            release();
            return false;
        }
        dev_state_ = d_state;
        if (!sync_dev_state()) {
            release();
            return false;
        }
    }
#endif

    return true;
}

bool GpuDirectRingAllocator::sync_dev_state() noexcept {
    if (!ctrl_host_ || !dev_state_) {
        return false;
    }
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
    GpuRingDevState h_ds{};
    const char* trace = std::getenv("DS41_P38A_PROF");
    h_ds.profile_decode_wait = trace && std::strcmp(trace, "1") == 0 && ctrl_host_->self_rank == 0;
    h_ds.p41a_compact_wait = ring_p41a_enabled(std::getenv("DS41_P41A_COMPACT_WAIT"));
    h_ds.gpu_seq_counter   = ring_host_load_acquire(&ctrl_host_->gpu_seq_counter);
    h_ds.initial_seq       = ctrl_host_->initial_seq;
    h_ds.self_rank         = ctrl_host_->self_rank;
    h_ds.fault_cached      = (ring_host_load_acquire_u32(&ctrl_host_->fault) != 0u) ? 1u : 0u;
    h_ds.rsbal_min_bytes   = ctrl_host_->rsbal_min_bytes;
    h_ds.rx_capacity_bytes = static_cast<uint64_t>(ctrl_host_->slots[0].rx_capacity_bytes);
    // Use sentinel 0xFFFFFFFFu so the first GPU kernel after proxy.start() lazily snapshots
    // live `direct_mr_enabled` / `rsbal_enabled` / `rsbal_min_bytes` into HBM once!
    h_ds.direct_mr_enabled = 0xFFFFFFFFu;
    h_ds.rsbal_enabled     = ctrl_host_->rsbal_enabled;
    h_ds.active_seq        = h_ds.gpu_seq_counter;
    h_ds.active_slot_idx   = 0u;
    h_ds.active_op         = static_cast<uint32_t>(GpuDirectRingOp::NONE);
    h_ds.active_M          = 0u;
    h_ds.direct_mr_credit_seq   = h_ds.initial_seq;
    h_ds.direct_mr_credit_claim = h_ds.initial_seq;
    h_ds.active_w0_cols         = 0u;
    for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
        h_ds.tx_buf[s]       = ctrl_host_->slots[s].dev_tx_buf;
        h_ds.aux_buf[s]      = ctrl_host_->slots[s].dev_aux_buf;
        h_ds.slot_op[s]      = static_cast<uint32_t>(ctrl_host_->slots[s].op);
        h_ds.slot_flags[s]   = ctrl_host_->slots[s].flags;
        h_ds.slot_M[s]       = ctrl_host_->slots[s].reserved0;
        h_ds.slot_w0_cols[s] = 0u;
        for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
            h_ds.rx_buf[s][k] = ctrl_host_->slots[s].dev_rx_buf[k];
        }
    }
    return cudaMemcpy(dev_state_, &h_ds, sizeof(GpuRingDevState), cudaMemcpyHostToDevice) == cudaSuccess;
#else
    return false;
#endif
}

void GpuDirectRingAllocator::release() {
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
    if (dev_state_ != nullptr) {
        (void)cudaFree(dev_state_);
        dev_state_ = nullptr;
    }
#else
    dev_state_ = nullptr;
#endif
    free_raw(slab_);
    ctrl_host_ = nullptr;
    ctrl_dev_  = nullptr;
}

// ============================================================================
// InProcessDirect4Fabric & InProcessDirect4Transport
// ============================================================================
InProcessDirect4Fabric::InProcessDirect4Fabric(size_t max_msg_bytes, size_t stripe_threshold)
    : max_msg_bytes_(max_msg_bytes), stripe_threshold_(stripe_threshold) {}

InProcessDirect4Fabric::~InProcessDirect4Fabric() {
    abort_all();
}

int InProcessDirect4Fabric::pair_index(int a, int b) noexcept {
    const int lo = (a < b) ? a : b;
    const int hi = (a < b) ? b : a;
    if (lo == 0 && hi == 1) return 0;
    if (lo == 0 && hi == 2) return 1;
    if (lo == 0 && hi == 3) return 2;
    if (lo == 1 && hi == 2) return 3;
    if (lo == 1 && hi == 3) return 4;
    if (lo == 2 && hi == 3) return 5;
    return -1;
}

void InProcessDirect4Fabric::abort_all() noexcept {
    aborted_.store(true, std::memory_order_release);
    for (int i = 0; i < 6; ++i) {
        std::lock_guard<std::mutex> lk(channels_[i].mtx);
        channels_[i].cv.notify_all();
    }
}

void InProcessDirect4Fabric::reset() noexcept {
    aborted_.store(false, std::memory_order_release);
    for (int i = 0; i < 6; ++i) {
        std::lock_guard<std::mutex> lk(channels_[i].mtx);
        for (int d = 0; d < 2; ++d) {
            channels_[i].dir[d].written    = 0u;
            channels_[i].dir[d].read       = 0u;
            channels_[i].dir[d].wire_bytes = 0u;
            channels_[i].dir[d].seq        = 0u;
            channels_[i].dir[d].buf.clear();
        }
    }
}

bool InProcessDirect4Fabric::post_pair(int src_rank, const RingPeerTransfer& xfer) {
    if (xfer.wire_bytes == 0u) return true;
    if (src_rank < 0 || src_rank >= 4 || xfer.peer_rank < 0 || xfer.peer_rank >= 4 ||
        src_rank == xfer.peer_rank || xfer.wire_bytes > max_msg_bytes_ ||
        xfer.tx_bytes > xfer.wire_bytes || xfer.rx_bytes > xfer.wire_bytes) {
        return false;
    }

    const int idx = pair_index(src_rank, xfer.peer_rank);
    if (idx < 0) return false;
    const int my_side = (src_rank < xfer.peer_rank) ? 0 : 1;

    PairChannel& ch = channels_[idx];
    std::unique_lock<std::mutex> lk(ch.mtx);
    DirMailbox& out = ch.dir[my_side];

    // Wait until peer has consumed our previous message on this directional mailbox
    ch.cv.wait(lk, [&]() {
        return (out.written == out.read) || aborted_.load(std::memory_order_acquire);
    });
    if (aborted_.load(std::memory_order_acquire)) return false;

    out.buf.resize(xfer.wire_bytes);
    if (xfer.tx_bytes > 0u) {
        if (!xfer.tx_ptr) return false;
        std::memcpy(out.buf.data(), xfer.tx_ptr, xfer.tx_bytes);
    }
    if (xfer.wire_bytes > xfer.tx_bytes) {
        std::memset(out.buf.data() + xfer.tx_bytes, 0, xfer.wire_bytes - xfer.tx_bytes);
    }
    out.wire_bytes = xfer.wire_bytes;
    out.seq        = xfer.seq;
    out.written   += 1u;
    ch.cv.notify_all();
    return true;
}

bool InProcessDirect4Fabric::wait_pair(int src_rank, const RingPeerTransfer& xfer) {
    if (xfer.wire_bytes == 0u) return true;
    if (src_rank < 0 || src_rank >= 4 || xfer.peer_rank < 0 || xfer.peer_rank >= 4 ||
        src_rank == xfer.peer_rank) {
        return false;
    }

    const int idx = pair_index(src_rank, xfer.peer_rank);
    if (idx < 0) return false;
    const int peer_side = (src_rank < xfer.peer_rank) ? 1 : 0;

    PairChannel& ch = channels_[idx];
    std::unique_lock<std::mutex> lk(ch.mtx);
    DirMailbox& in = ch.dir[peer_side];

    ch.cv.wait(lk, [&]() {
        return (in.written > in.read) || aborted_.load(std::memory_order_acquire);
    });
    if (aborted_.load(std::memory_order_acquire)) return false;

    // Validate exact wire symmetry (wire_bytes + seq) just like DualRailRoceLink::wait_both!
    if (in.wire_bytes != xfer.wire_bytes || in.seq != xfer.seq) {
        aborted_.store(true, std::memory_order_release);
        ch.cv.notify_all();
        return false;
    }

    if (xfer.rx_bytes > 0u) {
        if (!xfer.rx_ptr) return false;
        std::memcpy(xfer.rx_ptr, in.buf.data(), xfer.rx_bytes);
    }
    in.read += 1u;
    ch.cv.notify_all();
    return true;
}

bool InProcessDirect4Fabric::exchange_pair(int src_rank, const RingPeerTransfer& xfer) {
    return post_pair(src_rank, xfer) && wait_pair(src_rank, xfer);
}

InProcessDirect4Transport::InProcessDirect4Transport(InProcessDirect4Fabric& fabric, int rank, int world) noexcept
    : fabric_(fabric), rank_(rank), world_(world) {}

bool InProcessDirect4Transport::exchange_round(const RingPeerTransfer* xfers, size_t count) {
    if (count == 0u) return true;
    if (!xfers || count > kGpuDirectRingPeers) return false;

    // Validate & order by canonical 1-factorization (TP4: peer = rank^(k+1))
    const RingPeerTransfer* ordered[kGpuDirectRingPeers]{nullptr, nullptr, nullptr};
    for (size_t i = 0u; i < count; ++i) {
        if (xfers[i].wire_bytes == 0u) continue;
        if (xfers[i].peer_rank < 0 || xfers[i].peer_rank >= world_ || xfers[i].peer_rank == rank_) {
            return false;
        }
        const int pidx = ring_peer_index(rank_, xfers[i].peer_rank, world_);
        if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers) || ordered[pidx] != nullptr) {
            return false;
        }
        ordered[pidx] = &xfers[i];
    }

    // Phase 1: Post all 3 peers concurrently (mirrors live RoCE 3-QP post_exchange_full_duplex!)
    for (size_t k = 0u; k < kGpuDirectRingPeers; ++k) {
        if (!ordered[k]) continue;
        if (!fabric_.post_pair(rank_, *ordered[k])) {
            return false;
        }
    }

    // Phase 2: Wait for all 3 peer completions and record 50/50 RSBAL dual-rail & inline telemetry
    uint64_t round_exchanges = 0u;
    uint64_t round_tx = 0u;
    uint64_t round_r0 = 0u;
    uint64_t round_r1 = 0u;
    uint64_t round_inline = 0u;

    for (size_t k = 0u; k < kGpuDirectRingPeers; ++k) {
        if (!ordered[k]) continue;
        const RingPeerTransfer& x = *ordered[k];
        if (!fabric_.wait_pair(rank_, x)) {
            return false;
        }
        size_t r0 = x.wire_bytes, r1 = 0u;
        if (x.dual_rail && x.wire_bytes >= 2u) {
            r0 = x.wire_bytes / 2u;
            r1 = x.wire_bytes - r0;
        }
        round_exchanges += 1u;
        round_tx        += x.wire_bytes;
        round_r0        += r0;
        round_r1        += r1;
        if (x.inline_hint && x.wire_bytes <= kGpuDirectRingInlineMaxBytes) {
            round_inline += 1u;
        }
    }

    if (round_exchanges > 0u) {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        stats_.rounds_completed    += 1u;
        stats_.exchanges_completed += round_exchanges;
        stats_.total_tx_bytes      += round_tx;
        stats_.rail0_tx_bytes      += round_r0;
        stats_.rail1_tx_bytes      += round_r1;
        stats_.inline_tx_count     += round_inline;
    }
    return true;
}

RingTransportStats InProcessDirect4Transport::stats() const noexcept {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    return stats_;
}

// ============================================================================
// GpuDirectRingProxy
// ============================================================================
namespace {

inline uint64_t proxy_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

size_t rsag_env(const char* name, size_t fallback) noexcept {
    const char* s = std::getenv(name);
    if (!s || *s < '0' || *s > '9') return fallback;
    char* end = nullptr;
    errno = 0;
    const auto value = std::strtoull(s, &end, 10);
    return *end == '\0' && !errno && value <= std::numeric_limits<size_t>::max()
        ? static_cast<size_t>(value) : fallback;
}

} // namespace

// One synchronous job at a time. Only the proxy sees transport state. Release
// of epoch publishes the inputs and bounds, and each done release covers both
// the stripe stores and the last read of the job before the proxy reuses it.
class GpuDirectRingProxy::RsagPool {
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    static constexpr uint64_t kStop = UINT64_MAX;
    struct alignas(kGpuDirectRingCacheLine) Worker {
        std::atomic<uint64_t> done{0};
        std::thread thread;
        bool fp_ok = true;
    } workers_[3];

    enum class Job : uint8_t { kReduce4Bf16 = 0u, kPairAddF32 = 1u, kPairCrossBf16 = 2u };

    alignas(kGpuDirectRingCacheLine) std::atomic<uint64_t> epoch_{0};
    Job job_ = Job::kReduce4Bf16;
    const float* const* src_ = nullptr;
    const float* pair_a_ = nullptr;
    const float* pair_b_ = nullptr;
    const float* pair_c_ = nullptr;
    uint16_t* dst_ = nullptr;
    float* dst_f32_ = nullptr;
    bool own_is_01_ = false;
    size_t offsets_[5]{};
    std::fenv_t fp_env_{};
    size_t threads_ = 1;
    int world_ = 4;
    uint64_t idle_spin_ns_ = kGpuDirectRingRsagHelperSpinNs;
    std::atomic<uint64_t>* parks_counter_ = nullptr;

    // Cold idle-parking state: untouched on the hot active path (parked_count_ == 0).
    alignas(kGpuDirectRingCacheLine) std::atomic<uint32_t> parked_count_{0};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;

    void stripe(size_t i) const noexcept {
        const size_t start = offsets_[i];
        const size_t n = offsets_[i + 1] - start;
        if (n == 0u) return;
        if (job_ == Job::kReduce4Bf16) {
            ds41_ring_add_ranks_f32_to_bf16_rn(src_, world_, start, dst_, n);
        } else if (job_ == Job::kPairAddF32) {
            add2_f32_rn(pair_a_ + start, pair_b_ + start, dst_f32_ + start, n);
        } else {
            add_pair_and_cross_f32_to_bf16_rn(
                pair_a_ + start, pair_b_ + start, pair_c_ + start, own_is_01_, dst_ + start, n);
        }
    }

    void run(size_t i) noexcept {
        using Clock = std::chrono::steady_clock;
        const bool wfet_on = ds41::arm64_wfet::enabled(ds41::arm64_wfet::kBitProxy);
        const uint64_t wfet_ticks = wfet_on ? ds41::arm64_wfet::wfet_ticks() : 0ull;
        const uint64_t wfet_spin_ticks = wfet_on ? ds41::arm64_wfet::spin_ticks() : 0ull;
        uint64_t last_active_ticks = wfet_on ? ds41::arm64_wfet::read_cntvct() : 0ull;
        const auto spin_dur = std::chrono::nanoseconds(idle_spin_ns_);
        auto idle_at = Clock::now() + spin_dur;
        Worker& worker = workers_[i];
        uint64_t seen = 0;
        const uint32_t spin_batch = (idle_spin_ns_ == 0ull) ? 1u : 256u;
        uint32_t spins_left = spin_batch;
        for (;;) {
            uint64_t epoch = epoch_.load(std::memory_order_acquire);
            if (epoch == seen) {
                if (wfet_on &&
                    (ds41::arm64_wfet::read_cntvct() - last_active_ticks) >= wfet_spin_ticks) {
                    if (idle_spin_ns_ == 0ull || Clock::now() >= idle_at) {
                        std::unique_lock<std::mutex> lk(wake_mu_);
                        parked_count_.fetch_add(1u, std::memory_order_seq_cst);
                        if (parks_counter_) parks_counter_->fetch_add(1u, std::memory_order_relaxed);
                        wake_cv_.wait(lk, [&]() {
                            epoch = epoch_.load(std::memory_order_seq_cst);
                            return epoch != seen;
                        });
                        parked_count_.fetch_sub(1u, std::memory_order_seq_cst);
                        lk.unlock();
                    } else {
                        ds41::arm64_wfet::park_eq_atomic_u64_ticks(&epoch_, seen, wfet_ticks);
                        continue;
                    }
                } else if (--spins_left == 0) {
                    if (idle_spin_ns_ == 0ull || Clock::now() >= idle_at) {
                        std::unique_lock<std::mutex> lk(wake_mu_);
                        parked_count_.fetch_add(1u, std::memory_order_seq_cst);
                        if (parks_counter_) parks_counter_->fetch_add(1u, std::memory_order_relaxed);
                        wake_cv_.wait(lk, [&]() {
                            epoch = epoch_.load(std::memory_order_seq_cst);
                            return epoch != seen;
                        });
                        parked_count_.fetch_sub(1u, std::memory_order_seq_cst);
                        lk.unlock();
                    } else {
                        spins_left = spin_batch;
                        ring_cpu_pause();
                        continue;
                    }
                } else {
                    ring_cpu_pause();
                    continue;
                }
            }
            if (epoch == kStop) return;
            worker.fp_ok = std::fesetenv(&fp_env_) == 0;
            if (worker.fp_ok) stripe(i + 1);
            worker.done.store(epoch, std::memory_order_release);
            seen = epoch;
            spins_left = spin_batch;
            idle_at = Clock::now() + spin_dur;
            if (wfet_on) last_active_ticks = ds41::arm64_wfet::read_cntvct();
        }
    }

public:
    ~RsagPool() {
        epoch_.store(kStop, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }
        for (auto& worker : workers_) {
            if (worker.thread.joinable()) worker.thread.join();
        }
    }

    bool start(
        size_t threads,
        int world,
        int proxy_cpu,
        uint64_t idle_spin_ns = kGpuDirectRingRsagHelperSpinNs,
        std::atomic<uint64_t>* parks_counter = nullptr
    ) noexcept {
        threads_ = threads;
        world_ = world;
        idle_spin_ns_ = idle_spin_ns;
        parks_counter_ = parks_counter;
#if defined(__linux__) && defined(__aarch64__)
        // Use the engine's GB10 X925 topology, respecting its step core and
        // the original affinity mask. Host tests without a pin use the OS.
        cpu_set_t allowed;
        std::array<int, 3> cpus{};
        if (proxy_cpu >= 0) {
            if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return false;
            cpus = ds41::gb10::rsag_helper_cpus(rsag_env("DS41_PIN_CPU", 5), proxy_cpu,
                [&](int cpu) { return CPU_ISSET(cpu, &allowed); });
            if (cpus[threads - 2] < 0) return false;
        }
#else
        (void)proxy_cpu;
#endif
        try {
            for (size_t i = 0; i < threads - 1; ++i) {
                auto& thread = workers_[i].thread;
                thread = std::thread(&RsagPool::run, this, i);
#if defined(__linux__) && defined(__aarch64__)
                if (proxy_cpu >= 0) {
                    cpu_set_t mask;
                    CPU_ZERO(&mask);
                    CPU_SET(cpus[i], &mask);
                    if (::pthread_setaffinity_np(thread.native_handle(), sizeof(mask), &mask) != 0) return false;
                }
#endif
            }
        } catch (...) {
            return false; // Owner destroys the partial pool and joins every started thread.
        }
        return true;
    }

    uint64_t dispatch_stripes(uintptr_t dst_addr, size_t elem_bytes, size_t count) noexcept {
        // Round interior cuts to the nearest physical 64-byte line so threads never share a line.
        const size_t line = 64u / elem_bytes;
        const size_t bias = (dst_addr / elem_bytes) % line;
        offsets_[0] = 0u;
        for (size_t i = 1; i < threads_; ++i) {
            const size_t cut = (bias + count * i / threads_ + line / 2u) / line * line;
            offsets_[i] = cut > bias ? std::min(count, cut - bias) : 0u;
        }
        offsets_[threads_] = count;
        const uint64_t prev = epoch_.load(std::memory_order_relaxed);
        if (std::fegetenv(&fp_env_) != 0) {
            offsets_[1] = count;
            stripe(0);
            return prev;
        }
        const uint64_t epoch = prev + 1 == kStop ? 1 : prev + 1;
        epoch_.store(epoch, std::memory_order_seq_cst);
        if (parked_count_.load(std::memory_order_seq_cst) != 0u) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }
        stripe(0);
        for (size_t i = 0; i < threads_ - 1; ++i) {
            auto& worker = workers_[i];
            while (worker.done.load(std::memory_order_acquire) != epoch) ring_cpu_pause();
            if (!worker.fp_ok) stripe(i + 1);
        }
        return epoch;
    }

    uint64_t reduce(const float* const src[4], uint16_t* dst, size_t count) noexcept {
        job_ = Job::kReduce4Bf16;
        src_ = src;
        dst_ = dst;
        return dispatch_stripes(reinterpret_cast<uintptr_t>(dst), sizeof(*dst), count);
    }

    uint64_t pair_add_f32(const float* a, const float* b, float* dst, size_t count) noexcept {
        job_ = Job::kPairAddF32;
        pair_a_ = a;
        pair_b_ = b;
        dst_f32_ = dst;
        return dispatch_stripes(reinterpret_cast<uintptr_t>(dst), sizeof(*dst), count);
    }

    uint64_t pair_cross_bf16(
        const float* own_lo, const float* own_hi, const float* cross_sum,
        bool own_is_01, uint16_t* dst, size_t count
    ) noexcept {
        job_ = Job::kPairCrossBf16;
        pair_a_ = own_lo;
        pair_b_ = own_hi;
        pair_c_ = cross_sum;
        own_is_01_ = own_is_01;
        dst_ = dst;
        return dispatch_stripes(reinterpret_cast<uintptr_t>(dst), sizeof(*dst), count);
    }
};

inline void GpuDirectRingProxy::reduce_rsag(const float* const src[4], uint16_t* dst, size_t count) noexcept {
    if (count < rsag_min_elems_ || !rsag_pool_) {
        ds41_ring_add_ranks_f32_to_bf16_rn(src, cfg_.world_size, 0u, dst, count);
        return;
    }
    rsag_parallel_jobs_.store(rsag_pool_->reduce(src, dst, count), std::memory_order_relaxed);
}

inline void GpuDirectRingProxy::reduce_pair_add_f32(
    const float* a, const float* b, float* dst, size_t count
) noexcept {
    if (count == 0u) return;
    if (count < rsag_min_elems_ || !rsag_pool_) {
        add2_f32_rn(a, b, dst, count);
        return;
    }
    rsag_parallel_jobs_.store(rsag_pool_->pair_add_f32(a, b, dst, count), std::memory_order_relaxed);
}

inline void GpuDirectRingProxy::reduce_pair_cross_bf16(
    const float* own_lo, const float* own_hi, const float* cross_sum,
    bool own_is_01, uint16_t* dst, size_t count
) noexcept {
    if (count == 0u) return;
    if (count < rsag_min_elems_ || !rsag_pool_) {
        add_pair_and_cross_f32_to_bf16_rn(own_lo, own_hi, cross_sum, own_is_01, dst, count);
        return;
    }
    rsag_parallel_jobs_.store(
        rsag_pool_->pair_cross_bf16(own_lo, own_hi, cross_sum, own_is_01, dst, count),
        std::memory_order_relaxed);
}

GpuDirectRingProxy::GpuDirectRingProxy() = default;

GpuDirectRingProxy::~GpuDirectRingProxy() {
    stop();
}

// GB10 CPU topology: Cortex-A725 efficiency cores are 0..4, 10..14;
// Cortex-X925 performance cores are 5..9, 15..19.
// Stage B W4 (Hector Isaza / @making 0068, Robert Hattala TF_RDMA_PROXY_CPU):
// Two ranks check DS41_RDMA_PROXY_CPU first (supports core ID or "a725"/"auto"), then DS41_RING_PIN_CPU, then
// SPARKNET_ROCE_PROXY_CPU, then DS41_PIN_CPU. Three and four ranks: DS41_RING_PIN_CPU, then DS41_PIN_CPU.
int GpuDirectRingProxy::parse_pin_cpu_env(int world_size) noexcept {
    return resolve_rdma_proxy_cpu_env(world_size);
}

size_t GpuDirectRingProxy::parse_rsbal_min_bytes_env(int world) noexcept {
    size_t val = ring_default_rsbal_min_bytes(world);
    if (const char* env = std::getenv("DS41_RING_RSBAL_MIN_BYTES"); env && env[0] != '\0') {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 2ull && parsed <= (16ull * 1024ull * 1024ull)) {
            val = static_cast<size_t>(parsed);
        }
    }
    return val;
}

size_t GpuDirectRingProxy::parse_rsbal_min_bytes_env() noexcept {
    return parse_rsbal_min_bytes_env(static_cast<int>(kGpuDirectRingWorldSize));
}

size_t GpuDirectRingProxy::parse_pairwise_min_bytes_env() noexcept {
    size_t val = kGpuDirectRingPairwiseMinBytes;
    if (const char* env = std::getenv("DS41_ROCE_PAIRWISE_MIN_BYTES"); env && env[0] != '\0') {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && *end == '\0' && parsed <= (16ull * 1024ull * 1024ull)) {
            val = static_cast<size_t>(parsed);
        }
    }
    return val;
}

bool GpuDirectRingProxy::start(
    GpuDirectRingControl* ctrl,
    IRingTransport* transport,
    const GpuDirectRingProxyConfig& cfg
) {
    stop();
    if (!ctrl || !transport) return false;
    if (!ring_world_supported(cfg.world_size) ||
        // A world-3 slab has no third rx buffer, so it must never meet a world-4 proxy (or vice versa).
        static_cast<uint32_t>(cfg.world_size) != ctrl->world_size ||
        cfg.rank < 0 || cfg.rank >= cfg.world_size ||
        // Producers and reducers read rank and first seq from the slab, the proxy from its config. If they
        // disagree, the parts of a vector get swapped or every op waits on the wrong slot.
        static_cast<uint32_t>(cfg.rank) != ctrl->self_rank ||
        cfg.initial_seq != ctrl->initial_seq ||
        transport->rank() != cfg.rank ||
        transport->world_size() != cfg.world_size ||
        transport->max_msg_bytes() == 0u) {
        return false;
    }

    ctrl_      = ctrl;
    transport_ = transport;
    cfg_       = cfg;
    op_timeout_ms_.store(
        cfg_.op_timeout_ms > 0u ? cfg_.op_timeout_ms : kGpuDirectRingDefaultOpTimeoutMs,
        std::memory_order_release);

    slab_base_        = reinterpret_cast<const uint8_t*>(ctrl_);
    slab_bytes_       = static_cast<size_t>(ctrl_->slab_bytes);
    direct_mr_active_ = cfg_.enable_direct_mr &&
                        transport_->supports_direct_mr() &&
                        slab_base_ != nullptr &&
                        slab_bytes_ >= sizeof(GpuDirectRingControl);
    quad_rail_active_    = (cfg_.world_size == 2) && direct_mr_active_ && (transport_->num_rails() >= 4u);
    is_ring4_            = transport_->is_ring4();
    ring4_ag_min_        = is_ring4_ ? cfg_.ring4_bf16_ag_min_bytes : 0u;
    ring4_decode_ar_min_ = is_ring4_ ? cfg_.ring4_decode_ar_min_bytes : 0u;
    ring4_wh_paired_rs_min_ = (is_ring4_ && cfg_.world_size == 4) ? cfg_.ring4_wormhole_paired_rs_min_bytes : 0u;

    ctrl_->direct_mr_enabled = direct_mr_active_ ? 1u : 0u;
    ctrl_->rsbal_enabled     = !cfg_.rsbal_enabled ? 0u : (quad_rail_active_ ? 2u : 1u);
    ctrl_->rsbal_min_bytes   = static_cast<uint64_t>(cfg_.rsbal_min_bytes);
    ring_host_to_gpu_dma_fence();

    for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
        slot_pending_sends_[s]    = 0u;
        slot_pending_seq_[s]      = cfg.initial_seq;
        slot_posting_complete_[s] = true;
    }
    for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
        peer_rail_pending_[k][0] = 0u;
        peer_rail_pending_[k][1] = 0u;
    }
    total_pending_sends_    = 0u;
    has_prev_pairwise_      = false;
    prev_pairwise_slot_idx_ = 0u;
    prev_pairwise_seq_      = cfg.initial_seq;
    prev_pairwise_dual_     = false;

    stop_requested_.store(false, std::memory_order_release);
    wake_latch_.reset();
    ops_completed_.store(0u, std::memory_order_relaxed);
    idle_sleep_count_.store(0u, std::memory_order_relaxed);
    fault_count_.store(0u, std::memory_order_relaxed);
    last_completed_seq_.store(cfg.initial_seq, std::memory_order_relaxed);
    direct_sends_posted_.store(0u, std::memory_order_relaxed);
    direct_cqes_reaped_.store(0u, std::memory_order_relaxed);
    direct_phase_acks_posted_.store(0u, std::memory_order_relaxed);
    wormhole_waves_dispatched_.store(0u, std::memory_order_relaxed);
    wormhole_low_m_ops_.store(0u, std::memory_order_relaxed);
    wormhole_high_m_ops_.store(0u, std::memory_order_relaxed);
    wormhole_ooo_waves_.store(0u, std::memory_order_relaxed);
    inflight_naps_.store(0u, std::memory_order_relaxed);
    inflight_reap_resets_.store(0u, std::memory_order_relaxed);
    pending_sends_atomic_.store(0u, std::memory_order_relaxed);
    direct_mr_used_atomic_.store(direct_mr_active_, std::memory_order_release);
    quad_rail_active_atomic_.store(quad_rail_active_, std::memory_order_release);
    pinned_cpu_ok_.store(false, std::memory_order_relaxed);
    pinned_cpu_id_.store(-1, std::memory_order_relaxed);
    // Spawn before the proxy pins itself and enters SCHED_FIFO. Helpers must
    // never inherit the proxy's single-core mask or real-time scheduling.
    if (cfg_.pin_cpu < 0) cfg_.pin_cpu = parse_pin_cpu_env(cfg_.world_size);
    profile_decode_ = rsag_env("DS41_P38A_PROF", 0) == 1;
    for (int i = 0; i <= kProfileMaxM; ++i) rsag_profile_[i] = hop_profile_[i] = qkv_profile_[i] = {};
    const size_t threads = std::min<size_t>(4, rsag_env("DS41_RING_RSAG_THREADS", 4));
    rsag_min_elems_ = rsag_env("DS41_RING_RSAG_PAR_MIN_ELEMS", 16384);
    cfg_.rsag_helper_spin_ns = parse_rsag_helper_spin_ns_str(
        std::getenv("DS41_RING_RSAG_HELPER_SPIN_MS"), cfg.rsag_helper_spin_ns);
    rsag_helper_spin_ns_.store(cfg_.rsag_helper_spin_ns, std::memory_order_relaxed);
    rsag_helper_parks_.store(0, std::memory_order_relaxed);
    if (threads > 1) {
        rsag_pool_.reset(new (std::nothrow) RsagPool);
        if (rsag_pool_ && !rsag_pool_->start(threads, cfg_.world_size, cfg_.pin_cpu, cfg_.rsag_helper_spin_ns, &rsag_helper_parks_)) {
            rsag_pool_.reset();
        }
    }
    rsag_threads_.store(rsag_pool_ ? threads : 1, std::memory_order_relaxed);
    rsag_parallel_jobs_.store(0, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);

    for (;;) {
        try {
            worker_ = std::thread(&GpuDirectRingProxy::thread_main, this);
            return true;
        } catch (...) {
            if (!rsag_pool_) {
                stop();
                return false;
            }
            // Helpers may have consumed the last available thread. Retry
            // the mandatory transport owner once with no helpers.
            rsag_pool_.reset();
            rsag_threads_.store(1, std::memory_order_relaxed);
        }
    }
}

void GpuDirectRingProxy::wake_if_sleeping() noexcept {
    if (!running_.load(std::memory_order_acquire)) return;
    wake_latch_.wake_if_sleeping();
}

bool GpuDirectRingProxy::nap_wait_us(uint32_t sleep_us) noexcept {
    idle_sleep_count_.fetch_add(1u, std::memory_order_relaxed);
    return wake_latch_.wait_for_us(sleep_us, [&]() {
        return stop_requested_.load(std::memory_order_acquire);
    });
}

void GpuDirectRingProxy::stop() {
    if (!running_.load(std::memory_order_acquire) && !worker_.joinable()) {
        return;
    }
    stop_requested_.store(true, std::memory_order_release);
    wake_latch_.notify_stop();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (profile_decode_) {
        auto report = [&](const char* op, int m, const DecodeProfile& p) {
            if (!p.count) return;
            const double us = .001 / p.count;
            std::fprintf(stderr, "[ds41_prof] rank=%d P38A proxy op=%s M=%d n=%llu mean_us "
                "post=%.3f recv1=%.3f reduce=%.3f post2=%.3f\n", cfg_.rank, op, m,
                static_cast<unsigned long long>(p.count), p.post_ns * us, p.recv_ns * us,
                p.reduce_ns * us, p.gather_ns * us);
        };
        for (int m = 1; m <= kProfileMaxM; ++m) {
            report("rsag", m, rsag_profile_[m]);
            report("hop", m, hop_profile_[m]);
            report("ag448", m, qkv_profile_[m]);
        }
    }
    rsag_pool_.reset();
    running_.store(false, std::memory_order_release);
    direct_mr_used_atomic_.store(false, std::memory_order_release);
    quad_rail_active_atomic_.store(false, std::memory_order_release);
}

bool GpuDirectRingProxy::wait_direct_sends_drained(uint32_t timeout_ms) const noexcept {
    // audit P0-4: Drain both Direct-MR pending send CQEs AND legacy-QP proxy
    // completion (`last_completed_seq_ >= gpu_seq_counter`) so warm CUDA graph replays on
    // legacy-QP fallback can never overlap shared QPs/staging buffers with Engram gathers.
    const uint64_t target_seq = ctrl_ ? ring_host_load_acquire(&ctrl_->gpu_seq_counter) : cfg_.initial_seq;
    const bool direct_mr = direct_mr_used_atomic_.load(std::memory_order_acquire);
    auto is_drained = [&]() noexcept -> bool {
        return ring_seq_reached(last_completed_seq_.load(std::memory_order_acquire), target_seq) &&
               (!direct_mr || pending_sends_atomic_.load(std::memory_order_acquire) == 0u);
    };
    if (!running_.load(std::memory_order_acquire)) {
        return is_drained();
    }
    if (is_drained()) return true;
    const uint32_t eff_ms = (timeout_ms > 0u) ? timeout_ms : op_timeout_ms();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_ms);
    uint32_t spins = 0u;
    while (!is_drained()) {
        if (!running_.load(std::memory_order_acquire)) {
            return is_drained();
        }
        if (ctrl_ && ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
            return false;
        }
        if ((++spins & 4095u) == 0u) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
        }
        ring_cpu_pause();
    }
    return true;
}

GpuDirectRingProxyStats GpuDirectRingProxy::stats() const noexcept {
    GpuDirectRingProxyStats s{};
    s.ops_completed       = ops_completed_.load(std::memory_order_acquire);
    s.idle_sleep_count    = idle_sleep_count_.load(std::memory_order_acquire);
    s.fault_count         = fault_count_.load(std::memory_order_acquire);
    s.last_completed_seq  = last_completed_seq_.load(std::memory_order_acquire);
    s.direct_sends_posted      = direct_sends_posted_.load(std::memory_order_acquire);
    s.direct_cqes_reaped       = direct_cqes_reaped_.load(std::memory_order_acquire);
    s.direct_phase_acks_posted = direct_phase_acks_posted_.load(std::memory_order_acquire);
    s.wormhole_waves_dispatched = wormhole_waves_dispatched_.load(std::memory_order_acquire);
    s.wormhole_low_m_ops        = wormhole_low_m_ops_.load(std::memory_order_acquire);
    s.wormhole_high_m_ops       = wormhole_high_m_ops_.load(std::memory_order_acquire);
    s.wormhole_ooo_waves        = wormhole_ooo_waves_.load(std::memory_order_acquire);
    s.inflight_naps             = inflight_naps_.load(std::memory_order_acquire);
    s.inflight_reap_resets      = inflight_reap_resets_.load(std::memory_order_acquire);
    s.direct_mr_active         = direct_mr_used_atomic_.load(std::memory_order_acquire);
    s.pinned_cpu_ok       = pinned_cpu_ok_.load(std::memory_order_acquire);
    s.pinned_cpu_id       = pinned_cpu_id_.load(std::memory_order_acquire);
    s.rsag_threads        = rsag_threads_.load(std::memory_order_relaxed);
    s.rsag_parallel_jobs  = rsag_parallel_jobs_.load(std::memory_order_relaxed);
    s.rsag_helper_spin_ns = rsag_helper_spin_ns_.load(std::memory_order_relaxed);
    s.rsag_helper_parks   = rsag_helper_parks_.load(std::memory_order_relaxed);
    return s;
}

bool GpuDirectRingProxy::use_dual_rail(size_t wire_bytes, uint32_t flags) const noexcept {
    return ring_use_dual_rail(wire_bytes, flags, cfg_.rsbal_enabled, cfg_.rsbal_min_bytes);
}

bool GpuDirectRingProxy::use_quad_rail(size_t wire_bytes, uint32_t flags) const noexcept {
    return quad_rail_active_ && cfg_.rsbal_enabled &&
           ring_use_quad_rail(wire_bytes, flags, 2u, cfg_.rsbal_min_bytes);
}

bool GpuDirectRingProxy::use_inline_hint(size_t wire_bytes, uint32_t flags) const noexcept {
    return ((flags & kRingFlagInlineHint) != 0u) && (wire_bytes <= cfg_.inline_max_bytes);
}

bool GpuDirectRingProxy::direct_slab_offset(const void* ptr, size_t& off_out) const noexcept {
    if (!direct_mr_active_ || !slab_base_ || !ptr || slab_bytes_ == 0u) return false;
    const auto base = reinterpret_cast<uintptr_t>(slab_base_);
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < base) return false;
    const size_t off = static_cast<size_t>(addr - base);
    if (off >= slab_bytes_) return false;
    off_out = off;
    return true;
}

bool GpuDirectRingProxy::reap_single_rail_cq(int pidx, uint32_t rail, uint64_t& reaped_out) noexcept {
    if (peer_rail_pending_[pidx][rail] == 0u) return true;
    const bool aux_rail = (cfg_.world_size == 2 && pidx == 1);
    const int peer = ring_peer_rank(cfg_.rank, aux_rail ? 0 : pidx, cfg_.world_size);
    const uint32_t tr_rail = aux_rail ? (rail + 2u) : rail;
    uint64_t wr_ids[16]; // The transport fills exactly the returned prefix.
    const int n = transport_->poll_direct_send_cq(peer, tr_rail, wr_ids, 16);
    if (n < 0 || n > 16) {
        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const uint32_t s = decode_direct_wr_slot(wr_ids[i]);
        if (s >= kGpuDirectRingSlots || slot_pending_sends_[s] == 0u ||
            peer_rail_pending_[pidx][rail] == 0u || total_pending_sends_ == 0u) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
            return false;
        }
        if ((wr_ids[i] & 0x0FFFFFFFFFFFFFFFull) !=
            (slot_pending_seq_[s] & 0x0FFFFFFFFFFFFFFFull)) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
            return false;
        }
        peer_rail_pending_[pidx][rail] -= 1u;
        slot_pending_sends_[s]         -= 1u;
        total_pending_sends_           -= 1u;
        reaped_out                     += 1u;
        if (slot_posting_complete_[s] && slot_pending_sends_[s] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&ctrl_->slots[s].send_done_seq, slot_pending_seq_[s]);
        }
    }
    return true;
}

bool GpuDirectRingProxy::reap_direct_send_cqes() noexcept {
    if (!direct_mr_active_ || total_pending_sends_ == 0u) return true;
    uint64_t reaped_this_call = 0u;
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        if (peer_rail_pending_[k][0] != 0u && !reap_single_rail_cq(k, 0u, reaped_this_call)) {
            return false;
        }
        if (peer_rail_pending_[k][1] != 0u && !reap_single_rail_cq(k, 1u, reaped_this_call)) {
            return false;
        }
    }
    if (reaped_this_call > 0u) {
        direct_cqes_reaped_.fetch_add(reaped_this_call, std::memory_order_relaxed);
        pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    }
    return true;
}

bool GpuDirectRingProxy::reap_peer_send_cqes(int pidx, bool dual) noexcept {
    if (!direct_mr_active_ || total_pending_sends_ == 0u) return true;
    uint64_t reaped_this_call = 0u;
    if (peer_rail_pending_[pidx][0] != 0u && !reap_single_rail_cq(pidx, 0u, reaped_this_call)) {
        return false;
    }
    if (dual && peer_rail_pending_[pidx][1] != 0u && !reap_single_rail_cq(pidx, 1u, reaped_this_call)) {
        return false;
    }
    if (quad_rail_active_ && pidx == 0) {
        if (peer_rail_pending_[1][0] != 0u && !reap_single_rail_cq(1, 0u, reaped_this_call)) return false;
        if (peer_rail_pending_[1][1] != 0u && !reap_single_rail_cq(1, 1u, reaped_this_call)) return false;
    }
    if (reaped_this_call > 0u) {
        direct_cqes_reaped_.fetch_add(reaped_this_call, std::memory_order_relaxed);
        pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    }
    return true;
}

bool GpuDirectRingProxy::wait_slot_sends_free(uint32_t slot_idx, uint32_t timeout_ms) noexcept {
    if (slot_pending_sends_[slot_idx] == 0u) return true;
    const uint32_t eff_ms = (timeout_ms > 0u) ? timeout_ms : op_timeout_ms();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_ms);
    uint32_t spins = 0u;
    while (slot_pending_sends_[slot_idx] > 0u) {
        if (!reap_direct_send_cqes()) return false;
        if (slot_pending_sends_[slot_idx] == 0u) return true;
        if (stop_requested_.load(std::memory_order_acquire) ||
            ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
            return false;
        }
        if ((++spins & 4095u) == 0u) {
            if (std::chrono::steady_clock::now() > deadline) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                return false;
            }
        }
        ring_cpu_pause();
    }
    return true;
}

bool GpuDirectRingProxy::post_direct_peer_split(
    uint32_t slot_idx, int peer_rank, size_t local_off, size_t remote_off,
    size_t nbytes, size_t flag0_off, size_t flag1_off,
    uint64_t seq, bool dual, bool inl, bool count_round, size_t waves_left
) noexcept {
    const int pidx = ring_peer_index(cfg_.rank, peer_rank, cfg_.world_size);
    if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers)) return false;
    const uint64_t wr_id = encode_direct_wr_id(slot_idx, seq);
    const uint64_t flag_val = ring4_ag_wave_flag(seq, waves_left); // `seq` for everything but an unfinished half

    size_t r0_bytes = nbytes;
    size_t r1_bytes = 0u;
    if (dual && nbytes >= 2u) {
        r0_bytes = nbytes / 2u;
        r1_bytes = nbytes - r0_bytes;
    } else {
        dual = false;
    }

    // Fail-closed overflow-safe bounds validation across ALL rails BEFORE posting any WR,
    // so an out-of-bounds rail-1 span can never partially post rail 0.
    if (!ring_transfer_span_valid(RingTransferSpan{slab_bytes_, local_off, remote_off, r0_bytes, flag0_off})) {
        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusInvalidBounds);
        return false;
    }
    if (dual) {
        size_t r1_local_off = 0u, r1_remote_off = 0u;
        if (!safe_add_size(local_off, r0_bytes, r1_local_off) ||
            !safe_add_size(remote_off, r0_bytes, r1_remote_off) ||
            !ring_transfer_span_valid(RingTransferSpan{slab_bytes_, r1_local_off, r1_remote_off, r1_bytes, flag1_off})) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusInvalidBounds);
            return false;
        }
    }

    // Ring Rail 0 and Rail 1 chained [data -> inline flag] doorbells back-to-back with
    // zero intervening atomic RMWs to minimize dual-rail launch skew on ConnectX-7!
    if (!transport_->post_direct_write_with_flag(
            peer_rank, 0u, local_off, remote_off, r0_bytes, flag0_off, flag_val, wr_id)) {
        return false;
    }
    if (dual) {
        if (!transport_->post_direct_write_with_flag(
                peer_rank, 1u, local_off + r0_bytes, remote_off + r0_bytes,
                r1_bytes, flag1_off, flag_val, wr_id)) {
            peer_rail_pending_[pidx][0]   += 1u;
            slot_pending_sends_[slot_idx] += 1u;
            total_pending_sends_          += 1u;
            direct_sends_posted_.fetch_add(1u, std::memory_order_relaxed);
            pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
            return false;
        }
        peer_rail_pending_[pidx][0]   += 1u;
        peer_rail_pending_[pidx][1]   += 1u;
        slot_pending_sends_[slot_idx] += 2u;
        total_pending_sends_          += 2u;
        direct_sends_posted_.fetch_add(2u, std::memory_order_relaxed);
    } else {
        peer_rail_pending_[pidx][0]   += 1u;
        slot_pending_sends_[slot_idx] += 1u;
        total_pending_sends_          += 1u;
        direct_sends_posted_.fetch_add(1u, std::memory_order_relaxed);
    }

    pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    transport_->record_direct_stats(nbytes, r0_bytes, r1_bytes, inl, count_round);
    return true;
}

bool GpuDirectRingProxy::post_direct_peer_quad(
    uint32_t slot_idx, int peer_rank, size_t local_off, size_t remote_off,
    size_t nbytes, size_t flag0_off, size_t flag1_off, size_t flag2_off, size_t flag3_off,
    uint64_t seq, bool inl, bool count_round
) noexcept {
    if (cfg_.world_size != 2 || nbytes < 4u) return false;
    const uint64_t wr_id = encode_direct_wr_id(slot_idx, seq);
    const size_t q = nbytes / 4u;
    const size_t lens[4]  = {q, q, q, nbytes - 3u * q};
    const size_t offs[4]  = {0u, q, 2u * q, 3u * q};
    const size_t foffs[4] = {flag0_off, flag1_off, flag2_off, flag3_off};
    // Validate all 4 rail spans before posting ANY rail (zero partial posts on bad bounds).
    for (uint32_t r = 0u; r < 4u; ++r) {
        size_t lo = 0u, ro = 0u;
        if (!safe_add_size(local_off, offs[r], lo) ||
            !safe_add_size(remote_off, offs[r], ro) ||
            !ring_transfer_span_valid(RingTransferSpan{slab_bytes_, lo, ro, lens[r], foffs[r]})) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusInvalidBounds);
            return false;
        }
    }
    uint32_t posted = 0u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (!transport_->post_direct_write_with_flag(
                peer_rank, r, local_off + offs[r], remote_off + offs[r],
                lens[r], foffs[r], seq, wr_id)) {
            if (posted > 0u) {
                for (uint32_t p = 0u; p < posted; ++p) peer_rail_pending_[p >> 1][p & 1u] += 1u;
                slot_pending_sends_[slot_idx] += posted;
                total_pending_sends_          += posted;
                direct_sends_posted_.fetch_add(posted, std::memory_order_relaxed);
                pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
            }
            return false;
        }
        ++posted;
    }
    peer_rail_pending_[0][0]      += 1u;
    peer_rail_pending_[0][1]      += 1u;
    peer_rail_pending_[1][0]      += 1u;
    peer_rail_pending_[1][1]      += 1u;
    slot_pending_sends_[slot_idx] += 4u;
    total_pending_sends_          += 4u;
    direct_sends_posted_.fetch_add(4u, std::memory_order_relaxed);
    pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    transport_->record_direct_stats(nbytes, lens[0] + lens[2], lens[1] + lens[3], inl, count_round);
    return true;
}

bool GpuDirectRingProxy::post_direct_phase_ack(
    uint32_t slot_idx, int peer_rank, size_t remote_flag_off, uint64_t seq
) noexcept {
    const int pidx = ring_peer_index(cfg_.rank, peer_rank, cfg_.world_size);
    if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers)) return false;
    if (!ring_transfer_span_valid(RingTransferSpan{slab_bytes_, 0u, 0u, 0u, remote_flag_off})) {
        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusInvalidBounds);
        return false;
    }
    const uint64_t wr_id = encode_direct_wr_id(slot_idx, seq);
    if (!transport_->post_direct_write_with_flag(
            peer_rank, 0u, 0u, 0u, 0u, remote_flag_off, seq, wr_id)) {
        return false;
    }
    peer_rail_pending_[pidx][0]   += 1u;
    slot_pending_sends_[slot_idx] += 1u;
    total_pending_sends_          += 1u;
    direct_sends_posted_.fetch_add(1u, std::memory_order_relaxed);
    direct_phase_acks_posted_.fetch_add(1u, std::memory_order_relaxed);
    pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    return true;
}

uint32_t GpuDirectRingProxy::run_direct_pairwise_3phase_var(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
    const size_t tx_offs[kGpuDirectRingPeers],
    const size_t nbytes_per_peer[kGpuDirectRingPeers],
    bool dual
) noexcept {
    // P1-1 Global 4-Rank Phase Isolation:
    //   Exact K4 1-factorization:
    //     k=0: peer = rank ^ 1  (0<->1, 2<->3)
    //     k=1: peer = rank ^ 2  (0<->2, 1<->3)
    //     k=2: peer = rank ^ 3  (0<->3, 1<->2)
    //
    //   1. Pre-Phase-0 inter-op drain: wait until ALL prior outbound TX CQEs are RC-ACKed
    //      (`total_pending_sends_ == 0`) AND our own previous pairwise op's Phase 2 RX has
    //      landed (`prev_slot.peer_rx_flag[2]` >= `prev_pairwise_seq_`). Then exchange an
    //      8-byte inline `phase_ready_flag[0]` with `rank ^ 1` before posting Phase 0 payload
    //      so Phase 0 of `seq` can NEVER collide with Phase 2 of `seq - 1` on CRS812!
    //   2. Phase k -> k+1 (k=0, 1): as soon as `rx_ok` lands for phase k, immediately send
    //      an 8-byte inline `phase_ready_flag[k+1]` to next-phase peer `rank ^ (k+2)`
    //      (overlapping the ~1.5 us token flight with any remaining `tx_ok` CQE wait!),
    //      and wait for `rx_ok && tx_ok && peer_phase_ack_ok` before posting phase k+1!
    //   3. Guarantees mathematically 0% 2-to-1 / 3-to-1 CRS812 switch incast across ALL 4
    //      ranks and consecutive seqs, even under arbitrary pair skew!
    if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;

    const bool ring4_sched = is_ring4_;
    const int prev_last_pidx = ring4_sched ? 1 : 2;
    const bool check_prev_rx =
        has_prev_pairwise_ &&
        prev_pairwise_slot_idx_ != slot_idx &&
        (seq - prev_pairwise_seq_) < static_cast<uint64_t>(kGpuDirectRingSlots);
    const GpuDirectRingSlot* prev_slot = check_prev_rx ? &ctrl_->slots[prev_pairwise_slot_idx_] : nullptr;

    if (total_pending_sends_ > 0u || check_prev_rx) {
        const auto drain_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        uint32_t drain_spins = 0u;
        for (;;) {
            const bool prev_rx_ok = !check_prev_rx || (
                ring_seq_reached(ring_host_load_acquire(&prev_slot->peer_rx_flag[prev_last_pidx][0].seq), prev_pairwise_seq_) &&
                (!prev_pairwise_dual_ ||
                 ring_seq_reached(ring_host_load_acquire(&prev_slot->peer_rx_flag[prev_last_pidx][1].seq), prev_pairwise_seq_)));
            if (total_pending_sends_ > 0u && ((drain_spins & 3u) == 0u || prev_rx_ok)) {
                if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
            }
            if (prev_rx_ok && total_pending_sends_ == 0u) break;
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusTransportFailed;
            }
            if ((++drain_spins & 4095u) == 0u) {
                if (std::chrono::steady_clock::now() > drain_dl) {
                    ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                    return kRingStatusTransportFailed;
                }
            }
            ring_cpu_pause();
        }
    }

    size_t phase_flag_off[kGpuDirectRingPeers]{0u, 0u, 0u};
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        if (!direct_slab_offset(&slot.phase_ready_flag[k].seq, phase_flag_off[k])) {
            return kRingStatusTransportFailed;
        }
    }

    slot_posting_complete_[slot_idx] = false;
    slot_pending_seq_[slot_idx]      = seq;

    if (ring4_sched) {
        // Switchless 4-node ring (0-1-2-3-0) 2-phase conflict-free schedule:
        //   Phase 0: rank^1 (HCA A) and rank^3 (HCA B) simultaneously (400 Gb/s direct).
        //   Phase 1: rank^2 split 50/50 across CW & CCW pipelined relay (400 Gb/s aggregate).
        const int nb_peers[2] = {cfg_.rank ^ 1, cfg_.rank ^ 3};
        const int nb_pidx[2]  = {ring_peer_index(cfg_.rank, nb_peers[0]),
                                 ring_peer_index(cfg_.rank, nb_peers[1])};
        if (!post_direct_phase_ack(slot_idx, nb_peers[0], phase_flag_off[0], seq) ||
            !post_direct_phase_ack(slot_idx, nb_peers[1], phase_flag_off[2], seq)) {
            slot_posting_complete_[slot_idx] = true;
            return kRingStatusTransportFailed;
        }
        {
            const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
            uint32_t p0_spins = 0u;
            for (;;) {
                if (ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[0].seq), seq) &&
                    ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[2].seq), seq)) {
                    break;
                }
                if ((p0_spins & 3u) == 0u) {
                    if (peer_rail_pending_[nb_pidx[0]][0] > 0u &&
                        !reap_peer_send_cqes(nb_pidx[0], /*dual=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    if (peer_rail_pending_[nb_pidx[1]][0] > 0u &&
                        !reap_peer_send_cqes(nb_pidx[1], /*dual=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if ((++p0_spins & 4095u) == 0u && std::chrono::steady_clock::now() > p0_dl) {
                    ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                ring_cpu_pause();
            }
        }
        for (int ni = 0; ni < 2; ++ni) {
            const int peer = nb_peers[ni];
            const int pidx = nb_pidx[ni];
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            const size_t peer_nbytes = nbytes_per_peer[pidx];
            const bool peer_inl = use_inline_hint(peer_nbytes, slot.flags);
            if (!post_direct_peer_split(
                    slot_idx, peer, tx_offs[pidx], rx_off, peer_nbytes, f0_off, f1_off,
                    seq, dual, peer_inl, /*count_round=*/(ni == 0))) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }
        {
            const int opp_peer = cfg_.rank ^ 2;
            const auto phase_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
            uint32_t phase_spins = 0u;
            for (;;) {
                bool rx_ok = true;
                for (int ni = 0; ni < 2; ++ni) {
                    const int pidx = nb_pidx[ni];
                    if (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[pidx][0].seq), seq) ||
                        (dual && !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[pidx][1].seq), seq))) {
                        rx_ok = false;
                        break;
                    }
                }
                if ((phase_spins & 3u) == 0u || rx_ok) {
                    for (int ni = 0; ni < 2; ++ni) {
                        const int pidx = nb_pidx[ni];
                        if (peer_rail_pending_[pidx][0] > 0u || (dual && peer_rail_pending_[pidx][1] > 0u)) {
                            if (!reap_peer_send_cqes(pidx, dual)) {
                                slot_posting_complete_[slot_idx] = true;
                                return kRingStatusTransportFailed;
                            }
                        }
                    }
                }
                const bool tx_ok =
                    (peer_rail_pending_[nb_pidx[0]][0] == 0u) && (!dual || peer_rail_pending_[nb_pidx[0]][1] == 0u) &&
                    (peer_rail_pending_[nb_pidx[1]][0] == 0u) && (!dual || peer_rail_pending_[nb_pidx[1]][1] == 0u);
                // On a 4-node ring, receiving Phase 0 from both CW and CCW transitively proves
                // opp_peer entered seq before CW/CCW started Phase 0; no 2-hop opp ACK needed.
                if (rx_ok && tx_ok) break;
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if ((++phase_spins & 4095u) == 0u && std::chrono::steady_clock::now() > phase_dl) {
                    ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                ring_cpu_pause();
            }
            const int opp_pidx = ring_peer_index(cfg_.rank, opp_peer);
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[opp_pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[opp_pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[opp_pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            const size_t opp_nbytes = nbytes_per_peer[opp_pidx];
            const bool opp_inl = use_inline_hint(opp_nbytes, slot.flags);
            if (!post_direct_peer_split(
                    slot_idx, opp_peer, tx_offs[opp_pidx], rx_off, opp_nbytes, f0_off, f1_off,
                    seq, dual, opp_inl, /*count_round=*/true)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }
        has_prev_pairwise_      = true;
        prev_pairwise_slot_idx_ = slot_idx;
        prev_pairwise_seq_      = seq;
        prev_pairwise_dual_     = dual;
        slot.last_wire_rounds   = 2u;
        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        return kRingStatusOk;
    }

    // Pre-Phase-0 8-byte inline ready token with Phase 0 peer (`rank ^ 1`).
    {
        const int peer0 = cfg_.rank ^ 1;
        if (!post_direct_phase_ack(slot_idx, peer0, phase_flag_off[0], seq)) {
            slot_posting_complete_[slot_idx] = true;
            return kRingStatusTransportFailed;
        }
        if (!ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[0].seq), seq)) {
            const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
            uint32_t p0_spins = 0u;
            for (;;) {
                if (ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[0].seq), seq)) {
                    break;
                }
                if ((p0_spins & 3u) == 0u && peer_rail_pending_[0][0] > 0u) {
                    if (!reap_peer_send_cqes(0, /*dual=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if ((++p0_spins & 4095u) == 0u) {
                    if (std::chrono::steady_clock::now() > p0_dl) {
                        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                ring_cpu_pause();
            }
        }
    }

    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        const int peer = cfg_.rank ^ (k + 1);
        const int pidx = ring_peer_index(cfg_.rank, peer);
        size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
        if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
            !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
            !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
            slot_posting_complete_[slot_idx] = true;
            return kRingStatusTransportFailed;
        }
        const size_t peer_nbytes = nbytes_per_peer[pidx];
        const bool peer_inl = use_inline_hint(peer_nbytes, slot.flags);
        if (!post_direct_peer_split(
                slot_idx, peer, tx_offs[pidx], rx_off, peer_nbytes, f0_off, f1_off,
                seq, dual, peer_inl, /*count_round=*/true)) {
            slot_posting_complete_[slot_idx] = true;
            return kRingStatusTransportFailed;
        }

        // Phases 0 & 1: Wait for BOTH local full-duplex completion (`rx_ok && tx_ok`) AND
        // next-phase peer's RX completion token (`phase_ready_flag[k+1] >= seq`), sending our
        // own 8-byte inline `phase_ready_flag[k+1]` to `rank ^ (k+2)` the instant `rx_ok` lands!
        if (k + 1 < static_cast<int>(kGpuDirectRingPeers)) {
            const int next_peer = cfg_.rank ^ (k + 2);
            const auto phase_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
            uint32_t phase_spins = 0u;
            bool next_ack_sent = false;
            for (;;) {
                const bool rx_ok =
                    ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[pidx][0].seq), seq) &&
                    (!dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[pidx][1].seq), seq));
                if (rx_ok && !next_ack_sent) {
                    if (!post_direct_phase_ack(slot_idx, next_peer, phase_flag_off[k + 1], seq)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    next_ack_sent = true;
                }
                if (((phase_spins & 3u) == 0u || rx_ok) &&
                    (peer_rail_pending_[pidx][0] > 0u || (dual && peer_rail_pending_[pidx][1] > 0u))) {
                    if (!reap_peer_send_cqes(pidx, dual)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                const bool tx_ok =
                    (peer_rail_pending_[pidx][0] == 0u) &&
                    (!dual || peer_rail_pending_[pidx][1] == 0u);
                const bool peer_ack_ok =
                    ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k + 1].seq), seq);
                if (rx_ok && tx_ok && peer_ack_ok) break;
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if ((++phase_spins & 4095u) == 0u) {
                    if (std::chrono::steady_clock::now() > phase_dl) {
                        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                ring_cpu_pause();
            }
        }
    }

    has_prev_pairwise_      = true;
    prev_pairwise_slot_idx_ = slot_idx;
    prev_pairwise_seq_      = seq;
    prev_pairwise_dual_     = dual;
    slot.last_wire_rounds   = 3u;
    slot_posting_complete_[slot_idx] = true;
    if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
    if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
        ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
        ring_host_store_release(&slot.send_done_seq, seq);
    }
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_direct_pairwise_3phase(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
    size_t tx_off_p0, size_t tx_off_p1, size_t tx_off_p2,
    size_t nbytes, bool dual, bool inl
) noexcept {
    (void)inl;
    const size_t tx_offs[kGpuDirectRingPeers]{tx_off_p0, tx_off_p1, tx_off_p2};
    const size_t peer_bytes[kGpuDirectRingPeers]{nbytes, nbytes, nbytes};
    return run_direct_pairwise_3phase_var(slot, slot_idx, seq, tx_offs, peer_bytes, dual);
}

uint32_t GpuDirectRingProxy::run_direct_ring4_allgather(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
    size_t tx_off, size_t chunk_bytes
) noexcept {
    // Native 3-step 1-hop 400 Gb/s bidirectional ring AllGather for switchless tp4-ring:
    //   - Splits each rank's S bytes into H0=[0..half) (propagated CW at 200G dual-lane)
    //     and H1=[half..S) (propagated CCW at 200G dual-lane).
    //   - Total wire time = 3 * (0.5 S / 200G) = 1.5 S / 200G (2.0x faster than a 200G
    //     switch's 3.0 S / 200G), with zero 2-hop relay thread and zero aux_buf staging.
    //   - Uses unused peer_wave_rx_flag[pidx][0][0..1] (H0) and [pidx][1][0..1] (H1) for
    //     strict per-lane RC ordering, then publishes slot.peer_rx_flag[pidx][0..1] = seq
    //     for the GPU (zero GPU kernel or slot-layout changes).
    if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;

    const bool check_prev_rx =
        has_prev_pairwise_ &&
        prev_pairwise_slot_idx_ != slot_idx &&
        (seq - prev_pairwise_seq_) < static_cast<uint64_t>(kGpuDirectRingSlots);
    const GpuDirectRingSlot* prev_slot = check_prev_rx ? &ctrl_->slots[prev_pairwise_slot_idx_] : nullptr;
    if (total_pending_sends_ > 0u || check_prev_rx) {
        const auto drain_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        uint32_t drain_spins = 0u;
        for (;;) {
            const bool prev_rx_ok = !check_prev_rx || (
                ring_seq_reached(ring_host_load_acquire(&prev_slot->peer_rx_flag[1][0].seq), prev_pairwise_seq_) &&
                (!prev_pairwise_dual_ ||
                 ring_seq_reached(ring_host_load_acquire(&prev_slot->peer_rx_flag[1][1].seq), prev_pairwise_seq_)));
            if (total_pending_sends_ > 0u && ((drain_spins & 3u) == 0u || prev_rx_ok)) {
                if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
            }
            if (prev_rx_ok && total_pending_sends_ == 0u) break;
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusTransportFailed;
            }
            if ((++drain_spins & 4095u) == 0u && std::chrono::steady_clock::now() > drain_dl) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                return kRingStatusTransportFailed;
            }
            ring_cpu_pause();
        }
    }

    const int rank     = cfg_.rank;
    const int cw_peer  = (rank + 1) & 3;
    const int ccw_peer = (rank + 3) & 3;
    const int opp_peer = rank ^ 2;
    const int cw_pidx  = ring_peer_index(rank, cw_peer);
    const int ccw_pidx = ring_peer_index(rank, ccw_peer);

    size_t pf0_off = 0u, pf2_off = 0u;
    if (!direct_slab_offset(&slot.phase_ready_flag[0].seq, pf0_off) ||
        !direct_slab_offset(&slot.phase_ready_flag[2].seq, pf2_off)) {
        return kRingStatusTransportFailed;
    }

    slot_posting_complete_[slot_idx] = false;
    slot_pending_seq_[slot_idx]      = seq;

    // 1-hop pre-barrier with CW (writes cw.phase_ready_flag[0]) and CCW (writes ccw.phase_ready_flag[2]).
    // Every rank receives [0] from CCW and [2] from CW, proving both neighbors entered seq.
    if (!post_direct_phase_ack(slot_idx, cw_peer,  pf0_off, seq) ||
        !post_direct_phase_ack(slot_idx, ccw_peer, pf2_off, seq)) {
        slot_posting_complete_[slot_idx] = true;
        return kRingStatusTransportFailed;
    }
    {
        const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        uint32_t p0_spins = 0u;
        for (;;) {
            if (ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[0].seq), seq) &&
                ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[2].seq), seq)) {
                break;
            }
            if ((p0_spins & 3u) == 0u) {
                if (peer_rail_pending_[cw_pidx][0] > 0u && !reap_peer_send_cqes(cw_pidx, false)) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if (peer_rail_pending_[ccw_pidx][0] > 0u && !reap_peer_send_cqes(ccw_pidx, false)) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
            }
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if ((++p0_spins & 4095u) == 0u && std::chrono::steady_clock::now() > p0_dl) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            ring_cpu_pause();
        }
    }

    const size_t half = chunk_bytes / 2u;
    const size_t rem  = chunk_bytes - half;

    const Ring4AgWaves cw_waves  = ring4_ag_waves(half, cfg_.ring4_ag_wave_bytes);
    const Ring4AgWaves ccw_waves = ring4_ag_waves(rem, cfg_.ring4_ag_wave_bytes);
    if (cw_waves.count > 1u || ccw_waves.count > 1u) {
        return run_ring4_allgather_waves(slot, slot_idx, seq, tx_off, cw_waves, ccw_waves);
    }

    auto post_ring_hop = [&](int dst_peer, int origin_rank, size_t local_off,
                             size_t byte_off_in_rx, size_t nbytes, int wave_idx, bool count_round) noexcept -> bool {
        const int r_pidx = ring_peer_index(dst_peer, origin_rank);
        size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
        if (!direct_slab_offset(slot.rx_buf[r_pidx], rx_off) ||
            !direct_slab_offset(&slot.peer_wave_rx_flag[r_pidx][wave_idx][0].seq, f0_off) ||
            !direct_slab_offset(&slot.peer_wave_rx_flag[r_pidx][wave_idx][1].seq, f1_off)) {
            return false;
        }
        return post_direct_peer_split(
            slot_idx, dst_peer, local_off, rx_off + byte_off_in_rx,
            nbytes, f0_off, f1_off, seq, /*dual=*/true, /*inl=*/false, count_round);
    };

    // Step 0: send H0=[0..half) CW and H1=[half..S) CCW simultaneously at 400 Gb/s.
    if (!post_ring_hop(cw_peer,  rank, tx_off,        0u,   half, 0, /*count_round=*/true) ||
        !post_ring_hop(ccw_peer, rank, tx_off + half, half, rem,  1, /*count_round=*/false)) {
        slot_posting_complete_[slot_idx] = true;
        return kRingStatusTransportFailed;
    }

    // Independent CW (H0) and CCW (H1) ring forwarding streams (Steps 1, 2, 3).
    const int cw_origins[3]  = {ccw_peer, opp_peer, cw_peer};
    const int ccw_origins[3] = {cw_peer,  opp_peer, ccw_peer};
    int cw_step = 0, ccw_step = 0;
    const auto ring_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
    uint32_t spins = 0u;

    while (cw_step < 3 || ccw_step < 3) {
        bool progress = false;
        if (cw_step < 3) {
            const int origin = cw_origins[cw_step];
            const int lpidx  = ring_peer_index(rank, origin);
            if (ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[lpidx][0][0].seq), seq) &&
                ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[lpidx][0][1].seq), seq)) {
                if (cw_step < 2) {
                    size_t lrx_off = 0u;
                    if (!direct_slab_offset(slot.rx_buf[lpidx], lrx_off) ||
                        !post_ring_hop(cw_peer, origin, lrx_off, 0u, half, 0, /*count_round=*/true)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                ring_host_to_gpu_dma_fence();
                ring_host_store_release(&slot.peer_rx_flag[lpidx][0].seq, seq);
                ++cw_step;
                progress = true;
            }
        }
        if (ccw_step < 3) {
            const int origin = ccw_origins[ccw_step];
            const int lpidx  = ring_peer_index(rank, origin);
            if (ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[lpidx][1][0].seq), seq) &&
                ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[lpidx][1][1].seq), seq)) {
                if (ccw_step < 2) {
                    size_t lrx_off = 0u;
                    if (!direct_slab_offset(slot.rx_buf[lpidx], lrx_off) ||
                        !post_ring_hop(ccw_peer, origin, lrx_off + half, half, rem, 1, /*count_round=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                ring_host_to_gpu_dma_fence();
                ring_host_store_release(&slot.peer_rx_flag[lpidx][1].seq, seq);
                ++ccw_step;
                progress = true;
            }
        }
        if (!progress) {
            if ((spins & 3u) == 0u && total_pending_sends_ > 0u) {
                if (!reap_direct_send_cqes()) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
            }
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > ring_dl) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            ring_cpu_pause();
        }
    }

    return finish_ring4_allgather(slot, slot_idx, seq);
}

// The three hops of run_direct_ring4_allgather with each half cut into waves. A hop forwards what has landed instead of
// waiting for the whole half, so a late neighbor or a slow step costs one wave and not half a part.
//   - Clockwise and counterclockwise advance on their own.
//   - A direction sends its own waves first, then those of the rank behind it, then those of the opposite rank. The
//     opposite rank's part is therefore complete before that of a neighbor, as without waves.
//   - Both rails of a direction are RC connections and carry their waves in order, so a flag that names wave w vouches
//     for the waves before it, and one flag per half and rail is enough.
uint32_t GpuDirectRingProxy::run_ring4_allgather_waves(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
    size_t tx_off, const Ring4AgWaves& cw, const Ring4AgWaves& ccw
) noexcept {
    const int rank = cfg_.rank;
    const int next = (rank + 1) & 3;
    const int prev = (rank + 3) & 3;
    const int opp  = rank ^ 2;

    struct Direction {
        int          to;        // the neighbor this direction sends to
        uint32_t     lane;      // half of a part, and rail flag of the GPU: 0 clockwise, 1 counterclockwise
        size_t       base;      // offset of that half
        Ring4AgWaves waves;
        int          origin[3]; // whose half arrives in which hop
        int          in    = 0;  // halves that are here
        size_t       got   = 0u; // waves of the next one
        int          hop   = 0;  // what is being sent: own half, origin[0], origin[1]
        size_t       sent  = 0u; // waves of it
        bool done() const noexcept { return in == 3 && hop == 3; }
        size_t sendable() const noexcept { return hop == 0 || in >= hop ? waves.count : (in + 1 == hop ? got : 0u); }
    };
    Direction dirs[2] = {{next, 0u, 0u, cw, {prev, opp, next}}, {prev, 1u, cw.bytes, ccw, {next, opp, prev}}};

    const auto fail = [&]() noexcept -> uint32_t {
        slot_posting_complete_[slot_idx] = true;
        return kRingStatusTransportFailed;
    };
    const auto post_wave = [&](const Direction& d) noexcept -> bool {
        const int    origin = d.hop == 0 ? rank : d.origin[d.hop - 1];
        const int    j      = ring_peer_index(d.to, origin); // the origin's index on the receiver
        const size_t off    = d.base + d.waves.off(d.sent);
        size_t local_off = tx_off, rx_off = 0u, f0_off = 0u, f1_off = 0u;
        if ((d.hop > 0 && !direct_slab_offset(slot.rx_buf[ring_peer_index(rank, origin)], local_off)) ||
            !direct_slab_offset(slot.rx_buf[j], rx_off) ||
            !direct_slab_offset(&slot.peer_wave_rx_flag[j][d.lane][0].seq, f0_off) ||
            !direct_slab_offset(&slot.peer_wave_rx_flag[j][d.lane][1].seq, f1_off)) {
            return false;
        }
        return post_direct_peer_split(
            slot_idx, d.to, local_off + off, rx_off + off, d.waves.len(d.sent), f0_off, f1_off, seq,
            /*dual=*/true, /*inl=*/false, /*count_round=*/d.lane == 0u && d.sent == 0u, d.waves.count - 1u - d.sent);
    };

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
    uint32_t spins = 0u;
    while (!dirs[0].done() || !dirs[1].done()) {
        bool progress = false;
        for (Direction& d : dirs) {
            if (d.in < 3) {
                const int k = ring_peer_index(rank, d.origin[d.in]);
                const RingPeerRxFlag* flags = slot.peer_wave_rx_flag[k][d.lane];
                const size_t landed = std::min(
                    ring4_ag_waves_landed(ring_host_load_acquire(&flags[0].seq), seq, d.waves.count),
                    ring4_ag_waves_landed(ring_host_load_acquire(&flags[1].seq), seq, d.waves.count));
                if (landed > d.got) {
                    d.got = landed;
                    progress = true;
                }
                if (d.got == d.waves.count) {
                    ring_host_to_gpu_dma_fence();
                    ring_host_store_release(&slot.peer_rx_flag[k][d.lane].seq, seq);
                    ++d.in;
                    d.got = 0u;
                }
            }
            const uint32_t* pending = peer_rail_pending_[ring_peer_index(rank, d.to)];
            if (d.hop < 3 && d.sent < d.sendable() && std::max(pending[0], pending[1]) < kRing4AgWavesInFlight) {
                if (!post_wave(d)) return fail();
                if (++d.sent == d.waves.count) {
                    ++d.hop;
                    d.sent = 0u;
                }
                progress = true;
            }
        }
        if (progress) continue;
        if ((spins & 3u) == 0u && total_pending_sends_ > 0u && !reap_direct_send_cqes()) return fail();
        if (stopped()) return fail();
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return fail();
        }
        ring_cpu_pause();
    }
    return finish_ring4_allgather(slot, slot_idx, seq);
}

uint32_t GpuDirectRingProxy::finish_ring4_allgather(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq) noexcept {
    has_prev_pairwise_      = true;
    prev_pairwise_slot_idx_ = slot_idx;
    prev_pairwise_seq_      = seq;
    prev_pairwise_dual_     = true;
    slot.last_wire_rounds   = 3u;
    slot_posting_complete_[slot_idx] = true;
    if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
    if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
        ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
        ring_host_store_release(&slot.send_done_seq, seq);
    }
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_direct_ring4_bcast(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t chunk_bytes
) noexcept {
    // Rank 0 has two cables of 200 Gb/s. Sending the whole chunk to each worker puts 1.5 copies on each of
    // them, and the copy for rank 2 passes a relay thread. Here every cable carries half a chunk per
    // direction: the first half goes 0 -> 1 -> 2 -> 3, the second 0 -> 3 -> 2 -> 1, neighbours only.
    // The bytes land in rx_buf[ring_peer_index(rank, 0)] of each worker, as for the plain broadcast, and are
    // passed on from there. The slot keeps that buffer until send_done_seq, so no copy is needed.
    //
    // Grants: a worker tells its upstream neighbour that the slot is free. Ranks 1 and 3 tell rank 0 only
    // after rank 2 has told them, so rank 0 leaves this op knowing that all workers have entered it. The ops
    // that follow rely on that before they write into a slot (the plain broadcast gives the same guarantee).
    // Every token is awaited, and so is every segment flag: none can land late, on top of a newer one.
    const int root = ring_op_root(slot.op);
    if (root < 0 || root >= 4) return kRingStatusInvalidOp;
    if (!begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;

    const int rank      = cfg_.rank;
    const int rel       = (rank - root + 4) & 3;
    const int root_pidx = rank == root ? -1 : ring_peer_index(rank, root);
    const bool dual     = use_dual_rail(chunk_bytes, slot.flags);

    struct Direction {
        Ring4BcastHalf half;
        int      next = 0, prev = 0;             // neighbours down and up the path
        bool     receives = false, sends = false;
        bool     granted = false;                // `next` may be written to
        bool     grant_due = false;              // `prev` still has to hear from us
        uint32_t got = 0u, sent = 0u;            // segments
    } dirs[2];
    for (int d = 0; d < 2; ++d) {
        const int hop = d == 0 ? rel : (4 - rel) & 3; // position on the path, 0 = root
        dirs[d].half      = ring4_bcast_half(chunk_bytes, d);
        dirs[d].next      = d == 0 ? (rank + 1) & 3 : (rank + 3) & 3;
        dirs[d].prev      = d == 0 ? (rank + 3) & 3 : (rank + 1) & 3;
        dirs[d].receives  = hop > 0;
        dirs[d].sends     = hop < 3;
        dirs[d].grant_due = dirs[d].receives;
    }

    const auto seg_flags = [&](int d, uint32_t seg) noexcept -> const RingPeerRxFlag* {
        const uint32_t i = static_cast<uint32_t>(d) * kRing4BcastMaxSegs + seg;
        return slot.peer_wave_rx_flag[i / kRingWormholeNumWaves][i % kRingWormholeNumWaves];
    };
    const auto send_grant = [&](int peer) noexcept {
        size_t flag_off = 0u;
        return direct_slab_offset(&slot.phase_ready_flag[ring_peer_index(peer, rank)].seq, flag_off) &&
               post_direct_phase_ack(slot_idx, peer, flag_off, seq);
    };
    bool first = true;
    const auto send_segment = [&](int d, uint32_t seg) noexcept {
        const Direction& dir = dirs[d];
        const uint8_t* src = rank == root ? slot.tx_buf : slot.rx_buf[root_pidx];
        const RingPeerRxFlag* flags = seg_flags(d, seg);
        const size_t off = dir.half.seg_off(seg), len = dir.half.seg_len(seg);
        size_t src_off = 0u, dst_off = 0u, f0_off = 0u, f1_off = 0u;
        // All ranks allocate identical slabs, so local offsets address the peer's slab.
        if (!direct_slab_offset(src, src_off) ||
            !direct_slab_offset(slot.rx_buf[ring_peer_index(dir.next, root)], dst_off) ||
            !direct_slab_offset(&flags[0].seq, f0_off) || !direct_slab_offset(&flags[1].seq, f1_off) ||
            !post_direct_peer_split(slot_idx, dir.next, src_off + off, dst_off + off, len, f0_off, f1_off, seq,
                                    dual, use_inline_hint(len, slot.flags), first)) {
            return false;
        }
        first = false;
        return true;
    };

    // One loop drives both directions, so a stalled one never holds up the other.
    const auto run = [&]() noexcept -> uint32_t {
        bool published = rank == root;
        std::chrono::steady_clock::time_point deadline{};
        for (uint32_t spins = 0u;;) {
            if (stopped()) return kRingStatusTransportFailed;
            bool progress = false, done = true;
            for (int d = 0; d < 2; ++d) {
                Direction& dir = dirs[d];
                if (dir.sends && !dir.granted &&
                    ring_seq_reached(ring_host_load_acquire(
                        &slot.phase_ready_flag[ring_peer_index(rank, dir.next)].seq), seq)) {
                    dir.granted = true;
                    progress = true;
                }
                if (dir.grant_due && (dir.prev != root || dir.granted)) {
                    if (!send_grant(dir.prev)) return kRingStatusTransportFailed;
                    dir.grant_due = false;
                    progress = true;
                }
                while (dir.receives && dir.got < dir.half.n_segs) {
                    const RingPeerRxFlag* flags = seg_flags(d, dir.got);
                    if (!ring_seq_reached(ring_host_load_acquire(&flags[0].seq), seq) ||
                        (dual && dir.half.seg_len(dir.got) >= 2u &&
                         !ring_seq_reached(ring_host_load_acquire(&flags[1].seq), seq))) {
                        break;
                    }
                    ++dir.got;
                    progress = true;
                }
                const uint32_t ready = dir.receives ? dir.got : dir.half.n_segs;
                while (dir.sends && dir.granted && dir.sent < ready) {
                    if (!send_segment(d, dir.sent)) return kRingStatusTransportFailed;
                    ++dir.sent;
                    progress = true;
                }
                done = done && !dir.grant_due && (!dir.receives || dir.got == dir.half.n_segs) &&
                       (!dir.sends || dir.sent == dir.half.n_segs);
            }
            if (!published && dirs[0].got == dirs[0].half.n_segs && dirs[1].got == dirs[1].half.n_segs) {
                // The GPU waits on the flags of a plain broadcast from rank 0.
                ring_host_to_gpu_dma_fence();
                ring_host_store_release(&slot.peer_rx_flag[root_pidx][0].seq, seq);
                if (dual) ring_host_store_release(&slot.peer_rx_flag[root_pidx][1].seq, seq);
                published = true;
            }
            if (done) return kRingStatusOk;
            if (progress) continue;
            if ((spins & 3u) == 0u && total_pending_sends_ > 0u && !reap_direct_send_cqes()) {
                return kRingStatusTransportFailed;
            }
            if (spins == 0u) deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                return kRingStatusTimeout;
            }
            ring_cpu_pause();
        }
    };
    const uint32_t st = run();
    if (!finish_posting(slot, slot_idx, seq, st == kRingStatusOk)) {
        return st != kRingStatusOk ? st : kRingStatusTransportFailed;
    }
    slot.last_wire_rounds = 3u;
    return kRingStatusOk;
}

// What a running op still has to do on the switchless ring. A step runs once its flags have reached
// the op's seq: it sends bytes to a neighbour, most of them received from the other one, or it tells the
// local GPU that data is complete.
struct GpuDirectRingProxy::Ring4Steps {
    struct Step { // zeroed by `Step s{}`
        const RingPeerRxFlag* wait[2];    // null: nothing to wait for
        RingPeerRxFlag*       publish[4]; // if publish[0] is set, these are raised here and nothing is sent
        int                   dst;
        uint32_t              rail;
        const uint8_t*        src;
        const uint8_t*        to;         // our address of the place in dst's slab
        size_t                nbytes;
        const RingPeerRxFlag* flag;       // raised on dst behind the bytes, same convention
    };
    static constexpr uint32_t kMax = 16u; // four waves of two halves and two flags
    Step     step[kMax];                  // left uninitialised: most ops have none
    uint32_t count   = 0u;
    uint32_t pending = 0u; // bit i: step[i] is not done

    void add(const Step& s) noexcept {
        if (count >= kMax) std::abort();
        pending |= 1u << count;
        step[count++] = s;
    }
};

bool GpuDirectRingProxy::ring4_native_ag(size_t nbytes) const noexcept {
    return ring4_ag_min_ != 0u && nbytes >= std::max(ring4_ag_min_, ring4_opt::kBf16AgFloorBytes);
}

bool GpuDirectRingProxy::ring4_native_decode_ar(size_t nbytes) const noexcept {
    return ring4_decode_ar_min_ != 0u && nbytes >= std::max(ring4_decode_ar_min_, ring4_opt::kBf16AgFloorBytes);
}

bool GpuDirectRingProxy::ring4_paired_rs_active(size_t total_tx_bytes) const noexcept {
    return ring4_wh_paired_rs_min_ != 0u && total_tx_bytes >= ring4_wh_paired_rs_min_;
}

// Plans the second stage of an all-gather of `nbytes` per rank whose first stage sends to the two
// neighbours only. The first half of the previous rank's data goes on to the next rank, the second half
// of the next rank's data to the previous one, each as soon as its rail flag is here. The opposite rank's
// data thus reaches us as two halves from two cables, at the offsets a direct send would have used.
// Their flags are ones that no consumer of this op looks at. The flags the GPU waits for are raised by
// this thread, each only when all the bytes it stands for have landed.
void GpuDirectRingProxy::ring4_add_gather(
    GpuDirectRingSlot& slot, Ring4Steps& steps, Ring4Gather kind, int wave,
    size_t rx_byte_off, size_t nbytes, bool dual
) const noexcept {
    const int  rank = cfg_.rank;
    const auto gpu_flags = [&](int origin) -> RingPeerRxFlag* {
        const int k = ring_peer_index(rank, origin);
        return kind == Ring4Gather::BF16_OP ? slot.peer_rx_flag[k] : slot.peer_wave_rx_flag[k][wave];
    };
    // Four waves use every peer_wave_rx_flag, which leaves them one spare flag per half and so one rail.
    const bool two_rails = dual && kind != Ring4Gather::FOUR_WAVE;
    const auto spare = [&](int half, int rail) -> RingPeerRxFlag* {
        if (kind != Ring4Gather::FOUR_WAVE) return &slot.peer_wave_rx_flag[wave][2 + half][rail];
        return wave < 3 ? &slot.peer_rx_flag[wave][half] : &slot.peer_rx_flag_r1[0][half];
    };

    for (int half = 0; half < 2; ++half) {
        const int    origin = (rank + (half == 0 ? 3 : 1)) & 3;
        const int    dst    = origin ^ 2;
        const size_t begin  = half == 0 ? 0u : nbytes / 2u;
        const size_t len    = half == 0 ? nbytes / 2u : nbytes - nbytes / 2u;
        const size_t cut    = two_rails ? len / 2u : len;
        Ring4Steps::Step s{};
        s.wait[0] = &gpu_flags(origin)[dual ? half : 0]; // rail r carries half r
        s.dst     = dst;
        s.rail    = dual && !two_rails ? static_cast<uint32_t>((wave + half) & 1) : 0u;
        s.src     = slot.rx_buf[ring_peer_index(rank, origin)] + rx_byte_off + begin;
        s.to      = slot.rx_buf[ring_peer_index(dst, origin)] + rx_byte_off + begin;
        s.nbytes  = cut;
        s.flag    = spare(half, 0);
        steps.add(s);
        if (two_rails) {
            s.rail   = 1u;
            s.src   += cut;
            s.to    += cut;
            s.nbytes = len - cut;
            s.flag   = spare(half, 1);
            steps.add(s);
        }
    }

    RingPeerRxFlag* done = gpu_flags(rank ^ 2);
    if (dual) {
        for (int half = 0; half < 2; ++half) {
            Ring4Steps::Step s{};
            s.wait[0]    = spare(half, 0);
            s.wait[1]    = two_rails ? spare(half, 1) : nullptr;
            s.publish[0] = &done[half];
            steps.add(s);
        }
    } else {
        // A single-rail consumer looks at one flag for the whole payload.
        Ring4Steps::Step s{};
        s.wait[0]    = spare(0, 0);
        s.wait[1]    = spare(1, 0);
        s.publish[0] = &done[0];
        steps.add(s);
    }
}

bool GpuDirectRingProxy::post_direct_part(
    uint32_t slot_idx, int peer_rank, uint32_t rail, const void* src, const void* dst,
    size_t nbytes, const RingPeerRxFlag* flag, uint64_t seq
) noexcept {
    const int pidx = ring_peer_index(cfg_.rank, peer_rank, cfg_.world_size);
    size_t src_off = 0u, dst_off = 0u, flag_off = 0u;
    if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers) || rail > 1u ||
        !direct_slab_offset(src, src_off) || !direct_slab_offset(dst, dst_off) ||
        !direct_slab_offset(&flag->seq, flag_off) ||
        !transport_->post_direct_write_with_flag(
            peer_rank, rail, src_off, dst_off, nbytes, flag_off, seq, encode_direct_wr_id(slot_idx, seq))) {
        return false;
    }
    peer_rail_pending_[pidx][rail] += 1u;
    slot_pending_sends_[slot_idx]  += 1u;
    total_pending_sends_           += 1u;
    direct_sends_posted_.fetch_add(1u, std::memory_order_relaxed);
    pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    transport_->record_direct_stats(nbytes, rail == 0u ? nbytes : 0u, rail == 1u ? nbytes : 0u, false, false);
    return true;
}

// Does every step whose flags are here. False if a send failed or the ring is stopping.
bool GpuDirectRingProxy::ring4_run_steps(
    uint32_t slot_idx, uint64_t seq, Ring4Steps& steps, bool& progress
) noexcept {
    const auto landed = [&](const RingPeerRxFlag* f) {
        return f == nullptr || ring_seq_reached(ring_host_load_acquire(&f->seq), seq);
    };
    for (uint32_t i = 0u; i < steps.count; ++i) {
        const Ring4Steps::Step& s = steps.step[i];
        if ((steps.pending & (1u << i)) == 0u || !landed(s.wait[0]) || !landed(s.wait[1])) continue;
        if (stopped()) return false;
        if (s.publish[0] != nullptr) {
            ring_host_to_gpu_dma_fence();
            for (RingPeerRxFlag* f : s.publish) {
                if (f) ring_host_store_release(&f->seq, seq);
            }
        } else if (s.nbytes == 0u) {
            size_t flag_off = 0u;
            if (!direct_slab_offset(&s.flag->seq, flag_off) ||
                !post_direct_phase_ack(slot_idx, s.dst, flag_off, seq)) return false;
        } else if (!post_direct_part(slot_idx, s.dst, s.rail, s.src, s.to, s.nbytes, s.flag, seq)) {
            return false;
        }
        steps.pending &= ~(1u << i);
        progress = true;
    }
    return true;
}

uint32_t GpuDirectRingProxy::ring4_finish_steps(uint32_t slot_idx, uint64_t seq, Ring4Steps& steps) noexcept {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
    for (uint32_t spins = 0u; steps.pending != 0u;) {
        bool progress = false;
        if (stopped() || !ring4_run_steps(slot_idx, seq, steps, progress)) return kRingStatusTransportFailed;
        if (progress) continue;
        if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return kRingStatusTimeout;
        }
        ring_cpu_pause();
    }
    return kRingStatusOk;
}

// SWA boundary rows on the switchless ring: only the parts that ring4_opt::swa_boundary_needed names,
// over neighbour cables only. rx_buf of every other rank keeps what an older op left there.
//
// A full all-gather also proves to each rank that all others have entered `seq`, and later ops write into
// a peer's slot on the strength of it. Tokens keep that promise here. Each rank sends one to both
// neighbours on entry, and data goes to a rank only after its token. Once both have arrived it sends a
// second one to the next rank, which so learns that its opposite rank is here too. Only then are the
// flags of the parts that nobody sends raised, and the GPU waits for those like for any other.
uint32_t GpuDirectRingProxy::run_ring4_swa_boundary(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t nbytes
) noexcept {
    const int  rank = cfg_.rank;
    const int  next = (rank + 1) & 3;
    const int  prev = (rank + 3) & 3;
    const bool dual = use_dual_rail(nbytes, slot.flags);
    // phase_ready_flag[0]: entry token of the previous rank, [2]: of the next one, [1]: second token.
    const RingPeerRxFlag* const token_of_prev = &slot.phase_ready_flag[0];
    const RingPeerRxFlag* const token_of_next = &slot.phase_ready_flag[2];
    const RingPeerRxFlag* const second_token  = &slot.phase_ready_flag[1];

    Ring4Steps steps;
    {
        Ring4Steps::Step s{};
        s.wait[0] = token_of_prev;
        s.wait[1] = token_of_next;
        s.dst     = next;
        s.flag    = second_token;
        steps.add(s);
    }
    for (const int dst : {next, prev}) {
        for (int origin = 0; origin < 4; ++origin) {
            if (!ring4_opt::swa_boundary_needed(dst, origin) ||
                ring4_opt::swa_boundary_sender(origin, dst) != rank) continue;
            const int at = ring_peer_index(dst, origin);
            for (int rail = 0; rail < (dual ? 2 : 1); ++rail) {
                const size_t begin = rail == 0 ? 0u : nbytes / 2u;
                Ring4Steps::Step s{};
                s.wait[0] = dst == next ? token_of_next : token_of_prev;
                s.dst     = dst;
                s.rail    = static_cast<uint32_t>(rail);
                s.src     = slot.tx_buf + begin;
                s.to      = slot.rx_buf[at] + begin;
                s.nbytes  = !dual ? nbytes : (rail == 0 ? nbytes / 2u : nbytes - nbytes / 2u);
                s.flag    = &slot.peer_rx_flag[at][rail];
                if (origin != rank) {
                    const int from = ring_peer_index(rank, origin);
                    s.wait[1] = &slot.peer_rx_flag[from][rail];
                    s.src     = slot.rx_buf[from] + begin;
                }
                steps.add(s);
            }
        }
    }
    {
        Ring4Steps::Step s{};
        s.wait[0] = second_token;
        s.wait[1] = token_of_next;
        int n = 0;
        for (int origin = 0; origin < 4; ++origin) {
            if (origin == rank || ring4_opt::swa_boundary_needed(rank, origin)) continue;
            RingPeerRxFlag* flags = slot.peer_rx_flag[ring_peer_index(rank, origin)];
            s.publish[n++] = &flags[0];
            s.publish[n++] = &flags[1];
        }
        steps.add(s);
    }

    if (!begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
    size_t to_next = 0u, to_prev = 0u;
    const bool entered = direct_slab_offset(&token_of_prev->seq, to_next) &&
                         direct_slab_offset(&token_of_next->seq, to_prev) &&
                         post_direct_phase_ack(slot_idx, next, to_next, seq) &&
                         post_direct_phase_ack(slot_idx, prev, to_prev, seq);
    const uint32_t st = entered ? ring4_finish_steps(slot_idx, seq, steps) : kRingStatusTransportFailed;
    if (!finish_posting(slot, slot_idx, seq, st == kRingStatusOk)) return st != kRingStatusOk ? st : kRingStatusTransportFailed;
    slot.last_wire_rounds = 1u;
    return kRingStatusOk;
}

bool GpuDirectRingProxy::receive_and_reduce_rsag(
    GpuDirectRingSlot& slot, uint64_t seq, const RingQuarterPartition& part,
    size_t r1_rx_off, uint64_t posted_ns, uint64_t& recv_ns
) noexcept {
    const uint32_t peers = static_cast<uint32_t>(cfg_.world_size) - 1u;
    const size_t count = part.q_len[cfg_.rank];
    const bool dual = use_dual_rail(count * sizeof(float), slot.flags);
    const bool quad = (cfg_.world_size == 2) && use_quad_rail(count * sizeof(float), slot.flags);
    // Each sender splits this owner's part at the same byte offset. Decode
    // rows give two whole, cache-line-aligned ranges: 640*M floats each for
    // four ranks, a multiple of 32 for three (kRingThirdAlignElems).
    // Keep uneven parts, quad-rail, and helper-pool jobs as a single reduction.
    const bool can_split = dual && !quad && slot.elem_count <= 16u * kRingWormholeHiddenSize &&
        slot.elem_count % kRingWormholeHiddenSize == 0 && (!rsag_pool_ || count < rsag_min_elems_);
    const float* src[4]{};
    src[cfg_.rank] = reinterpret_cast<const float*>(slot.tx_buf) + part.q_off[cfg_.rank];
    for (int k = 0; k < static_cast<int>(peers); ++k) {
        src[ring_peer_rank(cfg_.rank, k, cfg_.world_size)] = reinterpret_cast<const float*>(slot.rx_buf[k] + r1_rx_off);
    }
    auto* dst = reinterpret_cast<uint16_t*>(slot.aux_buf);
    const auto reduce_half = [&](size_t offset) {
        ds41_ring_add_ranks_f32_to_bf16_rn(src, cfg_.world_size, offset, dst, count / 2);
    };

    // Latch each rail independently. Only the proxy reads the arrived
    // ranges, and neither the GPU nor the AG senders see partial results.
    uint32_t next_peer[2]{};
    const auto ready = [&](unsigned rail) {
        auto& k = next_peer[rail];
        while (k < peers) {
            if (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[k][rail].seq), seq))
                return false;
            ++k;
        }
        return true;
    };
    std::chrono::steady_clock::time_point deadline{};
    uint32_t waiting_peer = peers;
    uint32_t spins = 0;
    size_t remaining_offset = 0;
    bool split = false;
    uint64_t early_ns = 0;
    for (;;) {
        const bool first = ready(0);
        const bool second = (!dual && !quad) || ready(1);
        const bool aux_ok = !quad || (
            ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[1][0].seq), seq) &&
            ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[1][1].seq), seq));
        if (stop_requested_.load(std::memory_order_acquire) ||
            ring_host_load_acquire_u32(&ctrl_->fault) != 0u) return false;
        if (first && second && aux_ok) break;
        // Keep the per-peer timeout, starting the clock only
        // when a flag is missing. Both cursors advance monotonically.
        const auto missing = (!aux_ok) ? 0u : ((dual || quad) ? std::min(next_peer[0], next_peer[1]) : next_peer[0]);
        if (missing != waiting_peer) {
            waiting_peer = missing;
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        }
        if (can_split && !split && (first || second)) {
            const auto start = posted_ns ? proxy_ns() : 0;
            reduce_half(first ? 0 : count / 2);
            remaining_offset = first ? count / 2 : 0;
            split = true;
            if (posted_ns) early_ns = proxy_ns() - start;
            continue;
        }
        // Limit time away from RX flags to one peer per poll. The full
        // reap after the last AG post still covers all outstanding sends.
        if (total_pending_sends_ && (spins & 3u) == 3u &&
            !reap_peer_send_cqes((spins / 4u) % peers, true)) return false;
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return false;
        }
        ring_cpu_pause();
    }
    // Preserve the P38A time breakdown by charging both halves to reduce.
    if (posted_ns) recv_ns = proxy_ns() - posted_ns - early_ns;
    if (split) reduce_half(remaining_offset);
    else if (count) reduce_rsag(src, dst, count);
    return true;
}

void GpuDirectRingProxy::thread_main() {
    const int target_cpu = cfg_.pin_cpu;
    if (target_cpu >= 0) {
        const bool ok = pin_proxy_thread(target_cpu, cfg_.sched_fifo_prio);
#if defined(__linux__)
        if (!ok) {
            rsag_pool_.reset();
            rsag_threads_.store(1, std::memory_order_relaxed);
        }
#endif
        pinned_cpu_ok_.store(ok, std::memory_order_release);
        pinned_cpu_id_.store(target_cpu, std::memory_order_release);
    }

    uint64_t expected_seq = cfg_.initial_seq + 1ull; // Unsigned wraparound safe
    uint32_t slot_idx     = 0u;                      // Strict 0 -> 1 -> 2 -> 0 cadence
    auto now_ns = []() noexcept -> uint64_t {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    };
    const RoceNapConfig nap_cfg = parse_roce_nap_config_env(cfg_.idle_spin_ns, cfg_.idle_sleep_us);
    RoceIdleNapController nap_ctrl(nap_cfg, now_ns());
    uint32_t empty_spins  = 0u;
    uint32_t reap_div     = 0u;
    const bool wfet_on    = ds41::arm64_wfet::enabled(ds41::arm64_wfet::kBitProxy);
    const uint64_t wfet_ticks = wfet_on ? ds41::arm64_wfet::wfet_ticks() : 0ull;
    const uint64_t wfet_spin_ticks = wfet_on ? ds41::arm64_wfet::spin_ticks() : 0ull;
    uint64_t last_active_ticks = wfet_on ? ds41::arm64_wfet::read_cntvct() : 0ull;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        // Check GPU doorbell FIRST before polling NIC send CQs so the critical
        // GPU->NIC wakeup path pays zero `ibv_poll_cq` latency (< 0.5 us)!
        GpuDirectRingSlot& slot = ctrl_->slots[slot_idx];
        const uint64_t ready_seq = ring_host_load_acquire(&slot.gpu_ready_seq);

        if (ring_seq_reached(ready_seq, expected_seq)) {
            // Sticky fault suppression (P0-4): once ctrl_->fault is non-zero, NEVER dispatch
            // another transport op or touch live QPs/buffers — release doorbells with the
            // sticky fault code so any already-waiting stream unblocks fail-closed!
            bool direct_peer_flag_done = false;
            const uint32_t prior_fault = ring_host_load_acquire_u32(&ctrl_->fault);
            const uint32_t st = (prior_fault != 0u)
                ? prior_fault
                : dispatch_slot(slot, slot_idx, expected_seq, direct_peer_flag_done);
            slot.status = st;
            if (st != kRingStatusOk) {
                fault_count_.fetch_add(1u, std::memory_order_relaxed);
                ring_host_latch_fault_release_u32(&ctrl_->fault, st);
                ring_host_to_gpu_dma_fence();
                ring_host_store_release(&slot.cpu_done_seq, expected_seq);
                // Do NOT publish send_done_seq on a failed operation: partial-post DMA
                // (e.g. rail 0 posted before rail 1 failed) may still be reading slot.tx_buf;
                // GPU send-credit waiters unblock fail-closed via ctrl_->fault != 0!
            } else if (!direct_peer_flag_done) {
                // Legacy / fallback path: ensure all RDMA/CPU writes into slot buffers are
                // visible to GB10 GPU BEFORE releasing cpu_done_seq!
                ring_host_to_gpu_dma_fence();
                ring_host_store_release(&slot.cpu_done_seq, expected_seq);
                ring_host_store_release(&slot.send_done_seq, expected_seq);
            }

            ops_completed_.fetch_add(1u, std::memory_order_release);
            last_completed_seq_.store(expected_seq, std::memory_order_release);

            expected_seq += 1ull;
            slot_idx = (slot_idx + 1u) % kGpuDirectRingSlots;
            empty_spins = 0u;
            reap_div = 0u;
            wake_latch_.note_activity();
            nap_ctrl.on_activity(now_ns());
            if (wfet_on) last_active_ticks = ds41::arm64_wfet::read_cntvct();
            continue;
        }

        // Reap Direct-MR Send CQEs off the critical wakeup path: immediately if the
        // NEXT slot still holds pending sends (so GPU send-credit unblocks ASAP),
        // otherwise every 4 idle spins to keep `gpu_ready_seq` polling razor-sharp.
        if (direct_mr_active_ && total_pending_sends_ > 0u) {
            if (slot_pending_sends_[slot_idx] > 0u || ((++reap_div & 3u) == 0u)) {
                (void)reap_direct_send_cqes();
            }
        }

        // Opt-in ARM64 FEAT_WFxT cool-wait after hot-burst spin grace (only when all
        // Direct-MR sends have retired so pending send CQEs are never delayed): arm LDAXR
        // on slot.gpu_ready_seq so GPU NVLink-C2C stores wake the core in hardware.
        if (wfet_on && total_pending_sends_ == 0u &&
            (ds41::arm64_wfet::read_cntvct() - last_active_ticks) >= wfet_spin_ticks) {
            const uint32_t sleep_us = nap_ctrl.evaluate_idle_us(now_ns(), total_pending_sends_);
            if (sleep_us > 0u) {
                if (nap_wait_us(sleep_us)) {
                    empty_spins = 0u;
                    nap_ctrl.on_activity(now_ns());
                    last_active_ticks = ds41::arm64_wfet::read_cntvct();
                }
                continue;
            }
            ds41::arm64_wfet::park_eq_u64_ticks(&slot.gpu_ready_seq, ready_seq, wfet_ticks);
            continue;
        }

        // Adaptive idle RDMA proxy nap (Ash Hart / TensorFold `roce_nap.zig`):
        // hot-spin during `spin_grace_ns` (or while send CQEs are draining), then transition
        // cleanly to light nap (20..100 us) and deep nap (>= 2 s) for cool GB10 thermals.
        if (total_pending_sends_ == 0u && (++empty_spins & 255u) == 0u) {
            const uint32_t sleep_us = nap_ctrl.evaluate_idle_us(now_ns(), total_pending_sends_);
            if (sleep_us > 0u) {
                if (nap_wait_us(sleep_us)) {
                    empty_spins = 0u;
                    nap_ctrl.on_activity(now_ns());
                }
                continue;
            }
        }
        ring_cpu_pause();
    }

    // Shutdown drain: reap any remaining Direct-MR Send CQEs cleanly before teardown!
    if (direct_mr_active_ && total_pending_sends_ > 0u) {
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (total_pending_sends_ > 0u && std::chrono::steady_clock::now() < dl) {
            if (!reap_direct_send_cqes()) break;
            ring_cpu_pause();
        }
    }

    running_.store(false, std::memory_order_release);
}

uint32_t GpuDirectRingProxy::dispatch_slot(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    slot.last_wire_rounds = 0u;
    direct_peer_flag_out = false;
    if ((cfg_.world_size != 4 && ring_op_needs_four_ranks(slot.op)) ||
        (cfg_.world_size != 3 && ring_op_needs_three_ranks(slot.op))) return kRingStatusInvalidOp;
    if (ring_uses_rx_credit(cfg_.world_size)) {
        // Everything below overwrites the slot: peers once they have our grant, or our own two-sided receive.
        const uint32_t st = wait_slot_consumed(slot, seq);
        if (st != kRingStatusOk) return st;
    }
    switch (slot.op) {
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return run_rs_f32_ag_bf16_2round(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
            return run_alltoall_var_bytes_1hop(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR:
            return run_wormhole_low_m_waves(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16:
            return run_wormhole_high_m_waves(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16:
            return run_wormhole_2wave_rsag(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::MESH3_2WAVE_F32_1HOP:
            return run_mesh3_2wave(slot, slot_idx, seq, direct_peer_flag_out);
        default:
            return run_peer_exchange(slot, slot_idx, seq, direct_peer_flag_out);
    }
}

// What this rank sends to and gets from each peer, in peer order k = 0 .. world - 2.
struct GpuDirectRingProxy::PeerPlan {
    const uint8_t* tx[kGpuDirectRingPeers]{};
    size_t         tx_bytes[kGpuDirectRingPeers]{};
    uint8_t*       rx[kGpuDirectRingPeers]{};       // exchange_round path only
    size_t         rx_bytes[kGpuDirectRingPeers]{}; // exchange_round path only
    size_t         remote_rx_off = 0u;              // Direct-MR: offset inside the peer's rx_buf
    bool           send[kGpuDirectRingPeers]{true, true, true};
    // Rendezvous: `send_ready` grants this rank's slot to a peer, `wait_ready` holds every write until
    // that peer's grant for `seq` is here. See ring_uses_rx_credit. In a four-rank BCAST entering `seq`
    // is the proof that the slot's previous payload has been read.
    bool           send_ready[kGpuDirectRingPeers]{};
    bool           wait_ready = false;
    // Four-rank switched rooted broadcasts have no receive credit on subsequent small ops: wait
    // until every peer has entered `seq` before sending to any peer so no fast peer can wrap
    // 3 ops ahead and overwrite a lagging peer's slot rx_buf while it is still unpacking.
    bool           wait_all_ready = false;
    // Shared port: the token to the next rank waits until the previous rank's payload has landed, so
    // a cyclic shift runs (all to next, then all to previous) and no receiver has two senders.
    bool           one_sender = false;
    bool           far_first  = false; // switchless 4-ring: the two-hop peer goes first
};

bool GpuDirectRingProxy::stopped() const noexcept {
    return stop_requested_.load(std::memory_order_acquire) || ring_host_load_acquire_u32(&ctrl_->fault) != 0u;
}

// Until the local consumer has released what this slot held before `seq`. A producer that takes its
// send credit has seen that already, so this is one load. Other slots' completions are still reaped.
uint32_t GpuDirectRingProxy::wait_slot_consumed(const GpuDirectRingSlot& slot, uint64_t seq) noexcept {
    const uint64_t prev = seq - static_cast<uint64_t>(kGpuDirectRingSlots);
    std::chrono::steady_clock::time_point deadline{};
    for (uint32_t spins = 0u; !ring_seq_reached(ring_host_load_acquire(&slot.rx_consumed_seq), prev); ++spins) {
        if (stopped() || !reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (spins == 0u) {
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        } else if ((spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            return kRingStatusTimeout;
        }
        ring_cpu_pause();
    }
    return kRingStatusOk;
}

bool GpuDirectRingProxy::begin_posting(uint32_t slot_idx, uint64_t seq) noexcept {
    if (!wait_slot_sends_free(slot_idx)) return false;
    slot_posting_complete_[slot_idx] = false;
    slot_pending_seq_[slot_idx]      = seq;
    return true;
}

bool GpuDirectRingProxy::finish_posting(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool posted
) noexcept {
    slot_posting_complete_[slot_idx] = true;
    if (!posted || !reap_direct_send_cqes()) return false;
    // Every CQE may already have been reaped while posting was still marked incomplete.
    if (slot_pending_sends_[slot_idx] == 0u && ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
        ring_host_store_release(&slot.send_done_seq, seq);
    }
    return true;
}

// DS41_RING4_PAIRED_RS (ds41_ring4_paired_rs.hpp): PREFILL_RS over the two cables of this rank. The
// opposite rank is never addressed.
//
// The op returns once stage 2 is posted, and by then all four ranks have entered it. The barrier
// covers both neighbours. Stage 2 needs the partner's stage 1, which the partner only posts after the
// opposite rank's token. Ops without a barrier rely on this when they write into the oldest slot next.
uint32_t GpuDirectRingProxy::run_ring4_paired_rs(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t nbytes
) noexcept {
    constexpr int kPartner = 0, kOpposite = 1, kCross = 2; // peer indices: rank ^ 1, rank ^ 2, rank ^ 3
    const int  partner = cfg_.rank ^ 1;
    const int  cross   = cfg_.rank ^ 3;
    const bool dual    = use_dual_rail(nbytes, slot.flags); // every segment; the GPU waits ask the same
    const auto landed = [&](const RingPeerRxFlag* rails, uint64_t target, bool both) {
        return ring_seq_reached(ring_host_load_acquire(&rails[0].seq), target) &&
               (!both || ring_seq_reached(ring_host_load_acquire(&rails[1].seq), target));
    };
    // Spins until `done()` while it reaps completions. False on a fault, a stop or a timeout.
    const auto wait_for = [&](auto&& done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        for (uint32_t spins = 0u;; ++spins) {
            if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return false;
            if (stopped()) return false;
            if (done()) return true;
            if ((spins & 4095u) == 4095u && std::chrono::steady_clock::now() > deadline) {
                ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                return false;
            }
            ring_cpu_pause();
        }
    };
    // Part k goes to rx_buf[k] of `peer`. Segment 1 carries the flag of the whole part.
    const auto post = [&](int peer, int k, Ring4PairedSegment s, bool last, bool new_round) {
        const RingPeerRxFlag* rails = last ? slot.peer_rx_flag[k] : slot.peer_wave_rx_flag[k][0];
        const size_t off = static_cast<size_t>(s.off) * sizeof(float);
        size_t tx_off = 0u, rx_off = 0u, f0_off = 0u, f1_off = 0u;
        return direct_slab_offset(slot.tx_buf + static_cast<size_t>(k) * nbytes + off, tx_off) &&
               direct_slab_offset(slot.rx_buf[k] + off, rx_off) &&
               direct_slab_offset(&rails[0].seq, f0_off) && direct_slab_offset(&rails[1].seq, f1_off) &&
               post_direct_peer_split(
                   slot_idx, peer, tx_off, rx_off, static_cast<size_t>(s.len) * sizeof(float), f0_off, f1_off,
                   seq, dual, /*inl=*/false, new_round);
    };

    // The previous paced op must be off the wire and landed here, as in the unpaired schedule.
    const bool check_prev_rx =
        has_prev_pairwise_ && prev_pairwise_slot_idx_ != slot_idx &&
        (seq - prev_pairwise_seq_) < static_cast<uint64_t>(kGpuDirectRingSlots);
    if (!wait_for([&] {
            return total_pending_sends_ == 0u &&
                   (!check_prev_rx || landed(ctrl_->slots[prev_pairwise_slot_idx_].peer_rx_flag[kOpposite],
                                             prev_pairwise_seq_, prev_pairwise_dual_));
        }) ||
        !begin_posting(slot_idx, seq)) {
        return kRingStatusTransportFailed;
    }

    const uint64_t q_elems = nbytes / sizeof(float);
    const Ring4PairedSegment seg[kRing4PairedSegments] = {ring4_paired_segment(q_elems, 0u), ring4_paired_segment(q_elems, 1u)};
    size_t token_partner = 0u, token_cross = 0u;
    bool ok =
        direct_slab_offset(&slot.phase_ready_flag[kPartner].seq, token_partner) &&
        direct_slab_offset(&slot.phase_ready_flag[kCross].seq, token_cross) &&
        post_direct_phase_ack(slot_idx, partner, token_partner, seq) &&
        post_direct_phase_ack(slot_idx, cross, token_cross, seq) &&
        wait_for([&] {
            return ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[kPartner].seq), seq) &&
                   ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[kCross].seq), seq);
        }) &&
        // Stage 1. What the partner's pair sums need goes first, its own quarter last.
        post(partner, kOpposite, seg[0], false, true) &&
        post(partner, kOpposite, seg[1], true, false) &&
        post(partner, kPartner, Ring4PairedSegment{0ull, q_elems}, true, false);
    // Stage 2: the GPU hands over the pair sums of one segment at a time.
    for (uint32_t i = 0u; ok && i < kRing4PairedSegments; ++i) {
        ok = wait_for([&] { return ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[i].seq), seq); }) &&
             post(cross, kCross, seg[i], i + 1u == kRing4PairedSegments, i == 0u);
    }
    if (ok) {
        has_prev_pairwise_      = true;
        prev_pairwise_slot_idx_ = slot_idx;
        prev_pairwise_seq_      = seq;
        prev_pairwise_dual_     = dual;
        slot.last_wire_rounds   = 2u;
    }
    return finish_posting(slot, slot_idx, seq, ok) ? kRingStatusOk : kRingStatusTransportFailed;
}

// DS41_TP3_MOE_2WAVE_AR (ds41_tp3_moe_2wave.hpp): an FP32 all-reduce over the triangle in two waves. The GPU
// submits the op before it has computed the payload, and rings gpu_wave_ready_seq[w] when wave w is complete.
//
// A peer gets a wave once the GPU has rung for it and the peer has granted its slot, and always wave 0 before
// wave 1: the flag of wave 1 is the only one the peer's GPU waits for. A peer that grants late does not hold
// up the other one.
uint32_t GpuDirectRingProxy::run_mesh3_2wave(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    namespace w2 = ds41::tp3_moe_2wave;
    constexpr int kPeers = 2;
    // The kernels write and read the slab of the Direct-MR path only, so nothing else can stand in for it.
    if (cfg_.world_size != kPeers + 1 || !direct_mr_active_ || !ring3_uses_direct_peer_flags(ctrl_, &slot)) return kRingStatusInvalidOp;
    const size_t M = w2::slot_rows(slot);
    if (M == 0u) return kRingStatusInvalidBounds;
    // One decision for both waves, from the size that the GPU wait knows. Else the flags would not match.
    const bool dual = use_dual_rail(w2::total_bytes(M), slot.flags);

    if (!begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
    const auto grant = [&](int k) {
        const int peer = ring_peer_rank(cfg_.rank, k, cfg_.world_size);
        size_t off = 0u;
        return direct_slab_offset(&slot.phase_ready_flag[ring_peer_index(peer, cfg_.rank, cfg_.world_size)].seq, off) &&
               post_direct_phase_ack(slot_idx, peer, off, seq);
    };
    const auto post = [&](int k, int w, bool new_round) {
        const int peer = ring_peer_rank(cfg_.rank, k, cfg_.world_size);
        const int j    = ring_peer_index(peer, cfg_.rank, cfg_.world_size); // our index on the peer
        const w2::Wave part = w2::wave(M, w);
        const RingPeerRxFlag* rails = w + 1 == w2::kWaves ? slot.peer_rx_flag[j] : slot.peer_wave_rx_flag[j][w];
        size_t tx_off = 0u, rx_off = 0u, f0_off = 0u, f1_off = 0u;
        return direct_slab_offset(slot.tx_buf + part.off, tx_off) && direct_slab_offset(slot.rx_buf[j] + part.off, rx_off) &&
               direct_slab_offset(&rails[0].seq, f0_off) && direct_slab_offset(&rails[1].seq, f1_off) &&
               post_direct_peer_split(slot_idx, peer, tx_off, rx_off, part.bytes, f0_off, f1_off, seq, dual,
                                      /*inl=*/false, new_round);
    };
    const auto run = [&]() -> uint32_t {
        for (int k = 0; k < kPeers; ++k) {
            if (stopped() || !grant(k)) return kRingStatusTransportFailed;
        }
        int  next[kPeers]{}; // the wave each peer gets next
        bool rung[w2::kWaves]{}, out_of_order = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        for (uint32_t spins = 0u; next[0] < w2::kWaves || next[1] < w2::kWaves;) {
            if (stopped()) return kRingStatusTransportFailed;
            // The later wave first: only what was rung before wave 0 counts as out of order.
            for (int w = w2::kWaves - 1; w >= 0; --w) {
                rung[w] = rung[w] || ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq);
            }
            if (rung[1] && !rung[0] && !out_of_order) {
                out_of_order = true;
                wormhole_ooo_waves_.fetch_add(1u, std::memory_order_relaxed);
            }
            bool progress = false;
            for (int k = 0; k < kPeers; ++k) {
                if (next[k] == w2::kWaves || !rung[next[k]] ||
                    !ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k].seq), seq)) continue;
                const int w = next[k]++;
                if (!post(k, w, /*new_round=*/w == 0 && next[1 - k] == 0)) return kRingStatusTransportFailed;
                if (next[1 - k] > w) wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                progress = true;
            }
            if (progress) continue;
            if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return kRingStatusTransportFailed;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) return kRingStatusTimeout;
            ring_cpu_pause();
        }
        return kRingStatusOk;
    };
    const uint32_t st = run();
    if (!finish_posting(slot, slot_idx, seq, st == kRingStatusOk)) return st != kRingStatusOk ? st : kRingStatusTransportFailed;
    slot.last_wire_rounds = 1u;
    direct_peer_flag_out  = true;
    return kRingStatusOk;
}

// Direct-MR: posts the plan's tokens, then one RDMA_WRITE + flag per peer, in the staggered order
// (rank + 1), (rank + 2), ... With `wait_ready` each write waits for that peer's token.
uint32_t GpuDirectRingProxy::post_peers(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, const PeerPlan& p, bool round1
) noexcept {
    const int world = cfg_.world_size;
    const int peers = world - 1;
    const auto send_token = [&](int k) {
        const int peer = ring_peer_rank(cfg_.rank, k, world);
        size_t flag_off = 0u;
        return !stopped() && direct_slab_offset(&slot.phase_ready_flag[ring_peer_index(peer, cfg_.rank, world)].seq, flag_off) &&
               post_direct_phase_ack(slot_idx, peer, flag_off, seq);
    };
    uint32_t todo = 0u;
    for (int k = 0; k < peers; ++k) {
        if (p.send[k]) todo |= 1u << k;
        if (p.send_ready[k] && !(p.one_sender && k == 0) && !send_token(k)) return kRingStatusTransportFailed;
    }
    bool token_due = p.one_sender;
    const bool rx_dual = use_dual_rail(p.rx_bytes[1], slot.flags);

    bool first = true;
    std::chrono::steady_clock::time_point deadline{};
    for (uint32_t spins = 0u; todo != 0u || token_due;) {
        if (p.wait_ready && stopped()) return kRingStatusTransportFailed;
        bool progress = false;
        if (token_due && ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][0].seq), seq) &&
            (!rx_dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][1].seq), seq))) {
            if (!send_token(0)) return kRingStatusTransportFailed;
            token_due = false;
            progress = true;
        }
        if (p.wait_all_ready && todo != 0u) {
            bool all_ready = true;
            for (int k = 0; k < peers; ++k) {
                if ((todo & (1u << k)) != 0u &&
                    !ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k].seq), seq)) {
                    all_ready = false;
                    break;
                }
            }
            if (!all_ready) {
                if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return kRingStatusTransportFailed;
                if (spins == 0u) deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
                    ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                    return kRingStatusTimeout;
                }
                ring_cpu_pause();
                continue;
            }
            if (stopped()) return kRingStatusTransportFailed;
        }
        for (int i = 0; i < peers; ++i) {
            const int step = p.far_first && i < 2 ? 2 - i : i + 1;
            const int peer = (cfg_.rank + step) % world;
            const int k    = ring_peer_index(cfg_.rank, peer, world);
            if ((todo & (1u << k)) == 0u) continue;
            if (p.wait_ready) {
                if (!ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k].seq), seq)) continue;
                if (stopped()) return kRingStatusTransportFailed; // time has passed since dispatch
            }
            const int j = ring_peer_index(peer, cfg_.rank, world); // our index on the peer
            const RingPeerRxFlag* flags = round1 ? slot.peer_rx_flag_r1[j] : slot.peer_rx_flag[j];
            const size_t nbytes = p.tx_bytes[k];
            size_t tx_off = 0u, rx_off = 0u, f0_off = 0u, f1_off = 0u;
            // All ranks allocate identical slabs, so local offsets address the peer's slab.
            if (!direct_slab_offset(p.tx[k], tx_off) || !direct_slab_offset(slot.rx_buf[j], rx_off) ||
                !direct_slab_offset(&flags[0].seq, f0_off) || !direct_slab_offset(&flags[1].seq, f1_off)) {
                return kRingStatusTransportFailed;
            }
            if (world == 2 && use_quad_rail(nbytes, slot.flags)) {
                const RingPeerRxFlag* flags2 = round1 ? slot.peer_rx_flag_r1[1] : slot.peer_rx_flag[1];
                size_t f2_off = 0u, f3_off = 0u;
                if (!direct_slab_offset(&flags2[0].seq, f2_off) || !direct_slab_offset(&flags2[1].seq, f3_off) ||
                    !post_direct_peer_quad(slot_idx, peer, tx_off, rx_off + p.remote_rx_off, nbytes,
                                           f0_off, f1_off, f2_off, f3_off, seq,
                                           use_inline_hint(nbytes, slot.flags), first)) {
                    return kRingStatusTransportFailed;
                }
            } else if (!post_direct_peer_split(slot_idx, peer, tx_off, rx_off + p.remote_rx_off, nbytes, f0_off, f1_off, seq,
                                               use_dual_rail(nbytes, slot.flags), use_inline_hint(nbytes, slot.flags), first)) {
                return kRingStatusTransportFailed;
            }
            todo &= ~(1u << k);
            first = false;
            progress = true;
        }
        if (progress) continue;
        if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (spins == 0u) deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return kRingStatusTimeout;
        }
        ring_cpu_pause();
    }
    return kRingStatusOk;
}

// Two-sided fallback. `max_bytes` must be the same on every rank so wire_seq stays aligned
// even when two peers exchange different lengths.
bool GpuDirectRingProxy::exchange_peers(
    const GpuDirectRingSlot& slot, const PeerPlan& p, size_t max_bytes, uint32_t& wire_seq
) {
    const size_t cap = transport_->max_msg_bytes();
    if (cap == 0u) return false;
    for (size_t off = 0u; off < max_bytes; off += cap, ++wire_seq) {
        const auto part = [&](size_t total) { return total > off ? std::min(cap, total - off) : size_t{0}; };
        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        size_t count = 0u;
        for (int k = 0; k < cfg_.world_size - 1; ++k) {
            const size_t tx = part(p.tx_bytes[k]);
            const size_t rx = part(p.rx_bytes[k]);
            const size_t wire = std::max(tx, rx);
            if (wire == 0u) continue;
            RingPeerTransfer& x = xfers[count++];
            x.peer_rank   = ring_peer_rank(cfg_.rank, k, cfg_.world_size);
            x.tx_ptr      = tx > 0u ? p.tx[k] + off : nullptr;
            x.tx_bytes    = tx;
            x.rx_ptr      = rx > 0u ? p.rx[k] + off : nullptr;
            x.rx_bytes    = rx;
            x.wire_bytes  = wire;
            x.seq         = wire_seq;
            x.dual_rail   = use_dual_rail(wire, slot.flags);
            x.inline_hint = use_inline_hint(wire, slot.flags);
        }
        if (count > 0u && !transport_->exchange_round(xfers, count)) return false;
    }
    return true;
}

namespace {
// The one-round ops differ only in these four facts.
struct RingOpShape {
    enum Tx { kSame, kByPeerIndex, kByPeerRank } tx; // which staged payload goes to a peer
    size_t elem_bytes;                               // 0: slot.dtype_bytes
    bool   bulk;                                     // large payloads are paced
    bool   far_first;
};

bool ring_op_shape(GpuDirectRingOp op, RingOpShape& s) noexcept {
    switch (op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:     s = {RingOpShape::kSame, sizeof(float), false, true}; return true;
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:    s = {RingOpShape::kSame, sizeof(uint16_t), false, true}; return true;
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP: s = {RingOpShape::kSame, 1u, false, true}; return true;
        case GpuDirectRingOp::QTAIL_ROOT2_BF16:       s = {RingOpShape::kByPeerIndex, sizeof(uint16_t), false, false}; return true;
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:   s = {RingOpShape::kSame, 1u, true, false}; return true;
        case GpuDirectRingOp::ALLGATHER_FP8_1HOP:     s = {RingOpShape::kSame, 0u, false, false}; return true;
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16: s = {RingOpShape::kByPeerIndex, sizeof(float), true, false}; return true;
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:      s = {RingOpShape::kByPeerRank, 0u, true, false}; return true;
        default:                                      return false;
    }
}
} // namespace

// Every one-round op, both world sizes. Payloads above pairwise_min_bytes are paced: four ranks
// behind a switch run conflict-free pairwise phases (one sender per receiver) or the switchless
// 4-ring schedule; three ranks have one cable per peer and only need the receive credit, which they
// take for every op.
uint32_t GpuDirectRingProxy::run_peer_exchange(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const int world = cfg_.world_size;
    const int peers = world - 1;
    RingOpShape shape{};
    if (!ring_op_shape(slot.op, shape)) return kRingStatusInvalidOp;
    const size_t elem_bytes = shape.elem_bytes ? shape.elem_bytes : slot.dtype_bytes;
    const size_t tx_parts   = shape.tx == RingOpShape::kSame ? 1u : static_cast<size_t>(shape.tx == RingOpShape::kByPeerRank ? world : peers);
    size_t nbytes = 0u, total_tx = 0u;
    if (elem_bytes == 0u || (slot.dtype_bytes != 0u && slot.dtype_bytes != elem_bytes) || slot.elem_count == 0ull ||
        !safe_mul_size(static_cast<size_t>(slot.elem_count), elem_bytes, nbytes) ||
        !safe_mul_size(nbytes, tx_parts, total_tx) ||
        total_tx > slot.tx_capacity_bytes || nbytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    if ((slot.flags & kRingFlagRing4Paired) != 0u) {
        // The GPU side of a paired op is different, so nothing else can stand in for it.
        if (!is_ring4_ || !direct_mr_active_ || slot.op != GpuDirectRingOp::PREFILL_RS_F32_TO_BF16) return kRingStatusInvalidOp;
        if (!ring4_paired_rs_eligible(slot.elem_count, cfg_.pairwise_min_bytes)) return kRingStatusInvalidBounds;
        const uint32_t st = run_ring4_paired_rs(slot, slot_idx, seq, nbytes);
        direct_peer_flag_out = st == kRingStatusOk;
        return st;
    }

    const int  root  = ring_op_root(slot.op); // -1: every rank sends
    if (root >= world) return kRingStatusInvalidOp;
    const bool paced = shape.bulk && nbytes > cfg_.pairwise_min_bytes;
    const bool credit = ring_uses_rx_credit_for_op(world, slot.op, nbytes, cfg_.pairwise_min_bytes);
    PeerPlan p{};
    p.wait_ready = credit || root >= 0;
    p.wait_all_ready = (root >= 0 && world == 4);
    p.one_sender = (world == 3) && paced && transport_->shared_port();
    p.far_first  = shape.far_first && is_ring4_;
    for (int k = 0; k < peers; ++k) {
        const int peer = ring_peer_rank(cfg_.rank, k, world);
        const int part = shape.tx == RingOpShape::kSame ? 0 : (shape.tx == RingOpShape::kByPeerRank ? peer : k);
        p.send[k]       = root < 0 || cfg_.rank == root;
        p.tx[k]         = slot.tx_buf + static_cast<size_t>(part) * nbytes;
        p.tx_bytes[k]   = p.send[k] ? nbytes : 0u;
        p.rx[k]         = slot.rx_buf[k];
        p.rx_bytes[k]   = (root < 0 || peer == root) ? nbytes : 0u;
        p.send_ready[k] = p.wait_ready && p.rx_bytes[k] > 0u;
    }

    if (direct_mr_active_ && ring_host_uses_direct_peer_flags(ctrl_, &slot)) {
        if (is_ring4_ && ring_is_bcast_root_op(slot.op) && (slot.flags & kRingFlagRing4Split) != 0u) {
            const uint32_t st = run_direct_ring4_bcast(slot, slot_idx, seq, nbytes);
            direct_peer_flag_out = st == kRingStatusOk;
            return st;
        }
        if (is_ring4_ && slot.op == GpuDirectRingOp::ALLGATHER_BYTES_1HOP && (slot.flags & kRingFlagSwaBoundary) != 0u) {
            const uint32_t st = run_ring4_swa_boundary(slot, slot_idx, seq, nbytes);
            direct_peer_flag_out = st == kRingStatusOk;
            return st;
        }
        // Only the all-gather has a threshold of its own. A larger one than the pairwise threshold leaves the payloads
        // in between on the pairwise schedule: they stay paced.
        const bool native_ag = slot.op == GpuDirectRingOp::ALLGATHER_BYTES_1HOP &&
            ring4_ag_native(is_ring4_, nbytes, use_dual_rail(nbytes, slot.flags), cfg_.pairwise_min_bytes, cfg_.ring4_ag_min_bytes);
        if ((paced || native_ag) && !credit) {
            size_t tx_off[kGpuDirectRingPeers]{};
            for (int k = 0; k < peers; ++k) {
                if (!direct_slab_offset(p.tx[k], tx_off[k])) return kRingStatusTransportFailed;
            }
            const bool dual = use_dual_rail(nbytes, slot.flags);
            const uint32_t st = native_ag
                ? run_direct_ring4_allgather(slot, slot_idx, seq, tx_off[0], nbytes)
                : run_direct_pairwise_3phase(slot, slot_idx, seq, tx_off[0], tx_off[1], tx_off[2], nbytes, dual,
                                             use_inline_hint(nbytes, slot.flags));
            direct_peer_flag_out = st == kRingStatusOk;
            return st;
        }
        DecodeProfile* sample = nullptr;
        if (profile_decode_) {
            if (slot.op == GpuDirectRingOp::ALLREDUCE_F32_1HOP && slot.elem_count <= kProfileMaxM * 5120 &&
                slot.elem_count % 5120 == 0) sample = &hop_profile_[slot.elem_count / 5120];
            if (slot.op == GpuDirectRingOp::ALLGATHER_BF16_1HOP && slot.elem_count <= kProfileMaxM * 448 &&
                slot.elem_count % 448 == 0) sample = &qkv_profile_[slot.elem_count / 448];
        }
        const auto start = sample ? proxy_ns() : 0;
        const bool native =
            (slot.op == GpuDirectRingOp::ALLGATHER_BF16_1HOP && ring4_native_ag(nbytes)) ||
            ((slot.op == GpuDirectRingOp::ALLREDUCE_F32_1HOP ||
              slot.op == GpuDirectRingOp::ALLREDUCE_BF16_1HOP) &&
             ring4_native_decode_ar(nbytes));
        if (native) p.send[ring_peer_index(cfg_.rank, cfg_.rank ^ 2)] = false;
        if (!begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
        uint32_t st = post_peers(slot, slot_idx, seq, p, /*round1=*/false);
        if (native && st == kRingStatusOk) {
            Ring4Steps steps;
            ring4_add_gather(slot, steps, Ring4Gather::BF16_OP, 0, 0u, nbytes, use_dual_rail(nbytes, slot.flags));
            st = ring4_finish_steps(slot_idx, seq, steps);
        }
        if (sample) {
            sample->post_ns += proxy_ns() - start;
            ++sample->count;
        }
        if (!finish_posting(slot, slot_idx, seq, st == kRingStatusOk)) return st != kRingStatusOk ? st : kRingStatusTransportFailed;
        if (p.wait_ready && stopped()) return kRingStatusTransportFailed;
        slot.last_wire_rounds = native ? 2u : 1u;
        direct_peer_flag_out  = true;
        return kRingStatusOk;
    }

    const uint32_t first_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t wire_seq = first_seq;
    if (!exchange_peers(slot, p, nbytes, wire_seq)) return kRingStatusTransportFailed;
    slot.last_wire_rounds = wire_seq - first_seq;
    return kRingStatusOk;
}

// FP32 reduce-scatter, canonical sum, BF16 all-gather. Each rank owns one part of the vector.
//   Direct-MR round 1 writes into the upper half of the peer's rx_buf, round 2 sends aux_buf into the
//   lower half. The CPU waits for round 1 only; the GPU waits for round 2 and local_aux_ready_seq.
//   With three ranks the receive credit taken before round 1 covers both halves of the peer's rx_buf.
uint32_t GpuDirectRingProxy::run_rs_f32_ag_bf16_2round(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const int    world = cfg_.world_size;
    const size_t n     = static_cast<size_t>(slot.elem_count);
    size_t total_bytes = 0u;
    if (n == 0u || (slot.dtype_bytes != 0u && slot.dtype_bytes != sizeof(float)) ||
        !safe_mul_size(n, sizeof(float), total_bytes) || total_bytes > slot.tx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }
    const RingQuarterPartition part = ring_make_partition(n, world);
    const size_t own_len = part.q_len[cfg_.rank];
    const size_t max_len = part.q_len[world - 1];
    if (own_len * sizeof(uint16_t) > slot.aux_capacity_bytes || (own_len > 0u && !slot.aux_buf)) {
        return kRingStatusInvalidBounds;
    }
    for (int q = 0; q < world; ++q) {
        if (q != cfg_.rank && part.q_len[q] * sizeof(uint16_t) > slot.rx_capacity_bytes) return kRingStatusInvalidBounds;
    }
    const auto* tx_f32 = reinterpret_cast<const float*>(slot.tx_buf);
    auto*       aux    = reinterpret_cast<uint16_t*>(slot.aux_buf);

    if (direct_mr_active_ && ring_host_uses_direct_peer_flags(ctrl_, &slot)) {
        const size_t r1_rx_off = (slot.rx_capacity_bytes / 2u) & ~static_cast<size_t>(15u);
        const size_t r1_rx_upper = slot.rx_capacity_bytes - r1_rx_off;
        for (int q = 0; q < world; ++q) {
            size_t q_f32_bytes = 0u, q_bf16_bytes = 0u;
            if (!safe_mul_size(part.q_len[q], sizeof(float), q_f32_bytes) ||
                !safe_mul_size(part.q_len[q], sizeof(uint16_t), q_bf16_bytes) ||
                q_f32_bytes > r1_rx_upper ||
                q_bf16_bytes > r1_rx_off) {
                return kRingStatusInvalidBounds;
            }
        }
        PeerPlan r1{}, r2{};
        r1.far_first = r2.far_first = is_ring4_;
        r1.remote_rx_off = r1_rx_off;
        size_t r1_max_peer_bytes = 0u;
        for (int q = 0; q < world; ++q) {
            r1_max_peer_bytes = std::max(r1_max_peer_bytes, part.q_len[q] * sizeof(float));
        }
        r1.wait_ready    = ring_uses_rx_credit_for_op(world, slot.op, r1_max_peer_bytes, cfg_.pairwise_min_bytes);
        for (int k = 0; k < world - 1; ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k, world);
            r1.tx[k]       = reinterpret_cast<const uint8_t*>(tx_f32 + part.q_off[peer]);
            r1.tx_bytes[k] = part.q_len[peer] * sizeof(float);
            r1.send_ready[k] = r1.wait_ready;
            r2.tx[k]       = slot.aux_buf;
            r2.tx_bytes[k] = own_len * sizeof(uint16_t);
        }
        const size_t r2_bytes = own_len * sizeof(uint16_t);
        const bool uniform_quarters =
            world == 4 && part.q_len[0] == own_len && part.q_len[1] == own_len &&
            part.q_len[2] == own_len && part.q_len[3] == own_len;
        const bool r2_native = uniform_quarters && r2_bytes <= r1_rx_off &&
                               (ring4_native_ag(r2_bytes) || ring4_native_decode_ar(r2_bytes));
        if (r2_native) r2.send[ring_peer_index(cfg_.rank, cfg_.rank ^ 2)] = false;
        const bool sample = profile_decode_ && n <= kProfileMaxM * 5120 && n % 5120 == 0;
        const auto start = sample ? proxy_ns() : 0;
        if (!begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
        const bool equal_q = (world == 4) && (own_len > 0u) &&
            part.q_len[0] == own_len && part.q_len[1] == own_len &&
            part.q_len[2] == own_len && part.q_len[3] == own_len;
        const bool use_paired_r1 = ring4_paired_rs_active(total_bytes) && equal_q && !r1.wait_ready &&
            (own_len * sizeof(float) <= slot.rx_capacity_bytes - r1_rx_off);
        uint32_t st = kRingStatusOk;
        uint64_t posted = 0, recv_ns = 0, reduced = 0;
        if (use_paired_r1) {
            const int pair_peer  = ring4_opt::paired_rs_pair_peer(cfg_.rank);
            const int cross_peer = ring4_opt::paired_rs_cross_peer(cfg_.rank);
            const int opp_q      = ring4_opt::paired_rs_pair_cross_quarter(cfg_.rank);
            const int k_pair     = ring_peer_index(cfg_.rank, pair_peer);
            const int k_cross    = ring_peer_index(cfg_.rank, cross_peer);
            const int k_opp      = ring_peer_index(cfg_.rank, opp_q);
            const int r_me_on_pair   = ring_peer_index(pair_peer, cfg_.rank);
            const int r_opp_on_pair  = ring_peer_index(pair_peer, ring4_opt::paired_rs_opp_peer(pair_peer));
            const int r_me_on_cross  = ring_peer_index(cross_peer, cfg_.rank);
            const size_t q_f32_bytes = own_len * sizeof(float);
            const bool r1_dual       = use_dual_rail(q_f32_bytes, slot.flags);
            const bool r1_inl        = use_inline_hint(q_f32_bytes, slot.flags);
            size_t tx_base_off = 0u, rx_opp_local_off = 0u;
            size_t rx_opp_pair_off = 0u, f0_opp_pair = 0u, f1_opp_pair = 0u;
            size_t rx_me_pair_off  = 0u, f0_me_pair  = 0u, f1_me_pair  = 0u;
            size_t rx_me_cross_off = 0u, f0_me_cross = 0u, f1_me_cross = 0u;
            if (!direct_slab_offset(slot.tx_buf, tx_base_off) ||
                !direct_slab_offset(slot.rx_buf[k_opp], rx_opp_local_off) ||
                !direct_slab_offset(slot.rx_buf[r_opp_on_pair], rx_opp_pair_off) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_opp_on_pair][0].seq, f0_opp_pair) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_opp_on_pair][1].seq, f1_opp_pair) ||
                !direct_slab_offset(slot.rx_buf[r_me_on_pair], rx_me_pair_off) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_me_on_pair][0].seq, f0_me_pair) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_me_on_pair][1].seq, f1_me_pair) ||
                !direct_slab_offset(slot.rx_buf[r_me_on_cross], rx_me_cross_off) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_me_on_cross][0].seq, f0_me_cross) ||
                !direct_slab_offset(&slot.peer_rx_flag_r1[r_me_on_cross][1].seq, f1_me_cross)) {
                st = kRingStatusTransportFailed;
            } else {
                // Step 1: send Q_opp (pair's cross quarter) FIRST, then Q_pair to direct cable neighbour `pair_peer`.
                if (!post_direct_peer_split(
                        slot_idx, pair_peer,
                        tx_base_off + part.q_off[opp_q] * sizeof(float), rx_opp_pair_off + r1_rx_off,
                        q_f32_bytes, f0_opp_pair, f1_opp_pair, seq, r1_dual, r1_inl, /*count_round=*/true) ||
                    !post_direct_peer_split(
                        slot_idx, pair_peer,
                        tx_base_off + part.q_off[pair_peer] * sizeof(float), rx_me_pair_off + r1_rx_off,
                        q_f32_bytes, f0_me_pair, f1_me_pair, seq, r1_dual, r1_inl, /*count_round=*/false)) {
                    st = kRingStatusTransportFailed;
                }
            }
            posted = sample ? proxy_ns() : 0;
            const auto flag_ready = [&](int k) noexcept -> bool {
                return ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[k][0].seq), seq) &&
                       (!r1_dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[k][1].seq), seq));
            };
            const auto wait_flag = [&](int k0, int k1) noexcept -> bool {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
                uint32_t spins = 0u;
                for (;;) {
                    if (flag_ready(k0) && (k1 < 0 || flag_ready(k1))) return true;
                    if (stop_requested_.load(std::memory_order_acquire) ||
                        ring_host_load_acquire_u32(&ctrl_->fault) != 0u) return false;
                    if (total_pending_sends_ && (spins & 3u) == 3u && !reap_direct_send_cqes()) return false;
                    if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                        ring_host_latch_fault_release_u32(&ctrl_->fault, kRingStatusTimeout);
                        return false;
                    }
                    ring_cpu_pause();
                }
            };
            if (st == kRingStatusOk) {
                if (!wait_flag(k_opp, -1)) {
                    st = kRingStatusTransportFailed;
                } else {
                    const float* tx_cross = tx_f32 + part.q_off[cross_peer];
                    float* opp_buf = reinterpret_cast<float*>(slot.rx_buf[k_opp] + r1_rx_off);
                    if (cfg_.rank < pair_peer) reduce_pair_add_f32(tx_cross, opp_buf, opp_buf, own_len);
                    else                       reduce_pair_add_f32(opp_buf, tx_cross, opp_buf, own_len);
                    ring_host_to_gpu_dma_fence();
                    if (!post_direct_peer_split(
                            slot_idx, cross_peer,
                            rx_opp_local_off + r1_rx_off, rx_me_cross_off + r1_rx_off,
                            q_f32_bytes, f0_me_cross, f1_me_cross, seq, r1_dual, r1_inl, /*count_round=*/false)) {
                        st = kRingStatusTransportFailed;
                    }
                }
            }
            if (st == kRingStatusOk) {
                if (!wait_flag(k_pair, k_cross)) {
                    st = kRingStatusTransportFailed;
                } else {
                    if (sample) recv_ns = proxy_ns() - posted;
                    const float* tx_own   = tx_f32 + part.q_off[cfg_.rank];
                    const float* rx_pair  = reinterpret_cast<const float*>(slot.rx_buf[k_pair] + r1_rx_off);
                    const float* rx_cross = reinterpret_cast<const float*>(slot.rx_buf[k_cross] + r1_rx_off);
                    const float* own_lo   = (cfg_.rank < pair_peer) ? tx_own : rx_pair;
                    const float* own_hi   = (cfg_.rank < pair_peer) ? rx_pair : tx_own;
                    reduce_pair_cross_bf16(own_lo, own_hi, rx_cross, cfg_.rank < 2, aux, own_len);
                }
            }
        } else {
            st = post_peers(slot, slot_idx, seq, r1, /*round1=*/true);
            posted = sample ? proxy_ns() : 0;
            if (st == kRingStatusOk && !receive_and_reduce_rsag(slot, seq, part, r1_rx_off, posted, recv_ns)) {
                st = kRingStatusTransportFailed;
            }
        }
        if (st == kRingStatusOk) {
            ring_host_to_gpu_dma_fence();
            // Publish local aux_buf readiness BEFORE the GPU can unpack its own part.
            ring_host_store_release(&slot.local_aux_ready_seq, seq);
            reduced = sample ? proxy_ns() : 0;
            st = post_peers(slot, slot_idx, seq, r2, /*round1=*/false);
            if (r2_native && st == kRingStatusOk) {
                Ring4Steps steps;
                ring4_add_gather(slot, steps, Ring4Gather::BF16_OP, 0, 0u, r2_bytes,
                                 use_dual_rail(r2_bytes, slot.flags));
                st = ring4_finish_steps(slot_idx, seq, steps);
            }
        }
        if (sample && st == kRingStatusOk) {
            auto& prof = rsag_profile_[n / 5120];
            ++prof.count;
            prof.post_ns += posted - start;
            prof.recv_ns += recv_ns;
            prof.reduce_ns += reduced - posted - recv_ns;
            prof.gather_ns += proxy_ns() - reduced;
        }
        if (!finish_posting(slot, slot_idx, seq, st == kRingStatusOk)) return st != kRingStatusOk ? st : kRingStatusTransportFailed;
        slot.last_wire_rounds = 2u;
        direct_peer_flag_out  = true;
        return kRingStatusOk;
    }

    // Two-sided: both rounds run per chunk, so the scratch stays bounded by one message.
    const size_t max_elems = transport_->max_msg_bytes() / sizeof(float);
    const size_t chunk = max_elems >= 4u ? (max_elems & ~static_cast<size_t>(3u)) : max_elems;
    if (chunk == 0u) return kRingStatusTransportFailed;
    const float* src[4]{};
    for (int k = 0; k < world - 1; ++k) {
        const size_t want = std::min(max_len, chunk);
        if (rs_rx_scratch_[k].size() < want) rs_rx_scratch_[k].resize(want);
        src[ring_peer_rank(cfg_.rank, k, world)] = rs_rx_scratch_[k].data();
    }
    const uint32_t first_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t wire_seq = first_seq;
    for (size_t off = 0u; off < max_len; off += chunk) {
        const auto len = [&](int q) { return part.q_len[q] > off ? std::min(chunk, part.q_len[q] - off) : size_t{0}; };
        const size_t own = len(cfg_.rank);
        PeerPlan r1{}, r2{};
        for (int k = 0; k < world - 1; ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k, world);
            r1.tx[k]       = reinterpret_cast<const uint8_t*>(tx_f32 + part.q_off[peer] + off);
            r1.tx_bytes[k] = len(peer) * sizeof(float);
            r1.rx[k]       = reinterpret_cast<uint8_t*>(rs_rx_scratch_[k].data());
            r1.rx_bytes[k] = own * sizeof(float);
            r2.tx[k]       = reinterpret_cast<const uint8_t*>(aux + off);
            r2.tx_bytes[k] = own * sizeof(uint16_t);
            r2.rx[k]       = slot.rx_buf[k] + off * sizeof(uint16_t);
            r2.rx_bytes[k] = len(peer) * sizeof(uint16_t);
        }
        if (!exchange_peers(slot, r1, chunk * sizeof(float), wire_seq)) return kRingStatusTransportFailed;
        if (own > 0u) {
            src[cfg_.rank] = tx_f32 + part.q_off[cfg_.rank] + off;
            reduce_rsag(src, aux + off, own);
        }
        if (!exchange_peers(slot, r2, chunk * sizeof(uint16_t), wire_seq)) return kRingStatusTransportFailed;
    }
    slot.last_wire_rounds = wire_seq - first_seq;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_alltoall_var_bytes_1hop(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count < sizeof(RingVarSliceHeader) || !slot.tx_buf) {
        return kRingStatusInvalidBounds;
    }
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != 1u) {
        return kRingStatusInvalidBounds;
    }

    const size_t max_slice_bytes = static_cast<size_t>(slot.elem_count);
    size_t total_tx_bytes = 0u;
    if (!safe_mul_size(max_slice_bytes, kGpuDirectRingPeers, total_tx_bytes) ||
        total_tx_bytes > slot.tx_capacity_bytes ||
        max_slice_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    RingVarSliceHeader tx_hdr[kGpuDirectRingPeers]{};
    size_t tx_nbytes[kGpuDirectRingPeers]{0u, 0u, 0u};
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        std::memcpy(&tx_hdr[k], slot.tx_buf + static_cast<size_t>(k) * max_slice_bytes,
                    sizeof(RingVarSliceHeader));
        if (tx_hdr[k].magic != kRingVarSliceMagic ||
            tx_hdr[k].total_bytes < sizeof(RingVarSliceHeader) ||
            tx_hdr[k].total_bytes > max_slice_bytes) {
            return kRingStatusInvalidBounds;
        }
        tx_nbytes[k] = static_cast<size_t>(tx_hdr[k].total_bytes);
    }

    // Zero-Copy Direct-MR Variable-Length 3-Phase Pairwise Exchange:
    //   - `dual` is determined strictly from `(cfg_.rsbal_enabled, slot.flags, max_slice_bytes)` so
    //     both peers and GPU wait kernels agree on Rail-0 vs Rail-0+1 WITHOUT knowing peer length!
    //   - Every slice has `tx_nbytes[k] >= 16 >= 2`, so dual-rail never downgrades to single-rail.
    //   - Uses K4 1-factorization 3-phase isolation so asymmetric 16 B .. 12 MiB bursts across
    //     4 ranks produce 0% CRS812 switch incast, 0 `packet_seq_err`, and 0 deadlock!
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        const bool dual = use_dual_rail(max_slice_bytes, slot.flags);
        size_t tx_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off)) return kRingStatusTransportFailed;

        const size_t tx_offs[kGpuDirectRingPeers]{
            tx_base_off + 0u * max_slice_bytes,
            tx_base_off + 1u * max_slice_bytes,
            tx_base_off + 2u * max_slice_bytes,
        };
        const uint32_t st = run_direct_pairwise_3phase_var(
            slot, slot_idx, seq, tx_offs, tx_nbytes, dual);
        if (st != kRingStatusOk) return st;
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Legacy / Host-Sim `exchange_round` fallback:
    //   Round 0: 16B `RingVarSliceHeader` exchange with all 3 peers.
    //   Round 1+: Symmetric `max(tx_body[k], rx_body[k])` chunked body exchange per active pair!
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap < sizeof(RingVarSliceHeader)) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    {
        RingPeerTransfer hdr_xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            hdr_xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            hdr_xfers[k].tx_ptr      = slot.tx_buf + static_cast<size_t>(k) * max_slice_bytes;
            hdr_xfers[k].tx_bytes    = sizeof(RingVarSliceHeader);
            hdr_xfers[k].rx_ptr      = slot.rx_buf[k];
            hdr_xfers[k].rx_bytes    = sizeof(RingVarSliceHeader);
            hdr_xfers[k].wire_bytes  = sizeof(RingVarSliceHeader);
            hdr_xfers[k].seq         = wire_seq;
            hdr_xfers[k].dual_rail   = false;
            hdr_xfers[k].inline_hint = use_inline_hint(sizeof(RingVarSliceHeader), slot.flags);
        }
        if (!transport_->exchange_round(hdr_xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    PeerPlan body{};
    size_t max_body = 0u;
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        RingVarSliceHeader rx_hdr{};
        std::memcpy(&rx_hdr, slot.rx_buf[k], sizeof(RingVarSliceHeader));
        if (rx_hdr.magic != kRingVarSliceMagic ||
            rx_hdr.total_bytes < sizeof(RingVarSliceHeader) ||
            rx_hdr.total_bytes > max_slice_bytes) {
            return kRingStatusTransportFailed;
        }
        body.tx[k]       = slot.tx_buf + static_cast<size_t>(k) * max_slice_bytes + sizeof(RingVarSliceHeader);
        body.tx_bytes[k] = tx_nbytes[k] - sizeof(RingVarSliceHeader);
        body.rx[k]       = slot.rx_buf[k] + sizeof(RingVarSliceHeader);
        body.rx_bytes[k] = static_cast<size_t>(rx_hdr.total_bytes) - sizeof(RingVarSliceHeader);
        max_body = std::max({max_body, body.tx_bytes[k], body.rx_bytes[k]});
    }
    const uint32_t body_seq = wire_seq;
    if (!exchange_peers(slot, body, max_body, wire_seq)) return kRingStatusTransportFailed;
    rounds += wire_seq - body_seq;

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_wormhole_low_m_waves(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const size_t M = static_cast<size_t>(slot.reserved0);
    if (M == 0u || slot.elem_count != static_cast<uint64_t>(M) * static_cast<uint64_t>(kRingWormholeHiddenSize)) {
        return kRingStatusInvalidBounds;
    }
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != static_cast<uint32_t>(sizeof(float))) {
        return kRingStatusInvalidBounds;
    }

    size_t wave_bytes = 0u;
    size_t total_bytes = 0u;
    if (!safe_mul_size(M, static_cast<size_t>(kRingWormholeWaveCols) * sizeof(float), wave_bytes) ||
        !safe_mul_size(wave_bytes, static_cast<size_t>(kRingWormholeNumWaves), total_bytes) ||
        total_bytes == 0u || total_bytes > slot.tx_capacity_bytes || total_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        size_t tx_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off)) return kRingStatusTransportFailed;

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        const bool dual   = use_dual_rail(wave_bytes, slot.flags);
        const bool inl    = use_inline_hint(wave_bytes, slot.flags);
        const bool native = ring4_native_decode_ar(wave_bytes);
        Ring4Steps steps;
        for (int w = 0; native && w < static_cast<int>(kRingWormholeNumWaves); ++w) {
            ring4_add_gather(slot, steps, Ring4Gather::FOUR_WAVE, w,
                             static_cast<size_t>(w) * wave_bytes, wave_bytes, dual);
        }
        bool posted[kRingWormholeNumWaves]{false, false, false, false};
        uint32_t waves_done = 0u;
        int highest_wave_seen = -1;
        // One snapshot of the timeout feeds both deadlines. The counter is read before the steady clock,
        // so the WFET budget can end at or before `dl`, never after it.
        const uint32_t op_timeout_snap_ms = op_timeout_ms();
        const uint64_t inflight_ticks = ds41::arm64_wfet::inflight_ticks();
        const uint64_t inflight_start_ticks = (inflight_ticks != 0ull) ? ds41::arm64_wfet::read_cntvct() : 0ull;
        const uint64_t inflight_timeout_ticks = (inflight_ticks != 0ull)
            ? ds41::arm64_wfet::ns_to_ticks(static_cast<uint64_t>(op_timeout_snap_ms) * 1000000ull)
            : 0ull;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_snap_ms);
        uint32_t spins = 0u;
        uint32_t idle_polls = 0u; // polls without progress since the last progress

        while (waves_done < kRingWormholeNumWaves || steps.pending != 0u) {
            bool progress = false;
            if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
                if (posted[w]) continue;
                if (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                    continue;
                }
                if (w < highest_wave_seen) {
                    wormhole_ooo_waves_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    highest_wave_seen = w;
                }
                const size_t w_off = static_cast<size_t>(w) * wave_bytes;
                const bool ring4 = is_ring4_;
                const int first = native ? 1 : 0; // neighbours only, they forward to rank ^ 2
                for (int si = first; si < 3; ++si) {
                    const int step        = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                    const int peer        = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                    const int remote_pidx = ring_peer_index(peer, cfg_.rank);
                    size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                    if (!direct_slab_offset(slot.rx_buf[remote_pidx], rx_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][0].seq, f0_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][1].seq, f1_off)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    if (!post_direct_peer_split(
                            slot_idx, peer, tx_base_off + w_off, rx_off + w_off,
                            wave_bytes, f0_off, f1_off, seq, dual, inl,
                            /*count_round=*/(w == 0 && si == first))) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                }
                posted[w] = true;
                ++waves_done;
                wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                progress = true;
            }
            if (!progress) {
                // Before a nap the send CQ is always polled. A reaped completion counts as progress: the idle
                // count restarts at 0 and this poll neither naps nor counts as idle (stop, fault and timeout
                // are still checked).
                bool reaped = false;
                if (total_pending_sends_ > 0u &&
                    ((spins & 3u) == 0u || ds41::arm64_wfet::inflight_nap_due(idle_polls, inflight_ticks))) {
                    const uint32_t pending_before = total_pending_sends_;
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    if (total_pending_sends_ != pending_before) {
                        reaped = true;
                        if (inflight_ticks != 0ull) {
                            idle_polls = 0u;
                            inflight_reap_resets_.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusShutdown;
                }
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTimeout;
                }
                if (reaped) {
                    ring_cpu_pause();
                } else {
                    const ds41::arm64_wfet::InflightStep st = ring_inflight_pause(
                        idle_polls, inflight_ticks, inflight_start_ticks, inflight_timeout_ticks);
                    if (st == ds41::arm64_wfet::InflightStep::kTimeout) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTimeout;
                    }
                    if (st == ds41::arm64_wfet::InflightStep::kNap) {
                        inflight_naps_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            } else {
                idle_polls = 0u;
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = native ? 2u : 1u;
        wormhole_low_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Non-Direct-MR fallback: exchange waves in wave order via `exchange_round`.
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u || wave_bytes > chunk_cap) return kRingStatusTransportFailed;
    const bool dual = use_dual_rail(wave_bytes, slot.flags);
    const bool inl  = use_inline_hint(wave_bytes, slot.flags);
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
    for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
        uint32_t spins = 0u;
        while (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusShutdown;
            }
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                return kRingStatusTimeout;
            }
            ring_cpu_pause();
        }
        const size_t off = static_cast<size_t>(w) * wave_bytes;
        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            xfers[k].tx_ptr      = slot.tx_buf + off;
            xfers[k].tx_bytes    = wave_bytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = wave_bytes;
            xfers[k].wire_bytes  = wave_bytes;
            xfers[k].seq         = static_cast<uint32_t>(seq * 64ull + static_cast<uint64_t>(w));
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
    }
    slot.last_wire_rounds = 1u;
    wormhole_low_m_ops_.fetch_add(1u, std::memory_order_relaxed);
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_wormhole_high_m_waves(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const size_t M = static_cast<size_t>(slot.reserved0);
    if (M == 0u || slot.elem_count != static_cast<uint64_t>(M) * static_cast<uint64_t>(kRingWormholeHiddenSize)) {
        return kRingStatusInvalidBounds;
    }
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != static_cast<uint32_t>(sizeof(float))) {
        return kRingStatusInvalidBounds;
    }

    size_t subq_elems = 0u;
    size_t subq_f32_bytes = 0u;
    size_t subq_bf16_bytes = 0u;
    size_t total_tx_bytes = 0u;
    size_t total_aux_bytes = 0u;
    if (!safe_mul_size(M, static_cast<size_t>(kRingWormholeSubQuarterCols), subq_elems) ||
        !safe_mul_size(subq_elems, sizeof(float), subq_f32_bytes) ||
        !safe_mul_size(subq_elems, sizeof(uint16_t), subq_bf16_bytes) ||
        !safe_mul_size(subq_f32_bytes, 16u, total_tx_bytes) ||
        !safe_mul_size(subq_bf16_bytes, static_cast<size_t>(kRingWormholeNumWaves), total_aux_bytes)) {
        return kRingStatusInvalidBounds;
    }

    const size_t r1_rx_base = (slot.rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u);
    if (subq_elems == 0u || !slot.aux_buf ||
        total_tx_bytes > slot.tx_capacity_bytes ||
        total_aux_bytes > slot.aux_capacity_bytes ||
        static_cast<size_t>(kRingWormholeNumWaves) * subq_f32_bytes > (slot.rx_capacity_bytes - r1_rx_base) ||
        static_cast<size_t>(kRingWormholeNumWaves) * subq_bf16_bytes > r1_rx_base) {
        return kRingStatusInvalidBounds;
    }

    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        size_t tx_base_off = 0u, aux_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off) ||
            !direct_slab_offset(slot.aux_buf, aux_base_off)) {
            return kRingStatusTransportFailed;
        }

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        const bool r1_dual = use_dual_rail(subq_f32_bytes, slot.flags);
        const bool r1_inl  = use_inline_hint(subq_f32_bytes, slot.flags);
        const bool r2_dual = use_dual_rail(subq_bf16_bytes, slot.flags);
        const bool r2_inl  = use_inline_hint(subq_bf16_bytes, slot.flags);

        enum WaveState : uint8_t {
            WAITING_GPU = 0u, R1_POSTED = 1u, R1_PAIR_POSTED = 2u, R1_CROSS_POSTED = 3u, R2_POSTED = 4u
        };
        WaveState wstate[kRingWormholeNumWaves]{WAITING_GPU, WAITING_GPU, WAITING_GPU, WAITING_GPU};
        uint32_t waves_r2_done = 0u;
        int highest_gpu_wave = -1;
        // One snapshot of the timeout feeds both deadlines. The counter is read before the steady clock,
        // so the WFET budget can end at or before `dl`, never after it.
        const uint32_t op_timeout_snap_ms = op_timeout_ms();
        const uint64_t inflight_ticks = ds41::arm64_wfet::inflight_ticks();
        const uint64_t inflight_start_ticks = (inflight_ticks != 0ull) ? ds41::arm64_wfet::read_cntvct() : 0ull;
        const uint64_t inflight_timeout_ticks = (inflight_ticks != 0ull)
            ? ds41::arm64_wfet::ns_to_ticks(static_cast<uint64_t>(op_timeout_snap_ms) * 1000000ull)
            : 0ull;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_snap_ms);
        uint32_t spins = 0u;
        uint32_t idle_polls = 0u; // polls without progress since the last progress

        const bool r1_paired = ring4_paired_rs_active(total_tx_bytes);
        const int pair_peer  = ring4_opt::paired_rs_pair_peer(cfg_.rank);
        const int cross_peer = ring4_opt::paired_rs_cross_peer(cfg_.rank);
        const int opp_q      = ring4_opt::paired_rs_pair_cross_quarter(cfg_.rank);
        const int k_pair     = ring_peer_index(cfg_.rank, pair_peer);
        const int k_cross    = ring_peer_index(cfg_.rank, cross_peer);
        const int k_opp      = ring_peer_index(cfg_.rank, opp_q);
        const int r_me_on_pair  = ring_peer_index(pair_peer, cfg_.rank);
        const int r_opp_on_pair = ring_peer_index(pair_peer, ring4_opt::paired_rs_opp_peer(pair_peer));
        const int r_me_on_cross = ring_peer_index(cross_peer, cfg_.rank);

        const bool r2_native = ring4_native_ag(subq_bf16_bytes);
        Ring4Steps steps;
        for (int w = 0; r2_native && w < static_cast<int>(kRingWormholeNumWaves); ++w) {
            ring4_add_gather(slot, steps, Ring4Gather::FOUR_WAVE, w, static_cast<size_t>(w) * subq_bf16_bytes,
                             subq_bf16_bytes, r2_dual);
        }

        const auto post_r2_wave = [&](int w) noexcept -> bool {
            const bool ring4 = is_ring4_;
            const size_t aux_w_off = aux_base_off + static_cast<size_t>(w) * subq_bf16_bytes;
            const int first = r2_native ? 1 : 0; // neighbours only, they forward to rank ^ 2
            for (int si = first; si < 3; ++si) {
                const int step        = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                const int peer        = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                const int remote_pidx = ring_peer_index(peer, cfg_.rank);
                size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                if (!direct_slab_offset(slot.rx_buf[remote_pidx], rx_off) ||
                    !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][0].seq, f0_off) ||
                    !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][1].seq, f1_off)) {
                    return false;
                }
                const size_t remote_off = rx_off + static_cast<size_t>(w) * subq_bf16_bytes;
                if (!post_direct_peer_split(
                        slot_idx, peer, aux_w_off, remote_off,
                        subq_bf16_bytes, f0_off, f1_off, seq, r2_dual, r2_inl,
                        /*count_round=*/(w == 0 && si == first))) {
                    return false;
                }
            }
            return true;
        };

        while (waves_r2_done < kRingWormholeNumWaves || steps.pending != 0u) {
            bool progress = false;
            if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
                if (wstate[w] == WAITING_GPU) {
                    if (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                        continue;
                    }
                    if (w < highest_gpu_wave) {
                        wormhole_ooo_waves_.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        highest_gpu_wave = w;
                    }
                    if (r1_paired) {
                        size_t rx_opp_off = 0u, f0_opp = 0u, f1_opp = 0u;
                        size_t rx_me_off  = 0u, f0_me  = 0u, f1_me  = 0u;
                        if (!direct_slab_offset(slot.rx_buf[r_opp_on_pair], rx_opp_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_opp_on_pair][w][0].seq, f0_opp) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_opp_on_pair][w][1].seq, f1_opp) ||
                            !direct_slab_offset(slot.rx_buf[r_me_on_pair], rx_me_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_pair][w][0].seq, f0_me) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_pair][w][1].seq, f1_me)) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                        const size_t r1_w_off = r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                        // Post Q_opp (pair's cross quarter) FIRST so pair pipelines Step 2 while Q_pair is in flight.
                        if (!post_direct_peer_split(
                                slot_idx, pair_peer,
                                tx_base_off + static_cast<size_t>(w * 4 + opp_q) * subq_f32_bytes,
                                rx_opp_off + r1_w_off,
                                subq_f32_bytes, f0_opp, f1_opp, seq, r1_dual, r1_inl, /*count_round=*/(w == 0)) ||
                            !post_direct_peer_split(
                                slot_idx, pair_peer,
                                tx_base_off + static_cast<size_t>(w * 4 + pair_peer) * subq_f32_bytes,
                                rx_me_off + r1_w_off,
                                subq_f32_bytes, f0_me, f1_me, seq, r1_dual, r1_inl, /*count_round=*/false)) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                        wstate[w] = R1_PAIR_POSTED;
                    } else {
                        const bool ring4 = is_ring4_;
                        for (int si = 0; si < 3; ++si) {
                            const int step        = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                            const int peer        = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                            const int remote_pidx = ring_peer_index(peer, cfg_.rank);
                            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                            if (!direct_slab_offset(slot.rx_buf[remote_pidx], rx_off) ||
                                !direct_slab_offset(&slot.peer_wave_rx_flag_r1[remote_pidx][w][0].seq, f0_off) ||
                                !direct_slab_offset(&slot.peer_wave_rx_flag_r1[remote_pidx][w][1].seq, f1_off)) {
                                slot_posting_complete_[slot_idx] = true;
                                return kRingStatusTransportFailed;
                            }
                            const size_t local_off  = tx_base_off + static_cast<size_t>(w * 4 + peer) * subq_f32_bytes;
                            const size_t remote_off = rx_off + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                            if (!post_direct_peer_split(
                                    slot_idx, peer, local_off, remote_off,
                                    subq_f32_bytes, f0_off, f1_off, seq, r1_dual, r1_inl,
                                    /*count_round=*/(w == 0 && si == 0))) {
                                slot_posting_complete_[slot_idx] = true;
                                return kRingStatusTransportFailed;
                            }
                        }
                        wstate[w] = R1_POSTED;
                    }
                    progress = true;
                }

                if (wstate[w] == R1_PAIR_POSTED) {
                    const bool opp_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_opp][w][0].seq), seq) &&
                        (!r1_dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_opp][w][1].seq), seq));
                    if (!opp_ok) continue;
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    const size_t r1_w_off = r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                    const float* tx_cross = reinterpret_cast<const float*>(
                        slot.tx_buf + static_cast<size_t>(w * 4 + cross_peer) * subq_f32_bytes);
                    float* opp_buf = reinterpret_cast<float*>(slot.rx_buf[k_opp] + r1_w_off);
                    if (cfg_.rank < pair_peer) reduce_pair_add_f32(tx_cross, opp_buf, opp_buf, subq_elems);
                    else                       reduce_pair_add_f32(opp_buf, tx_cross, opp_buf, subq_elems);
                    ring_host_to_gpu_dma_fence();
                    size_t local_opp_base = 0u, rx_cross_off = 0u, f0_cross = 0u, f1_cross = 0u;
                    if (!direct_slab_offset(slot.rx_buf[k_opp], local_opp_base) ||
                        !direct_slab_offset(slot.rx_buf[r_me_on_cross], rx_cross_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_cross][w][0].seq, f0_cross) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_cross][w][1].seq, f1_cross) ||
                        !post_direct_peer_split(
                            slot_idx, cross_peer,
                            local_opp_base + r1_w_off, rx_cross_off + r1_w_off,
                            subq_f32_bytes, f0_cross, f1_cross, seq, r1_dual, r1_inl, /*count_round=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    wstate[w] = R1_CROSS_POSTED;
                    progress = true;
                }

                if (wstate[w] == R1_CROSS_POSTED) {
                    const bool pair_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_pair][w][0].seq), seq) &&
                        (!r1_dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_pair][w][1].seq), seq));
                    const bool cross_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_cross][w][0].seq), seq) &&
                        (!r1_dual || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_cross][w][1].seq), seq));
                    if (!pair_ok || !cross_ok) continue;
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    const size_t r1_w_off = r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                    const float* tx_own = reinterpret_cast<const float*>(
                        slot.tx_buf + static_cast<size_t>(w * 4 + cfg_.rank) * subq_f32_bytes);
                    const float* rx_pair  = reinterpret_cast<const float*>(slot.rx_buf[k_pair] + r1_w_off);
                    const float* rx_cross = reinterpret_cast<const float*>(slot.rx_buf[k_cross] + r1_w_off);
                    const float* own_lo   = (cfg_.rank < pair_peer) ? tx_own : rx_pair;
                    const float* own_hi   = (cfg_.rank < pair_peer) ? rx_pair : tx_own;
                    auto* aux_dst = reinterpret_cast<uint16_t*>(
                        slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes);
                    reduce_pair_cross_bf16(own_lo, own_hi, rx_cross, cfg_.rank < 2, aux_dst, subq_elems);
                    ring_host_to_gpu_dma_fence();
                    ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);
                    if (!post_r2_wave(w)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }

                if (wstate[w] == R1_POSTED) {
                    bool all_r1_arrived = true;
                    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                        const bool ok0 = ring_seq_reached(
                            ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][0].seq), seq);
                        const bool ok1 = !r1_dual || ring_seq_reached(
                            ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][1].seq), seq);
                        if (!ok0 || !ok1) {
                            all_r1_arrived = false;
                            break;
                        }
                    }
                    if (!all_r1_arrived) continue;
                    // A neighbour waits for what we forward: look once more before the sum below.
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }

                    // Canonical 0-ULP 4-way FP32 sum ((r0+r1)+(r2+r3)) -> RNE BF16 pack into aux_buf
                    const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
                    r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
                        slot.tx_buf + static_cast<size_t>(w * 4 + cfg_.rank) * subq_f32_bytes);
                    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                        r_ptrs[ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                            slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes);
                    }
                    auto* aux_dst = reinterpret_cast<uint16_t*>(
                        slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes);
                    reduce_rsag(r_ptrs, aux_dst, subq_elems);
                    ring_host_to_gpu_dma_fence();
                    ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

                    if (!post_r2_wave(w)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }

                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }
            }

            if (!progress) {
                // Before a nap the send CQ is always polled. A reaped completion counts as progress: the idle
                // count restarts at 0 and this poll neither naps nor counts as idle (stop, fault and timeout
                // are still checked).
                bool reaped = false;
                if (total_pending_sends_ > 0u &&
                    ((spins & 3u) == 0u || ds41::arm64_wfet::inflight_nap_due(idle_polls, inflight_ticks))) {
                    const uint32_t pending_before = total_pending_sends_;
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    if (total_pending_sends_ != pending_before) {
                        reaped = true;
                        if (inflight_ticks != 0ull) {
                            idle_polls = 0u;
                            inflight_reap_resets_.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusShutdown;
                }
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTimeout;
                }
                if (reaped) {
                    ring_cpu_pause();
                } else {
                    const ds41::arm64_wfet::InflightStep st = ring_inflight_pause(
                        idle_polls, inflight_ticks, inflight_start_ticks, inflight_timeout_ticks);
                    if (st == ds41::arm64_wfet::InflightStep::kTimeout) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTimeout;
                    }
                    if (st == ds41::arm64_wfet::InflightStep::kNap) {
                        inflight_naps_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            } else {
                idle_polls = 0u;
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = 2u;
        wormhole_high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Non-Direct-MR fallback: per-wave exchange_round (R1 FP32 RS -> NEON sum -> R2 BF16 AG)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u || subq_f32_bytes > chunk_cap) return kRingStatusTransportFailed;
    const bool r1_dual = use_dual_rail(subq_f32_bytes, slot.flags);
    const bool r1_inl  = use_inline_hint(subq_f32_bytes, slot.flags);
    const bool r2_dual = use_dual_rail(subq_bf16_bytes, slot.flags);
    const bool r2_inl  = use_inline_hint(subq_bf16_bytes, slot.flags);
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());

    for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
        uint32_t spins = 0u;
        while (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusShutdown;
            }
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                return kRingStatusTimeout;
            }
            ring_cpu_pause();
        }

        RingPeerTransfer r1_xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k);
            r1_xfers[k].peer_rank   = peer;
            r1_xfers[k].tx_ptr      = slot.tx_buf + static_cast<size_t>(w * 4 + peer) * subq_f32_bytes;
            r1_xfers[k].tx_bytes    = subq_f32_bytes;
            r1_xfers[k].rx_ptr      = slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
            r1_xfers[k].rx_bytes    = subq_f32_bytes;
            r1_xfers[k].wire_bytes  = subq_f32_bytes;
            r1_xfers[k].seq         = static_cast<uint32_t>(seq * 64ull + static_cast<uint64_t>(w * 2));
            r1_xfers[k].dual_rail   = r1_dual;
            r1_xfers[k].inline_hint = r1_inl;
        }
        if (!transport_->exchange_round(r1_xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }

        const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
            slot.tx_buf + static_cast<size_t>(w * 4 + cfg_.rank) * subq_f32_bytes);
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            r_ptrs[ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes);
        }
        auto* aux_dst = reinterpret_cast<uint16_t*>(slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes);
        reduce_rsag(r_ptrs, aux_dst, subq_elems);
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

        RingPeerTransfer r2_xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k);
            r2_xfers[k].peer_rank   = peer;
            r2_xfers[k].tx_ptr      = slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes;
            r2_xfers[k].tx_bytes    = subq_bf16_bytes;
            r2_xfers[k].rx_ptr      = slot.rx_buf[k] + static_cast<size_t>(w) * subq_bf16_bytes;
            r2_xfers[k].rx_bytes    = subq_bf16_bytes;
            r2_xfers[k].wire_bytes  = subq_bf16_bytes;
            r2_xfers[k].seq         = static_cast<uint32_t>(seq * 64ull + static_cast<uint64_t>(w * 2 + 1));
            r2_xfers[k].dual_rail   = r2_dual;
            r2_xfers[k].inline_hint = r2_inl;
        }
        if (!transport_->exchange_round(r2_xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
    }
    slot.last_wire_rounds = 2u;
    wormhole_high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
    return kRingStatusOk;
}

// ============================================================================
// 2-Wave LPT-1K Cut-Through Wormhole RoCE (`2560+2560` & `4096+1024`)
//   Retains full non-blocking out-of-order state machine over waves {0, 1},
//   with per-wave dual-rail selection so Asymmetric 4096+1024 keeps Wave 0 at
//   >= 24 KiB dual-rail while Wave 1 runs single-rail!
//   Striped 3840+1280 (DS41_C1_RDMA_STRIPE): wave 1 is one FP32 hop to every
//   peer. It has no Round 1 flags, no Grace sum and no aux, the GPU sums it.
// ============================================================================
uint32_t GpuDirectRingProxy::run_wormhole_2wave_rsag(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const size_t M = static_cast<size_t>(ring_wormhole_2wave_unpack_M(slot.reserved0));
    const uint32_t w0_cols = ring_wormhole_2wave_unpack_w0_cols(slot.reserved0);
    if (M == 0u || !ring_wormhole_2wave_valid_w0_cols(w0_cols) ||
        slot.elem_count != static_cast<uint64_t>(M) * static_cast<uint64_t>(kRingWormholeHiddenSize)) {
        return kRingStatusInvalidBounds;
    }
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != static_cast<uint32_t>(sizeof(float))) {
        return kRingStatusInvalidBounds;
    }

    const size_t w_cols[2]      = {static_cast<size_t>(w0_cols), static_cast<size_t>(kRingWormholeHiddenSize - w0_cols)};
    const size_t w_subq_cols[2] = {w_cols[0] >> 2, w_cols[1] >> 2};
    size_t w_subq_elems[2]{0u, 0u};
    size_t w_subq_f32_bytes[2]{0u, 0u};
    size_t w_subq_bf16_bytes[2]{0u, 0u};
    for (int w = 0; w < 2; ++w) {
        if (!safe_mul_size(M, w_subq_cols[w], w_subq_elems[w]) ||
            !safe_mul_size(w_subq_elems[w], sizeof(float), w_subq_f32_bytes[w]) ||
            !safe_mul_size(w_subq_elems[w], sizeof(uint16_t), w_subq_bf16_bytes[w])) {
            return kRingStatusInvalidBounds;
        }
    }

    const size_t tx_wave_off_bytes[2]  = {0u, 4u * w_subq_f32_bytes[0]};
    const size_t r1_wave_off_bytes[2]  = {0u, w_subq_f32_bytes[0]};
    const size_t r2_wave_off_bytes[2]  = {0u, w_subq_bf16_bytes[0]};
    const size_t total_tx_bytes        = 4u * (w_subq_f32_bytes[0] + w_subq_f32_bytes[1]);
    const bool   tail_1hop             = ring_wormhole_2wave_tail_1hop(w0_cols);
    const size_t tail_bytes            = 4u * w_subq_f32_bytes[1];
    const size_t total_r1_rx_bytes     = w_subq_f32_bytes[0] + ring_wormhole_2wave_w1_f32_rx_bytes(M, w0_cols);
    const size_t total_aux_bytes       = w_subq_bf16_bytes[0] + w_subq_bf16_bytes[1];
    const size_t r1_rx_base            = (slot.rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u);

    if (w_subq_elems[0] == 0u || w_subq_elems[1] == 0u || !slot.aux_buf ||
        total_tx_bytes > slot.tx_capacity_bytes ||
        total_aux_bytes > slot.aux_capacity_bytes ||
        total_r1_rx_bytes > (slot.rx_capacity_bytes - r1_rx_base) ||
        total_aux_bytes > r1_rx_base) {
        return kRingStatusInvalidBounds;
    }

    const bool r1_dual[2] = {use_dual_rail(w_subq_f32_bytes[0], slot.flags),  use_dual_rail(w_subq_f32_bytes[1], slot.flags)};
    const bool r1_inl[2]  = {use_inline_hint(w_subq_f32_bytes[0], slot.flags), use_inline_hint(w_subq_f32_bytes[1], slot.flags)};
    const bool r2_dual[2] = {use_dual_rail(w_subq_bf16_bytes[0], slot.flags),  use_dual_rail(w_subq_bf16_bytes[1], slot.flags)};
    const bool r2_inl[2]  = {use_inline_hint(w_subq_bf16_bytes[0], slot.flags), use_inline_hint(w_subq_bf16_bytes[1], slot.flags)};
    const bool tail_dual  = use_dual_rail(tail_bytes, slot.flags);
    const bool tail_inl   = use_inline_hint(tail_bytes, slot.flags);

    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        size_t tx_base_off = 0u, aux_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off) ||
            !direct_slab_offset(slot.aux_buf, aux_base_off)) {
            return kRingStatusTransportFailed;
        }

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        enum WaveState : uint8_t {
            WAITING_GPU = 0u, R1_POSTED = 1u, R1_PAIR_POSTED = 2u, R1_CROSS_POSTED = 3u, R2_POSTED = 4u
        };
        WaveState wstate[kRingWormhole2WaveNumWaves]{WAITING_GPU, WAITING_GPU};
        uint32_t waves_r2_done = 0u;
        int highest_gpu_wave = -1;
        // One snapshot of the timeout feeds both deadlines. The counter is read before the steady clock,
        // so the WFET budget can end at or before `dl`, never after it.
        const uint32_t op_timeout_snap_ms = op_timeout_ms();
        const uint64_t inflight_ticks = ds41::arm64_wfet::inflight_ticks();
        const uint64_t inflight_start_ticks = (inflight_ticks != 0ull) ? ds41::arm64_wfet::read_cntvct() : 0ull;
        const uint64_t inflight_timeout_ticks = (inflight_ticks != 0ull)
            ? ds41::arm64_wfet::ns_to_ticks(static_cast<uint64_t>(op_timeout_snap_ms) * 1000000ull)
            : 0ull;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_snap_ms);
        uint32_t spins = 0u;
        uint32_t idle_polls = 0u; // polls without progress since the last progress

        const bool r1_paired = ring4_paired_rs_active(total_tx_bytes);
        const int pair_peer  = ring4_opt::paired_rs_pair_peer(cfg_.rank);
        const int cross_peer = ring4_opt::paired_rs_cross_peer(cfg_.rank);
        const int opp_q      = ring4_opt::paired_rs_pair_cross_quarter(cfg_.rank);
        const int k_pair     = ring_peer_index(cfg_.rank, pair_peer);
        const int k_cross    = ring_peer_index(cfg_.rank, cross_peer);
        const int k_opp      = ring_peer_index(cfg_.rank, opp_q);
        const int r_me_on_pair  = ring_peer_index(pair_peer, cfg_.rank);
        const int r_opp_on_pair = ring_peer_index(pair_peer, ring4_opt::paired_rs_opp_peer(pair_peer));
        const int r_me_on_cross = ring_peer_index(cross_peer, cfg_.rank);

        const bool r2_native[2] = {ring4_native_ag(w_subq_bf16_bytes[0]), !tail_1hop && ring4_native_ag(w_subq_bf16_bytes[1])};
        const bool tail_native  = tail_1hop && ring4_native_decode_ar(tail_bytes);
        Ring4Steps steps;
        for (int w = 0; w < 2; ++w) {
            if (r2_native[w]) {
                ring4_add_gather(slot, steps, Ring4Gather::TWO_WAVE, w, r2_wave_off_bytes[w], w_subq_bf16_bytes[w], r2_dual[w]);
            }
        }
        if (tail_native) {
            ring4_add_gather(slot, steps, Ring4Gather::TWO_WAVE, 1,
                             r1_rx_base + r1_wave_off_bytes[1], tail_bytes, tail_dual);
        }

        const auto post_r2_wave = [&](int w) noexcept -> bool {
            const bool ring4 = is_ring4_;
            const size_t aux_w_off = aux_base_off + r2_wave_off_bytes[w];
            const int first = r2_native[w] ? 1 : 0; // neighbours only, they forward to rank ^ 2
            for (int si = first; si < 3; ++si) {
                const int step        = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                const int peer        = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                const int remote_pidx = ring_peer_index(peer, cfg_.rank);
                size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                if (!direct_slab_offset(slot.rx_buf[remote_pidx], rx_off) ||
                    !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][0].seq, f0_off) ||
                    !direct_slab_offset(&slot.peer_wave_rx_flag[remote_pidx][w][1].seq, f1_off)) {
                    return false;
                }
                const size_t remote_off = rx_off + r2_wave_off_bytes[w];
                if (!post_direct_peer_split(
                        slot_idx, peer, aux_w_off, remote_off,
                        w_subq_bf16_bytes[w], f0_off, f1_off, seq, r2_dual[w], r2_inl[w],
                        /*count_round=*/(w == 0 && si == first))) {
                    return false;
                }
            }
            return true;
        };

        while (waves_r2_done < kRingWormhole2WaveNumWaves || steps.pending != 0u) {
            bool progress = false;
            if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            for (int wi = 0; wi < static_cast<int>(kRingWormhole2WaveNumWaves); ++wi) {
                // A finished one-hop tail is only a post, and it is last on the critical path:
                // look at it before wave 0's sum.
                const int w = tail_1hop ? 1 - wi : wi;
                if (wstate[w] == WAITING_GPU) {
                    if (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                        continue;
                    }
                    if (w < highest_gpu_wave) {
                        wormhole_ooo_waves_.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        highest_gpu_wave = w;
                    }
                    const bool hop = tail_1hop && w == 1;
                    if (r1_paired && !hop) {
                        size_t rx_opp_off = 0u, f0_opp = 0u, f1_opp = 0u;
                        size_t rx_me_off  = 0u, f0_me  = 0u, f1_me  = 0u;
                        if (!direct_slab_offset(slot.rx_buf[r_opp_on_pair], rx_opp_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_opp_on_pair][w][0].seq, f0_opp) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_opp_on_pair][w][1].seq, f1_opp) ||
                            !direct_slab_offset(slot.rx_buf[r_me_on_pair], rx_me_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_pair][w][0].seq, f0_me) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_pair][w][1].seq, f1_me)) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                        const size_t r1_w_off = r1_rx_base + r1_wave_off_bytes[w];
                        if (!post_direct_peer_split(
                                slot_idx, pair_peer,
                                tx_base_off + tx_wave_off_bytes[w] + static_cast<size_t>(opp_q) * w_subq_f32_bytes[w],
                                rx_opp_off + r1_w_off,
                                w_subq_f32_bytes[w], f0_opp, f1_opp, seq, r1_dual[w], r1_inl[w],
                                /*count_round=*/(w == 0)) ||
                            !post_direct_peer_split(
                                slot_idx, pair_peer,
                                tx_base_off + tx_wave_off_bytes[w] + static_cast<size_t>(pair_peer) * w_subq_f32_bytes[w],
                                rx_me_off + r1_w_off,
                                w_subq_f32_bytes[w], f0_me, f1_me, seq, r1_dual[w], r1_inl[w],
                                /*count_round=*/false)) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                        wstate[w] = R1_PAIR_POSTED;
                    } else {
                        const bool ring4 = is_ring4_;
                        const int  first = (hop && tail_native) ? 1 : 0; // neighbours only, they forward to rank ^ 2
                        for (int si = first; si < 3; ++si) {
                            const int step        = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                            const int peer        = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                            const int remote_pidx = ring_peer_index(peer, cfg_.rank);
                            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                            // The hop is the peers' final data, so it raises the flags they wait on.
                            const RingPeerRxFlag* flags = hop ? slot.peer_wave_rx_flag[remote_pidx][w]
                                                              : slot.peer_wave_rx_flag_r1[remote_pidx][w];
                            if (!direct_slab_offset(slot.rx_buf[remote_pidx], rx_off) ||
                                !direct_slab_offset(&flags[0].seq, f0_off) ||
                                !direct_slab_offset(&flags[1].seq, f1_off)) {
                                slot_posting_complete_[slot_idx] = true;
                                return kRingStatusTransportFailed;
                            }
                            const size_t local_off  = tx_base_off + tx_wave_off_bytes[w] +
                                                      (hop ? 0u : static_cast<size_t>(peer) * w_subq_f32_bytes[w]);
                            const size_t remote_off = rx_off + r1_rx_base + r1_wave_off_bytes[w];
                            if (!post_direct_peer_split(
                                    slot_idx, peer, local_off, remote_off,
                                    hop ? tail_bytes : w_subq_f32_bytes[w], f0_off, f1_off, seq,
                                    hop ? tail_dual : r1_dual[w], hop ? tail_inl : r1_inl[w],
                                    /*count_round=*/(w == 0 && si == first))) {
                                slot_posting_complete_[slot_idx] = true;
                                return kRingStatusTransportFailed;
                            }
                        }
                        wstate[w] = hop ? R2_POSTED : R1_POSTED;
                        if (hop) {
                            ++waves_r2_done;
                            wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                    progress = true;
                }

                if (wstate[w] == R1_PAIR_POSTED) {
                    const bool opp_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_opp][w][0].seq), seq) &&
                        (!r1_dual[w] || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_opp][w][1].seq), seq));
                    if (!opp_ok) continue;
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    const size_t r1_w_off = r1_rx_base + r1_wave_off_bytes[w];
                    const float* tx_cross = reinterpret_cast<const float*>(
                        slot.tx_buf + tx_wave_off_bytes[w] + static_cast<size_t>(cross_peer) * w_subq_f32_bytes[w]);
                    float* opp_buf = reinterpret_cast<float*>(slot.rx_buf[k_opp] + r1_w_off);
                    if (cfg_.rank < pair_peer) reduce_pair_add_f32(tx_cross, opp_buf, opp_buf, w_subq_elems[w]);
                    else                       reduce_pair_add_f32(opp_buf, tx_cross, opp_buf, w_subq_elems[w]);
                    ring_host_to_gpu_dma_fence();
                    size_t local_opp_base = 0u, rx_cross_off = 0u, f0_cross = 0u, f1_cross = 0u;
                    if (!direct_slab_offset(slot.rx_buf[k_opp], local_opp_base) ||
                        !direct_slab_offset(slot.rx_buf[r_me_on_cross], rx_cross_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_cross][w][0].seq, f0_cross) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag_r1[r_me_on_cross][w][1].seq, f1_cross) ||
                        !post_direct_peer_split(
                            slot_idx, cross_peer,
                            local_opp_base + r1_w_off, rx_cross_off + r1_w_off,
                            w_subq_f32_bytes[w], f0_cross, f1_cross, seq, r1_dual[w], r1_inl[w], /*count_round=*/false)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    wstate[w] = R1_CROSS_POSTED;
                    progress = true;
                }

                if (wstate[w] == R1_CROSS_POSTED) {
                    const bool pair_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_pair][w][0].seq), seq) &&
                        (!r1_dual[w] || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_pair][w][1].seq), seq));
                    const bool cross_ok =
                        ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_cross][w][0].seq), seq) &&
                        (!r1_dual[w] || ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k_cross][w][1].seq), seq));
                    if (!pair_ok || !cross_ok) continue;
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    const size_t r1_w_off = r1_rx_base + r1_wave_off_bytes[w];
                    const float* tx_own = reinterpret_cast<const float*>(
                        slot.tx_buf + tx_wave_off_bytes[w] + static_cast<size_t>(cfg_.rank) * w_subq_f32_bytes[w]);
                    const float* rx_pair  = reinterpret_cast<const float*>(slot.rx_buf[k_pair] + r1_w_off);
                    const float* rx_cross = reinterpret_cast<const float*>(slot.rx_buf[k_cross] + r1_w_off);
                    const float* own_lo   = (cfg_.rank < pair_peer) ? tx_own : rx_pair;
                    const float* own_hi   = (cfg_.rank < pair_peer) ? rx_pair : tx_own;
                    auto* aux_dst = reinterpret_cast<uint16_t*>(slot.aux_buf + r2_wave_off_bytes[w]);
                    reduce_pair_cross_bf16(own_lo, own_hi, rx_cross, cfg_.rank < 2, aux_dst, w_subq_elems[w]);
                    ring_host_to_gpu_dma_fence();
                    ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);
                    if (!post_r2_wave(w)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }

                if (wstate[w] == R1_POSTED) {
                    bool all_r1_arrived = true;
                    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                        const bool ok0 = ring_seq_reached(
                            ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][0].seq), seq);
                        const bool ok1 = !r1_dual[w] || ring_seq_reached(
                            ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][1].seq), seq);
                        if (!ok0 || !ok1) {
                            all_r1_arrived = false;
                            break;
                        }
                    }
                    if (!all_r1_arrived) continue;
                    // A neighbour waits for what we forward: look once more before the sum below.
                    if (steps.pending != 0u && !ring4_run_steps(slot_idx, seq, steps, progress)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }

                    const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
                    r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
                        slot.tx_buf + tx_wave_off_bytes[w] + static_cast<size_t>(cfg_.rank) * w_subq_f32_bytes[w]);
                    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                        r_ptrs[ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                            slot.rx_buf[k] + r1_rx_base + r1_wave_off_bytes[w]);
                    }
                    auto* aux_dst = reinterpret_cast<uint16_t*>(slot.aux_buf + r2_wave_off_bytes[w]);
                    reduce_rsag(r_ptrs, aux_dst, w_subq_elems[w]);
                    ring_host_to_gpu_dma_fence();
                    ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

                    if (!post_r2_wave(w)) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }

                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }
            }

            if (!progress) {
                // Before a nap the send CQ is always polled. A reaped completion counts as progress: the idle
                // count restarts at 0 and this poll neither naps nor counts as idle (stop, fault and timeout
                // are still checked).
                bool reaped = false;
                if (total_pending_sends_ > 0u &&
                    ((spins & 3u) == 0u || ds41::arm64_wfet::inflight_nap_due(idle_polls, inflight_ticks))) {
                    const uint32_t pending_before = total_pending_sends_;
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
                    }
                    if (total_pending_sends_ != pending_before) {
                        reaped = true;
                        if (inflight_ticks != 0ull) {
                            idle_polls = 0u;
                            inflight_reap_resets_.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusShutdown;
                }
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTimeout;
                }
                if (reaped) {
                    ring_cpu_pause();
                } else {
                    const ds41::arm64_wfet::InflightStep st = ring_inflight_pause(
                        idle_polls, inflight_ticks, inflight_start_ticks, inflight_timeout_ticks);
                    if (st == ds41::arm64_wfet::InflightStep::kTimeout) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTimeout;
                    }
                    if (st == ds41::arm64_wfet::InflightStep::kNap) {
                        inflight_naps_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            } else {
                idle_polls = 0u;
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = 2u;
        wormhole_high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Non-Direct-MR fallback: per-wave exchange_round (R1 FP32 RS -> NEON sum -> R2 BF16 AG)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u || w_subq_f32_bytes[0] > chunk_cap ||
        ring_wormhole_2wave_w1_f32_rx_bytes(M, w0_cols) > chunk_cap) {
        return kRingStatusTransportFailed;
    }
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(op_timeout_ms());
    for (int w = 0; w < static_cast<int>(kRingWormhole2WaveNumWaves); ++w) {
        uint32_t spins = 0u;
        while (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusShutdown;
            }
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                return kRingStatusTimeout;
            }
            ring_cpu_pause();
        }

        const bool   hop      = tail_1hop && w == 1;
        const size_t r1_bytes = hop ? tail_bytes : w_subq_f32_bytes[w];
        RingPeerTransfer r1_xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k);
            r1_xfers[k].peer_rank   = peer;
            r1_xfers[k].tx_ptr      = slot.tx_buf + tx_wave_off_bytes[w] +
                                      (hop ? 0u : static_cast<size_t>(peer) * w_subq_f32_bytes[w]);
            r1_xfers[k].tx_bytes    = r1_bytes;
            r1_xfers[k].rx_ptr      = slot.rx_buf[k] + r1_rx_base + r1_wave_off_bytes[w];
            r1_xfers[k].rx_bytes    = r1_bytes;
            r1_xfers[k].wire_bytes  = r1_bytes;
            r1_xfers[k].seq         = static_cast<uint32_t>(seq * 64ull + static_cast<uint64_t>(w * 2));
            r1_xfers[k].dual_rail   = hop ? tail_dual : r1_dual[w];
            r1_xfers[k].inline_hint = hop ? tail_inl : r1_inl[w];
        }
        if (!transport_->exchange_round(r1_xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        if (hop) {
            wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
            continue; // the consumer sums the tail
        }

        const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
            slot.tx_buf + tx_wave_off_bytes[w] + static_cast<size_t>(cfg_.rank) * w_subq_f32_bytes[w]);
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            r_ptrs[ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                slot.rx_buf[k] + r1_rx_base + r1_wave_off_bytes[w]);
        }
        auto* aux_dst = reinterpret_cast<uint16_t*>(slot.aux_buf + r2_wave_off_bytes[w]);
        reduce_rsag(r_ptrs, aux_dst, w_subq_elems[w]);
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

        RingPeerTransfer r2_xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int peer = ring_peer_rank(cfg_.rank, k);
            r2_xfers[k].peer_rank   = peer;
            r2_xfers[k].tx_ptr      = slot.aux_buf + r2_wave_off_bytes[w];
            r2_xfers[k].tx_bytes    = w_subq_bf16_bytes[w];
            r2_xfers[k].rx_ptr      = slot.rx_buf[k] + r2_wave_off_bytes[w];
            r2_xfers[k].rx_bytes    = w_subq_bf16_bytes[w];
            r2_xfers[k].wire_bytes  = w_subq_bf16_bytes[w];
            r2_xfers[k].seq         = static_cast<uint32_t>(seq * 64ull + static_cast<uint64_t>(w * 2 + 1));
            r2_xfers[k].dual_rail   = r2_dual[w];
            r2_xfers[k].inline_hint = r2_inl[w];
        }
        if (!transport_->exchange_round(r2_xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
    }
    slot.last_wire_rounds = 2u;
    wormhole_high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
    return kRingStatusOk;
}

} // namespace ds41::comm
