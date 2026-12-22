#include "ds41_gpu_direct_ring.hpp"
#include "ds41_ring3.hpp"
#include "ds41_arm64_wfet.hpp"
#include "ds41_gb10_affinity.hpp"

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
        struct sched_param sp{};
        sp.sched_priority = sched_fifo_prio;
        (void)::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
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
// Pass 12F: Single-Pass Fused 0-ULP Bit-Exact 4-Way FP32 Sum -> RNE BF16 Pack
//
// Computes `dst[i] = float_to_bf16_rn((r0[i] + r1[i]) + (r2[i] + r3[i]))` in
// registers with ZERO intermediate `rs_own_f32_scratch_` write/read traffic:
//   - Preserves exact canonical FP32 parenthesization `((r0 + r1) + (r2 + r3))`
//   - Bit-exact IEEE-754 RNE BF16 rounding across ALL 2^32 FP32 bit patterns
//     (+-0, subnormals, exact ties-to-even, max-finite->Inf, +-Inf, sNaN/qNaN
//     -> canonical 0x7FFF matching `float_to_bf16_rn` and CUDA `__float2bfloat16_rn`)
//   - 16-element ARM64 NEON loop, rounding eight independent sums at once
// ============================================================================
void ds41_ring_add4_f32_to_bf16_rn(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    uint16_t* __restrict__ dst,
    size_t n
) noexcept {
    size_t i = 0u;
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    const auto sum4 = [&](size_t j) {
        const float32x4_t s01 = vaddq_f32(vld1q_f32(r0 + j), vld1q_f32(r1 + j));
        const float32x4_t s23 = vaddq_f32(vld1q_f32(r2 + j), vld1q_f32(r3 + j));
        return vreinterpretq_u16_f32(vaddq_f32(s01, s23));
    };
    const auto pack_sums = [](uint16x8_t a, uint16x8_t b) {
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
    };
    for (; i + 16u <= n; i += 16u) {
        vst1q_u16(dst + i, pack_sums(sum4(i), sum4(i + 4u)));
        vst1q_u16(dst + i + 8u, pack_sums(sum4(i + 8u), sum4(i + 12u)));
    }
    if (i + 8u <= n) {
        vst1q_u16(dst + i, pack_sums(sum4(i), sum4(i + 4u)));
        i += 8u;
    }
    if (i + 4u <= n) {
        const uint16x8_t a = sum4(i);
        vst1_u16(dst + i, vget_low_u16(pack_sums(a, a)));
        i += 4u;
    }
#endif
    for (; i < n; ++i) {
        const float s01 = r0[i] + r1[i];
        const float s23 = r2[i] + r3[i];
        dst[i] = float_to_bf16_rn(s01 + s23);
    }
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
#if defined(__CUDACC__) || (defined(__linux__) && defined(DS41_RING_HAS_CUDART_H) && defined(DS41_USE_CUDART))
            (void)cudaFreeHost(alloc.host_ptr);
#endif
            break;
        case RingAllocBackend::POSIX_MEMALIGN:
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
    if (cfg.world_size == kRing3World) {
        // Unrounded capacities place the RSAG round-1 half, so all three ranks have to agree on them.
        // The TP4 checksum stays as it was.
        checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.world_size));
        checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_tx_bytes));
        checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_rx_bytes));
        checksum = fnv1a_mix_u64(checksum, static_cast<uint64_t>(cfg.slot_aux_bytes));
    }

    ctrl_host_->gpu_seq_counter   = cfg.initial_seq;
    ctrl_host_->initial_seq       = cfg.initial_seq;
    ctrl_host_->self_rank         = static_cast<uint32_t>(cfg.rank);
    ctrl_host_->world_size        = static_cast<uint32_t>(cfg.world_size);
    ctrl_host_->num_slots         = kGpuDirectRingSlots;
    ctrl_host_->fault             = 0u;
    ctrl_host_->direct_mr_enabled = 0u;
    ctrl_host_->rsbal_enabled     = 1u;
    ctrl_host_->rsbal_min_bytes   = static_cast<uint64_t>(kGpuDirectRingRsbalMinBytes);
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

    // Pass 11C: Allocate GPU-HBM `GpuRingDevState` mirror via `cudaMalloc` when CUDA runtime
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

    alignas(kGpuDirectRingCacheLine) std::atomic<uint64_t> epoch_{0};
    const float* const* src_ = nullptr;
    uint16_t* dst_ = nullptr;
    size_t offsets_[5]{};
    std::fenv_t fp_env_{};
    size_t threads_ = 1;
    uint64_t idle_spin_ns_ = kGpuDirectRingRsagHelperSpinNs;
    std::atomic<uint64_t>* parks_counter_ = nullptr;

    // Cold idle-parking state: untouched on the hot active path (parked_count_ == 0).
    alignas(kGpuDirectRingCacheLine) std::atomic<uint32_t> parked_count_{0};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;

    void stripe(size_t i) const noexcept {
        const size_t start = offsets_[i];
        const size_t n = offsets_[i + 1] - start;
        if (n != 0u) {
            ds41_ring_add4_f32_to_bf16_rn(src_[0] + start, src_[1] + start,
                                          src_[2] + start, src_[3] + start, dst_ + start, n);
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
        int proxy_cpu,
        uint64_t idle_spin_ns = kGpuDirectRingRsagHelperSpinNs,
        std::atomic<uint64_t>* parks_counter = nullptr
    ) noexcept {
        threads_ = threads;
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

    uint64_t reduce(const float* const src[4], uint16_t* dst, size_t count) noexcept {
        src_ = src;
        dst_ = dst;
        // Round interior cuts to the nearest physical 64-byte BF16 line.
        // Slab bases are aligned, but a legacy chunk can start mid-line.
        constexpr size_t line = 64 / sizeof(*dst);
        const size_t bias = (reinterpret_cast<uintptr_t>(dst) / sizeof(*dst)) % line;
        for (size_t i = 1; i < threads_; ++i) {
            const size_t cut = (bias + count * i / threads_ + line / 2) / line * line;
            offsets_[i] = cut > bias ? std::min(count, cut - bias) : 0;
        }
        offsets_[threads_] = count;
        const uint64_t prev = epoch_.load(std::memory_order_relaxed);
        if (std::fegetenv(&fp_env_) != 0) {
            ds41_ring_add4_f32_to_bf16_rn(src[0], src[1], src[2], src[3], dst, count);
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
};

inline void GpuDirectRingProxy::reduce_rsag(const float* const src[4], uint16_t* dst, size_t count) noexcept {
    if (count < rsag_min_elems_ || !rsag_pool_) {
        ds41_ring_add4_f32_to_bf16_rn(src[0], src[1], src[2], src[3], dst, count);
        return;
    }
    rsag_parallel_jobs_.store(rsag_pool_->reduce(src, dst, count), std::memory_order_relaxed);
}

GpuDirectRingProxy::GpuDirectRingProxy() = default;

GpuDirectRingProxy::~GpuDirectRingProxy() {
    stop();
}

// GB10 CPU topology: Cortex-A725 efficiency cores are 0..4, 10..14;
// Cortex-X925 performance cores are 5..9, 15..19.
// Checks DS41_RING_PIN_CPU first, then DS41_PIN_CPU.
int GpuDirectRingProxy::parse_pin_cpu_env() noexcept {
    auto parse_one = [](const char* name) noexcept -> int {
        const char* env = std::getenv(name);
        if (!env || env[0] == '\0') return -1;
        char* end = nullptr;
        long val = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || val < 0 || val > 4096) return -1;
        return static_cast<int>(val);
    };
    const int ring_pin = parse_one("DS41_RING_PIN_CPU");
    if (ring_pin >= 0) return ring_pin;
    return parse_one("DS41_PIN_CPU");
}

size_t GpuDirectRingProxy::parse_rsbal_min_bytes_env() noexcept {
    size_t val = kGpuDirectRingRsbalMinBytes;
    if (const char* env = std::getenv("DS41_RING_RSBAL_MIN_BYTES"); env && env[0] != '\0') {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 2ull && parsed <= (16ull * 1024ull * 1024ull)) {
            val = static_cast<size_t>(parsed);
        }
    }
    return val;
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
        (cfg.world_size == kRing3World) != (ctrl->world_size == static_cast<uint32_t>(kRing3World)) ||
        // The three-rank peer map is not symmetric: a slab made for another rank would swap payloads.
        (cfg.world_size == kRing3World && ctrl->self_rank != static_cast<uint32_t>(cfg.rank)) ||
        cfg.rank < 0 || cfg.rank >= cfg.world_size ||
        transport->rank() != cfg.rank ||
        transport->world_size() != cfg.world_size ||
        transport->max_msg_bytes() == 0u) {
        return false;
    }

    ctrl_      = ctrl;
    transport_ = transport;
    cfg_       = cfg;

    slab_base_        = reinterpret_cast<const uint8_t*>(ctrl_);
    slab_bytes_       = static_cast<size_t>(ctrl_->slab_bytes);
    direct_mr_active_ = cfg_.enable_direct_mr &&
                        transport_->supports_direct_mr() &&
                        slab_base_ != nullptr &&
                        slab_bytes_ >= sizeof(GpuDirectRingControl);
    is_ring4_         = transport_->is_ring4();

    ctrl_->direct_mr_enabled = direct_mr_active_ ? 1u : 0u;
    ctrl_->rsbal_enabled     = cfg_.rsbal_enabled ? 1u : 0u;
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
    ring3_prev_flags_       = false;
    rs_own_f32_scratch_.clear();

    stop_requested_.store(false, std::memory_order_release);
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
    pending_sends_atomic_.store(0u, std::memory_order_relaxed);
    direct_mr_used_atomic_.store(direct_mr_active_, std::memory_order_release);
    pinned_cpu_ok_.store(false, std::memory_order_relaxed);
    pinned_cpu_id_.store(-1, std::memory_order_relaxed);
    // Spawn before the proxy pins itself and enters SCHED_FIFO. Helpers must
    // never inherit the proxy's single-core mask or real-time scheduling.
    if (cfg_.pin_cpu < 0) cfg_.pin_cpu = parse_pin_cpu_env();
    profile_decode_ = rsag_env("DS41_P38A_PROF", 0) == 1;
    for (int i = 0; i <= kProfileMaxM; ++i) rsag_profile_[i] = hop_profile_[i] = qkv_profile_[i] = {};
    // The helper pool only knows the 4-way reduction; world 3 reduces on the proxy thread.
    const size_t threads = cfg_.world_size == kRing3World
        ? 1u : std::min<size_t>(4, rsag_env("DS41_RING_RSAG_THREADS", 4));
    rsag_min_elems_ = rsag_env("DS41_RING_RSAG_PAR_MIN_ELEMS", 16384);
    cfg_.rsag_helper_spin_ns = parse_rsag_helper_spin_ns_str(
        std::getenv("DS41_RING_RSAG_HELPER_SPIN_MS"), cfg.rsag_helper_spin_ns);
    rsag_helper_spin_ns_.store(cfg_.rsag_helper_spin_ns, std::memory_order_relaxed);
    rsag_helper_parks_.store(0, std::memory_order_relaxed);
    if (threads > 1) {
        rsag_pool_.reset(new (std::nothrow) RsagPool);
        if (rsag_pool_ && !rsag_pool_->start(threads, cfg_.pin_cpu, cfg_.rsag_helper_spin_ns, &rsag_helper_parks_)) {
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

void GpuDirectRingProxy::stop() {
    if (!running_.load(std::memory_order_acquire) && !worker_.joinable()) {
        return;
    }
    stop_requested_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        wake_cv_.notify_all();
    }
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
}

bool GpuDirectRingProxy::wait_direct_sends_drained(uint32_t timeout_ms) const noexcept {
    // Pass 13 audit P0-4: Drain both Direct-MR pending send CQEs AND legacy-QP proxy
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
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

bool GpuDirectRingProxy::use_inline_hint(size_t wire_bytes, uint32_t flags) const noexcept {
    return ((flags & kRingFlagInlineHint) != 0u) && (wire_bytes <= cfg_.inline_max_bytes);
}

bool GpuDirectRingProxy::direct_slab_offset(const void* ptr, size_t& off_out) const noexcept {
    if (!direct_mr_active_ || !slab_base_ || !ptr) return false;
    const auto base = reinterpret_cast<uintptr_t>(slab_base_);
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < base || addr >= base + slab_bytes_) return false;
    off_out = static_cast<size_t>(addr - base);
    return true;
}

bool GpuDirectRingProxy::reap_single_rail_cq(int pidx, uint32_t rail, uint64_t& reaped_out) noexcept {
    if (peer_rail_pending_[pidx][rail] == 0u) return true;
    const int peer = ring_peer_rank(cfg_.rank, pidx, cfg_.world_size);
    uint64_t wr_ids[16]; // The transport fills exactly the returned prefix.
    const int n = transport_->poll_direct_send_cq(peer, rail, wr_ids, 16);
    if (n < 0 || n > 16) {
        ring_host_or_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const uint32_t s = decode_direct_wr_slot(wr_ids[i]);
        if (s >= kGpuDirectRingSlots || slot_pending_sends_[s] == 0u ||
            peer_rail_pending_[pidx][rail] == 0u || total_pending_sends_ == 0u) {
            ring_host_or_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
            return false;
        }
        if ((wr_ids[i] & 0x0FFFFFFFFFFFFFFFull) !=
            (slot_pending_seq_[s] & 0x0FFFFFFFFFFFFFFFull)) {
            ring_host_or_release_u32(&ctrl_->fault, kRingStatusTransportFailed);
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
    if (reaped_this_call > 0u) {
        direct_cqes_reaped_.fetch_add(reaped_this_call, std::memory_order_relaxed);
        pending_sends_atomic_.store(total_pending_sends_, std::memory_order_release);
    }
    return true;
}

bool GpuDirectRingProxy::wait_slot_sends_free(uint32_t slot_idx, uint32_t timeout_ms) noexcept {
    if (slot_pending_sends_[slot_idx] == 0u) return true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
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
                ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
    uint64_t seq, bool dual, bool inl, bool count_round
) noexcept {
    const int pidx = ring_peer_index(cfg_.rank, peer_rank, cfg_.world_size);
    if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers)) return false;
    const uint64_t wr_id = encode_direct_wr_id(slot_idx, seq);

    size_t r0_bytes = nbytes;
    size_t r1_bytes = 0u;
    if (dual && nbytes >= 2u) {
        r0_bytes = nbytes / 2u;
        r1_bytes = nbytes - r0_bytes;
    } else {
        dual = false;
    }

    // Ring Rail 0 and Rail 1 chained [data -> inline flag] doorbells back-to-back with
    // zero intervening atomic RMWs to minimize dual-rail launch skew on ConnectX-7!
    if (!transport_->post_direct_write_with_flag(
            peer_rank, 0u, local_off, remote_off, r0_bytes, flag0_off, seq, wr_id)) {
        return false;
    }
    if (dual) {
        if (!transport_->post_direct_write_with_flag(
                peer_rank, 1u, local_off + r0_bytes, remote_off + r0_bytes,
                r1_bytes, flag1_off, seq, wr_id)) {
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

bool GpuDirectRingProxy::post_direct_phase_ack(
    uint32_t slot_idx, int peer_rank, size_t remote_flag_off, uint64_t seq
) noexcept {
    const int pidx = ring_peer_index(cfg_.rank, peer_rank, cfg_.world_size);
    if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers)) return false;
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
    // Pass 15 P1-1 Global 4-Rank Phase Isolation:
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
        const auto drain_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                    ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
            const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                    ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
            const auto phase_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                    ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
            const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                        ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
            const auto phase_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                        ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
        const auto drain_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
        const auto p0_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            ring_cpu_pause();
        }
    }

    const size_t half = chunk_bytes / 2u;
    const size_t rem  = chunk_bytes - half;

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
    const auto ring_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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
                ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            ring_cpu_pause();
        }
    }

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

bool GpuDirectRingProxy::receive_and_reduce_rsag(
    GpuDirectRingSlot& slot, uint64_t seq, const RingQuarterPartition& qp,
    size_t r1_rx_off, uint64_t posted_ns, uint64_t& recv_ns
) noexcept {
    const size_t count = qp.q_len[cfg_.rank];
    const bool dual = use_dual_rail(count * sizeof(float), slot.flags);
    // Each sender splits this owner's quarter at the same byte offset.
    // Decode rows give two whole, cache-line-aligned ranges of 640*M floats.
    // Keep uneven quarters and helper-pool jobs as a single reduction.
    const bool can_split = dual && slot.elem_count <= 16u * kRingWormholeHiddenSize &&
        slot.elem_count % kRingWormholeHiddenSize == 0 && (!rsag_pool_ || count < rsag_min_elems_);
    const float* src[4]{};
    src[cfg_.rank] = reinterpret_cast<const float*>(slot.tx_buf) + qp.q_off[cfg_.rank];
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        src[ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(slot.rx_buf[k] + r1_rx_off);
    }
    auto* dst = reinterpret_cast<uint16_t*>(slot.aux_buf);
    const auto reduce_half = [&](size_t offset) {
        ds41_ring_add4_f32_to_bf16_rn(src[0] + offset, src[1] + offset,
            src[2] + offset, src[3] + offset, dst + offset, count / 2);
    };

    // Latch each rail independently. Only the proxy reads the arrived
    // ranges, and neither the GPU nor the AG senders see partial results.
    uint32_t next_peer[2]{};
    const auto ready = [&](unsigned rail) {
        auto& k = next_peer[rail];
        while (k < kGpuDirectRingPeers) {
            if (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag_r1[k][rail].seq), seq))
                return false;
            ++k;
        }
        return true;
    };
    std::chrono::steady_clock::time_point deadline{};
    uint32_t waiting_peer = kGpuDirectRingPeers;
    uint32_t spins = 0;
    size_t remaining_offset = 0;
    bool split = false;
    uint64_t early_ns = 0;
    for (;;) {
        const bool first = ready(0);
        const bool second = !dual || ready(1);
        if (stop_requested_.load(std::memory_order_acquire) ||
            ring_host_load_acquire_u32(&ctrl_->fault) != 0u) return false;
        if (first && second) break;
        // Keep the five-second timeout per peer, starting the clock only
        // when a flag is missing. Both cursors advance monotonically.
        const auto missing = dual ? std::min(next_peer[0], next_peer[1]) : next_peer[0];
        if (missing != waiting_peer) {
            waiting_peer = missing;
            deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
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
            !reap_peer_send_cqes((spins / 4u) % kGpuDirectRingPeers, true)) return false;
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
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
    auto last_active_tp   = std::chrono::steady_clock::now();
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
                ring_host_or_release_u32(&ctrl_->fault, st);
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
            last_active_tp = std::chrono::steady_clock::now();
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
            const auto now = std::chrono::steady_clock::now();
            const uint64_t idle_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_active_tp).count()
            );
            if (idle_ns >= cfg_.idle_spin_ns) {
                idle_sleep_count_.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t sleep_us = (cfg_.idle_sleep_us > 0u && idle_ns >= 2000000000ull)
                    ? std::max<uint32_t>(cfg_.idle_sleep_us, 1000u)
                    : cfg_.idle_sleep_us;
                std::unique_lock<std::mutex> lk(wake_mtx_);
                wake_cv_.wait_for(lk, std::chrono::microseconds(sleep_us), [&]() {
                    return stop_requested_.load(std::memory_order_acquire);
                });
                continue;
            }
            ds41::arm64_wfet::park_eq_u64_ticks(&slot.gpu_ready_seq, ready_seq, wfet_ticks);
            continue;
        }

        // Active low-latency spin while busy (or while Direct-MR Send CQEs are still draining!);
        // back off to 0% CPU sleep after idle_spin_ns (default 50 ms in engine, 2 ms in unit tests) once all sends have retired.
        if (total_pending_sends_ == 0u && (++empty_spins & 255u) == 0u) {
            const auto now = std::chrono::steady_clock::now();
            const uint64_t idle_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_active_tp).count()
            );
            if (idle_ns >= cfg_.idle_spin_ns) {
                idle_sleep_count_.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t sleep_us = (cfg_.idle_sleep_us > 0u && idle_ns >= 2000000000ull)
                    ? std::max<uint32_t>(cfg_.idle_sleep_us, 1000u)
                    : cfg_.idle_sleep_us;
                std::unique_lock<std::mutex> lk(wake_mtx_);
                wake_cv_.wait_for(lk, std::chrono::microseconds(sleep_us), [&]() {
                    return stop_requested_.load(std::memory_order_acquire);
                });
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
    if (cfg_.world_size == kRing3World) return dispatch_slot_ring3(slot, slot_idx, seq, direct_peer_flag_out);
    switch (slot.op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
            return run_allreduce_1hop(slot, slot_idx, seq, sizeof(float), direct_peer_flag_out);
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
            return run_allreduce_1hop(slot, slot_idx, seq, sizeof(uint16_t), direct_peer_flag_out);
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return run_rs_f32_ag_bf16_2round(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
            return run_prefill_rs_f32_to_bf16(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
            return run_allgather_bytes_1hop(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
            return run_bcast_root0_bytes_1hop(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
            return run_alltoall_fp8_1hop(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
            return run_alltoall_var_bytes_1hop(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::ALLGATHER_FP8_1HOP:
            return run_allgather_fp8_1hop(slot, seq);
        case GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR:
            return run_wormhole_low_m_waves(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16:
            return run_wormhole_high_m_waves(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16:
            return run_wormhole_2wave_rsag(slot, slot_idx, seq, direct_peer_flag_out);
        case GpuDirectRingOp::NONE:
        default:
            return kRingStatusInvalidOp;
    }
}

uint32_t GpuDirectRingProxy::run_allreduce_1hop(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t elem_bytes,
    bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull) return kRingStatusInvalidBounds;
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != static_cast<uint32_t>(elem_bytes)) {
        return kRingStatusInvalidBounds;
    }

    size_t total_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(slot.elem_count), elem_bytes, total_bytes)) {
        return kRingStatusInvalidBounds;
    }
    if (total_bytes > slot.tx_capacity_bytes || total_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    // Pass 6E Zero-Copy Direct-MR 1-Hop Fast Path:
    //   ZERO CPU memcpy, ZERO recv reposts, ZERO CPU wait for peer RX!
    //   Deterministic staggered posting order: (rank + 1)%4, (rank + 2)%4, (rank + 3)%4.
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        DecodeProfile* sample = nullptr;
        if (profile_decode_) {
            if (slot.op == GpuDirectRingOp::ALLREDUCE_F32_1HOP && slot.elem_count <= kProfileMaxM * 5120 &&
                slot.elem_count % 5120 == 0) sample = &hop_profile_[slot.elem_count / 5120];
            if (slot.op == GpuDirectRingOp::ALLGATHER_BF16_1HOP && slot.elem_count <= kProfileMaxM * 448 &&
                slot.elem_count % 448 == 0) sample = &qkv_profile_[slot.elem_count / 448];
        }
        const auto start = sample ? proxy_ns() : 0;
        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        size_t tx_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_off)) return kRingStatusTransportFailed;

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        const bool dual = use_dual_rail(total_bytes, slot.flags);
        const bool inl  = use_inline_hint(total_bytes, slot.flags);

        const bool ring4 = is_ring4_;
        for (int si = 0; si < 3; ++si) {
            const int step = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
            const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
            const int pidx = ring_peer_index(cfg_.rank, peer);
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if (!post_direct_peer_split(
                    slot_idx, peer, tx_off, rx_off, total_bytes, f0_off, f1_off,
                    seq, dual, inl, /*count_round=*/(si == 0))) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }

        if (sample) {
            sample->post_ns += proxy_ns() - start;
            ++sample->count;
        }
        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        slot.last_wire_rounds = 1u;
        direct_peer_flag_out  = true;
        return kRingStatusOk;
    }

    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < total_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, total_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            xfers[k].tx_ptr      = slot.tx_buf + off;
            xfers[k].tx_bytes    = nbytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = nbytes;
            xfers[k].wire_bytes  = nbytes;
            xfers[k].seq         = wire_seq;
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_rs_f32_ag_bf16_2round(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull) return kRingStatusInvalidBounds;
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != sizeof(float)) {
        return kRingStatusInvalidBounds;
    }

    const size_t n = static_cast<size_t>(slot.elem_count);
    size_t total_f32_bytes = 0u;
    if (!safe_mul_size(n, sizeof(float), total_f32_bytes) ||
        total_f32_bytes > slot.tx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    const RingQuarterPartition qp = ring_make_quarter_partition(n);
    const size_t own_bf16_bytes = qp.q_len[cfg_.rank] * sizeof(uint16_t);
    if (own_bf16_bytes > slot.aux_capacity_bytes || (own_bf16_bytes > 0u && !slot.aux_buf)) {
        return kRingStatusInvalidBounds;
    }
    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        const int p = ring_peer_rank(cfg_.rank, k);
        if (qp.q_len[p] * sizeof(uint16_t) > slot.rx_capacity_bytes) {
            return kRingStatusInvalidBounds;
        }
    }

    // Pass 6E Zero-Copy Direct-MR 2-Round Decode RS_F32 + BF16_AG (M = 9..96+):
    //   Round 1: zero-copy RDMA_WRITE of Q_p directly into peer's upper half `rx_buf[pidx] + r1_off`
    //            + inline `peer_rx_flag_r1[pidx][rail]`.
    //   Local NEON 4-way canonical FP32 sum + exact RNE BF16 straight into `slot.aux_buf` (ZERO memcpy!).
    //   Round 2: zero-copy RDMA_WRITE of `slot.aux_buf` into peer's lower half `rx_buf[pidx] + 0`
    //            + inline `peer_rx_flag[pidx][rail]` (ZERO CPU wait for Round 2 RX!).
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        const size_t r1_rx_off = (slot.rx_capacity_bytes / 2u) & ~static_cast<size_t>(15u);
        if (qp.q_len[3] * sizeof(float) <= (slot.rx_capacity_bytes - r1_rx_off) &&
            qp.q_len[3] * sizeof(uint16_t) <= r1_rx_off) {
            const bool sample = profile_decode_ && n <= kProfileMaxM * 5120 && n % 5120 == 0;
            const auto start = sample ? proxy_ns() : 0;
            if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
            size_t tx_base_off = 0u, aux_base_off = 0u;
            if (!direct_slab_offset(slot.tx_buf, tx_base_off) ||
                !direct_slab_offset(slot.aux_buf, aux_base_off)) {
                return kRingStatusTransportFailed;
            }

            slot_posting_complete_[slot_idx] = false;
            slot_pending_seq_[slot_idx]      = seq;

            // Round 1: Staggered FP32 ReduceScatter (on ring4, post 2-hop opposite first)
            const bool ring4 = is_ring4_;
            for (int si = 0; si < 3; ++si) {
                const int step = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                const int pidx = ring_peer_index(cfg_.rank, peer);
                const size_t r1_bytes = qp.q_len[peer] * sizeof(float);
                const bool dual = use_dual_rail(r1_bytes, slot.flags);
                const bool inl  = use_inline_hint(r1_bytes, slot.flags);
                size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                    !direct_slab_offset(&slot.peer_rx_flag_r1[pidx][0].seq, f0_off) ||
                    !direct_slab_offset(&slot.peer_rx_flag_r1[pidx][1].seq, f1_off)) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if (!post_direct_peer_split(
                        slot_idx, peer,
                        tx_base_off + qp.q_off[peer] * sizeof(float),
                        rx_off + r1_rx_off,
                        r1_bytes, f0_off, f1_off, seq, dual, inl, /*count_round=*/(si == 0))) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
            }

            const auto posted = sample ? proxy_ns() : 0;
            uint64_t recv_ns = 0;
            if (!receive_and_reduce_rsag(slot, seq, qp, r1_rx_off, posted, recv_ns)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            ring_host_to_gpu_dma_fence();
            // Publish local aux_buf readiness with release semantics BEFORE GPU can unpack own quarter!
            ring_host_store_release(&slot.local_aux_ready_seq, seq);

            const auto reduced = sample ? proxy_ns() : 0;
            // Round 2: Staggered BF16 AllGather directly from `aux_buf` -> peer's `rx_buf[pidx] + 0`
            const bool own_r2_dual = use_dual_rail(own_bf16_bytes, slot.flags);
            const bool own_r2_inl  = use_inline_hint(own_bf16_bytes, slot.flags);
            for (int si = 0; si < 3; ++si) {
                const int step = ring4 ? (si == 0 ? 2 : (si == 1 ? 1 : 3)) : (si + 1);
                const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
                const int pidx = ring_peer_index(cfg_.rank, peer);
                size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                    !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                    !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                if (!post_direct_peer_split(
                        slot_idx, peer, aux_base_off, rx_off,
                        own_bf16_bytes, f0_off, f1_off, seq, own_r2_dual, own_r2_inl,
                        /*count_round=*/(si == 0))) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
            }

            if (sample) {
                auto& p = rsag_profile_[n / 5120];
                ++p.count;
                p.post_ns += posted - start;
                p.recv_ns += recv_ns;
                p.reduce_ns += reduced - posted - recv_ns;
                p.gather_ns += proxy_ns() - reduced;
            }
            slot_posting_complete_[slot_idx] = true;
            if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
            slot.last_wire_rounds = 2u;
            direct_peer_flag_out  = true;
            return kRingStatusOk;
        }
    }

    const size_t max_q_len = qp.q_len[3]; // Q3 >= Q0 = Q1 = Q2
    const size_t max_elems_f32 = transport_->max_msg_bytes() / sizeof(float);
    const size_t chunk_cap = (max_elems_f32 >= 4u)
        ? (max_elems_f32 & ~static_cast<size_t>(3u))
        : max_elems_f32;
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    const size_t scratch_elems = std::min(max_q_len, chunk_cap);
    for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
        if (rs_rx_scratch_[k].size() < scratch_elems) {
            rs_rx_scratch_[k].resize(scratch_elems);
        }
    }

    const auto* tx_f32 = reinterpret_cast<const float*>(slot.tx_buf);
    auto* aux_bf16     = reinterpret_cast<uint16_t*>(slot.aux_buf);

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t q_off_c = 0u; q_off_c < max_q_len; q_off_c += chunk_cap) {
        size_t qc_len[4]{0u, 0u, 0u, 0u};
        for (int q = 0; q < 4; ++q) {
            if (q_off_c < qp.q_len[q]) {
                qc_len[q] = std::min(chunk_cap, qp.q_len[q] - q_off_c);
            }
        }

        // Round 1: Direct 1-Hop All-to-All FP32 ReduceScatter (0.75 * S)
        RingPeerTransfer r1_xfers[kGpuDirectRingPeers]{};
        size_t r1_count = 0u;
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int p = ring_peer_rank(cfg_.rank, k);
            const size_t exch_cnt = std::max(qc_len[p], qc_len[cfg_.rank]);
            if (exch_cnt == 0u) continue;
            const size_t wire_bytes = exch_cnt * sizeof(float);
            RingPeerTransfer& x = r1_xfers[r1_count++];
            x.peer_rank   = p;
            x.tx_ptr      = (qc_len[p] > 0u) ? (tx_f32 + qp.q_off[p] + q_off_c) : nullptr;
            x.tx_bytes    = qc_len[p] * sizeof(float);
            x.rx_ptr      = (qc_len[cfg_.rank] > 0u) ? rs_rx_scratch_[k].data() : nullptr;
            x.rx_bytes    = qc_len[cfg_.rank] * sizeof(float);
            x.wire_bytes  = wire_bytes;
            x.seq         = wire_seq;
            x.dual_rail   = use_dual_rail(wire_bytes, slot.flags);
            x.inline_hint = use_inline_hint(wire_bytes, slot.flags);
        }
        if (r1_count > 0u) {
            if (!transport_->exchange_round(r1_xfers, r1_count)) {
                return kRingStatusTransportFailed;
            }
            ++rounds;
        }
        ++wire_seq;

        // Canonical 4-way FP32 sum ((r0 + r1) + (r2 + r3)) + exact IEEE RNE BF16 pack into aux_buf
        if (qc_len[cfg_.rank] > 0u) {
            const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
            r_ptrs[cfg_.rank] = tx_f32 + qp.q_off[cfg_.rank] + q_off_c;
            for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                r_ptrs[ring_peer_rank(cfg_.rank, k)] = rs_rx_scratch_[k].data();
            }
            reduce_rsag(r_ptrs, aux_bf16 + q_off_c, qc_len[cfg_.rank]);
        }

        // Round 2: Direct 1-Hop BF16 AllGather (0.375 * S -> total 1.125 * S!)
        RingPeerTransfer r2_xfers[kGpuDirectRingPeers]{};
        size_t r2_count = 0u;
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int p = ring_peer_rank(cfg_.rank, k);
            const size_t exch_cnt = std::max(qc_len[p], qc_len[cfg_.rank]);
            if (exch_cnt == 0u) continue;
            const size_t wire_bytes = exch_cnt * sizeof(uint16_t);
            RingPeerTransfer& x = r2_xfers[r2_count++];
            x.peer_rank   = p;
            x.tx_ptr      = (qc_len[cfg_.rank] > 0u) ? (aux_bf16 + q_off_c) : nullptr;
            x.tx_bytes    = qc_len[cfg_.rank] * sizeof(uint16_t);
            x.rx_ptr      = (qc_len[p] > 0u)
                ? (reinterpret_cast<uint16_t*>(slot.rx_buf[k]) + q_off_c)
                : nullptr;
            x.rx_bytes    = qc_len[p] * sizeof(uint16_t);
            x.wire_bytes  = wire_bytes;
            x.seq         = wire_seq;
            x.dual_rail   = use_dual_rail(wire_bytes, slot.flags);
            x.inline_hint = use_inline_hint(wire_bytes, slot.flags);
        }
        if (r2_count > 0u) {
            if (!transport_->exchange_round(r2_xfers, r2_count)) {
                return kRingStatusTransportFailed;
            }
            ++rounds;
        }
        ++wire_seq;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_prefill_rs_f32_to_bf16(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull) return kRingStatusInvalidBounds;
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != sizeof(float)) {
        return kRingStatusInvalidBounds;
    }

    size_t q_bytes = 0u;
    size_t total_tx_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(slot.elem_count), sizeof(float), q_bytes) ||
        !safe_mul_size(q_bytes, kGpuDirectRingPeers, total_tx_bytes)) {
        return kRingStatusInvalidBounds;
    }
    if (total_tx_bytes > slot.tx_capacity_bytes || q_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    // Pass 6E/11A Zero-Copy Direct-MR Async Overlapped Prefill ReduceScatter:
    //   - Large chunks (`q_bytes > pairwise_min_bytes`, default 512 KiB):
    //     Uses 3 conflict-free 1-factorization pairwise phases (`rank^1`, `rank^2`, `rank^3`):
    //     EXACTLY 1 sender per receiver on CRS812 -> 22.25 GB/s uni (44.5 GB/s bidir), 0 drops!
    //     Phase 0 + Phase 1 form a transitive 4-rank barrier before moving to `seq + 1`, so
    //     2-stage 3-slot pipelining is 100% race-free while Phase 2 skips CPU RX wait!
    //   - Small chunks (`q_bytes <= pairwise_min_bytes`):
    //     Single-shot staggered posting `(rank+1)%4, (rank+2)%4, (rank+3)%4` with zero CPU wait!
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        const bool dual = use_dual_rail(q_bytes, slot.flags);
        const bool inl  = use_inline_hint(q_bytes, slot.flags);
        const bool pairwise_pace = (q_bytes > cfg_.pairwise_min_bytes);

        size_t tx_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off)) return kRingStatusTransportFailed;

        if (pairwise_pace) {
            const uint32_t st = run_direct_pairwise_3phase(
                slot, slot_idx, seq,
                tx_base_off + 0u * q_bytes,
                tx_base_off + 1u * q_bytes,
                tx_base_off + 2u * q_bytes,
                q_bytes, dual, inl);
            if (st != kRingStatusOk) return st;
            direct_peer_flag_out = true;
            return kRingStatusOk;
        }

        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        for (int step = 1; step < static_cast<int>(kGpuDirectRingWorldSize); ++step) {
            const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
            const int pidx = ring_peer_index(cfg_.rank, peer);
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if (!post_direct_peer_split(
                    slot_idx, peer,
                    tx_base_off + static_cast<size_t>(pidx) * q_bytes,
                    rx_off, q_bytes, f0_off, f1_off, seq, dual, inl, /*count_round=*/(step == 1))) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }
        slot.last_wire_rounds = 1u;

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Legacy / Host-Sim `exchange_round` fallback path (exact same 3-peer quarter layout!)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < q_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, q_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            xfers[k].tx_ptr      = slot.tx_buf + static_cast<size_t>(k) * q_bytes + off;
            xfers[k].tx_bytes    = nbytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = nbytes;
            xfers[k].wire_bytes  = nbytes;
            xfers[k].seq         = wire_seq;
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_allgather_bytes_1hop(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull) return kRingStatusInvalidBounds;
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != 1u) {
        return kRingStatusInvalidBounds;
    }

    const size_t chunk_bytes = static_cast<size_t>(slot.elem_count);
    if (chunk_bytes > slot.tx_capacity_bytes || chunk_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    // Pass 9B/11A Zero-Copy Direct-MR Async 0-Drop Prefill Byte AllGather:
    //   - Large chunks (`chunk_bytes > pairwise_min_bytes`, default 512 KiB):
    //     Uses 3 conflict-free 1-factorization pairwise phases (`rank^1`, `rank^2`, `rank^3`):
    //     EXACTLY 1 sender per receiver on CRS812 -> 22.25 GB/s uni (44.5 GB/s bidir), 0 drops!
    //     Phase 0 + Phase 1 form a transitive 4-rank barrier before moving to `seq + 1`, so
    //     2-stage 3-slot pipelining is 100% race-free while Phase 2 skips CPU RX wait!
    //   - Small chunks (`chunk_bytes <= pairwise_min_bytes`):
    //     Single-shot staggered posting `(rank+1)%4, (rank+2)%4, (rank+3)%4` with zero CPU wait!
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        const bool dual = use_dual_rail(chunk_bytes, slot.flags);
        const bool inl  = use_inline_hint(chunk_bytes, slot.flags);
        const bool pairwise_pace = (chunk_bytes > cfg_.pairwise_min_bytes);

        size_t tx_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_off)) return kRingStatusTransportFailed;

        if (pairwise_pace) {
            const uint32_t st = (is_ring4_ && dual && chunk_bytes >= 64u)
                ? run_direct_ring4_allgather(slot, slot_idx, seq, tx_off, chunk_bytes)
                : run_direct_pairwise_3phase(
                      slot, slot_idx, seq, tx_off, tx_off, tx_off, chunk_bytes, dual, inl);
            if (st != kRingStatusOk) return st;
            direct_peer_flag_out = true;
            return kRingStatusOk;
        }

        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        for (int step = 1; step < static_cast<int>(kGpuDirectRingWorldSize); ++step) {
            const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
            const int pidx = ring_peer_index(cfg_.rank, peer);
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if (!post_direct_peer_split(
                    slot_idx, peer,
                    tx_off, rx_off, chunk_bytes, f0_off, f1_off,
                    seq, dual, inl, /*count_round=*/(step == 1))) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }
        slot.last_wire_rounds = 1u;

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Legacy / Host-Sim `exchange_round` fallback path (0-byte-diff identical!)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < chunk_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, chunk_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            xfers[k].tx_ptr      = slot.tx_buf + off;
            xfers[k].tx_bytes    = nbytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = nbytes;
            xfers[k].wire_bytes  = nbytes;
            xfers[k].seq         = wire_seq;
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_bcast_root0_bytes_1hop(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull) return kRingStatusInvalidBounds;
    if (slot.dtype_bytes != 0u && slot.dtype_bytes != 1u) {
        return kRingStatusInvalidBounds;
    }

    const size_t chunk_bytes = static_cast<size_t>(slot.elem_count);
    if (chunk_bytes > slot.tx_capacity_bytes || chunk_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    // WH-10 Zero-Copy Direct-MR 1-Hop Rank-0 -> Workers 1..3 Registered-Buffer RoCE Broadcast:
    //   1. Each worker (rank 1..3) sends an 8-byte inline `phase_ready_flag[rank - 1] = seq` ACK
    //      to Rank 0 as soon as its GPU stream signals `seq` (proving prior ops & prior multi-chunk
    //      unpacks on `slot_idx` are 100% done -> zero RX-slot overwrite races!).
    //   2. Rank 0 waits per-peer for `phase_ready_flag[k] >= seq` and immediately posts Direct-MR
    //      RDMA_WRITE of `slot.tx_buf[0..chunk_bytes)` into `peer.slot.rx_buf[k]` + inline
    //      `peer.slot.peer_rx_flag[k][rail] = seq` (with dual-rail RSBAL >= rsbal_min_bytes).
    //   3. Workers wait ONLY on `peer_rx_flag[rank - 1][rail]` and unpack bit-exact bytes!
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        if (stop_requested_.load(std::memory_order_acquire) ||
            ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
            return kRingStatusTransportFailed;
        }

        if (cfg_.rank != 0) {
            const int pidx_on_r0 = ring_peer_index(0, cfg_.rank);
            if (pidx_on_r0 < 0 || pidx_on_r0 >= static_cast<int>(kGpuDirectRingPeers)) {
                return kRingStatusInvalidBounds;
            }
            size_t ack_off = 0u;
            if (!direct_slab_offset(&slot.phase_ready_flag[pidx_on_r0].seq, ack_off)) {
                return kRingStatusTransportFailed;
            }
            // P1-3: Fresh stop/sticky-fault check immediately before posting worker ACK.
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusTransportFailed;
            }
            slot_posting_complete_[slot_idx] = false;
            slot_pending_seq_[slot_idx]      = seq;
            if (!post_direct_phase_ack(slot_idx, 0, ack_off, seq)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            slot_posting_complete_[slot_idx] = true;
            if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
            if (slot_pending_sends_[slot_idx] == 0u) {
                ring_host_store_release(&slot.send_done_seq, seq);
            }
            // P1-3: Recheck stop/fault after final post while preserving send accounting.
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return kRingStatusTransportFailed;
            }
            slot.last_wire_rounds = 1u;
            direct_peer_flag_out  = true;
            return kRingStatusOk;
        }

        size_t tx_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_off)) return kRingStatusTransportFailed;

        size_t rx_off[kGpuDirectRingPeers]{0u, 0u, 0u};
        size_t f0_off[kGpuDirectRingPeers]{0u, 0u, 0u};
        size_t f1_off[kGpuDirectRingPeers]{0u, 0u, 0u};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            if (!direct_slab_offset(slot.rx_buf[k], rx_off[k]) ||
                !direct_slab_offset(&slot.peer_rx_flag[k][0].seq, f0_off[k]) ||
                !direct_slab_offset(&slot.peer_rx_flag[k][1].seq, f1_off[k])) {
                return kRingStatusTransportFailed;
            }
        }

        const bool dual = use_dual_rail(chunk_bytes, slot.flags);
        const bool inl  = use_inline_hint(chunk_bytes, slot.flags);
        // On ring4 (0-1-2-3-0), peer 2 (k=1) is 2-hop: give it priority when ACKs are ready!
        const int scan_order[kGpuDirectRingPeers] = {
            is_ring4_ ? 1 : 0,
            is_ring4_ ? 0 : 1,
            2
        };

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        uint32_t posted_mask = 0u;
        uint32_t posted_count = 0u;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        uint32_t spins = 0u;

        while (posted_mask != 0x7u) {
            // P1-3: Check stop/sticky-fault BEFORE scanning/posting any peer write.
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            bool progress = false;
            for (int si = 0; si < static_cast<int>(kGpuDirectRingPeers); ++si) {
                const int k = scan_order[si];
                const uint32_t bit = 1u << static_cast<uint32_t>(k);
                if ((posted_mask & bit) != 0u) continue;
                if (!ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k].seq), seq)) {
                    continue;
                }
                // P1-3: Fresh stop/sticky-fault check immediately before EACH peer post.
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                const int peer = ring_peer_rank(0, k);
                if (!post_direct_peer_split(
                        slot_idx, peer, tx_off, rx_off[k], chunk_bytes, f0_off[k], f1_off[k],
                        seq, dual, inl, /*count_round=*/(posted_count == 0u))) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
                posted_mask |= bit;
                ++posted_count;
                progress = true;
            }
            if (posted_mask == 0x7u) break;
            if (stop_requested_.load(std::memory_order_acquire) ||
                ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                if (!reap_direct_send_cqes()) {
                    slot_posting_complete_[slot_idx] = true;
                    return kRingStatusTransportFailed;
                }
            }
            if (!progress) {
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
                    slot_posting_complete_[slot_idx] = true;
                    ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
                    return kRingStatusTimeout;
                }
                ring_cpu_pause();
            }
        }

        slot.last_wire_rounds = 1u;
        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_pending_sends_[slot_idx] == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        // P1-3: Recheck stop/fault after final posting operation while keeping send accounting intact.
        if (stop_requested_.load(std::memory_order_acquire) ||
            ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
            return kRingStatusTransportFailed;
        }
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Legacy / Host-Sim `exchange_round` fallback path (0-byte-diff identical!)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < chunk_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, chunk_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        if (cfg_.rank == 0) {
            RingPeerTransfer xfers[kGpuDirectRingPeers]{};
            for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                xfers[k].peer_rank   = ring_peer_rank(0, k);
                xfers[k].tx_ptr      = slot.tx_buf + off;
                xfers[k].tx_bytes    = nbytes;
                xfers[k].rx_ptr      = nullptr;
                xfers[k].rx_bytes    = 0u;
                xfers[k].wire_bytes  = nbytes;
                xfers[k].seq         = wire_seq;
                xfers[k].dual_rail   = dual;
                xfers[k].inline_hint = inl;
            }
            if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
                return kRingStatusTransportFailed;
            }
        } else {
            const int pidx = ring_peer_index(cfg_.rank, 0);
            if (pidx < 0 || pidx >= static_cast<int>(kGpuDirectRingPeers)) {
                return kRingStatusInvalidBounds;
            }
            RingPeerTransfer xfer{};
            xfer.peer_rank   = 0;
            xfer.tx_ptr      = nullptr;
            xfer.tx_bytes    = 0u;
            xfer.rx_ptr      = slot.rx_buf[pidx] + off;
            xfer.rx_bytes    = nbytes;
            xfer.wire_bytes  = nbytes;
            xfer.seq         = wire_seq;
            xfer.dual_rail   = dual;
            xfer.inline_hint = inl;
            if (!transport_->exchange_round(&xfer, 1u)) {
                return kRingStatusTransportFailed;
            }
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_alltoall_fp8_1hop(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    if (slot.elem_count == 0ull || slot.dtype_bytes == 0u || !slot.tx_buf) {
        return kRingStatusInvalidBounds;
    }
    size_t slice_bytes = 0u;
    size_t total_tx_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(slot.elem_count), static_cast<size_t>(slot.dtype_bytes), slice_bytes) ||
        !safe_mul_size(slice_bytes, kGpuDirectRingWorldSize, total_tx_bytes)) {
        return kRingStatusInvalidBounds;
    }
    if (total_tx_bytes > slot.tx_capacity_bytes || slice_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    // Pass 14A Zero-Copy Direct-MR 1-Factorization Pairwise Full-Duplex All-to-All:
    //   Each rank `r` holds 4 contiguous quarter-blocks `[q=0..3]` of `slice_bytes` each
    //   (e.g. `wo_a -> wo_b` at M=8192: 2048 rows x 2112 B/row = 4.125 MiB/quarter -> 12.375 MiB/rank wire,
    //   9.7x less RoCE traffic than 120 MiB FP32 RS!).
    //   - Large chunks (`slice_bytes > pairwise_min_bytes`, default 512 KiB):
    //     3 conflict-free K4 1-factorization phases (`peer = r ^ (k+1)` for k=0,1,2) sending
    //     quarter `peer` directly to `peer`'s RX slot `ring_peer_index(peer, r) == k`, with strict
    //     full-duplex TX+RX phase isolation after phases 0 & 1 and inter-slot drain (ZERO CRS812 incast!).
    //   - Small chunks (`slice_bytes <= pairwise_min_bytes`):
    //     Single-shot staggered posting `(r+1)%4, (r+2)%4, (r+3)%4` with zero CPU RX wait!
    if (direct_mr_active_ && ring_slot_uses_direct_peer_flags(ctrl_, &slot)) {
        const bool dual = use_dual_rail(slice_bytes, slot.flags);
        const bool inl  = use_inline_hint(slice_bytes, slot.flags);
        const bool pairwise_pace = (slice_bytes > cfg_.pairwise_min_bytes);

        size_t tx_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off)) return kRingStatusTransportFailed;

        if (pairwise_pace) {
            const uint32_t st = run_direct_pairwise_3phase(
                slot, slot_idx, seq,
                tx_base_off + static_cast<size_t>(cfg_.rank ^ 1) * slice_bytes,
                tx_base_off + static_cast<size_t>(cfg_.rank ^ 2) * slice_bytes,
                tx_base_off + static_cast<size_t>(cfg_.rank ^ 3) * slice_bytes,
                slice_bytes, dual, inl);
            if (st != kRingStatusOk) return st;
            direct_peer_flag_out = true;
            return kRingStatusOk;
        }

        if (!wait_slot_sends_free(slot_idx)) return kRingStatusTransportFailed;
        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        for (int step = 1; step < static_cast<int>(kGpuDirectRingWorldSize); ++step) {
            const int peer = (cfg_.rank + step) % static_cast<int>(kGpuDirectRingWorldSize);
            const int pidx = ring_peer_index(cfg_.rank, peer);
            size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
            if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][0].seq, f0_off) ||
                !direct_slab_offset(&slot.peer_rx_flag[pidx][1].seq, f1_off)) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
            if (!post_direct_peer_split(
                    slot_idx, peer,
                    tx_base_off + static_cast<size_t>(peer) * slice_bytes,
                    rx_off, slice_bytes, f0_off, f1_off, seq, dual, inl, /*count_round=*/(step == 1))) {
                slot_posting_complete_[slot_idx] = true;
                return kRingStatusTransportFailed;
            }
        }
        slot.last_wire_rounds = 1u;

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Legacy / Host-Sim `exchange_round` fallback path (0-byte-diff identical!)
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < slice_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, slice_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            const int p = ring_peer_rank(cfg_.rank, k);
            xfers[k].peer_rank   = p;
            xfers[k].tx_ptr      = slot.tx_buf + static_cast<size_t>(p) * slice_bytes + off;
            xfers[k].tx_bytes    = nbytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = nbytes;
            xfers[k].wire_bytes  = nbytes;
            xfers[k].seq         = wire_seq;
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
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

    // Pass 15M Zero-Copy Direct-MR Variable-Length 3-Phase Pairwise Exchange:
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

    size_t tx_body[kGpuDirectRingPeers]{0u, 0u, 0u};
    size_t rx_body[kGpuDirectRingPeers]{0u, 0u, 0u};
    size_t max_body[kGpuDirectRingPeers]{0u, 0u, 0u};
    size_t global_max_body = 0u;

    for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
        RingVarSliceHeader rx_hdr{};
        std::memcpy(&rx_hdr, slot.rx_buf[k], sizeof(RingVarSliceHeader));
        if (rx_hdr.magic != kRingVarSliceMagic ||
            rx_hdr.total_bytes < sizeof(RingVarSliceHeader) ||
            rx_hdr.total_bytes > max_slice_bytes) {
            return kRingStatusTransportFailed;
        }
        tx_body[k]  = tx_nbytes[k] - sizeof(RingVarSliceHeader);
        rx_body[k]  = static_cast<size_t>(rx_hdr.total_bytes) - sizeof(RingVarSliceHeader);
        max_body[k] = std::max(tx_body[k], rx_body[k]);
        if (max_body[k] > global_max_body) global_max_body = max_body[k];
    }

    for (size_t off = 0u; off < global_max_body; off += chunk_cap) {
        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        size_t xfer_count = 0u;
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            if (off >= max_body[k]) continue;
            const size_t wb = std::min(chunk_cap, max_body[k] - off);
            const size_t tb = (off < tx_body[k]) ? std::min(wb, tx_body[k] - off) : 0u;
            const size_t rb = (off < rx_body[k]) ? std::min(wb, rx_body[k] - off) : 0u;
            RingPeerTransfer& x = xfers[xfer_count++];
            x.peer_rank   = ring_peer_rank(cfg_.rank, k);
            x.tx_ptr      = (tb > 0u)
                ? (slot.tx_buf + static_cast<size_t>(k) * max_slice_bytes + sizeof(RingVarSliceHeader) + off)
                : nullptr;
            x.tx_bytes    = tb;
            x.rx_ptr      = (rb > 0u)
                ? (slot.rx_buf[k] + sizeof(RingVarSliceHeader) + off)
                : nullptr;
            x.rx_bytes    = rb;
            x.wire_bytes  = wb;
            x.seq         = wire_seq;
            x.dual_rail   = use_dual_rail(wb, slot.flags);
            x.inline_hint = use_inline_hint(wb, slot.flags);
        }
        if (xfer_count > 0u) {
            if (!transport_->exchange_round(xfers, xfer_count)) {
                return kRingStatusTransportFailed;
            }
            ++rounds;
        }
        ++wire_seq;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_allgather_fp8_1hop(GpuDirectRingSlot& slot, uint64_t seq) {
    if (slot.elem_count == 0ull || slot.dtype_bytes == 0u) {
        return kRingStatusInvalidBounds;
    }
    size_t slice_bytes = 0u;
    if (!safe_mul_size(static_cast<size_t>(slot.elem_count), static_cast<size_t>(slot.dtype_bytes), slice_bytes)) {
        return kRingStatusInvalidBounds;
    }
    if (slice_bytes > slot.tx_capacity_bytes || slice_bytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u) return kRingStatusTransportFailed;

    uint32_t wire_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t rounds   = 0u;

    for (size_t off = 0u; off < slice_bytes; off += chunk_cap) {
        const size_t nbytes = std::min(chunk_cap, slice_bytes - off);
        const bool dual     = use_dual_rail(nbytes, slot.flags);
        const bool inl      = use_inline_hint(nbytes, slot.flags);

        RingPeerTransfer xfers[kGpuDirectRingPeers]{};
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
            xfers[k].peer_rank   = ring_peer_rank(cfg_.rank, k);
            xfers[k].tx_ptr      = slot.tx_buf + off;
            xfers[k].tx_bytes    = nbytes;
            xfers[k].rx_ptr      = slot.rx_buf[k] + off;
            xfers[k].rx_bytes    = nbytes;
            xfers[k].wire_bytes  = nbytes;
            xfers[k].seq         = wire_seq;
            xfers[k].dual_rail   = dual;
            xfers[k].inline_hint = inl;
        }
        if (!transport_->exchange_round(xfers, kGpuDirectRingPeers)) {
            return kRingStatusTransportFailed;
        }
        ++wire_seq;
        ++rounds;
    }

    slot.last_wire_rounds = rounds;
    return kRingStatusOk;
}

// ============================================================================
// Pass 15Q: Native 4-Wave Cut-Through Wormhole RoCE Dispatch inside GpuDirectRingProxy
//   - Shares the existing registered Direct-MR slab + ring QPs + monotonic seq!
//   - Low-M (`M <= 8`):  4 waves x 1280 cols, immediate 1-hop staggered cyclic
//     RDMA_WRITE per wave (out-of-order safe, zero head-of-line blocking!).
//   - High-M (`M >= 9`): 4 waves x 4 symmetric 320-col sub-quarters, event-driven
//     per-wave state machine (WAITING_GPU -> R1_POSTED -> canonical 0-ULP NEON sum
//     + RNE BF16 pack -> R2_POSTED; zero 3-to-1 switch incast, zero packet_seq_err!).
// ============================================================================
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

        const bool dual = use_dual_rail(wave_bytes, slot.flags);
        const bool inl  = use_inline_hint(wave_bytes, slot.flags);
        bool posted[kRingWormholeNumWaves]{false, false, false, false};
        uint32_t waves_done = 0u;
        int highest_wave_seen = -1;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        uint32_t spins = 0u;

        while (waves_done < kRingWormholeNumWaves) {
            bool progress = false;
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
                for (int si = 0; si < 3; ++si) {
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
                            /*count_round=*/(w == 0 && si == 0))) {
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
                if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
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
                ring_cpu_pause();
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return kRingStatusTransportFailed;
        if (slot_posting_complete_[slot_idx] && slot_pending_sends_[slot_idx] == 0u &&
            ring_host_load_acquire_u32(&ctrl_->fault) == 0u) {
            ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = 1u;
        wormhole_low_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return kRingStatusOk;
    }

    // Non-Direct-MR fallback: exchange waves in wave order via `exchange_round`.
    const size_t chunk_cap = transport_->max_msg_bytes();
    if (chunk_cap == 0u || wave_bytes > chunk_cap) return kRingStatusTransportFailed;
    const bool dual = use_dual_rail(wave_bytes, slot.flags);
    const bool inl  = use_inline_hint(wave_bytes, slot.flags);
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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

        enum WaveState : uint8_t { WAITING_GPU = 0u, R1_POSTED = 1u, R2_POSTED = 2u };
        WaveState wstate[kRingWormholeNumWaves]{WAITING_GPU, WAITING_GPU, WAITING_GPU, WAITING_GPU};
        uint32_t waves_r2_done = 0u;
        int highest_gpu_wave = -1;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        uint32_t spins = 0u;

        while (waves_r2_done < kRingWormholeNumWaves) {
            bool progress = false;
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

                    const bool ring4 = is_ring4_;
                    const size_t aux_w_off = aux_base_off + static_cast<size_t>(w) * subq_bf16_bytes;
                    for (int si = 0; si < 3; ++si) {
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
                        const size_t remote_off = rx_off + static_cast<size_t>(w) * subq_bf16_bytes;
                        if (!post_direct_peer_split(
                                slot_idx, peer, aux_w_off, remote_off,
                                subq_bf16_bytes, f0_off, f1_off, seq, r2_dual, r2_inl,
                                /*count_round=*/(w == 0 && si == 0))) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                    }

                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }
            }

            if (!progress) {
                if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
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
                ring_cpu_pause();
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
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);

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
// Pass 17D-B: 2-Wave LPT-1K Cut-Through Wormhole RoCE (`2560+2560` & `4096+1024`)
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

        enum WaveState : uint8_t { WAITING_GPU = 0u, R1_POSTED = 1u, R2_POSTED = 2u };
        WaveState wstate[kRingWormhole2WaveNumWaves]{WAITING_GPU, WAITING_GPU};
        uint32_t waves_r2_done = 0u;
        int highest_gpu_wave = -1;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        uint32_t spins = 0u;

        while (waves_r2_done < kRingWormhole2WaveNumWaves) {
            bool progress = false;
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
                    const bool ring4 = is_ring4_;
                    const bool hop   = tail_1hop && w == 1;
                    for (int si = 0; si < 3; ++si) {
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
                                /*count_round=*/(w == 0 && si == 0))) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                    }
                    wstate[w] = hop ? R2_POSTED : R1_POSTED;
                    if (hop) {
                        ++waves_r2_done;
                        wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    }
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

                    const bool ring4 = is_ring4_;
                    const size_t aux_w_off = aux_base_off + r2_wave_off_bytes[w];
                    for (int si = 0; si < 3; ++si) {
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
                        const size_t remote_off = rx_off + r2_wave_off_bytes[w];
                        if (!post_direct_peer_split(
                                slot_idx, peer, aux_w_off, remote_off,
                                w_subq_bf16_bytes[w], f0_off, f1_off, seq, r2_dual[w], r2_inl[w],
                                /*count_round=*/(w == 0 && si == 0))) {
                            slot_posting_complete_[slot_idx] = true;
                            return kRingStatusTransportFailed;
                        }
                    }

                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    wormhole_waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }
            }

            if (!progress) {
                if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return kRingStatusTransportFailed;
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
                ring_cpu_pause();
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
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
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

// ============================================================================
// world_size 3: switchless triangle (see ds41_ring3.hpp)
// ============================================================================
struct GpuDirectRingProxy::Ring3Payload {
    const uint8_t* tx[kRing3Peers]{};       // k order: next, previous
    size_t         tx_bytes[kRing3Peers]{};
    uint8_t*       rx[kRing3Peers]{};       // exchange_round path only
    size_t         rx_bytes[kRing3Peers]{}; // exchange_round path only
    size_t         remote_rx_off = 0u;      // Direct-MR: offset inside the peer's rx_buf
    bool           send[kRing3Peers]{true, true};
    // Rendezvous: a rank that enters `seq` on a slot has finished reading that slot's previous
    // payload, so its token makes the following RDMA write safe however far the ranks drift.
    bool           send_ready[kRing3Peers]{false, false};
    bool           wait_ready = false;
};

// Receive credit: may the peers' copy of this slot be overwritten?
//
// Slots are reused every three ops. A GPU signals op s-1 only after it has read op s-3, both in
// lockstep and with two ops in flight, so a peer's flag for s-1 shows that slot s is free. The
// flag is on its way in any case: this costs no message, and in lockstep it has already arrived
// before the local GPU could signal s. Ops that did not leave such flags (a broadcast, or the
// two-sided path) are followed by an explicit token exchange instead. Which case applies depends
// only on the op sequence, so all ranks choose the same one.
GpuDirectRingProxy::Ring3Credit GpuDirectRingProxy::ring3_credit(uint64_t seq) const noexcept {
    if (seq - ctrl_->initial_seq <= kGpuDirectRingSlots) return Ring3Credit::FREE;
    return ring3_prev_flags_ ? Ring3Credit::PREV_FLAGS : Ring3Credit::TOKENS;
}

bool GpuDirectRingProxy::ring3_wait_prev_flags(uint64_t seq) noexcept {
    // Rail 0 carries a flag for every payload; any rail of s-1 proves that the peer signalled it.
    return ring3_wait_flags(ctrl_->slots[ring_slot_index(seq - 1ull, ctrl_->initial_seq)].peer_rx_flag, seq - 1ull,
                            /*dual=*/false);
}

bool GpuDirectRingProxy::ring3_begin_posting(uint32_t slot_idx, uint64_t seq) noexcept {
    if (!wait_slot_sends_free(slot_idx)) return false;
    slot_posting_complete_[slot_idx] = false;
    slot_pending_seq_[slot_idx]      = seq;
    return true;
}

bool GpuDirectRingProxy::ring3_finish_posting(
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

bool GpuDirectRingProxy::ring3_post_direct(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, const Ring3Payload& p, bool round1
) noexcept {
    const auto stopped = [&]() {
        return stop_requested_.load(std::memory_order_acquire) || ring_host_load_acquire_u32(&ctrl_->fault) != 0u;
    };
    uint32_t todo = 0u;
    for (int k = 0; k < kRing3Peers; ++k) {
        if (p.send[k]) todo |= 1u << k;
        if (!p.send_ready[k]) continue;
        const int peer = ring_peer_rank(cfg_.rank, k, kRing3World);
        const int j    = ring_peer_index(peer, cfg_.rank, kRing3World); // our index on the peer
        size_t flag_off = 0u;
        if (stopped() || !direct_slab_offset(&slot.phase_ready_flag[j].seq, flag_off) ||
            !post_direct_phase_ack(slot_idx, peer, flag_off, seq)) {
            return false;
        }
    }

    bool first = true;
    uint32_t spins = 0u;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (todo != 0u) {
        bool progress = false;
        if (stopped()) return false;
        for (int k = 0; k < kRing3Peers; ++k) {
            if ((todo & (1u << k)) == 0u) continue;
            if (p.wait_ready && !ring_seq_reached(ring_host_load_acquire(&slot.phase_ready_flag[k].seq), seq)) continue;
            const int peer = ring_peer_rank(cfg_.rank, k, kRing3World);
            const int j    = ring_peer_index(peer, cfg_.rank, kRing3World);
            const RingPeerRxFlag* flags = round1 ? slot.peer_rx_flag_r1[j] : slot.peer_rx_flag[j];
            const size_t nbytes = p.tx_bytes[k];
            size_t tx_off = 0u, rx_off = 0u, f0_off = 0u, f1_off = 0u;
            // All ranks allocate identical slabs, so local offsets address the peer's slab.
            if (!direct_slab_offset(p.tx[k], tx_off) || !direct_slab_offset(slot.rx_buf[j], rx_off) ||
                !direct_slab_offset(&flags[0].seq, f0_off) || !direct_slab_offset(&flags[1].seq, f1_off) ||
                !post_direct_peer_split(slot_idx, peer, tx_off, rx_off + p.remote_rx_off, nbytes, f0_off, f1_off, seq,
                                        use_dual_rail(nbytes, slot.flags), use_inline_hint(nbytes, slot.flags), first)) {
                return false;
            }
            todo &= ~(1u << k);
            first = false;
            progress = true;
        }
        if (progress) continue;
        if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return false;
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return false;
        }
        ring_cpu_pause();
    }
    return true;
}

bool GpuDirectRingProxy::ring3_wait_flags(const RingPeerRxFlag (*flags)[2], uint64_t seq, bool dual) noexcept {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (uint32_t spins = 1u;; ++spins) {
        bool ready = true;
        for (int k = 0; k < kRing3Peers && ready; ++k) {
            ready = ring_seq_reached(ring_host_load_acquire(&flags[k][0].seq), seq) &&
                    (!dual || ring_seq_reached(ring_host_load_acquire(&flags[k][1].seq), seq));
        }
        if (stop_requested_.load(std::memory_order_acquire) || ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
            return false;
        }
        if (ready) return true;
        if ((spins & 3u) == 0u && !reap_direct_send_cqes()) return false;
        if ((spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_or_release_u32(&ctrl_->fault, kRingStatusTimeout);
            return false;
        }
        ring_cpu_pause();
    }
}

// Two-sided fallback. `max_bytes` must be the same on every rank so wire_seq stays aligned
// even when the two peers exchange different lengths.
bool GpuDirectRingProxy::ring3_exchange(
    const GpuDirectRingSlot& slot, const Ring3Payload& p, size_t max_bytes, uint32_t& wire_seq
) {
    const size_t cap = transport_->max_msg_bytes();
    if (cap == 0u) return false;
    for (size_t off = 0u; off < max_bytes; off += cap, ++wire_seq) {
        const auto part = [&](size_t total) { return total > off ? std::min(cap, total - off) : size_t{0}; };
        RingPeerTransfer xfers[kRing3Peers]{};
        size_t count = 0u;
        for (int k = 0; k < kRing3Peers; ++k) {
            const size_t tx = part(p.tx_bytes[k]);
            const size_t rx = part(p.rx_bytes[k]);
            const size_t wire = std::max(tx, rx);
            if (wire == 0u) continue;
            RingPeerTransfer& x = xfers[count++];
            x.peer_rank   = ring_peer_rank(cfg_.rank, k, kRing3World);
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

uint32_t GpuDirectRingProxy::dispatch_slot_ring3(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const bool bcast = slot.op == GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
    const uint32_t status = run_ring3_op(slot, slot_idx, seq, direct_peer_flag_out);
    ring3_prev_flags_ = status == kRingStatusOk && direct_peer_flag_out && !bcast;
    return status;
}

uint32_t GpuDirectRingProxy::run_ring3_op(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    uint32_t want_dtype = 0u; // 0 = any non-zero size
    size_t   tx_parts   = 1u; // payloads staged back to back in tx_buf
    bool     bulk       = false;
    switch (slot.op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
            want_dtype = sizeof(float);
            break;
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
            want_dtype = sizeof(uint16_t);
            break;
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
            want_dtype = sizeof(float);
            tx_parts = kRing3Peers;
            bulk = true;
            break;
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
            want_dtype = 1u;
            bulk = true;
            break;
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
            want_dtype = 1u;
            break;
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
            tx_parts = kRing3World;
            bulk = true;
            break;
        case GpuDirectRingOp::ALLGATHER_FP8_1HOP:
            break;
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return run_ring3_rsag(slot, slot_idx, seq, direct_peer_flag_out);
        default:
            return kRingStatusInvalidOp;
    }
    const bool dtype_ok = want_dtype == 0u ? slot.dtype_bytes != 0u
                                           : (slot.dtype_bytes == 0u || slot.dtype_bytes == want_dtype);
    const size_t elem_bytes = want_dtype == 0u ? slot.dtype_bytes : want_dtype;
    size_t nbytes = 0u, total_tx = 0u;
    if (!dtype_ok || slot.elem_count == 0ull ||
        !safe_mul_size(static_cast<size_t>(slot.elem_count), elem_bytes, nbytes) ||
        !safe_mul_size(nbytes, tx_parts, total_tx) ||
        total_tx > slot.tx_capacity_bytes || nbytes > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    const bool bcast = slot.op == GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
    const Ring3Credit credit = ring3_credit(seq);
    const bool gated = (bulk && nbytes > cfg_.pairwise_min_bytes) || (!bcast && credit == Ring3Credit::TOKENS);
    Ring3Payload p{};
    p.wait_ready = gated || bcast;
    for (int k = 0; k < kRing3Peers; ++k) {
        const int peer = ring_peer_rank(cfg_.rank, k, kRing3World);
        const size_t part = slot.op == GpuDirectRingOp::PREFILL_RS_F32_TO_BF16 ? static_cast<size_t>(k)
                          : slot.op == GpuDirectRingOp::ALLTOALL_FP8_1HOP      ? static_cast<size_t>(peer)
                                                                               : 0u;
        p.send[k]       = !bcast || cfg_.rank == 0;
        p.send_ready[k] = gated || (bcast && peer == 0);
        p.tx[k]         = slot.tx_buf + part * nbytes;
        p.tx_bytes[k]   = p.send[k] ? nbytes : 0u;
        p.rx[k]         = slot.rx_buf[k];
        p.rx_bytes[k]   = (!bcast || peer == 0) ? nbytes : 0u;
    }

    if (direct_mr_active_ && ring3_uses_direct_peer_flags(ctrl_, &slot)) {
        if (!p.wait_ready && credit == Ring3Credit::PREV_FLAGS && !ring3_wait_prev_flags(seq)) {
            return kRingStatusTransportFailed;
        }
        if (!ring3_begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
        const bool posted = ring3_post_direct(slot, slot_idx, seq, p, /*round1=*/false);
        if (!ring3_finish_posting(slot, slot_idx, seq, posted)) return kRingStatusTransportFailed;
        slot.last_wire_rounds = 1u;
        direct_peer_flag_out  = true;
        return kRingStatusOk;
    }

    const uint32_t first_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t wire_seq = first_seq;
    if (!ring3_exchange(slot, p, nbytes, wire_seq)) return kRingStatusTransportFailed;
    slot.last_wire_rounds = wire_seq - first_seq;
    return kRingStatusOk;
}

uint32_t GpuDirectRingProxy::run_ring3_rsag(
    GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
) {
    const size_t n = static_cast<size_t>(slot.elem_count);
    size_t total_bytes = 0u;
    if (n == 0u || (slot.dtype_bytes != 0u && slot.dtype_bytes != sizeof(float)) ||
        !safe_mul_size(n, sizeof(float), total_bytes) || total_bytes > slot.tx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }
    const RingThirdPartition part = ring_make_third_partition(n);
    const size_t own_len = part.len[cfg_.rank];
    const size_t max_len = part.len[2];
    if (!slot.aux_buf || max_len * sizeof(uint16_t) > slot.aux_capacity_bytes ||
        max_len * sizeof(uint16_t) > slot.rx_capacity_bytes) {
        return kRingStatusInvalidBounds;
    }

    const bool   direct   = direct_mr_active_ && ring3_uses_direct_peer_flags(ctrl_, &slot);
    const size_t r1_off   = ring3_round1_rx_off(&slot);
    const auto*  tx_f32   = reinterpret_cast<const float*>(slot.tx_buf);
    const uint32_t first_seq = static_cast<uint32_t>(seq * 64ull);
    uint32_t wire_seq = first_seq;

    // Round 1: FP32 reduce-scatter. Each peer gets the third it owns.
    Ring3Payload r1{};
    const float* src[kRing3World]{};
    src[cfg_.rank] = tx_f32 + part.off[cfg_.rank];
    r1.remote_rx_off = r1_off;
    for (int k = 0; k < kRing3Peers; ++k) {
        const int peer = ring_peer_rank(cfg_.rank, k, kRing3World);
        if (!direct) {
            if (rs_rx_scratch_[k].size() < own_len) rs_rx_scratch_[k].resize(own_len);
            r1.rx[k] = reinterpret_cast<uint8_t*>(rs_rx_scratch_[k].data());
        } else {
            r1.rx[k] = slot.rx_buf[k] + r1_off;
        }
        r1.tx[k]       = reinterpret_cast<const uint8_t*>(tx_f32 + part.off[peer]);
        r1.tx_bytes[k] = part.len[peer] * sizeof(float);
        r1.rx_bytes[k] = own_len * sizeof(float);
        src[peer]      = reinterpret_cast<const float*>(r1.rx[k]);
    }
    if (direct) {
        // Round 2 needs no credit of its own: a peer that sent round 1 has entered this op.
        const Ring3Credit credit = ring3_credit(seq);
        r1.wait_ready = r1.send_ready[0] = r1.send_ready[1] = credit == Ring3Credit::TOKENS;
        if (credit == Ring3Credit::PREV_FLAGS && !ring3_wait_prev_flags(seq)) return kRingStatusTransportFailed;
        if (!ring3_begin_posting(slot_idx, seq)) return kRingStatusTransportFailed;
        if (!ring3_post_direct(slot, slot_idx, seq, r1, /*round1=*/true) ||
            !ring3_wait_flags(slot.peer_rx_flag_r1, seq, use_dual_rail(own_len * sizeof(float), slot.flags))) {
            (void)ring3_finish_posting(slot, slot_idx, seq, false);
            return kRingStatusTransportFailed;
        }
    } else if (!ring3_exchange(slot, r1, max_len * sizeof(float), wire_seq)) {
        return kRingStatusTransportFailed;
    }

    ring3_add3_f32_to_bf16(src[0], src[1], src[2], reinterpret_cast<uint16_t*>(slot.aux_buf), own_len);
    ring_host_to_gpu_dma_fence();
    ring_host_store_release(&slot.local_aux_ready_seq, seq);

    // Round 2: BF16 all-gather of the reduced thirds.
    Ring3Payload r2{};
    for (int k = 0; k < kRing3Peers; ++k) {
        const int peer = ring_peer_rank(cfg_.rank, k, kRing3World);
        r2.tx[k]       = slot.aux_buf;
        r2.tx_bytes[k] = own_len * sizeof(uint16_t);
        r2.rx[k]       = slot.rx_buf[k];
        r2.rx_bytes[k] = part.len[peer] * sizeof(uint16_t);
    }
    if (direct) {
        const bool posted = ring3_post_direct(slot, slot_idx, seq, r2, /*round1=*/false);
        if (!ring3_finish_posting(slot, slot_idx, seq, posted)) return kRingStatusTransportFailed;
        slot.last_wire_rounds = 2u;
        direct_peer_flag_out  = true;
        return kRingStatusOk;
    }
    if (!ring3_exchange(slot, r2, max_len * sizeof(uint16_t), wire_seq)) return kRingStatusTransportFailed;
    slot.last_wire_rounds = wire_seq - first_seq;
    return kRingStatusOk;
}

} // namespace ds41::comm
