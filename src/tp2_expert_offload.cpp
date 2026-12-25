#include "ds41_tp2_nvme_uring.hpp"

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#include <csignal>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

#if defined(DS41_ENABLE_CUDA_VMM)
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#endif

namespace ds41::tp2 {

// ============================================================================
// Thread Pinning & Portable Exact pread
// ============================================================================

bool pin_io_thread(int cpu_id, int sched_fifo_prio) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
        return false;
    }
    if (sched_fifo_prio > 0) {
        struct sched_param sp{};
        sp.sched_priority = sched_fifo_prio;
        (void)::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
    }
    return true;
#else
    (void)cpu_id;
    (void)sched_fifo_prio;
    return false;
#endif
}

namespace {

bool pread_all_exact(int fd, void* dst, size_t len, uint64_t off) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

bool SimUringBackend::pread_exact(int fd, void* dst, uint32_t len, uint64_t off) noexcept {
    return pread_all_exact(fd, dst, len, off);
}

// ============================================================================
// Tp2HostNumaSlab (CUDA Driver VMM HOST_NUMA on GB10; 64 KiB posix_memalign host)
// ============================================================================

#if defined(DS41_ENABLE_CUDA_VMM)
namespace {

struct CudaVmmDriverApi {
    using FnCtxGetDevice = CUresult (*)(CUdevice*);
    using FnDevGetAttr   = CUresult (*)(int*, CUdevice_attribute, CUdevice);
    using FnGetGran      = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnAddrReserve  = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnAddrFree     = CUresult (*)(CUdeviceptr, size_t);
    using FnCreate       = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnMap          = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnSetAccess    = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using FnUnmap        = CUresult (*)(CUdeviceptr, size_t);
    using FnRelease      = CUresult (*)(CUmemGenericAllocationHandle);

    void*          lib       = nullptr;
    FnCtxGetDevice ctx_dev   = nullptr;
    FnDevGetAttr   dev_attr  = nullptr;
    FnGetGran      get_gran  = nullptr;
    FnAddrReserve  addr_res  = nullptr;
    FnAddrFree     addr_free = nullptr;
    FnCreate       create    = nullptr;
    FnMap          map       = nullptr;
    FnSetAccess    set_acc   = nullptr;
    FnUnmap        unmap     = nullptr;
    FnRelease      release   = nullptr;
    bool           ready     = false;

    static const CudaVmmDriverApi& get() noexcept {
        static CudaVmmDriverApi api = []() {
            CudaVmmDriverApi a{};
            a.lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!a.lib) return a;
            a.ctx_dev   = reinterpret_cast<FnCtxGetDevice>(::dlsym(a.lib, "cuCtxGetDevice"));
            a.dev_attr  = reinterpret_cast<FnDevGetAttr>(::dlsym(a.lib, "cuDeviceGetAttribute"));
            a.get_gran  = reinterpret_cast<FnGetGran>(::dlsym(a.lib, "cuMemGetAllocationGranularity"));
            a.addr_res  = reinterpret_cast<FnAddrReserve>(::dlsym(a.lib, "cuMemAddressReserve"));
            a.addr_free = reinterpret_cast<FnAddrFree>(::dlsym(a.lib, "cuMemAddressFree"));
            a.create    = reinterpret_cast<FnCreate>(::dlsym(a.lib, "cuMemCreate"));
            a.map       = reinterpret_cast<FnMap>(::dlsym(a.lib, "cuMemMap"));
            a.set_acc   = reinterpret_cast<FnSetAccess>(::dlsym(a.lib, "cuMemSetAccess"));
            a.unmap     = reinterpret_cast<FnUnmap>(::dlsym(a.lib, "cuMemUnmap"));
            a.release   = reinterpret_cast<FnRelease>(::dlsym(a.lib, "cuMemRelease"));
            a.ready = a.ctx_dev && a.dev_attr && a.get_gran && a.addr_res && a.addr_free &&
                      a.create && a.map && a.set_acc && a.unmap && a.release;
            return a;
        }();
        return api;
    }
};

} // namespace
#endif

Tp2HostNumaSlab::Tp2HostNumaSlab(Tp2HostNumaSlab&& other) noexcept
    : ptr_(other.ptr_),
      req_bytes_(other.req_bytes_),
      alloc_bytes_(other.alloc_bytes_),
      vmm_handle_(other.vmm_handle_),
      is_cuda_vmm_(other.is_cuda_vmm_),
      quarantined_(other.quarantined_) {
    other.ptr_         = nullptr;
    other.req_bytes_   = 0u;
    other.alloc_bytes_ = 0u;
    other.vmm_handle_  = 0ULL;
    other.is_cuda_vmm_ = false;
    other.quarantined_ = false;
}

Tp2HostNumaSlab& Tp2HostNumaSlab::operator=(Tp2HostNumaSlab&& other) noexcept {
    if (this != &other) {
        free();
        ptr_               = other.ptr_;
        req_bytes_         = other.req_bytes_;
        alloc_bytes_       = other.alloc_bytes_;
        vmm_handle_        = other.vmm_handle_;
        is_cuda_vmm_       = other.is_cuda_vmm_;
        quarantined_       = other.quarantined_;
        other.ptr_         = nullptr;
        other.req_bytes_   = 0u;
        other.alloc_bytes_ = 0u;
        other.vmm_handle_  = 0ULL;
        other.is_cuda_vmm_ = false;
        other.quarantined_ = false;
    }
    return *this;
}

bool Tp2HostNumaSlab::alloc(size_t req_bytes, bool zero_init, bool for_uring_register) noexcept {
    free();
    if (req_bytes == 0u) return false;

#if defined(DS41_ENABLE_CUDA_VMM)
    // Fail-closed CUDA VMM HOST_NUMA allocation via explicit dlopen("libcuda.so.1"):
    // NEVER silently fall back to non-GPU-mapped posix_memalign when CUDA VMM is enabled!
    const auto& api = CudaVmmDriverApi::get();
    if (!api.ready) return false;

    // Ensure the CUDA runtime primary context is initialized and bound on the calling thread.
    if (cudaFree(nullptr) != cudaSuccess) return false;

    CUdevice dev = 0;
    if (api.ctx_dev(&dev) != CUDA_SUCCESS) return false;

    int vmm_supported = 0;
    if (api.dev_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
        vmm_supported == 0) {
        return false;
    }

    int numa_id = -1;
    if (api.dev_attr(&numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev) != CUDA_SUCCESS || numa_id < 0) {
        numa_id = 0;
    }

    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id   = numa_id;

    size_t gran = 0u;
    if (api.get_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0u) {
        return false;
    }
    if (req_bytes > std::numeric_limits<size_t>::max() - (gran - 1u)) return false;
    const size_t aligned = (req_bytes + gran - 1u) & ~(gran - 1u);
    if (for_uring_register && static_cast<uint64_t>(aligned) > kMaxRegisteredBufBytes) {
        return false;
    }

    CUdeviceptr dptr = 0;
    CUmemGenericAllocationHandle handle = 0;
    if (api.addr_res(&dptr, aligned, gran, 0, 0ULL) != CUDA_SUCCESS || dptr == 0) {
        return false;
    }
    if (api.create(&handle, aligned, &prop, 0ULL) != CUDA_SUCCESS) {
        (void)api.addr_free(dptr, aligned);
        return false;
    }
    if (api.map(dptr, aligned, 0u, handle, 0ULL) != CUDA_SUCCESS) {
        (void)api.release(handle);
        (void)api.addr_free(dptr, aligned);
        return false;
    }

    CUmemAccessDesc access[2]{};
    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[0].location.id   = static_cast<int>(dev);
    access[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    access[1].location.id   = numa_id;
    access[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (api.set_acc(dptr, aligned, access, 2u) != CUDA_SUCCESS) {
        (void)api.unmap(dptr, aligned);
        (void)api.release(handle);
        (void)api.addr_free(dptr, aligned);
        return false;
    }

    ptr_         = reinterpret_cast<void*>(dptr);
    req_bytes_   = req_bytes;
    alloc_bytes_ = aligned;
    vmm_handle_  = static_cast<uint64_t>(handle);
    is_cuda_vmm_ = true;
    quarantined_ = false;
    if (zero_init) std::memset(ptr_, 0, aligned);
    return true;
#else
    constexpr size_t kAlign = kTmaAlignBytes; // 64 KiB O_DIRECT & TMA alignment
    if (req_bytes > std::numeric_limits<size_t>::max() - (kAlign - 1u)) return false;
    const size_t aligned = (req_bytes + kAlign - 1u) & ~(kAlign - 1u);
    if (for_uring_register && static_cast<uint64_t>(aligned) > kMaxRegisteredBufBytes) {
        return false;
    }
    void* p = nullptr;
    if (::posix_memalign(&p, kAlign, aligned) != 0 || !p) return false;
    if (zero_init) std::memset(p, 0, aligned);
    ptr_         = p;
    req_bytes_   = req_bytes;
    alloc_bytes_ = aligned;
    vmm_handle_  = 0ULL;
    is_cuda_vmm_ = false;
    quarantined_ = false;
    return true;
#endif
}

void Tp2HostNumaSlab::free() noexcept {
    if (!ptr_) {
        quarantined_ = false;
        return;
    }
    if (quarantined_) {
        // Intentionally leak quarantined backing allocation so in-flight kernel DMA cannot UAF.
        ptr_         = nullptr;
        req_bytes_   = 0u;
        alloc_bytes_ = 0u;
        vmm_handle_  = 0ULL;
        is_cuda_vmm_ = false;
        quarantined_ = false;
        return;
    }
#if defined(DS41_ENABLE_CUDA_VMM)
    if (is_cuda_vmm_) {
        const auto& api = CudaVmmDriverApi::get();
        if (api.ready) {
            const CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr_);
            (void)api.unmap(dptr, alloc_bytes_);
            if (vmm_handle_ != 0ULL) {
                (void)api.release(static_cast<CUmemGenericAllocationHandle>(vmm_handle_));
            }
            (void)api.addr_free(dptr, alloc_bytes_);
        }
        ptr_         = nullptr;
        req_bytes_   = 0u;
        alloc_bytes_ = 0u;
        vmm_handle_  = 0ULL;
        is_cuda_vmm_ = false;
        quarantined_ = false;
        return;
    }
#endif
    std::free(ptr_);
    ptr_         = nullptr;
    req_bytes_   = 0u;
    alloc_bytes_ = 0u;
    vmm_handle_  = 0ULL;
    is_cuda_vmm_ = false;
    quarantined_ = false;
}

// ============================================================================
// Raw Linux Kernel io_uring Backend (flags=0, io_poll=0, EXT_ARG 15s Timeout)
// ============================================================================

#if defined(__linux__)
namespace {

struct KernelTimespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};

inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_register(int fd, uint32_t opcode, const void* arg, uint32_t nr_args) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

inline int sys_io_uring_enter_basic(
    int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags
) noexcept {
    return static_cast<int>(::syscall(
        __NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, _NSIG / 8));
}

inline int sys_io_uring_enter_timeout(
    int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags, int64_t timeout_ns
) noexcept {
#if defined(IORING_ENTER_EXT_ARG)
    if (timeout_ns <= 0) {
        errno = EINVAL;
        return -1;
    }
    KernelTimespec ts{};
    ts.tv_sec  = timeout_ns / 1000000000LL;
    ts.tv_nsec = timeout_ns % 1000000000LL;
    struct io_uring_getevents_arg arg{};
    arg.sigmask    = 0u;
    arg.sigmask_sz = _NSIG / 8;
    arg.ts         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ts));
    return static_cast<int>(::syscall(
        __NR_io_uring_enter, fd, to_submit, min_complete,
        flags | IORING_ENTER_EXT_ARG, &arg, sizeof(arg)));
#else
    (void)fd; (void)to_submit; (void)min_complete; (void)flags; (void)timeout_ns;
    errno = ENOSYS;
    return -1;
#endif
}

class LinuxUringBackend final : public INvmeUringBackend {
public:
    LinuxUringBackend() = default;
    ~LinuxUringBackend() override { close_ring(); }

    bool init(
        const UringBackendConfig& cfg,
        const std::vector<RegisteredBufDesc>& bufs,
        int data_fd
    ) override {
        close_ring();
        if (cfg.ring_entries == 0u || data_fd < 0) return false;
        if (!validate_registered_buffers(bufs)) return false;

        // Strictly flags=0 (io_poll=0, 100% cross-thread safe across decode proxy & prefill).
        struct io_uring_params p{};
        ring_fd_ = sys_io_uring_setup(cfg.ring_entries, &p);
        if (ring_fd_ < 0) {
            ring_fd_ = -1;
            return false;
        }
#if defined(IORING_FEAT_EXT_ARG)
        if ((p.features & IORING_FEAT_EXT_ARG) == 0u) {
            // Fail closed: kernel lacks bounded EXT_ARG GETEVENTS timeout support.
            close_ring();
            return false;
        }
#endif
        inflight_sqes_       = 0u;
        buffers_quarantined_ = false;

        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz_ = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }

        sq_ptr_ = ::mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            sq_ptr_ = nullptr;
            close_ring();
            return false;
        }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cq_ptr_ = nullptr;
                close_ring();
                return false;
            }
        }

        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            close_ring();
            return false;
        }

        auto* sb  = static_cast<uint8_t*>(sq_ptr_);
        auto* cb  = static_cast<uint8_t*>(cq_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask_  = *reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask_  = *reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        std::vector<struct iovec> iovs(bufs.size());
        for (size_t i = 0u; i < bufs.size(); ++i) {
            iovs[i].iov_base = bufs[i].base;
            iovs[i].iov_len  = bufs[i].bytes;
        }
        if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS,
                                  iovs.data(), static_cast<uint32_t>(iovs.size())) != 0) {
            close_ring();
            return false;
        }
        registered_bufs_ = true;

        int fds[1] = {data_fd};
        if (sys_io_uring_register(ring_fd_, IORING_REGISTER_FILES, fds, 1u) == 0) {
            registered_files_ = true;
            registered_fd_    = data_fd;
        }

        cfg_        = cfg;
        data_fd_    = data_fd;
        sq_entries_ = p.sq_entries;
        return true;
    }

    void close_ring() noexcept override {
        if (is_open() && inflight_sqes_ > 0u) {
            cancel_all_inflight();
        }
        if (ring_fd_ >= 0 && registered_files_) {
            if (sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0u) != 0 && errno == EBUSY) {
                reap_bounded_drain(200000000ULL);
                (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0u);
            }
            registered_files_ = false;
            registered_fd_    = -1;
        }
        if (ring_fd_ >= 0 && registered_bufs_) {
            bool unreg_ok = false;
            const uint64_t deadline = steady_now_ns() + 500000000ULL; // 500 ms bounded retry
            while (true) {
                if (sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u) == 0) {
                    unreg_ok = true;
                    break;
                }
                if (errno != EBUSY || steady_now_ns() >= deadline) {
                    break;
                }
                reap_bounded_drain(50000000ULL); // Drain any straggler CQEs for up to 50 ms
            }
            if (!unreg_ok) {
                // Kernel DMA may still pin registered pages -> caller MUST quarantine backing slabs!
                buffers_quarantined_ = true;
            }
            registered_bufs_ = false;
        }
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) {
            ::munmap(cq_ptr_, cq_sz_);
        }
        if (sq_ptr_) {
            ::munmap(sq_ptr_, sq_sz_);
        }
        sq_ptr_   = nullptr;
        cq_ptr_   = nullptr;
        sq_head_  = nullptr;
        sq_tail_  = nullptr;
        sq_array_ = nullptr;
        cq_head_  = nullptr;
        cq_tail_  = nullptr;
        cqes_     = nullptr;
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        data_fd_       = -1;
        sq_entries_    = 0u;
        inflight_sqes_ = 0u;
    }

    bool buffers_quarantined() const noexcept override { return buffers_quarantined_; }

    bool is_open() const noexcept override {
        return ring_fd_ >= 0 && sqes_ != nullptr && sq_ptr_ != nullptr && cq_ptr_ != nullptr;
    }

    bool has_registered_files() const noexcept override { return registered_files_; }
    uint32_t ring_entries() const noexcept override { return sq_entries_; }

    bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& out_fault) override {
        out_fault = NvmeFaultCode::None;
        if (!is_open()) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (count == 0u) return true;
        if (!sqes || count > sq_entries_) {
            out_fault = NvmeFaultCode::BufRange;
            return false;
        }

        const bool use_fixed = registered_files_ && (data_fd_ == registered_fd_);
        uint32_t tail = *sq_tail_;
        const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if ((tail - head) + count > sq_entries_) {
            out_fault = NvmeFaultCode::BufRange;
            return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (sqes[i].len > kMaxSqeBytes) {
                out_fault = NvmeFaultCode::BadAlign;
                return false;
            }
            const uint32_t idx = tail & sq_mask_;
            struct io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ_FIXED;
            sqe.flags     = use_fixed ? IOSQE_FIXED_FILE : 0u;
            sqe.fd        = use_fixed ? 0 : data_fd_;
            sqe.off       = sqes[i].file_offset;
            sqe.addr      = reinterpret_cast<uint64_t>(sqes[i].dst);
            sqe.len       = sqes[i].len;
            sqe.buf_index = sqes[i].buf_index;
            sqe.user_data = sqes[i].user_data;
            sq_array_[idx] = idx;
            ++tail;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

        // 30 s bounded flushSq() backoff on EAGAIN/EBUSY (Credits: MiaAI-Lab 0048/0113, TensorFold).
        uint32_t submitted = 0u;
        const bool ok = flush_sq_bounded(
            count, kFlushSqTimeoutMs,
            [&](uint32_t rem, int& err_out) noexcept -> int {
                const int rc = sys_io_uring_enter_basic(ring_fd_, rem, 0u, 0u);
                if (rc < 0) err_out = errno;
                return rc;
            },
            submitted, out_fault);
        inflight_sqes_ += submitted;
        // Take the rest back, or the next submission would hand these reads to the kernel after their slots have moved on.
        if (!ok) __atomic_store_n(sq_tail_, __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
        return ok;
    }

    bool wait_cqes(
        uint32_t want_count,
        bool use_decode_spin,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        return wait_cqes_until(0u, want_count, use_decode_spin, out_cqes, out_fault);
    }

    // until_ns = 0: a full timeout, counted from the end of the spin.
    bool wait_cqes_until(
        uint64_t until_ns,
        uint32_t want_count,
        bool use_decode_spin,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        if (!is_open()) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (want_count == 0u) return true;
        out_cqes.reserve(want_count);

        // 512-entry reapReady split (Credits: MiaAI-Lab 0048, Ash Hart / TensorFold `espa_expert_stream`):
        // advances cq_head_ in <= 512-entry slices so kernel CQ head never stalls during deep bursts.
        auto reap_ready = [&]() {
            while (out_cqes.size() < want_count) {
                uint32_t head = *cq_head_;
                const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                if (head == ctail) break;
                uint32_t reaped = 0u;
                while (head != ctail && out_cqes.size() < want_count && reaped < kReapReadyMaxBatch) {
                    const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                    out_cqes.push_back({cqe.user_data, cqe.res});
                    ++head;
                    ++reaped;
                }
                if (reaped > 0u) {
                    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                    inflight_sqes_ = (inflight_sqes_ > reaped) ? (inflight_sqes_ - reaped) : 0u;
                }
                if (reaped < kReapReadyMaxBatch) break;
            }
        };

        // 1. Bounded userspace CQ spin (zero syscall overhead on fast NVMe hits)
        if (cfg_.spin_cq) {
            const uint64_t spin_budget = use_decode_spin ? cfg_.decode_spin_ns : cfg_.async_spin_ns;
            const uint64_t t0 = steady_now_ns();
            uint32_t iters = 0u;
            while (out_cqes.size() < want_count) {
                reap_ready();
                if (out_cqes.size() >= want_count) return true;
                if ((++iters & 63u) == 0u && (steady_now_ns() - t0) >= spin_budget) break;
                cpu_relax();
            }
        }

        // 2. Blocking IORING_ENTER_GETEVENTS strictly with bounded EXT_ARG timeout.
        // NEVER fall back to timeout-less GETEVENTS on EINVAL — fail closed instead!
        const uint64_t eff_timeout_ms = (cfg_.enter_timeout_ms > 0u)
                                            ? static_cast<uint64_t>(cfg_.enter_timeout_ms)
                                            : static_cast<uint64_t>(kDefaultEnterTimeoutMs);
        const uint64_t deadline_ns = until_ns != 0u ? until_ns : steady_now_ns() + eff_timeout_ms * 1000000ULL;
        while (out_cqes.size() < want_count) {
            reap_ready();
            if (out_cqes.size() >= want_count) return true;

            const uint64_t now = steady_now_ns();
            if (now >= deadline_ns) {
                out_fault = NvmeFaultCode::Timeout;
                return false;
            }
            const int64_t rem_ns = static_cast<int64_t>(std::max<uint64_t>(1000000ULL, deadline_ns - now));
            const uint32_t rem = want_count - static_cast<uint32_t>(out_cqes.size());
            const int rc = sys_io_uring_enter_timeout(ring_fd_, 0u, rem, IORING_ENTER_GETEVENTS, rem_ns);
            if (rc < 0) {
                if (errno == EINTR) continue;
                if (errno == ETIME || errno == ETIMEDOUT) {
                    reap_ready();
                    if (out_cqes.size() >= want_count) return true;
                    out_fault = NvmeFaultCode::Timeout;
                    return false;
                }
                // Fail closed on EINVAL / ENOSYS / EIO (no unbounded blocking fallback!)
                out_fault = NvmeFaultCode::IoError;
                return false;
            }
            reap_ready();
        }
        return true;
    }

    bool poll_cqes(
        uint32_t max_count,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        if (!is_open()) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (max_count == 0u) return true;
        uint32_t total_reaped = 0u;
        while (total_reaped < max_count) {
            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == ctail) break;
            uint32_t reaped = 0u;
            while (head != ctail && total_reaped < max_count && reaped < kReapReadyMaxBatch) {
                const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                out_cqes.push_back({cqe.user_data, cqe.res});
                ++head;
                ++reaped;
                ++total_reaped;
            }
            if (reaped > 0u) {
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                inflight_sqes_ = (inflight_sqes_ > reaped) ? (inflight_sqes_ - reaped) : 0u;
            }
            if (reaped < kReapReadyMaxBatch) break;
        }
        return true;
    }

    void cancel_all_inflight() noexcept override {
        if (!is_open()) return;
#if defined(IORING_ASYNC_CANCEL_ANY) && defined(IORING_ASYNC_CANCEL_ALL)
        uint32_t tail = *sq_tail_;
        const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if ((tail - head) < sq_entries_) {
            const uint32_t idx = tail & sq_mask_;
            struct io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode       = IORING_OP_ASYNC_CANCEL;
            sqe.cancel_flags = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
            sqe.user_data    = kPadTag;
            sq_array_[idx]   = idx;
            __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
            const int rc = sys_io_uring_enter_basic(ring_fd_, 1u, 0u, 0u);
            if (rc > 0) {
                inflight_sqes_ += static_cast<uint32_t>(rc);
            }
        }
#endif
        // Reap cancelled CQEs with bounded 2 s deadline before returning so kernel DMA settles!
        reap_bounded_drain(2000000000ULL);
    }

private:
    void reap_bounded_drain(uint64_t budget_ns) noexcept {
        if (!is_open()) return;
        const uint64_t deadline = steady_now_ns() + budget_ns;
        while (true) {
            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            uint32_t reaped = 0u;
            while (head != ctail) {
                ++head;
                ++reaped;
            }
            if (reaped > 0u) {
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                inflight_sqes_ = (inflight_sqes_ > reaped) ? (inflight_sqes_ - reaped) : 0u;
            }
            if (inflight_sqes_ == 0u) break;
            const uint64_t now = steady_now_ns();
            if (now >= deadline) break;
            const int64_t rem_ns = static_cast<int64_t>(std::min<uint64_t>(deadline - now, 50000000ULL));
            const int rc = sys_io_uring_enter_timeout(ring_fd_, 0u, 1u, IORING_ENTER_GETEVENTS, rem_ns);
            if (rc < 0 && errno != EINTR && errno != ETIME && errno != ETIMEDOUT) {
                break;
            }
        }
    }

    UringBackendConfig   cfg_{};
    int                  ring_fd_             = -1;
    int                  data_fd_             = -1;
    int                  registered_fd_       = -1;
    bool                 registered_bufs_     = false;
    bool                 registered_files_    = false;
    bool                 buffers_quarantined_ = false;
    uint32_t             sq_entries_          = 0u;
    uint32_t             inflight_sqes_       = 0u;
    void*                sq_ptr_           = nullptr;
    void*                cq_ptr_           = nullptr;
    size_t               sq_sz_            = 0u;
    size_t               cq_sz_            = 0u;
    struct io_uring_sqe* sqes_             = nullptr;
    size_t               sqes_sz_          = 0u;
    uint32_t*            sq_head_          = nullptr;
    uint32_t*            sq_tail_          = nullptr;
    uint32_t             sq_mask_          = 0u;
    uint32_t*            sq_array_         = nullptr;
    uint32_t*            cq_head_          = nullptr;
    uint32_t*            cq_tail_          = nullptr;
    uint32_t             cq_mask_          = 0u;
    struct io_uring_cqe* cqes_             = nullptr;
};

} // namespace
#endif // __linux__

std::unique_ptr<INvmeUringBackend> create_linux_uring_backend() {
#if defined(__linux__)
    return std::make_unique<LinuxUringBackend>();
#else
    return nullptr;
#endif
}

// ============================================================================
// Tp2NvmeUringEngine APST Keepalive Thread (7 ms rotating O_DIRECT tick)
// ============================================================================

void Tp2NvmeUringEngine::start_keepalive_locked() {
    if (keepalive_thread_.joinable()) return;
    if (!keepalive_buf_.alloc(kPageBytes, true)) return;
    keepalive_stop_.store(false, std::memory_order_release);
    keepalive_thread_ = std::thread([this]() { keepalive_loop(); });
}

void Tp2NvmeUringEngine::stop_keepalive() noexcept {
    {
        std::lock_guard<std::mutex> lk(keepalive_mu_);
        keepalive_stop_.store(true, std::memory_order_release);
    }
    keepalive_cv_.notify_all();
    if (keepalive_thread_.joinable()) {
        keepalive_thread_.join();
    }
    keepalive_buf_.free();
}

void Tp2NvmeUringEngine::keepalive_loop() {
    const uint64_t interval_ns = static_cast<uint64_t>(cfg_.apst_keepalive_ms) * 1000000ULL;
    const bool active_only     = cfg_.apst_active_inference_only;
    uint64_t rotate_page = 0ULL;

    while (!keepalive_stop_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> lk(keepalive_mu_);
            if (active_only && inference_active_refs_ == 0u) {
                // Active-inference-only APST keepalive (MiaAI-Lab 0057): sleep cleanly on condvar
                // when engine is idle -> zero unnecessary SSD wear/heat!
                keepalive_cv_.wait(lk, [this]() {
                    return keepalive_stop_.load(std::memory_order_acquire) || inference_active_refs_ > 0u;
                });
                if (keepalive_stop_.load(std::memory_order_acquire)) break;
                // Fall through immediately to check elapsed time since last real I/O!
            } else {
                keepalive_cv_.wait_for(lk, std::chrono::milliseconds(1), [this]() {
                    return keepalive_stop_.load(std::memory_order_acquire);
                });
                if (keepalive_stop_.load(std::memory_order_acquire)) break;
            }
        }

        const uint64_t now  = steady_now_ns();
        const uint64_t last = last_io_ns_.load(std::memory_order_acquire);
        if (now >= last && (now - last) >= interval_ns) {
            int kfd = -1;
            void* kbuf = nullptr;
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                kfd  = keepalive_fd_;
                kbuf = keepalive_buf_.data();
            }
            if (kfd >= 0 && kbuf != nullptr) {
                const uint64_t off = (rotate_page & 15ULL) * kPageBytes;
                ++rotate_page;
                ssize_t n = ::pread(kfd, kbuf, kPageBytes, static_cast<off_t>(off));
                if (n < 0 && off > 0ULL) {
                    n = ::pread(kfd, kbuf, kPageBytes, 0);
                }
                (void)n;
                last_io_ns_.store(steady_now_ns(), std::memory_order_release);
                std::lock_guard<std::mutex> lk(io_mu_);
                ++stats_.keepalive_ticks;
            }
        }
    }
}

// ============================================================================
// Self-Contained FIPS 180-4 SHA-256 Implementation
// ============================================================================

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

} // namespace

void Sha256Hasher::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    bitlen_   = 0ULL;
    buflen_   = 0u;
    std::memset(buf_, 0, sizeof(buf_));
}

void Sha256Hasher::transform(const uint8_t block[64]) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24u) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8u)  |
               (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u)  ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256Hasher::update(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    size_t i = 0u;
    if (buflen_ > 0u) {
        while (i < len && buflen_ < 64u) buf_[buflen_++] = data[i++];
        if (buflen_ == 64u) {
            transform(buf_);
            bitlen_ += 512ULL;
            buflen_ = 0u;
        }
    }
    while (i + 64u <= len) {
        transform(data + i);
        bitlen_ += 512ULL;
        i += 64u;
    }
    while (i < len) {
        buf_[buflen_++] = data[i++];
    }
}

Sha256Digest Sha256Hasher::finish() noexcept {
    bitlen_ += static_cast<uint64_t>(buflen_) * 8ULL;
    buf_[buflen_++] = 0x80u;
    if (buflen_ > 56u) {
        while (buflen_ < 64u) buf_[buflen_++] = 0u;
        transform(buf_);
        buflen_ = 0u;
    }
    while (buflen_ < 56u) buf_[buflen_++] = 0u;
    for (int i = 7; i >= 0; --i) {
        buf_[buflen_++] = static_cast<uint8_t>((bitlen_ >> (i * 8)) & 0xFFu);
    }
    transform(buf_);

    Sha256Digest out{};
    for (int i = 0; i < 8; ++i) {
        out.bytes[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
        out.bytes[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
        out.bytes[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8u)  & 0xFFu);
        out.bytes[4 * i + 3] = static_cast<uint8_t>((state_[i] >> 0u)  & 0xFFu);
    }
    return out;
}

Sha256Digest sha256_bytes(const uint8_t* data, size_t len) noexcept {
    Sha256Hasher h;
    h.update(data, len);
    return h.finish();
}

// ============================================================================
// Hardened O_DIRECT Experts File Open (O_NOFOLLOW | O_CLOEXEC + S_ISREG)
// (Canonical DS41EXPB v1 header/table/SHA-256 routines live in
//  include/ds41_tp2_experts_format.hpp.)
// ============================================================================

int open_experts_file_direct(
    const std::string& path,
    bool allow_buffered_fallback,
    bool* out_o_direct_active
) noexcept {
    return open_expb_fd_readonly(path, /*use_o_direct=*/true, allow_buffered_fallback, out_o_direct_active);
}

} // namespace ds41::tp2
