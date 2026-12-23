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

bool write_all_exact(int fd, const void* src, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::write(fd, p + done, len - done);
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

Tp2HostNumaSlab::Tp2HostNumaSlab(Tp2HostNumaSlab&& other) noexcept
    : ptr_(other.ptr_),
      req_bytes_(other.req_bytes_),
      alloc_bytes_(other.alloc_bytes_),
      vmm_handle_(other.vmm_handle_),
      is_cuda_vmm_(other.is_cuda_vmm_) {
    other.ptr_         = nullptr;
    other.req_bytes_   = 0u;
    other.alloc_bytes_ = 0u;
    other.vmm_handle_  = 0ULL;
    other.is_cuda_vmm_ = false;
}

Tp2HostNumaSlab& Tp2HostNumaSlab::operator=(Tp2HostNumaSlab&& other) noexcept {
    if (this != &other) {
        free();
        ptr_               = other.ptr_;
        req_bytes_         = other.req_bytes_;
        alloc_bytes_       = other.alloc_bytes_;
        vmm_handle_        = other.vmm_handle_;
        is_cuda_vmm_       = other.is_cuda_vmm_;
        other.ptr_         = nullptr;
        other.req_bytes_   = 0u;
        other.alloc_bytes_ = 0u;
        other.vmm_handle_  = 0ULL;
        other.is_cuda_vmm_ = false;
    }
    return *this;
}

bool Tp2HostNumaSlab::alloc(size_t req_bytes, bool zero_init) noexcept {
    free();
    if (req_bytes == 0u) return false;

#if defined(DS41_ENABLE_CUDA_VMM)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int numa_id = -1;
        cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev);
        if (numa_id < 0) numa_id = 0;

        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = numa_id;

        size_t gran = 0u;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            gran == 0u) {
            gran = static_cast<size_t>(kVmmHugepageBytes);
        }
        if (req_bytes > std::numeric_limits<size_t>::max() - (gran - 1u)) return false;
        const size_t aligned = (req_bytes + gran - 1u) & ~(gran - 1u);

        CUdeviceptr dptr = 0;
        CUmemGenericAllocationHandle handle = 0;
        if (cuMemAddressReserve(&dptr, aligned, gran, 0, 0) == CUDA_SUCCESS) {
            if (cuMemCreate(&handle, aligned, &prop, 0) == CUDA_SUCCESS) {
                if (cuMemMap(dptr, aligned, 0, handle, 0) == CUDA_SUCCESS) {
                    CUmemAccessDesc access[2]{};
                    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access[0].location.id   = dev;
                    access[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                    access[1].location.id   = numa_id;
                    access[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    if (cuMemSetAccess(dptr, aligned, access, 2) == CUDA_SUCCESS) {
                        ptr_         = reinterpret_cast<void*>(dptr);
                        req_bytes_   = req_bytes;
                        alloc_bytes_ = aligned;
                        vmm_handle_  = static_cast<uint64_t>(handle);
                        is_cuda_vmm_ = true;
                        if (zero_init) std::memset(ptr_, 0, aligned);
                        return true;
                    }
                    cuMemUnmap(dptr, aligned);
                }
                cuMemRelease(handle);
            }
            cuMemAddressFree(dptr, aligned);
        }
        return false;
    }
#endif

    constexpr size_t kAlign = kTmaAlignBytes; // 64 KiB O_DIRECT & TMA alignment
    if (req_bytes > std::numeric_limits<size_t>::max() - (kAlign - 1u)) return false;
    const size_t aligned = (req_bytes + kAlign - 1u) & ~(kAlign - 1u);
    void* p = nullptr;
    if (::posix_memalign(&p, kAlign, aligned) != 0 || !p) return false;
    if (zero_init) std::memset(p, 0, aligned);
    ptr_         = p;
    req_bytes_   = req_bytes;
    alloc_bytes_ = aligned;
    vmm_handle_  = 0ULL;
    is_cuda_vmm_ = false;
    return true;
}

void Tp2HostNumaSlab::free() noexcept {
    if (!ptr_) return;
#if defined(DS41_ENABLE_CUDA_VMM)
    if (is_cuda_vmm_) {
        const CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr_);
        cuMemUnmap(dptr, alloc_bytes_);
        if (vmm_handle_ != 0ULL) {
            cuMemRelease(static_cast<CUmemGenericAllocationHandle>(vmm_handle_));
        }
        cuMemAddressFree(dptr, alloc_bytes_);
        ptr_         = nullptr;
        req_bytes_   = 0u;
        alloc_bytes_ = 0u;
        vmm_handle_  = 0ULL;
        is_cuda_vmm_ = false;
        return;
    }
#endif
    std::free(ptr_);
    ptr_         = nullptr;
    req_bytes_   = 0u;
    alloc_bytes_ = 0u;
    vmm_handle_  = 0ULL;
    is_cuda_vmm_ = false;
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
    if (timeout_ns > 0) {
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
    }
#endif
    (void)timeout_ns;
    return sys_io_uring_enter_basic(fd, to_submit, min_complete, flags);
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
        if (ring_fd_ >= 0 && registered_files_) {
            (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0u);
            registered_files_ = false;
            registered_fd_    = -1;
        }
        if (ring_fd_ >= 0 && registered_bufs_) {
            (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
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
        data_fd_    = -1;
        sq_entries_ = 0u;
    }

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

        uint32_t to_submit = count;
        while (to_submit > 0u) {
            const int rc = sys_io_uring_enter_basic(ring_fd_, to_submit, 0u, 0u);
            if (rc < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                out_fault = NvmeFaultCode::IoError;
                return false;
            }
            const uint32_t s = static_cast<uint32_t>(rc);
            if (s == 0u) {
                out_fault = NvmeFaultCode::IoError;
                return false;
            }
            to_submit = (s >= to_submit) ? 0u : (to_submit - s);
        }
        return true;
    }

    bool wait_cqes(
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

        auto reap_ready = [&]() {
            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            uint32_t reaped = 0u;
            while (head != ctail && out_cqes.size() < want_count) {
                const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                out_cqes.push_back({cqe.user_data, cqe.res});
                ++head;
                ++reaped;
            }
            if (reaped > 0u) {
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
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

        // 2. Blocking IORING_ENTER_GETEVENTS fallback with 15 s EXT_ARG timeout
        const uint64_t deadline_ns =
            steady_now_ns() + static_cast<uint64_t>(cfg_.enter_timeout_ms) * 1000000ULL;
        bool ext_arg_ok = true;
        while (out_cqes.size() < want_count) {
            reap_ready();
            if (out_cqes.size() >= want_count) return true;

            const uint64_t now = steady_now_ns();
            if (cfg_.enter_timeout_ms > 0u && now >= deadline_ns) {
                out_fault = NvmeFaultCode::Timeout;
                return false;
            }
            const int64_t rem_ns = (cfg_.enter_timeout_ms > 0u)
                                       ? static_cast<int64_t>(std::max<uint64_t>(1000000ULL, deadline_ns - now))
                                       : 0LL;
            const uint32_t rem = want_count - static_cast<uint32_t>(out_cqes.size());
            int rc = -1;
            if (ext_arg_ok && rem_ns > 0) {
                rc = sys_io_uring_enter_timeout(ring_fd_, 0u, rem, IORING_ENTER_GETEVENTS, rem_ns);
                if (rc < 0 && errno == EINVAL) {
                    ext_arg_ok = false;
                    rc = sys_io_uring_enter_basic(ring_fd_, 0u, rem, IORING_ENTER_GETEVENTS);
                }
            } else {
                rc = sys_io_uring_enter_basic(ring_fd_, 0u, rem, IORING_ENTER_GETEVENTS);
            }
            if (rc < 0) {
                if (errno == EINTR) continue;
                if (errno == ETIME || errno == ETIMEDOUT) {
                    reap_ready();
                    if (out_cqes.size() >= want_count) return true;
                    out_fault = NvmeFaultCode::Timeout;
                    return false;
                }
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
        uint32_t head = *cq_head_;
        const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        uint32_t reaped = 0u;
        while (head != ctail && reaped < max_count) {
            const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
            out_cqes.push_back({cqe.user_data, cqe.res});
            ++head;
            ++reaped;
        }
        if (reaped > 0u) {
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return true;
    }

    void cancel_all_inflight() noexcept override {
#if defined(IORING_OP_ASYNC_CANCEL) && defined(IORING_ASYNC_CANCEL_ANY)
        if (!is_open()) return;
        uint32_t tail = *sq_tail_;
        const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if ((tail - head) >= sq_entries_) return;
        const uint32_t idx = tail & sq_mask_;
        struct io_uring_sqe& sqe = sqes_[idx];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode       = IORING_OP_ASYNC_CANCEL;
        sqe.cancel_flags = IORING_ASYNC_CANCEL_ANY;
        sqe.user_data    = kPadTag;
        sq_array_[idx]   = idx;
        __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
        (void)sys_io_uring_enter_basic(ring_fd_, 1u, 0u, 0u);
#endif
    }

private:
    UringBackendConfig   cfg_{};
    int                  ring_fd_          = -1;
    int                  data_fd_          = -1;
    int                  registered_fd_    = -1;
    bool                 registered_bufs_  = false;
    bool                 registered_files_ = false;
    uint32_t             sq_entries_       = 0u;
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
    keepalive_stop_.store(true, std::memory_order_release);
    if (keepalive_thread_.joinable()) {
        keepalive_thread_.join();
    }
    keepalive_buf_.free();
}

void Tp2NvmeUringEngine::keepalive_loop() {
    const uint64_t interval_ns = static_cast<uint64_t>(cfg_.apst_keepalive_ms) * 1000000ULL;
    uint64_t rotate_page = 0ULL;
    while (!keepalive_stop_.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (keepalive_stop_.load(std::memory_order_acquire)) break;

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
// rank{r}.experts.bin Atomic Writer, Manifest Loader & Boot SHA-256 Verifier
// ============================================================================

int open_experts_file_direct(
    const std::string& path,
    bool allow_buffered_fallback,
    bool* out_o_direct_active
) noexcept {
    if (out_o_direct_active) *out_o_direct_active = false;
    int flags = O_RDONLY;
#if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#endif
#if defined(__linux__) && defined(O_DIRECT)
    int fd = ::open(path.c_str(), flags | O_DIRECT);
    if (fd >= 0) {
        if (out_o_direct_active) *out_o_direct_active = true;
        return fd;
    }
    if (!allow_buffered_fallback || (errno != EINVAL && errno != EOPNOTSUPP)) {
        return -1;
    }
#else
    (void)allow_buffered_fallback;
#endif
    return ::open(path.c_str(), flags);
}

bool write_experts_file_atomic(
    const std::string& path,
    uint32_t rank,
    uint32_t num_layers,
    uint32_t num_experts,
    uint64_t expert_slot_bytes,
    const Sha256Digest& checkpoint_sha256,
    uint64_t order_digest_u64,
    const std::function<void(uint32_t layer, uint32_t eid, uint8_t* dst, size_t len)>& fill_fn,
    std::string* err_out
) {
    if (err_out) err_out->clear();
    if (rank >= kWorldSizeTp2 || num_layers == 0u || num_experts == 0u ||
        expert_slot_bytes == 0ULL || (expert_slot_bytes % kPageBytes) != 0ULL || !fill_fn) {
        if (err_out) *err_out = "invalid write_experts_file_atomic arguments";
        return false;
    }

    const uint64_t total_experts = static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts);
    const uint64_t data_off      = kTmaAlignBytes; // 64 KiB aligned payload start
    const uint64_t payload_bytes = total_experts * expert_slot_bytes;
    const uint64_t manifest_off  = data_off + payload_bytes;
    const uint64_t manifest_sz   = total_experts * sizeof(Sha256Digest);
    const uint64_t total_sz      = manifest_off + manifest_sz;

    Tp2ExpertsFileHeader hdr{};
    std::memcpy(hdr.magic, kExpertsFileMagic, sizeof(hdr.magic));
    hdr.version           = 1u;
    hdr.rank              = rank;
    hdr.world_size        = kWorldSizeTp2;
    hdr.num_layers        = num_layers;
    hdr.num_experts       = num_experts;
    hdr.flags             = 0u;
    hdr.expert_slot_bytes = expert_slot_bytes;
    hdr.data_offset       = data_off;
    hdr.manifest_offset   = manifest_off;
    hdr.total_file_bytes  = total_sz;
    std::memcpy(hdr.checkpoint_sha256, checkpoint_sha256.bytes.data(), 32u);
    hdr.order_digest_u64  = order_digest_u64;

    const std::string tmp_path = path + ".tmp";
    int open_flags = O_WRONLY | O_CREAT | O_TRUNC;
#if defined(O_CLOEXEC)
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(tmp_path.c_str(), open_flags, 0644);
    if (fd < 0) {
        if (err_out) *err_out = "failed to open temporary experts file";
        return false;
    }

    std::vector<uint8_t> hdr_pad(static_cast<size_t>(data_off), 0u);
    std::memcpy(hdr_pad.data(), &hdr, sizeof(hdr));
    if (!write_all_exact(fd, hdr_pad.data(), hdr_pad.size())) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "failed writing header";
        return false;
    }

    std::vector<uint8_t> blob(static_cast<size_t>(expert_slot_bytes), 0u);
    std::vector<Sha256Digest> manifest;
    manifest.reserve(static_cast<size_t>(total_experts));

    for (uint32_t l = 0u; l < num_layers; ++l) {
        for (uint32_t e = 0u; e < num_experts; ++e) {
            std::memset(blob.data(), 0, blob.size());
            fill_fn(l, e, blob.data(), blob.size());
            manifest.push_back(sha256_bytes(blob.data(), blob.size()));
            if (!write_all_exact(fd, blob.data(), blob.size())) {
                ::close(fd);
                (void)::unlink(tmp_path.c_str());
                if (err_out) *err_out = "failed writing expert payload";
                return false;
            }
        }
    }

    if (!write_all_exact(fd, manifest.data(), manifest.size() * sizeof(Sha256Digest))) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "failed writing SHA-256 manifest";
        return false;
    }

    if (::fsync(fd) != 0) {
        ::close(fd);
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "fsync failed on temporary experts file";
        return false;
    }
    ::close(fd);

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "atomic rename failed for experts file";
        return false;
    }
    return true;
}

bool load_experts_file_manifest(
    const std::string& path,
    uint32_t expected_rank,
    const Sha256Digest& expected_checkpoint_sha256,
    Tp2ExpertsFileHeader& out_hdr,
    std::vector<Sha256Digest>& out_expert_sha256s,
    std::string* err_out
) {
    if (err_out) err_out->clear();
    out_hdr = Tp2ExpertsFileHeader{};
    out_expert_sha256s.clear();

    int open_flags = O_RDONLY;
#if defined(O_CLOEXEC)
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), open_flags);
    if (fd < 0) {
        if (err_out) *err_out = "cannot open experts file";
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Tp2ExpertsFileHeader))) {
        ::close(fd);
        if (err_out) *err_out = "experts file too small or fstat failed";
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    Tp2ExpertsFileHeader hdr{};
    if (!pread_all_exact(fd, &hdr, sizeof(hdr), 0ULL)) {
        ::close(fd);
        if (err_out) *err_out = "failed reading experts header";
        return false;
    }

    if (std::memcmp(hdr.magic, kExpertsFileMagic, sizeof(hdr.magic)) != 0 ||
        hdr.version != 1u ||
        hdr.world_size != kWorldSizeTp2 ||
        hdr.rank != expected_rank ||
        hdr.num_layers == 0u || hdr.num_layers > kNumLayers ||
        hdr.num_experts == 0u || hdr.num_experts > kNumExperts ||
        hdr.expert_slot_bytes == 0ULL || (hdr.expert_slot_bytes % kPageBytes) != 0ULL) {
        ::close(fd);
        if (err_out) *err_out = "invalid experts header magic/version/geometry";
        return false;
    }

    if (std::memcmp(hdr.checkpoint_sha256, expected_checkpoint_sha256.bytes.data(), 32u) != 0) {
        ::close(fd);
        if (err_out) *err_out = "experts file checkpoint_sha256 mismatch";
        return false;
    }

    // Strict canonical offset & total file size equality checks (prevents shifted/truncated tables!)
    const uint64_t total_experts = static_cast<uint64_t>(hdr.num_layers) * static_cast<uint64_t>(hdr.num_experts);
    const uint64_t exp_data_off  = kTmaAlignBytes;
    if (hdr.expert_slot_bytes > std::numeric_limits<uint64_t>::max() / total_experts) {
        ::close(fd);
        if (err_out) *err_out = "experts file byte size overflow";
        return false;
    }
    const uint64_t payload_sz   = total_experts * hdr.expert_slot_bytes;
    const uint64_t exp_man_off  = exp_data_off + payload_sz;
    const uint64_t exp_man_sz   = total_experts * sizeof(Sha256Digest);
    const uint64_t exp_total_sz = exp_man_off + exp_man_sz;

    if (hdr.data_offset != exp_data_off ||
        hdr.manifest_offset != exp_man_off ||
        hdr.total_file_bytes != exp_total_sz ||
        fsz != exp_total_sz) {
        ::close(fd);
        if (err_out) *err_out = "experts file canonical offset or size mismatch";
        return false;
    }

    std::vector<Sha256Digest> manifest(static_cast<size_t>(total_experts));
    if (!pread_all_exact(fd, manifest.data(), static_cast<size_t>(exp_man_sz), hdr.manifest_offset)) {
        ::close(fd);
        if (err_out) *err_out = "failed reading experts SHA-256 manifest";
        return false;
    }
    ::close(fd);

    out_hdr            = hdr;
    out_expert_sha256s = std::move(manifest);
    return true;
}

bool verify_experts_file_boot_sha256(
    const std::string& path,
    const Tp2ExpertsFileHeader& hdr,
    const std::vector<Sha256Digest>& expected_expert_sha256s,
    uint64_t* out_verified_experts,
    std::string* err_out
) {
    if (out_verified_experts) *out_verified_experts = 0ULL;
    if (err_out) err_out->clear();

    const uint64_t total_experts =
        static_cast<uint64_t>(hdr.num_layers) * static_cast<uint64_t>(hdr.num_experts);
    if (total_experts == 0ULL || expected_expert_sha256s.size() != total_experts ||
        hdr.expert_slot_bytes == 0ULL || (hdr.expert_slot_bytes % kPageBytes) != 0ULL) {
        if (err_out) *err_out = "invalid manifest size for boot SHA-256 verification";
        return false;
    }

    const int fd = open_experts_file_direct(path, /*allow_buffered_fallback=*/true);
    if (fd < 0) {
        if (err_out) *err_out = "cannot open experts file for boot SHA-256 verification";
        return false;
    }

    // Stream in bounded 1 MiB aligned bounce chunks so boot verification never bloats RAM or page cache.
    const size_t chunk_cap = static_cast<size_t>(std::min<uint64_t>(hdr.expert_slot_bytes, 1024ULL * 1024ULL));
    Tp2HostNumaSlab bounce;
    if (!bounce.alloc(chunk_cap, false)) {
        ::close(fd);
        if (err_out) *err_out = "failed allocating aligned bounce buffer for boot SHA-256";
        return false;
    }

    uint64_t verified = 0ULL;
    for (uint32_t l = 0u; l < hdr.num_layers; ++l) {
        for (uint32_t e = 0u; e < hdr.num_experts; ++e) {
            const uint64_t base_off = experts_file_blob_offset(hdr, l, e);
            Sha256Hasher hasher;
            uint64_t rem = hdr.expert_slot_bytes;
            uint64_t pos = 0ULL;
            while (rem > 0ULL) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, chunk_cap));
                if (!pread_all_exact(fd, bounce.data(), take, base_off + pos)) {
                    ::close(fd);
                    if (err_out) *err_out = "short read during boot SHA-256 verification";
                    return false;
                }
                hasher.update(bounce.bytes_ptr(), take);
                pos += take;
                rem -= take;
            }
            const Sha256Digest got = hasher.finish();
            const size_t idx = static_cast<size_t>(l) * hdr.num_experts + e;
            if (got != expected_expert_sha256s[idx]) {
                ::close(fd);
                if (err_out) {
                    char msg[128];
                    std::snprintf(msg, sizeof(msg),
                                  "boot SHA-256 mismatch at layer %u expert %u", l, e);
                    *err_out = msg;
                }
                return false;
            }
            ++verified;
        }
    }

    ::close(fd);
    if (out_verified_experts) *out_verified_experts = verified;
    return true;
}

} // namespace ds41::tp2
