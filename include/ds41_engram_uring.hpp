#pragma once

// ============================================================================
// ds41_engram_uring.hpp — Zero-Dependency Raw Linux io_uring Engram NVMe Reader
//                         & Background APST PS0 Keepalive (DS4.1-Fast v0.5.0)
//
// Design:
//   - Direct Linux syscalls (__NR_io_uring_setup / enter / register) against
//     <linux/io_uring.h> — ZERO liburing-dev dependency!
//   - Clean ::pread fallback on macOS or whenever io_uring is unavailable.
//   - 64 KiB-aligned staging slab registered via IORING_REGISTER_BUFFERS so
//     QD=12..64 x 16 KiB Engram lookups use IORING_OP_READ_FIXED with ZERO
//     per-IO page pinning.
//   - Enforces NVMe MDTS (default 128 KiB max per SQE) via automatic splitting.
//   - Strict ARM64 acquire/release ordering on SQ/CQ rings, unique monotonic
//     user_data per SQE, guaranteed full CQE draining (retrying on EINTR/EAGAIN)
//     before returning, and ARM64 `dmb osh` host-to-GPU DMA completion fence.
//   - EngramApstKeepalive RAII background thread (default 7 ms, 5..10 ms) that
//     issues a tiny 4 KiB O_DIRECT read to hold Samsung MZALC4T0HBL1-00B07 in
//     PS0 and eliminate 25 ms (~1.3 ms) and 120 ms (~10.4 ms) APST cliffs.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>

#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "ds41_engram_stall_log.hpp"

#if defined(__linux__)
#include <csignal>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#endif

namespace ds41 {
namespace engram {

inline constexpr size_t   kPageBytes             = 4096;
inline constexpr size_t   kSlabAlignBytes        = 65536;            // 64 KiB O_DIRECT / DMA alignment
inline constexpr uint32_t kDefaultMdtsBytes      = 128u * 1024u;     // GB10 NVMe max_hw_sectors_kb = 128
inline constexpr uint32_t kMaxSqeBytes           = 0x7FFFF000u;      // Largest 4 KiB-aligned < 2 GiB SQE len (MiaAI-Lab 0048/0113)
inline constexpr uint32_t kFlushSqTimeoutMs      = 30000u;           // 30 s bounded flushSq() backoff on EAGAIN/EBUSY
inline constexpr uint32_t kReapReadyMaxBatch     = 512u;             // 512-entry reapReady split (TensorFold espa_expert_stream)
inline constexpr uint32_t kDefaultRingDepth      = 256u;             // Single-submit for QD=64 + splits
inline constexpr size_t   kDefaultSlabBytes      = 4u * 1024u * 1024u; // 4 MiB registered staging slab
inline constexpr int      kDefaultApstIntervalMs = 7;
inline constexpr int      kMinApstIntervalMs     = 5;
inline constexpr int      kMaxApstIntervalMs     = 10;
inline constexpr int      kDefaultX925SchedPrio  = 45;               // Just below comm prio 50
inline constexpr uint32_t kDefaultCqeWaitTimeoutMs = 15000u;         // Audit P1-9: 15s bounded completion deadline
inline constexpr uint32_t kUringPadModulus         = 8u;             // Samsung OEM NVMe IRQ-coalescing threshold
inline constexpr uint64_t kPadTag                  = (1ULL << 63);   // Sentinel SQE/CQE user_data for mod-8 dummy reads
inline constexpr double   kPadProbeMinRatio        = 2.5;            // Auto-probe trigger: t(n=4) > 2.5 * t(n=8)
inline constexpr double   kPadProbeMinN4Us         = 80.0;           // Auto-probe trigger: t(n=4) > 80 us

enum class UringPadMode {
    Off  = 0,
    On   = 1,
    Auto = 2
};

// Returns dummy 4 KiB SQE count in [0, 7] to pad n_sqes up to a multiple of 8
// without exceeding queue depth `qd`. Returns 0 when n_sqes == 0, already a
// multiple of 8, n_sqes >= qd, or when rounding up would exceed qd.
inline constexpr uint32_t pad_count_mod8(uint32_t n_sqes, uint32_t qd = kDefaultRingDepth) noexcept {
    if (n_sqes == 0u || n_sqes >= qd) return 0u;
    const uint32_t rem = n_sqes % kUringPadModulus;
    if (rem == 0u) return 0u;
    const uint32_t pad = kUringPadModulus - rem;
    return (n_sqes + pad <= qd) ? pad : 0u;
}

// Auto-probe decision rule for mod-8 IRQ-coalescing cliff detection.
inline constexpr bool should_enable_pad_mod8(double n4_us, double n8_us) noexcept {
    return (n4_us > kPadProbeMinN4Us) && (n8_us > 0.0) && (n4_us > kPadProbeMinRatio * n8_us);
}

// Parses DS41_ENGRAM_URING_PAD (default = Auto; supports "0"/"1"/"auto" + bool aliases).
inline UringPadMode parse_engram_uring_pad_mode(const char* val) noexcept {
    if (!val || val[0] == '\0') return UringPadMode::Auto;
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "no") == 0 || std::strcmp(val, "NO") == 0) {
        return UringPadMode::Off;
    }
    if (std::strcmp(val, "1") == 0 ||
        std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
        std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
        std::strcmp(val, "yes") == 0 || std::strcmp(val, "YES") == 0 ||
        std::strcmp(val, "8") == 0) {
        return UringPadMode::On;
    }
    if (std::strcmp(val, "auto") == 0 || std::strcmp(val, "AUTO") == 0 ||
        std::strcmp(val, "Auto") == 0) {
        return UringPadMode::Auto;
    }
    return UringPadMode::Auto;
}

inline UringPadMode engram_uring_pad_mode_from_env() noexcept {
    return parse_engram_uring_pad_mode(std::getenv("DS41_ENGRAM_URING_PAD"));
}

inline UringPadMode resolve_engram_uring_pad_mode(UringPadMode opt_mode) noexcept {
    const char* v = std::getenv("DS41_ENGRAM_URING_PAD");
    if (v && v[0] != '\0') return parse_engram_uring_pad_mode(v);
    return opt_mode;
}

// Parses DS41_CPU_DMA_LATENCY_ZERO (default = true).
inline bool parse_cpu_dma_latency_zero_enabled(const char* val) noexcept {
    if (!val || val[0] == '\0') return true;
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "no") == 0 || std::strcmp(val, "NO") == 0) {
        return false;
    }
    if (std::strcmp(val, "1") == 0 ||
        std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
        std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
        std::strcmp(val, "yes") == 0 || std::strcmp(val, "YES") == 0) {
        return true;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(val, &end, 10);
    if (errno == 0 && end != val && *end == '\0') {
        return parsed != 0;
    }
    return true;
}

inline bool cpu_dma_latency_zero_enabled_from_env() noexcept {
    return parse_cpu_dma_latency_zero_enabled(std::getenv("DS41_CPU_DMA_LATENCY_ZERO"));
}

// Best-effort RAII PM QoS /dev/cpu_dma_latency=0 keepalive guard.
// Opens /dev/cpu_dma_latency, writes int32_t(0), and holds the FD open until
// release()/destruction so Grace CPU cores avoid deep C-state wakeup jitter.
// Strictly non-fatal on non-Linux hosts or when EACCES without root privileges.
class CpuDmaLatencyGuard {
public:
    static constexpr const char* kDefaultDevicePath = "/dev/cpu_dma_latency";

    explicit CpuDmaLatencyGuard(bool auto_acquire = true,
                                const char* device_path = kDefaultDevicePath) noexcept {
        if (auto_acquire && cpu_dma_latency_zero_enabled_from_env()) {
            (void)acquire(device_path, 0);
        }
    }

    ~CpuDmaLatencyGuard() noexcept { release(); }

    CpuDmaLatencyGuard(const CpuDmaLatencyGuard&)            = delete;
    CpuDmaLatencyGuard& operator=(const CpuDmaLatencyGuard&) = delete;

    CpuDmaLatencyGuard(CpuDmaLatencyGuard&& other) noexcept
        : fd_(other.fd_), latency_us_(other.latency_us_), last_errno_(other.last_errno_) {
        other.fd_         = -1;
        other.latency_us_ = -1;
        other.last_errno_ = 0;
    }

    CpuDmaLatencyGuard& operator=(CpuDmaLatencyGuard&& other) noexcept {
        if (this != &other) {
            release();
            fd_               = other.fd_;
            latency_us_       = other.latency_us_;
            last_errno_       = other.last_errno_;
            other.fd_         = -1;
            other.latency_us_ = -1;
            other.last_errno_ = 0;
        }
        return *this;
    }

    bool acquire(const char* device_path = kDefaultDevicePath, int32_t latency_us = 0) noexcept {
        release();
        if (!device_path || device_path[0] == '\0' || latency_us < 0) {
            last_errno_ = EINVAL;
            return false;
        }
#if !defined(__linux__)
        if (std::strcmp(device_path, kDefaultDevicePath) == 0) {
            last_errno_ = ENOTSUP;
            return false;
        }
#endif
        int open_flags = O_WRONLY;
#if defined(O_CLOEXEC)
        open_flags |= O_CLOEXEC;
#endif
        const int fd = ::open(device_path, open_flags);
        if (fd < 0) {
            last_errno_ = errno;
            return false;
        }
        ssize_t w = -1;
        do {
            w = ::write(fd, &latency_us, sizeof(latency_us));
        } while (w < 0 && errno == EINTR);
        if (w != static_cast<ssize_t>(sizeof(latency_us))) {
            last_errno_ = (w < 0) ? errno : EIO;
            ::close(fd);
            return false;
        }
        fd_         = fd;
        latency_us_ = latency_us;
        last_errno_ = 0;
        return true;
    }

    void release() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        latency_us_ = -1;
    }

    bool    is_active() const noexcept { return fd_ >= 0; }
    int     fd() const noexcept { return fd_; }
    int32_t latency_us() const noexcept { return latency_us_; }
    int     last_errno() const noexcept { return last_errno_; }

private:
    int     fd_         = -1;
    int32_t latency_us_ = -1;
    int     last_errno_ = 0;
};

inline uint32_t engram_uring_timeout_ms_from_env(uint32_t fallback_ms = kDefaultCqeWaitTimeoutMs) noexcept {
    const char* v = std::getenv("DS41_ENGRAM_URING_TIMEOUT_MS");
    if (!v || !*v) return fallback_ms;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (!end || end == v || *end != '\0' || parsed < 0) return fallback_ms;
    return (parsed > 600000L) ? 600000u : static_cast<uint32_t>(parsed);
}

// Outer-shareable DMA fence ensuring NVMe DMA writes to host unified memory
// are globally visible to GB10 GPU consumers before releasing completion flags.
inline void host_to_gpu_dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Pin calling thread to a Cortex-X925 core (CPUs 5-9, 15-19 on GB10) and
// optionally elevate to SCHED_FIFO prio 45 (gracefully ignores EPERM).
inline bool pin_thread_x925(int target_cpu, int sched_fifo_prio = kDefaultX925SchedPrio) noexcept {
#if defined(__linux__)
    if (target_cpu < 0) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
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
    (void)target_cpu;
    (void)sched_fifo_prio;
    return false;
#endif
}

enum class ReadMode {
    Auto,           // READ_FIXED (if ptr in registered slab) -> READ -> pread
    UringReadFixed, // Require io_uring + registered slab + ptr in slab
    UringRead,      // Require io_uring non-fixed READ
    Pread           // Force synchronous ::pread path
};

struct ReadRequest {
    uint64_t file_offset = 0;       // 4 KiB aligned when O_DIRECT is active
    void*    dst_buf     = nullptr; // 4 KiB aligned (64 KiB slab recommended)
    uint32_t byte_len    = 0;       // Auto-split if > max_sqe_bytes (128 KiB MDTS)
};

struct ReadSegment {
    uint64_t file_offset    = 0;
    void*    dst_buf        = nullptr;
    uint32_t byte_len       = 0;
    uint32_t parent_req_idx = 0;
};

// Validates O_DIRECT 4 KiB alignment for file offset, buffer pointer, and length.
inline bool is_o_direct_aligned(uint64_t file_offset,
                                const void* dst_buf,
                                uint32_t byte_len) noexcept {
    if (byte_len == 0u) return true;
    if (!dst_buf) return false;
    return ((file_offset % kPageBytes) == 0u) &&
           ((byte_len % kPageBytes) == 0u) &&
           ((reinterpret_cast<uintptr_t>(dst_buf) % kPageBytes) == 0u);
}

inline bool validate_o_direct_requests(const ReadRequest* reqs, uint32_t count) noexcept {
    if (count == 0u) return true;
    if (!reqs) return false;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!is_o_direct_aligned(reqs[i].file_offset, reqs[i].dst_buf, reqs[i].byte_len)) {
            return false;
        }
    }
    return true;
}

// Deterministically splits requests so every output segment has byte_len <= max_sqe_bytes.
// Enforces max_sqe_bytes >= 4096 and 4 KiB-aligned (P1-01) so O_DIRECT splits stay aligned.
// Returns false on invalid arguments (null dst_buf with non-zero len, invalid max_sqe_bytes,
// or 64-bit offset overflow).
inline bool split_requests_for_mdts(const ReadRequest* reqs,
                                    uint32_t count,
                                    uint32_t max_sqe_bytes,
                                    std::vector<ReadSegment>& out) {
    out.clear();
    if (max_sqe_bytes < kPageBytes || (max_sqe_bytes % kPageBytes) != 0u ||
        max_sqe_bytes > kMaxSqeBytes) return false;
    if (count == 0u) return true;
    if (!reqs) return false;

    out.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const ReadRequest& r = reqs[i];
        if (r.byte_len == 0u) continue;
        if (!r.dst_buf) return false;
        if (r.file_offset > (std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(r.byte_len))) {
            return false;
        }
        auto*    dst = static_cast<uint8_t*>(r.dst_buf);
        uint32_t pos = 0u;
        uint32_t rem = r.byte_len;
        while (rem > 0u) {
            const uint32_t chunk = (rem > max_sqe_bytes) ? max_sqe_bytes : rem;
            ReadSegment seg{};
            seg.file_offset    = r.file_offset + static_cast<uint64_t>(pos);
            seg.dst_buf        = dst + pos;
            seg.byte_len       = chunk;
            seg.parent_req_idx = i;
            out.push_back(seg);
            pos += chunk;
            rem -= chunk;
        }
    }
    return true;
}

struct ReaderOptions {
    bool     use_o_direct               = true;
    bool     allow_o_direct_fallback    = true;
    bool     enforce_o_direct_alignment = false; // Force 4 KiB alignment validation even without kernel O_DIRECT
    bool     enable_io_uring            = true;
    bool     register_staging_slab      = true;
    bool     single_issuer              = false;
    uint32_t ring_depth                 = kDefaultRingDepth;
    uint32_t max_sqe_bytes              = kDefaultMdtsBytes;
    size_t       slab_bytes                 = kDefaultSlabBytes;
    uint32_t     cqe_wait_timeout_ms        = kDefaultCqeWaitTimeoutMs; // Audit P1-9: 0 = unlimited, >0 bounded wait (default 15s)
    uint32_t     pad_probe_timeout_ms       = 200u; // Limit per probe batch at open(); on timeout the reader runs without padding
    UringPadMode pad_mod8_mode              = UringPadMode::Auto;       // Overridden by DS41_ENGRAM_URING_PAD if set
    uint32_t     submit_retry_ms            = kFlushSqTimeoutMs; // How long submit_async() tries while the kernel is busy
};

struct ReaderStats {
    uint64_t batches_completed   = 0;
    uint64_t requests_completed  = 0;
    uint64_t sqes_submitted      = 0;
    uint64_t cqes_reaped         = 0;
    uint64_t pad_sqes_submitted  = 0;
    uint64_t pad_cqes_ignored    = 0;
    uint64_t pad_batches         = 0;
    uint64_t bytes_read          = 0;
    uint64_t mdts_splits         = 0;
    uint64_t fixed_sqes          = 0;
    uint64_t non_fixed_sqes      = 0;
    uint64_t pread_ops           = 0;
    uint64_t wait_timeouts       = 0;
    uint64_t last_batch_segments = 0;
    uint64_t last_user_data      = 0;
};

namespace detail {

// P1-02: Checked size rounding to prevent size_t wraparound (e.g. raw_bytes > SIZE_MAX - 65535).
inline bool round_up_size_checked(size_t value, size_t align, size_t& out) noexcept {
    if (align == 0u) {
        out = value;
        return true;
    }
    const size_t rem = value % align;
    if (rem == 0u) {
        out = value;
        return true;
    }
    const size_t pad = align - rem;
    if (value > std::numeric_limits<size_t>::max() - pad) {
        return false;
    }
    out = value + pad;
    return true;
}

// P0-09: Per-SQE independent completion tracker.
// Tracks each submitted real SQE ID independently (`seen_[idx]`) and advances
// `matched_count_` ONLY on matching, previously unseen completions (`expected_req_id`).
// Mod-8 dummy pad completions (`kPadTag`) are tracked separately (`pad_reaped_`) and
// ignored cleanly without affecting `matched_count_`, `bytes_accum`, or `any_io_error_`.
// Foreign or duplicate CQEs mark `poison_required_` without inflating `matched_count_`.
class CqeBatchTracker {
public:
    enum class CqeOutcome {
        MatchedOk,
        MatchedIoError,
        PadIgnored,
        Duplicate,
        Foreign
    };

    void reset(uint64_t base_id, uint32_t count, uint32_t expected_pad = 0u) {
        base_id_         = base_id;
        count_           = count;
        expected_pad_    = expected_pad;
        matched_count_   = 0u;
        pad_reaped_      = 0u;
        total_reaped_    = 0u;
        any_io_error_    = false;
        poison_required_ = false;
        expected_lens_.assign(count, 0u);
        seen_.assign(count, 0u);
    }

    void set_expected_pad(uint32_t expected_pad) noexcept { expected_pad_ = expected_pad; }

    void set_expected_len(uint32_t idx, uint32_t byte_len) noexcept {
        if (idx < count_) {
            expected_lens_[idx] = byte_len;
        }
    }

    CqeOutcome record_cqe(uint64_t cqe_user_data, int32_t cqe_res, uint64_t& bytes_accum) noexcept {
        ++total_reaped_;
        if (cqe_user_data == kPadTag) {
            if (pad_reaped_ < expected_pad_) {
                ++pad_reaped_;
                return CqeOutcome::PadIgnored;
            }
            poison_required_ = true;
            return CqeOutcome::Foreign;
        }
        if (cqe_user_data < base_id_ || (cqe_user_data - base_id_) >= static_cast<uint64_t>(count_)) {
            poison_required_ = true;
            return CqeOutcome::Foreign;
        }
        const uint32_t idx             = static_cast<uint32_t>(cqe_user_data - base_id_);
        const uint64_t expected_req_id = base_id_ + static_cast<uint64_t>(idx);
        if (cqe_user_data != expected_req_id) {
            poison_required_ = true;
            return CqeOutcome::Foreign;
        }
        if (seen_[idx] != 0u) {
            poison_required_ = true;
            return CqeOutcome::Duplicate;
        }
        seen_[idx] = 1u;
        ++matched_count_;
        if (cqe_res < 0 || static_cast<uint32_t>(cqe_res) != expected_lens_[idx]) {
            any_io_error_ = true;
            return CqeOutcome::MatchedIoError;
        }
        bytes_accum += static_cast<uint64_t>(cqe_res);
        return CqeOutcome::MatchedOk;
    }

    uint32_t matched_count() const noexcept { return matched_count_; }
    uint32_t pad_reaped() const noexcept { return pad_reaped_; }
    uint32_t expected_pad() const noexcept { return expected_pad_; }
    uint32_t total_completed() const noexcept { return matched_count_ + pad_reaped_; }
    uint32_t total_reaped() const noexcept { return total_reaped_; }
    bool     any_io_error() const noexcept { return any_io_error_; }
    bool     poison_required() const noexcept { return poison_required_; }
    bool     is_seen(uint32_t idx) const noexcept { return idx < count_ && seen_[idx] != 0u; }

    bool all_seen(uint32_t expected_submitted, uint32_t expected_pad_submitted = 0u) const noexcept {
        if (expected_submitted > count_ || matched_count_ != expected_submitted ||
            pad_reaped_ != expected_pad_submitted) {
            return false;
        }
        for (uint32_t i = 0u; i < expected_submitted; ++i) {
            if (seen_[i] != 1u) return false;
        }
        return true;
    }

private:
    uint64_t              base_id_         = 0u;
    uint32_t              count_           = 0u;
    uint32_t              expected_pad_    = 0u;
    uint32_t              matched_count_   = 0u;
    uint32_t              pad_reaped_      = 0u;
    uint32_t              total_reaped_    = 0u;
    bool                  any_io_error_    = false;
    bool                  poison_required_ = false;
    std::vector<uint32_t> expected_lens_;
    std::vector<uint8_t>  seen_;
};

#if defined(__linux__)
inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd,
                              uint32_t to_submit,
                              uint32_t min_complete,
                              uint32_t flags,
                              sigset_t* sig) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, sig, _NSIG / 8));
}

#if defined(IORING_ENTER_EXT_ARG)
struct UringKernelTimespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};

inline int sys_io_uring_enter_timeout(int fd,
                                      uint32_t to_submit,
                                      uint32_t min_complete,
                                      uint32_t flags,
                                      int64_t timeout_ns) noexcept {
    if (timeout_ns <= 0) {
        return sys_io_uring_enter(fd, to_submit, min_complete, flags, nullptr);
    }
    UringKernelTimespec ts{};
    ts.tv_sec  = timeout_ns / 1000000000LL;
    ts.tv_nsec = timeout_ns % 1000000000LL;
    struct io_uring_getevents_arg arg{};
    arg.sigmask    = 0u;
    arg.sigmask_sz = _NSIG / 8;
    // arg{} zero-initializes the third field (pad on Linux <=6.10, min_wait_usec on 6.11+).
    arg.ts         = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ts));
    return static_cast<int>(::syscall(
        __NR_io_uring_enter, fd, to_submit, min_complete,
        flags | IORING_ENTER_EXT_ARG, &arg, sizeof(arg)));
}
#endif

inline int sys_io_uring_register(int fd, uint32_t opcode, const void* arg, uint32_t nr_args) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

// Retain any staging slab that may still be targeted by unresolved kernel DMA
// for process lifetime instead of freeing live DMA memory.
inline void retain_unresolved_dma_slab(std::shared_ptr<void> slab_owner) noexcept {
    if (!slab_owner) return;
    try {
        static std::mutex mu;
        static std::vector<std::shared_ptr<void>> retained;
        std::lock_guard<std::mutex> lk(mu);
        retained.push_back(std::move(slab_owner));
    } catch (...) {
        // Intentional leak fallback if retaining vector cannot grow: never free live DMA slab!
        auto* leaked = new (std::nothrow) std::shared_ptr<void>(std::move(slab_owner));
        (void)leaked;
    }
}
#endif

} // namespace detail

// Reference-counted lifetime lease for RawUringEngramReader's staging slab.
// Guarantees the backing memory stays alive even if another thread concurrently
// closes or reopens the reader.
class SlabLease {
public:
    SlabLease() = default;
    SlabLease(std::shared_ptr<void> owner, size_t bytes) noexcept
        : owner_(std::move(owner)), bytes_(owner_ ? bytes : 0u) {}

    void* data() const noexcept { return owner_.get(); }
    size_t bytes() const noexcept { return bytes_; }

    void* slice(size_t byte_offset, size_t byte_len) const noexcept {
        if (!owner_ || byte_len > bytes_ || byte_offset > (bytes_ - byte_len)) {
            return nullptr;
        }
        return static_cast<uint8_t*>(owner_.get()) + byte_offset;
    }

    explicit operator bool() const noexcept { return owner_ != nullptr && bytes_ > 0u; }

private:
    std::shared_ptr<void> owner_;
    size_t                bytes_ = 0u;
};

// ============================================================================
// RawUringEngramReader
// ============================================================================
class RawUringEngramReader {
public:
    RawUringEngramReader() = default;
    ~RawUringEngramReader() { close(); }

    RawUringEngramReader(const RawUringEngramReader&)            = delete;
    RawUringEngramReader& operator=(const RawUringEngramReader&) = delete;

    bool open(const std::string& path, const ReaderOptions& opts = ReaderOptions{}) {
        std::lock_guard<std::mutex> lk(io_mu_);
        close_locked();

        // P1-01 + Stage B W2: enforce mdts_bytes >= 4096, 4 KiB-aligned, and <= 0x7FFFF000.
        if (opts.max_sqe_bytes < kPageBytes || (opts.max_sqe_bytes % kPageBytes) != 0u ||
            opts.max_sqe_bytes > kMaxSqeBytes || opts.ring_depth == 0u) {
            return false;
        }
        // P1-02: checked 64 KiB rounding before allocating staging slab.
        size_t aligned_slab_sz = 0u;
        if (opts.slab_bytes > 0u) {
            if (opts.slab_bytes > (std::numeric_limits<size_t>::max() - (kSlabAlignBytes - 1u)) ||
                !detail::round_up_size_checked(opts.slab_bytes, kSlabAlignBytes, aligned_slab_sz)) {
                return false;
            }
        }

        int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
        if (opts.use_o_direct) {
            flags |= O_DIRECT;
            o_direct_active_ = true;
        }
#endif
        fd_ = ::open(path.c_str(), flags);
#if defined(__linux__) && defined(O_DIRECT)
        if (fd_ < 0 && opts.use_o_direct && opts.allow_o_direct_fallback &&
            (errno == EINVAL || errno == EOPNOTSUPP)) {
            o_direct_active_ = false;
            fd_              = ::open(path.c_str(), O_RDONLY);
        }
#endif
        if (fd_ < 0) {
            o_direct_active_ = false;
            return false;
        }

        struct stat st{};
        if (::fstat(fd_, &st) == 0 && st.st_size >= 0) {
            file_size_ = static_cast<uint64_t>(st.st_size);
        } else {
            file_size_ = 0u;
        }

        max_sqe_bytes_              = opts.max_sqe_bytes;
        cqe_wait_timeout_ms_        = opts.cqe_wait_timeout_ms;
        submit_retry_ms_            = opts.submit_retry_ms;
        probe_timeout_ms_           = opts.pad_probe_timeout_ms;
        enforce_o_direct_alignment_ = opts.enforce_o_direct_alignment;
        ring_poisoned_              = false;
        stats_                      = ReaderStats{};

        // Allocate 64 KiB-aligned staging slab (works identically on macOS and Linux).
        if (aligned_slab_sz > 0u) {
            void* mem = nullptr;
            if (::posix_memalign(&mem, kSlabAlignBytes, aligned_slab_sz) != 0 || !mem) {
                close_locked();
                return false;
            }
            std::memset(mem, 0, aligned_slab_sz);
            try {
                slab_owner_ = std::shared_ptr<void>(mem, [](void* p) noexcept { std::free(p); });
            } catch (...) {
                std::free(mem);
                close_locked();
                return false;
            }
            slab_       = mem;
            slab_bytes_ = aligned_slab_sz;
        }

        // Allocate dedicated 4 KiB-aligned scratch buffer for mod-8 dummy SQEs
        // (never overlaps caller slab_).
        {
            void* pad_mem = nullptr;
            if (::posix_memalign(&pad_mem, kPageBytes, kPageBytes) != 0 || !pad_mem) {
                close_locked();
                return false;
            }
            std::memset(pad_mem, 0, kPageBytes);
            try {
                pad_scratch_owner_ = std::shared_ptr<void>(pad_mem, [](void* p) noexcept { std::free(p); });
            } catch (...) {
                std::free(pad_mem);
                close_locked();
                return false;
            }
            pad_scratch_ = pad_mem;
        }

        if (cpu_dma_latency_zero_enabled_from_env()) {
            (void)dma_latency_guard_.acquire();
        }

#if defined(__linux__)
        if (opts.enable_io_uring) {
            const auto setup_ring = [&]() {
                uint32_t ring_flags = 0u;
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
                if (opts.single_issuer) {
                    ring_flags |= IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
                }
#endif
                if (!init_ring_locked(opts.ring_depth, ring_flags) && ring_flags != 0u) {
                    // Retry with default flags on older kernels that reject SINGLE_ISSUER/DEFER_TASKRUN.
                    (void)init_ring_locked(opts.ring_depth, 0u);
                }

                if (uring_ready_ && opts.register_staging_slab && slab_ && slab_bytes_ > 0u) {
                    if (pad_scratch_) {
                        struct iovec iovs[2]{};
                        iovs[0].iov_base = slab_;
                        iovs[0].iov_len  = slab_bytes_;
                        iovs[1].iov_base = pad_scratch_;
                        iovs[1].iov_len  = kPageBytes;
                        if (detail::sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs, 2u) == 0) {
                            bufs_registered_    = true;
                            pad_buf_registered_ = true;
                            pad_buf_index_      = 1u;
                        }
                    }
                    if (!bufs_registered_) {
                        struct iovec iov{};
                        iov.iov_base = slab_;
                        iov.iov_len  = slab_bytes_;
                        if (detail::sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, &iov, 1u) == 0) {
                            bufs_registered_ = true;
                        }
                    }
                }
            };
            setup_ring();

            const UringPadMode pad_mode = resolve_engram_uring_pad_mode(opts.pad_mod8_mode);
            if (uring_ready_ && pad_scratch_ && sq_entries_ >= kUringPadModulus &&
                file_size_ >= kPageBytes) {
                if (pad_mode == UringPadMode::On) {
                    pad_mod8_active_ = true;
                } else if (pad_mode == UringPadMode::Auto && o_direct_active_) {
                    probe_pad_mod8_locked();
                    if (ring_poisoned_) {
                        // The probe is only a measurement: a slow disk must not cost the reader.
                        // Start a fresh ring without padding (late probe reads only target pad_scratch_).
                        ring_poisoned_ = false;
                        setup_ring();
                    }
                }
            }
        }
#endif
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(io_mu_);
        close_locked();
    }

    bool is_open() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return fd_ >= 0;
    }

    bool is_o_direct() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return o_direct_active_;
    }

    bool using_io_uring() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return uring_ready_ && !ring_poisoned_;
    }

    bool is_ring_poisoned() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return ring_poisoned_;
    }

    bool buffers_registered() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return bufs_registered_;
    }

    bool pad_mod8_active() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return pad_mod8_active_;
    }

    bool pad_buffer_registered() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return pad_buf_registered_;
    }

    double probe_n4_us() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return probe_n4_us_;
    }

    double probe_n8_us() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return probe_n8_us_;
    }

    bool cpu_dma_latency_active() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return dma_latency_guard_.is_active();
    }

    uint64_t file_size() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return file_size_;
    }

    uint32_t max_sqe_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return max_sqe_bytes_;
    }

    uint32_t sq_entries() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return sq_entries_;
    }

    // P1-02: Lock io_mu_ in all public slab accessors; prefer acquire_slab_lease() across concurrent close/reopen.
    SlabLease acquire_slab_lease() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return SlabLease(slab_owner_, slab_bytes_);
    }
    void* slab_data() noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return slab_;
    }
    const void* slab_data() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return slab_;
    }
    size_t slab_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return slab_bytes_;
    }

    void* slab_slice(size_t byte_offset, size_t byte_len) noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (!slab_ || byte_len > slab_bytes_ || byte_offset > (slab_bytes_ - byte_len)) {
            return nullptr;
        }
        return static_cast<uint8_t*>(slab_) + byte_offset;
    }

    bool is_in_slab(const void* ptr, size_t len) const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return is_in_slab_locked(ptr, len);
    }

    ReaderStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return stats_;
    }

    void reset_stats() noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        stats_ = ReaderStats{};
    }

    // Keeps the slowest batch of all readers that share `sink`, in ns from submit to last completion.
    // Null, the default, takes no timestamps.
    void set_slowest_batch_sink(std::atomic<uint64_t>* sink) noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        slowest_batch_ns_ = sink;
    }

    // Submit a batch of 1..N read requests.
    // - Auto-splits any request > max_sqe_bytes (default 128 KiB MDTS).
    // - On Linux io_uring: assigns unique monotonic user_data per SQE, drains
    //   ALL submitted CQEs (retrying on EINTR/EAGAIN) before returning, verifies
    //   exact byte counts & absence of duplicates, and emits ARM64 `dmb osh`.
    // - On macOS or fallback: executes split segments via ::pread + DMA fence.
    // - Pass 18B: Optional `on_first_submit` callback fires immediately after the
    //   first io_uring SQE batch is submitted to the kernel (before CQE wait),
    //   allowing L14 NVMe submission to pipeline cleanly behind L1!
    using SubmitNotifyFn = void (*)(void*);

    bool read_batch(const ReadRequest* reqs,
                    uint32_t count,
                    ReadMode mode = ReadMode::Auto,
                    SubmitNotifyFn on_first_submit = nullptr,
                    void* on_first_submit_ctx = nullptr) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (fd_ < 0 || ring_poisoned_ || async_open_ != 0u) return false;
        if (count == 0u) {
            if (on_first_submit) on_first_submit(on_first_submit_ctx);
            return true;
        }
        if (!reqs) return false;

        if (!split_checked_locked(reqs, count)) return false;
        const size_t total_segs = segments_scratch_.size();
        if (total_segs == 0u) return true;

        uint32_t non_empty_reqs = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (reqs[i].byte_len > 0u) ++non_empty_reqs;
        }
        const uint64_t split_extra = (total_segs > non_empty_reqs)
                                         ? static_cast<uint64_t>(total_segs - non_empty_reqs)
                                         : 0u;

        const uint64_t t_submit = slowest_batch_ns_ ? engram_stall::now_ns() : 0u;
        bool ok = false;
        if (mode == ReadMode::Pread) {
            if (on_first_submit) on_first_submit(on_first_submit_ctx);
            ok = read_segments_pread_locked(segments_scratch_);
        } else {
#if defined(__linux__)
            if (uring_ready_) {
                if (mode == ReadMode::UringReadFixed) {
                    if (!bufs_registered_) return false;
                    for (const auto& seg : segments_scratch_) {
                        if (!is_in_slab_locked(seg.dst_buf, seg.byte_len)) return false;
                    }
                }
                ok = read_segments_uring_locked(segments_scratch_, mode, on_first_submit, on_first_submit_ctx);
            } else {
                if (mode == ReadMode::UringRead || mode == ReadMode::UringReadFixed) {
                    return false;
                }
                if (on_first_submit) on_first_submit(on_first_submit_ctx);
                ok = read_segments_pread_locked(segments_scratch_);
            }
#else
            if (mode == ReadMode::UringRead || mode == ReadMode::UringReadFixed) {
                return false;
            }
            if (on_first_submit) on_first_submit(on_first_submit_ctx);
            ok = read_segments_pread_locked(segments_scratch_);
#endif
        }

        if (slowest_batch_ns_) engram_stall::store_max(*slowest_batch_ns_, engram_stall::now_ns() - t_submit);

        if (ok) {
            host_to_gpu_dma_fence();
            ++stats_.batches_completed;
            stats_.requests_completed += non_empty_reqs;
            stats_.mdts_splits += split_extra;
            stats_.last_batch_segments = static_cast<uint64_t>(total_segs);
        }
        return ok;
    }

    bool read_one(uint64_t file_offset, void* dst_buf, uint32_t byte_len, ReadMode mode = ReadMode::Auto) {
        ReadRequest req{file_offset, dst_buf, byte_len};
        return read_batch(&req, 1u, mode);
    }

    // ---- Overlapped batches (DS41_ENGRAM_DRAFT_PF_INFLIGHT) ----
    // Up to kMaxAsyncBatches read batches in flight on one ring, one per slot. submit_async() and
    // poll_async() never wait for the drive. A batch is Done only when every one of its reads came back
    // with its full length. Until poll_async() or wait_async() has returned Done or Failed, its
    // destination belongs to the drive. read_batch() is refused while a slot is taken: give this a
    // reader of its own. Calls may come from different threads, but one at a time per slot.
    static constexpr uint32_t kMaxAsyncBatches = 4u;
    enum class AsyncState { Idle, Pending, Done, Failed };

    // True when reads really overlap. Otherwise submit_async() reads everything before it returns.
    bool supports_async() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
#if defined(__linux__)
        // DEFER_TASKRUN and the like post completions only inside io_uring_enter(), which polling never calls.
        return uring_ready_ && !ring_poisoned_ && params_.flags == 0u;
#else
        return false;
#endif
    }

    // False: nothing was submitted and the destinations are untouched.
    bool submit_async(uint32_t slot, const ReadRequest* reqs, uint32_t count) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (slot >= kMaxAsyncBatches || fd_ < 0 || ring_poisoned_ || !reqs || count == 0u) return false;
        AsyncBatch& b = async_[slot];
        if (b.state != AsyncState::Idle) return false;
        if (!split_checked_locked(reqs, count) || segments_scratch_.empty()) return false;
        b.requests = count;
#if defined(__linux__)
        if (uring_ready_) return submit_async_uring_locked(b);
#endif
        const bool ok = read_segments_pread_locked(segments_scratch_);
        if (ok) finish_async_stats_locked(b);
        b.state = ok ? AsyncState::Done : AsyncState::Failed;
        ++async_open_;
        return true;
    }

    // Done and Failed are returned once and free the slot. Idle: no such batch (or the reader was closed).
    AsyncState poll_async(uint32_t slot) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (slot >= kMaxAsyncBatches) return AsyncState::Idle;
        AsyncBatch& b = async_[slot];
#if defined(__linux__)
        if (b.state == AsyncState::Pending) {
            if (!reap_async_locked() ||
                (b.state == AsyncState::Pending && std::chrono::steady_clock::now() >= b.deadline)) {
                poison_async_locked();
            }
        }
#endif
        return take_async_locked(b);
    }

    // As poll_async(), but waits for the batch, at most until its completion deadline.
    AsyncState wait_async(uint32_t slot) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (slot >= kMaxAsyncBatches) return AsyncState::Idle;
        AsyncBatch& b = async_[slot];
#if defined(__linux__)
        wait_async_locked(b);
#endif
        return take_async_locked(b);
    }

private:
    struct AsyncBatch {
        AsyncState state    = AsyncState::Idle;
        bool       io_error = false; // a read failed or was short, or not every read could be submitted
        uint32_t   requests = 0u;
        uint32_t   sqes     = 0u;    // submitted, including padding
        uint64_t   base_id  = 0u;
        uint64_t   bytes    = 0u;
        std::chrono::steady_clock::time_point deadline{};
        detail::CqeBatchTracker tracker;
    };

    AsyncState take_async_locked(AsyncBatch& b) noexcept {
        const AsyncState st = b.state;
        if (st == AsyncState::Done || st == AsyncState::Failed) {
            b.state = AsyncState::Idle;
            --async_open_;
        }
        return st;
    }

    void finish_async_stats_locked(const AsyncBatch& b) noexcept {
        host_to_gpu_dma_fence();
        ++stats_.batches_completed;
        stats_.requests_completed += b.requests;
    }

    // Checks a batch and splits it into segments_scratch_. Shared by read_batch() and submit_async().
    bool split_checked_locked(const ReadRequest* reqs, uint32_t count) {
        // Reject ANY request partially overlapping the registered slab (starts inside & ends outside,
        // or starts before & ends inside / encloses slab) across ALL modes before splitting!
        for (uint32_t i = 0u; i < count; ++i) {
            if (reqs[i].byte_len == 0u) continue;
            if (!reqs[i].dst_buf) return false;
            if (overlaps_slab_partially_locked(reqs[i].dst_buf, reqs[i].byte_len)) {
                return false;
            }
        }

        // P1-01: Validate 4 KiB O_DIRECT alignment before splitting or submitting.
        if (o_direct_active_ || enforce_o_direct_alignment_) {
            if (!validate_o_direct_requests(reqs, count)) {
                return false;
            }
        }

        if (!split_requests_for_mdts(reqs, count, max_sqe_bytes_, segments_scratch_)) {
            return false;
        }

        if (o_direct_active_ || enforce_o_direct_alignment_) {
            for (const auto& seg : segments_scratch_) {
                if (!is_o_direct_aligned(seg.file_offset, seg.dst_buf, seg.byte_len)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool is_in_slab_locked(const void* ptr, size_t len) const noexcept {
        if (!slab_ || !ptr || len > slab_bytes_) return false;
        const auto base = reinterpret_cast<uintptr_t>(slab_);
        const auto p    = reinterpret_cast<uintptr_t>(ptr);
        if (p < base) return false;
        const uintptr_t off = p - base;
        return off <= (slab_bytes_ - len);
    }

    bool overlaps_slab_partially_locked(const void* ptr, size_t len) const noexcept {
        if (!slab_ || slab_bytes_ == 0u || !ptr || len == 0u) return false;
        const uintptr_t slab_start = reinterpret_cast<uintptr_t>(slab_);
        const uintptr_t slab_end   = slab_start + slab_bytes_;
        const uintptr_t req_start  = reinterpret_cast<uintptr_t>(ptr);
        if (len > (std::numeric_limits<uintptr_t>::max() - req_start)) return true;
        const uintptr_t req_end = req_start + len;
        const bool overlaps  = (req_start < slab_end) && (slab_start < req_end);
        const bool contained = (req_start >= slab_start) && (req_end <= slab_end);
        return overlaps && !contained;
    }

    bool read_segments_pread_locked(const std::vector<ReadSegment>& segs) {
        uint64_t batch_bytes = 0u;
        for (const auto& seg : segs) {
            uint32_t done = 0u;
            auto*    dst  = static_cast<uint8_t*>(seg.dst_buf);
            while (done < seg.byte_len) {
                const ssize_t r = ::pread(fd_,
                                          dst + done,
                                          static_cast<size_t>(seg.byte_len - done),
                                          static_cast<off_t>(seg.file_offset + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false; // Unexpected EOF
                done += static_cast<uint32_t>(r);
            }
            ++stats_.pread_ops;
            batch_bytes += seg.byte_len;
        }
        stats_.bytes_read += batch_bytes;
        return true;
    }

#if defined(__linux__)
    bool init_ring_locked(uint32_t entries, uint32_t flags) {
        close_ring_locked();
        std::memset(&params_, 0, sizeof(params_));
        params_.flags = flags;
        ring_fd_      = detail::sys_io_uring_setup(entries, &params_);
        if (ring_fd_ < 0) {
            ring_fd_ = -1;
            return false;
        }

        sq_ring_sz_ = params_.sq_off.array + params_.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = params_.cq_off.cqes + params_.cq_entries * sizeof(struct io_uring_cqe);
        if (params_.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz_ > sq_ring_sz_) sq_ring_sz_ = cq_ring_sz_;
            cq_ring_sz_ = sq_ring_sz_;
        }

        sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            sq_ptr_ = nullptr;
            close_ring_locked();
            return false;
        }

        if (params_.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cq_ptr_ = nullptr;
                close_ring_locked();
                return false;
            }
        }

        sqes_sz_ = params_.sq_entries * sizeof(struct io_uring_sqe);
        sqes_    = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            close_ring_locked();
            return false;
        }

        auto* sqb = static_cast<uint8_t*>(sq_ptr_);
        auto* cqb = static_cast<uint8_t*>(cq_ptr_);

        sq_head_  = reinterpret_cast<uint32_t*>(sqb + params_.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sqb + params_.sq_off.tail);
        sq_mask_  = *reinterpret_cast<uint32_t*>(sqb + params_.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(sqb + params_.sq_off.array);

        cq_head_ = reinterpret_cast<uint32_t*>(cqb + params_.cq_off.head);
        cq_tail_ = reinterpret_cast<uint32_t*>(cqb + params_.cq_off.tail);
        cq_mask_ = *reinterpret_cast<uint32_t*>(cqb + params_.cq_off.ring_mask);
        cqes_    = reinterpret_cast<struct io_uring_cqe*>(cqb + params_.cq_off.cqes);

        sq_entries_    = params_.sq_entries;
        sq_local_tail_ = *sq_tail_;
        uring_ready_   = true;
        return true;
    }

    void close_ring_locked(bool skip_buf_unreg = false) {
        if ((bufs_registered_ || pad_buf_registered_) && ring_fd_ >= 0) {
            if (!skip_buf_unreg) {
                (void)detail::sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            }
            bufs_registered_    = false;
            pad_buf_registered_ = false;
            pad_buf_index_      = 0u;
        }
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) {
            ::munmap(cq_ptr_, cq_ring_sz_);
        }
        cq_ptr_ = nullptr;
        if (sq_ptr_) {
            ::munmap(sq_ptr_, sq_ring_sz_);
            sq_ptr_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        sq_head_       = nullptr;
        sq_tail_       = nullptr;
        sq_array_      = nullptr;
        cq_head_       = nullptr;
        cq_tail_       = nullptr;
        cqes_          = nullptr;
        sq_mask_       = 0u;
        cq_mask_       = 0u;
        sq_entries_    = 0u;
        sq_local_tail_ = 0u;
        uring_ready_   = false;
    }

    // Submits `n` dummy 4 KiB reads from offset 0 into `pad_scratch_` tagged with kPadTag
    // and returns elapsed wall time in microseconds. Used once at open() for auto-probing.
    bool probe_dummy_batch_us_locked(uint32_t n, double& elapsed_us) {
        if (!uring_ready_ || ring_poisoned_ || ring_fd_ < 0 || !pad_scratch_ ||
            n == 0u || n > sq_entries_ || file_size_ < kPageBytes) {
            return false;
        }

        const uint32_t sq_head_snap = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if ((sq_local_tail_ - sq_head_snap) + n > sq_entries_) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t idx = sq_local_tail_ & sq_mask_;
            sq_array_[idx]     = idx;
            struct io_uring_sqe* sqe = &sqes_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode    = pad_buf_registered_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd        = fd_;
            sqe->off       = 0u;
            sqe->addr      = reinterpret_cast<uint64_t>(pad_scratch_);
            sqe->len       = static_cast<uint32_t>(kPageBytes);
            sqe->buf_index = pad_buf_registered_ ? pad_buf_index_ : 0u;
            sqe->user_data = kPadTag;
            ++sq_local_tail_;
        }
        __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);

        uint32_t to_submit         = n;
        uint32_t submitted_total   = 0u;
        uint32_t reaped_total      = 0u;
        bool     all_ok            = true;
        bool     ext_arg_supported = true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(probe_timeout_ms_);

        auto reap_probe = [&]() {
            uint32_t head       = *cq_head_;
            const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (head != tail) {
                const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                if (cqe.user_data != kPadTag || cqe.res != static_cast<int32_t>(kPageBytes)) {
                    all_ok = false;
                }
                ++reaped_total;
                ++head;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        };

        while (to_submit > 0u || reaped_total < submitted_total) {
            reap_probe();
            if (to_submit == 0u && reaped_total >= submitted_total) break;

            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                all_ok = false;
                break;
            }
            int64_t rem_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
            if (rem_ns < 1000000LL) rem_ns = 1000000LL;

            const uint32_t want_complete =
                (to_submit > 0u) ? ((submitted_total == 0u) ? to_submit : 0u)
                                 : (submitted_total - reaped_total);
            const uint32_t enter_flags = (want_complete > 0u) ? IORING_ENTER_GETEVENTS : 0u;

            int rc = -1;
#if defined(IORING_ENTER_EXT_ARG)
            if (want_complete > 0u && ext_arg_supported) {
                rc = detail::sys_io_uring_enter_timeout(
                    ring_fd_, to_submit, want_complete, enter_flags, rem_ns);
                if (rc < 0 && errno == EINVAL) {
                    ext_arg_supported = false;
                    rc = detail::sys_io_uring_enter(
                        ring_fd_, to_submit, want_complete, enter_flags, nullptr);
                }
            } else
#endif
            {
                rc = detail::sys_io_uring_enter(
                    ring_fd_, to_submit, want_complete, enter_flags, nullptr);
            }
            if (rc < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
                all_ok = false;
                if (to_submit > 0u) {
                    const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                    const uint32_t consumed    = cur_sq_head - sq_head_snap;
                    if (consumed > submitted_total && consumed <= n) {
                        submitted_total = consumed;
                    }
                    to_submit = 0u;
                    continue;
                }
                break;
            }
            if (to_submit > 0u) {
                uint32_t s = static_cast<uint32_t>(rc);
                if (s > to_submit) s = to_submit;
                submitted_total += s;
                to_submit -= s;
                if (s == 0u && to_submit > 0u) {
                    all_ok    = false;
                    to_submit = 0u;
                }
            }
            reap_probe();
        }
        const auto t1 = std::chrono::steady_clock::now();

        if (submitted_total < n || reaped_total != submitted_total) {
            const bool unresolved = (reaped_total != submitted_total);
            ring_poisoned_        = true;
            close_ring_locked(unresolved);
            if (unresolved) {
                // Probe reads only write to pad_scratch_, so the staging slab stays usable.
                if (pad_scratch_owner_) {
                    detail::retain_unresolved_dma_slab(std::move(pad_scratch_owner_));
                }
                pad_scratch_ = nullptr;
            }
            return false;
        }
        if (!all_ok) return false;
        elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return true;
    }

    // Auto-probe (~1.6-2.0 ms at open()): compare median t(n=4) vs t(n=8) dummy 4 KiB
    // O_DIRECT io_uring reads at offset 0. Runs 3 warmup batches to guarantee PS0 wakeup
    // on cold SSDs before sampling, then enables mod-8 SQE padding when
    // t(n=4) > 2.5 * t(n=8) && t(n=4) > 80 us (Samsung OEM NVMe IRQ-coalescing cliff).
    void probe_pad_mod8_locked() {
        double warmup_us = 0.0;
        for (int w = 0; w < 3; ++w) {
            if (!probe_dummy_batch_us_locked(8u, warmup_us)) {
                return;
            }
        }
        constexpr int kTrials = 5;
        double        n4_samples[kTrials]{};
        double        n8_samples[kTrials]{};
        for (int i = 0; i < kTrials; ++i) {
            if (!probe_dummy_batch_us_locked(4u, n4_samples[i])) return;
            if (!probe_dummy_batch_us_locked(8u, n8_samples[i])) return;
        }
        std::sort(n4_samples, n4_samples + kTrials);
        std::sort(n8_samples, n8_samples + kTrials);
        probe_n4_us_ = n4_samples[kTrials / 2];
        probe_n8_us_ = n8_samples[kTrials / 2];
        if (should_enable_pad_mod8(probe_n4_us_, probe_n8_us_)) {
            pad_mod8_active_ = true;
            std::fprintf(stderr,
                         "[engram_uring] mod-8 IRQ-coalescing pad auto-enabled (n4=%.1fus vs n8=%.1fus)\n",
                         probe_n4_us_, probe_n8_us_);
        }
    }

    bool read_segments_uring_locked(const std::vector<ReadSegment>& segs,
                                    ReadMode mode,
                                    SubmitNotifyFn on_first_submit = nullptr,
                                    void* on_first_submit_ctx = nullptr) {
        if (ring_poisoned_ || !uring_ready_ || ring_fd_ < 0) return false;

        bool   ok              = true;
        bool   submit_cb_fired = false;
        size_t offset          = 0u;

        while (offset < segs.size() && ok) {
            const uint32_t chunk = static_cast<uint32_t>(
                std::min<size_t>(segs.size() - offset, static_cast<size_t>(sq_entries_)));

            // Keep monotonic real user_data IDs strictly below kPadTag (1ULL << 63).
            if (next_user_data_ >= (kPadTag - static_cast<uint64_t>(sq_entries_) - 2u)) {
                next_user_data_ = 0u;
            }
            const uint64_t base_id         = next_user_data_ + 1u;
            uint32_t       real_prepared   = 0u;
            uint32_t       pad_prepared    = 0u;
            uint64_t       chunk_fixed     = 0u;
            uint64_t       chunk_non_fixed = 0u;

            const uint32_t want_pad = (pad_mod8_active_ && pad_scratch_ && file_size_ >= kPageBytes)
                                          ? pad_count_mod8(chunk, sq_entries_)
                                          : 0u;

            cqe_tracker_.reset(base_id, chunk, want_pad);

            // Populate SQEs using local tail first; publish sq_tail_ ONCE with
            // ARM64 release ordering after all SQE fields are written.
            const uint32_t sq_head_snap = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            for (uint32_t i = 0u; i < chunk; ++i) {
                if ((sq_local_tail_ - sq_head_snap) >= sq_entries_) {
                    ok = false;
                    break;
                }
                const ReadSegment& seg = segs[offset + i];
                const uint32_t     idx = sq_local_tail_ & sq_mask_;
                sq_array_[idx]         = idx;

                struct io_uring_sqe* sqe = &sqes_[idx];
                std::memset(sqe, 0, sizeof(*sqe));

                const bool use_fixed =
                    (mode == ReadMode::UringReadFixed) ||
                    (mode == ReadMode::Auto && bufs_registered_ && is_in_slab_locked(seg.dst_buf, seg.byte_len));

                sqe->opcode    = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe->fd        = fd_;
                sqe->off       = seg.file_offset;
                sqe->addr      = reinterpret_cast<uint64_t>(seg.dst_buf);
                sqe->len       = seg.byte_len;
                sqe->buf_index = use_fixed ? 0u : 0u;
                sqe->user_data = base_id + i;

                cqe_tracker_.set_expected_len(i, seg.byte_len);
                ++sq_local_tail_;
                ++real_prepared;
                if (use_fixed) {
                    ++chunk_fixed;
                } else {
                    ++chunk_non_fixed;
                }
            }
            next_user_data_ += real_prepared;

            if (real_prepared == 0u) {
                ok = false;
                break;
            }

            // Mod-8 SQE padding: append dummy 4 KiB reads at offset 0 into dedicated pad_scratch_
            // tagged with kPadTag so Samsung OEM NVMe fires immediate coalesced IRQ.
            if (ok && real_prepared == chunk && want_pad > 0u &&
                ((sq_local_tail_ - sq_head_snap) + want_pad <= sq_entries_)) {
                const bool pad_use_fixed = (mode != ReadMode::UringRead) && pad_buf_registered_;
                for (uint32_t p = 0u; p < want_pad; ++p) {
                    const uint32_t idx = sq_local_tail_ & sq_mask_;
                    sq_array_[idx]     = idx;

                    struct io_uring_sqe* sqe = &sqes_[idx];
                    std::memset(sqe, 0, sizeof(*sqe));

                    sqe->opcode    = pad_use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
                    sqe->fd        = fd_;
                    sqe->off       = 0u;
                    sqe->addr      = reinterpret_cast<uint64_t>(pad_scratch_);
                    sqe->len       = static_cast<uint32_t>(kPageBytes);
                    sqe->buf_index = pad_use_fixed ? pad_buf_index_ : 0u;
                    sqe->user_data = kPadTag;

                    ++sq_local_tail_;
                    ++pad_prepared;
                }
            }
            cqe_tracker_.set_expected_pad(pad_prepared);
            const uint32_t total_prepared = real_prepared + pad_prepared;

            // Release-store sq_tail_ so every SQE field write happens-before kernel sees sq_tail_.
            __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);

            uint32_t to_submit         = total_prepared;
            uint32_t submitted_total   = 0u;
            uint64_t chunk_bytes       = 0u;
            bool     submit_failed     = false;
            bool     fatal_drain_error = false;
            static constexpr uint64_t kCancelUserData = std::numeric_limits<uint64_t>::max();

            auto real_submitted_count = [&]() noexcept -> uint32_t {
                return (submitted_total < real_prepared) ? submitted_total : real_prepared;
            };
            auto pad_submitted_count = [&]() noexcept -> uint32_t {
                return (submitted_total > real_prepared) ? (submitted_total - real_prepared) : 0u;
            };

            // 512-entry reapReady split (MiaAI-Lab 0048 / TensorFold espa_expert_stream):
            // advances cq_head_ in <= 512-entry slices so kernel CQ head never starves on deep bursts.
            auto reap_available = [&](bool ignore_cancel_tag) {
                while (true) {
                    uint32_t head       = *cq_head_;
                    const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                    if (head == tail) break;
                    uint32_t reaped = 0u;
                    while (head != tail && reaped < kReapReadyMaxBatch) {
                        const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                        if (!(ignore_cancel_tag && cqe.user_data == kCancelUserData)) {
                            const auto outcome = cqe_tracker_.record_cqe(cqe.user_data, cqe.res, chunk_bytes);
                            if (outcome != detail::CqeBatchTracker::CqeOutcome::MatchedOk &&
                                outcome != detail::CqeBatchTracker::CqeOutcome::PadIgnored) {
                                ok = false;
                            }
                        }
                        ++head;
                        ++reaped;
                    }
                    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                    if (reaped < kReapReadyMaxBatch) break;
                }
            };

            auto cancel_and_quiesce = [&]() {
                // Reconcile any SQEs consumed by the kernel before an error/timeout return,
                // and retract unsubmitted SQEs from sq_tail_ so submitting cancel SQEs never
                // starts reads that the kernel had not yet consumed.
                const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                const uint32_t consumed    = cur_sq_head - sq_head_snap;
                if (consumed > submitted_total && consumed <= total_prepared) {
                    submitted_total = consumed;
                }
                if (sq_local_tail_ != cur_sq_head) {
                    sq_local_tail_ = cur_sq_head;
                    __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);
                }
                const uint32_t real_sub = real_submitted_count();
                const uint32_t pad_sub  = pad_submitted_count();
                if (ring_fd_ < 0 || cqe_tracker_.all_seen(real_sub, pad_sub)) return;
#if defined(IORING_ASYNC_CANCEL_ALL)
                uint32_t cancel_prepared = 0u;
                for (uint32_t i = 0u; i < real_sub; ++i) {
                    if (cqe_tracker_.is_seen(i)) continue;
                    if ((sq_local_tail_ - cur_sq_head) >= sq_entries_) break;
                    const uint32_t idx = sq_local_tail_ & sq_mask_;
                    sq_array_[idx]     = idx;
                    struct io_uring_sqe* sqe = &sqes_[idx];
                    std::memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode    = IORING_OP_ASYNC_CANCEL;
                    sqe->addr      = base_id + i;
                    sqe->user_data = kCancelUserData;
                    ++sq_local_tail_;
                    ++cancel_prepared;
                }
                if (pad_sub > cqe_tracker_.pad_reaped() && (sq_local_tail_ - cur_sq_head) < sq_entries_) {
                    const uint32_t idx = sq_local_tail_ & sq_mask_;
                    sq_array_[idx]     = idx;
                    struct io_uring_sqe* sqe = &sqes_[idx];
                    std::memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode       = IORING_OP_ASYNC_CANCEL;
                    sqe->addr         = kPadTag;
                    sqe->cancel_flags = IORING_ASYNC_CANCEL_ALL;
                    sqe->user_data    = kCancelUserData;
                    ++sq_local_tail_;
                    ++cancel_prepared;
                }
                if (cancel_prepared > 0u) {
                    __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);
                    (void)detail::sys_io_uring_enter(ring_fd_, cancel_prepared, 0u, 0u, nullptr);
                }
#endif
                for (int attempt = 0; attempt < 64 && !cqe_tracker_.all_seen(real_sub, pad_sub); ++attempt) {
                    (void)detail::sys_io_uring_enter(ring_fd_, 0u, 0u, IORING_ENTER_GETEVENTS, nullptr);
                    reap_available(true);
                    if (cqe_tracker_.all_seen(real_sub, pad_sub)) break;
                    if (attempt < 16) {
                        std::this_thread::yield();
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
            };

            // CRITICAL (P0-09 + P1-9): Track EVERY submitted real SQE ID independently and
            // drain ALL submitted pad SQEs (`kPadTag`) before returning so zero DMA stays
            // in-flight and zero stale CQEs leak into subsequent batches.
            // Enforce a bounded completion wait deadline (`cqe_wait_timeout_ms`, default 15s) via
            // IORING_ENTER_EXT_ARG + steady_clock budget so a stalled NVMe request fails closed
            // cleanly instead of hanging forever.
            const uint32_t wait_timeout_ms = engram_uring_timeout_ms_from_env(cqe_wait_timeout_ms_);
            const auto wait_deadline = (wait_timeout_ms > 0u)
                ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_timeout_ms))
                : std::chrono::steady_clock::time_point::max();
            bool ext_arg_supported = true;
            while (to_submit > 0u || cqe_tracker_.total_completed() < submitted_total) {
                reap_available(false);
                if (cqe_tracker_.poison_required()) {
                    ok                = false;
                    fatal_drain_error = true;
                    to_submit         = 0u;
                    cancel_and_quiesce();
                    break;
                }
                if (to_submit == 0u && cqe_tracker_.total_completed() >= submitted_total) break;

                int64_t rem_ns = 0;
                if (wait_timeout_ms > 0u) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= wait_deadline) {
                        ok                = false;
                        fatal_drain_error = true;
                        ring_poisoned_    = true;
                        ++stats_.wait_timeouts;
                        to_submit         = 0u;
                        cancel_and_quiesce();
                        break;
                    }
                    rem_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(wait_deadline - now).count();
                    if (rem_ns < 1000000LL) rem_ns = 1000000LL; // >= 1 ms floor
                }

                uint32_t want_complete = 0u;
                uint32_t enter_flags   = 0u;
                if (to_submit > 0u) {
                    // Pass 18B: If caller requested submit-pipelined notification and it has not
                    // fired yet, issue submit-only FIRST so L1 SQEs queue ahead of L14, fire callback,
                    // then enter GETEVENTS on the next iteration!
                    const bool split_for_cb = (on_first_submit != nullptr && !submit_cb_fired && submitted_total == 0u);
                    want_complete = (!split_for_cb && submitted_total == 0u) ? to_submit : 0u;
                    enter_flags   = (want_complete > 0u) ? IORING_ENTER_GETEVENTS : 0u;
                } else {
                    want_complete = submitted_total - cqe_tracker_.total_completed();
                    enter_flags   = IORING_ENTER_GETEVENTS;
                }

                int rc = -1;
#if defined(IORING_ENTER_EXT_ARG)
                if (wait_timeout_ms > 0u && want_complete > 0u && ext_arg_supported) {
                    rc = detail::sys_io_uring_enter_timeout(
                        ring_fd_, to_submit, want_complete, enter_flags, rem_ns);
                    if (rc < 0 && errno == EINVAL) {
                        // Older kernel without IORING_ENTER_EXT_ARG: fall back cleanly
                        ext_arg_supported = false;
                        rc = detail::sys_io_uring_enter(
                            ring_fd_, to_submit, want_complete, enter_flags, nullptr);
                    }
                } else
#endif
                {
                    rc = detail::sys_io_uring_enter(
                        ring_fd_, to_submit, want_complete, enter_flags, nullptr);
                }
                if (rc < 0) {
                    if (errno == ETIME) {
                        reap_available(false);
                        if (to_submit == 0u && cqe_tracker_.total_completed() >= submitted_total) break;
                        ok                = false;
                        fatal_drain_error = true;
                        ring_poisoned_    = true;
                        ++stats_.wait_timeouts;
                        to_submit         = 0u;
                        cancel_and_quiesce();
                        break;
                    }
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EBUSY) {
                        // Bounded backoff on EAGAIN/EBUSY (respects wait_deadline / 30 s flushSq cap).
                        if (wait_timeout_ms == 0u) {
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        } else {
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                        continue;
                    }
                    ok = false;
                    if (to_submit > 0u) {
                        // Reconcile any SQEs already consumed by kernel before stopping submission.
                        const uint32_t cur_sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                        const uint32_t consumed    = cur_sq_head - sq_head_snap;
                        if (consumed > submitted_total && consumed <= total_prepared) {
                            submitted_total = consumed;
                        }
                        submit_failed = true;
                        to_submit     = 0u; // Stop submitting; continue draining submitted_total CQEs!
                        continue;
                    }
                    // Non-retryable fatal error while CQEs remain outstanding -> cancel, quiesce & poison.
                    fatal_drain_error = true;
                    ring_poisoned_    = true;
                    cancel_and_quiesce();
                    break;
                }

                if (to_submit > 0u) {
                    uint32_t s = static_cast<uint32_t>(rc);
                    if (s > to_submit) s = to_submit;
                    submitted_total += s;
                    to_submit -= s;
                    if (on_first_submit && !submit_cb_fired && submitted_total > 0u) {
                        submit_cb_fired = true;
                        on_first_submit(on_first_submit_ctx);
                    }
                    if (s == 0u && to_submit > 0u) {
                        ok            = false;
                        submit_failed = true;
                        to_submit     = 0u;
                    }
                }
                reap_available(false);
            }

            const uint32_t real_submitted = real_submitted_count();
            const uint32_t pad_submitted  = pad_submitted_count();

            stats_.sqes_submitted     += submitted_total;
            stats_.cqes_reaped        += cqe_tracker_.total_reaped();
            stats_.pad_sqes_submitted += pad_submitted;
            stats_.pad_cqes_ignored   += cqe_tracker_.pad_reaped();
            if (pad_submitted > 0u) ++stats_.pad_batches;
            stats_.bytes_read         += chunk_bytes;
            stats_.fixed_sqes         += chunk_fixed;
            stats_.non_fixed_sqes     += chunk_non_fixed;
            stats_.last_user_data      = next_user_data_;

            const bool all_matched = cqe_tracker_.all_seen(real_submitted, pad_submitted);
            if (!all_matched || submitted_total < total_prepared ||
                cqe_tracker_.poison_required() || fatal_drain_error) {
                ok = false;
            }

            // P0-09: NEVER reuse a ring that had partial submit, unexpected/duplicate CQEs,
            // unresolved completions, or a fatal drain error. Mark ring_poisoned_ and tear down!
            // If unresolved CQEs remain after bounded cancel/quiesce, retain the staging slab
            // and pad scratch buffer (never std::free while kernel DMA could still write!).
            if (submitted_total < total_prepared || submit_failed || fatal_drain_error ||
                cqe_tracker_.poison_required() || !all_matched) {
                const bool unresolved = !all_matched;
                ring_poisoned_        = true;
                close_ring_locked(unresolved);
                if (unresolved) {
                    if (slab_owner_) {
                        detail::retain_unresolved_dma_slab(std::move(slab_owner_));
                    }
                    slab_       = nullptr;
                    slab_bytes_ = 0u;
                    if (pad_scratch_owner_) {
                        detail::retain_unresolved_dma_slab(std::move(pad_scratch_owner_));
                    }
                    pad_scratch_ = nullptr;
                }
                break;
            }

            offset += real_prepared;
        }
        return ok;
    }

    // Queues segments_scratch_ and returns without waiting. All reads in flight, padding included, stay
    // within the submission ring, so the completion ring (twice that size) cannot overflow.
    bool submit_async_uring_locked(AsyncBatch& b) {
        const size_t segs = segments_scratch_.size();
        if (params_.flags != 0u || ring_fd_ < 0 || segs > sq_entries_) return false;
        const uint32_t n   = static_cast<uint32_t>(segs);
        const uint32_t pad = (pad_mod8_active_ && pad_scratch_ && file_size_ >= kPageBytes)
                                 ? pad_count_mod8(n, sq_entries_) : 0u;
        const uint32_t total = n + pad;
        const uint32_t head0 = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (total > sq_entries_ - async_inflight_ || head0 != sq_local_tail_) return false;
        if (next_user_data_ >= kPadTag - total - 2u) {
            if (async_inflight_ != 0u) return false;
            next_user_data_ = 0u;
        }

        b.base_id = next_user_data_ + 1u;
        b.tracker.reset(b.base_id, total); // may allocate: before anything is queued
        uint32_t fixed = 0u;
        for (uint32_t i = 0u; i < total; ++i) {
            const bool     is_pad = i >= n;
            void* const    dst    = is_pad ? pad_scratch_ : segments_scratch_[i].dst_buf;
            const uint32_t len    = is_pad ? static_cast<uint32_t>(kPageBytes) : segments_scratch_[i].byte_len;
            const bool use_fixed  = is_pad ? pad_buf_registered_ : (bufs_registered_ && is_in_slab_locked(dst, len));
            const uint32_t idx    = sq_local_tail_++ & sq_mask_;
            sq_array_[idx]        = idx;
            struct io_uring_sqe* sqe = &sqes_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode    = use_fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd        = fd_;
            sqe->off       = is_pad ? 0u : segments_scratch_[i].file_offset;
            sqe->addr      = reinterpret_cast<uint64_t>(dst);
            sqe->len       = len;
            sqe->buf_index = (is_pad && use_fixed) ? pad_buf_index_ : 0u;
            sqe->user_data = b.base_id + i;
            b.tracker.set_expected_len(i, len);
            if (use_fixed && !is_pad) ++fixed;
        }
        __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);

        // The kernel takes entries only inside this call (no SQPOLL), so its head says how many it has.
        // 30 s bounded flushSq() backoff on EAGAIN/EBUSY (MiaAI-Lab 0048/0113).
        uint32_t taken = 0u;
        const auto flush_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(submit_retry_ms_);
        for (uint32_t attempt = 0u; taken < total; ++attempt) {
            const int rc  = detail::sys_io_uring_enter(ring_fd_, total - taken, 0u, 0u, nullptr);
            const int err = rc < 0 ? errno : 0;
            taken = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) - head0;
            if (taken >= total) break;
            if (rc == 0 || (rc < 0 && err != EINTR && err != EAGAIN && err != EBUSY)) break;
            if (rc < 0) {
                if (std::chrono::steady_clock::now() >= flush_deadline) break;
                if (attempt < 64u) std::this_thread::yield();
                else if (attempt < 256u) std::this_thread::sleep_for(std::chrono::microseconds(50));
                else std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
        }
        if (taken < total) { // take the rest back
            sq_local_tail_ = head0 + taken;
            __atomic_store_n(sq_tail_, sq_local_tail_, __ATOMIC_RELEASE);
            if (taken == 0u) return false;
        }

        const uint32_t timeout_ms = engram_uring_timeout_ms_from_env(cqe_wait_timeout_ms_);
        b.deadline = timeout_ms > 0u ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
                                     : std::chrono::steady_clock::time_point::max();
        b.sqes     = taken;
        b.bytes    = 0u;
        b.io_error = taken < total;
        b.state    = AsyncState::Pending;
        ++async_open_;
        async_inflight_ += taken;
        next_user_data_ += total;
        stats_.sqes_submitted     += taken;
        stats_.fixed_sqes         += fixed;
        stats_.non_fixed_sqes     += n - fixed;
        stats_.pad_sqes_submitted += taken > n ? taken - n : 0u;
        if (pad > 0u) ++stats_.pad_batches;
        stats_.last_batch_segments = n;
        stats_.last_user_data      = next_user_data_;
        return true;
    }

    // Books every completion that is already there in <= 512-entry reapReady slices.
    // False: one belongs to no open batch.
    bool reap_async_locked() noexcept {
        bool ok = true;
        while (true) {
            uint32_t       head = *cq_head_;
            const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == tail) break;
            uint32_t reaped = 0u;
            for (; head != tail && reaped < kReapReadyMaxBatch; ++head, ++reaped) {
                const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
                AsyncBatch* owner = nullptr;
                for (auto& b : async_) {
                    if (b.state == AsyncState::Pending && cqe.user_data >= b.base_id && cqe.user_data - b.base_id < b.sqes) {
                        owner = &b;
                    }
                }
                if (!owner) { ok = false; continue; }
                const auto outcome = owner->tracker.record_cqe(cqe.user_data, cqe.res, owner->bytes);
                if (outcome == detail::CqeBatchTracker::CqeOutcome::Duplicate) { ok = false; continue; }
                if (outcome != detail::CqeBatchTracker::CqeOutcome::MatchedOk) owner->io_error = true;
                --async_inflight_;
                ++stats_.cqes_reaped;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
            if (reaped < kReapReadyMaxBatch) break;
        }
        for (auto& b : async_) {
            if (b.state != AsyncState::Pending || b.tracker.matched_count() != b.sqes) continue;
            b.state = b.io_error ? AsyncState::Failed : AsyncState::Done;
            if (b.io_error) continue;
            stats_.bytes_read += b.bytes;
            finish_async_stats_locked(b);
        }
        return ok;
    }

    void wait_async_locked(AsyncBatch& b) noexcept {
        while (b.state == AsyncState::Pending) {
            if (!reap_async_locked()) { poison_async_locked(); return; }
            if (b.state != AsyncState::Pending) return;
            // Completions of other batches can end this early, never late: ours need at least this many.
            const uint32_t want = b.sqes - b.tracker.matched_count();
            int rc = -1;
#if defined(IORING_ENTER_EXT_ARG)
            if (b.deadline != std::chrono::steady_clock::time_point::max()) {
                const int64_t left = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    b.deadline - std::chrono::steady_clock::now()).count();
                if (left <= 0) { ++stats_.wait_timeouts; poison_async_locked(); return; }
                rc = detail::sys_io_uring_enter_timeout(ring_fd_, 0u, want, IORING_ENTER_GETEVENTS,
                                                        std::max<int64_t>(left, 1000000));
                if (rc >= 0 || errno != EINVAL) {
                    if (rc < 0 && errno != ETIME && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                        poison_async_locked();
                        return;
                    }
                    continue;
                }
                // EINVAL: a kernel without the timed call.
            }
#endif
            rc = detail::sys_io_uring_enter(ring_fd_, 0u, want, IORING_ENTER_GETEVENTS, nullptr);
            if (rc < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) { poison_async_locked(); return; }
        }
    }

    // The ring cannot be trusted any more. Every open batch fails. Memory that a late read could still
    // write to is kept for the life of the process.
    void poison_async_locked() noexcept {
        ring_poisoned_ = true;
        for (int attempt = 0; attempt < 64 && async_inflight_ > 0u; ++attempt) {
            (void)detail::sys_io_uring_enter(ring_fd_, 0u, 0u, IORING_ENTER_GETEVENTS, nullptr);
            (void)reap_async_locked();
            if (attempt < 16) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        drop_async_ring_locked();
    }

    void drop_async_ring_locked() noexcept {
        const bool unresolved = async_inflight_ > 0u;
        for (auto& b : async_) {
            if (b.state == AsyncState::Pending) b.state = AsyncState::Failed;
        }
        async_inflight_ = 0u;
        close_ring_locked(unresolved);
        if (!unresolved) return;
        detail::retain_unresolved_dma_slab(std::move(slab_owner_));
        detail::retain_unresolved_dma_slab(std::move(pad_scratch_owner_));
        slab_        = nullptr;
        slab_bytes_  = 0u;
        pad_scratch_ = nullptr;
    }
#endif

    void close_locked() {
#if defined(__linux__)
        for (auto& b : async_) wait_async_locked(b);
        close_ring_locked();
#endif
        for (auto& b : async_) b.state = AsyncState::Idle;
        async_open_ = 0u;
        dma_latency_guard_.release();
        slab_owner_.reset();
        slab_       = nullptr;
        slab_bytes_ = 0u;
        pad_scratch_owner_.reset();
        pad_scratch_ = nullptr;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        o_direct_active_            = false;
        enforce_o_direct_alignment_ = false;
        ring_poisoned_              = false;
        pad_mod8_active_            = false;
        pad_buf_registered_         = false;
        pad_buf_index_              = 0u;
        probe_n4_us_                = 0.0;
        probe_n8_us_                = 0.0;
        file_size_                  = 0u;
        next_user_data_             = 0u;
    }

    mutable std::mutex       io_mu_;
    int                      fd_                         = -1;
    bool                     o_direct_active_            = false;
    bool                     enforce_o_direct_alignment_ = false;
    bool                     uring_ready_                = false;
    bool                     ring_poisoned_              = false;
    bool                     bufs_registered_            = false;
    bool                     pad_mod8_active_            = false;
    bool                     pad_buf_registered_         = false;
    uint16_t                 pad_buf_index_              = 0u;
    double                   probe_n4_us_                = 0.0;
    double                   probe_n8_us_                = 0.0;
    uint64_t                 file_size_                  = 0u;
    uint32_t                 max_sqe_bytes_              = kDefaultMdtsBytes;
    uint32_t                 cqe_wait_timeout_ms_        = kDefaultCqeWaitTimeoutMs;
    uint32_t                 submit_retry_ms_            = kFlushSqTimeoutMs;
    uint32_t                 probe_timeout_ms_           = 200u;
    uint32_t                 sq_entries_                 = 0u;
    std::shared_ptr<void>    slab_owner_;
    void*                    slab_                       = nullptr;
    size_t                   slab_bytes_                 = 0u;
    std::shared_ptr<void>    pad_scratch_owner_;
    void*                    pad_scratch_                = nullptr;
    CpuDmaLatencyGuard       dma_latency_guard_{false};
    uint64_t                 next_user_data_             = 0u;
    ReaderStats              stats_{};
    std::atomic<uint64_t>*   slowest_batch_ns_           = nullptr;
    std::vector<ReadSegment> segments_scratch_;
    std::array<AsyncBatch, kMaxAsyncBatches> async_{};
    uint32_t                 async_open_                 = 0u; // slots whose result was not collected yet

#if defined(__linux__)
    uint32_t                async_inflight_ = 0u; // reads of all slots the drive has not answered yet
    int                     ring_fd_       = -1;
    struct io_uring_params  params_{};
    void*                   sq_ptr_        = nullptr;
    void*                   cq_ptr_        = nullptr;
    struct io_uring_sqe*    sqes_          = nullptr;
    size_t                  sq_ring_sz_    = 0u;
    size_t                  cq_ring_sz_    = 0u;
    size_t                  sqes_sz_       = 0u;
    uint32_t*               sq_head_       = nullptr;
    uint32_t*               sq_tail_       = nullptr;
    uint32_t                sq_mask_       = 0u;
    uint32_t*               sq_array_      = nullptr;
    uint32_t*               cq_head_       = nullptr;
    uint32_t*               cq_tail_       = nullptr;
    uint32_t                cq_mask_       = 0u;
    struct io_uring_cqe*    cqes_          = nullptr;
    uint32_t                sq_local_tail_ = 0u;
    detail::CqeBatchTracker cqe_tracker_;
#endif
};

// ============================================================================
// EngramApstKeepalive — RAII Background PS0 Keepalive Thread
// ============================================================================
// Issues a tiny 4 KiB O_DIRECT read every `interval_ms` (default 7 ms, clamped
// to [5, 10] ms) to keep Samsung MZALC4T0HBL1-00B07 locked in NVMe PS0 and
// prevent 25 ms (~1.28 ms penalty) and 120 ms (~10.4 ms penalty) APST wakeups.
// Uses condition_variable wait_for so stop()/destructor wakes immediately.
// By default every tick reads page 0, which the drive may serve from its own cache while the flash
// sleeps. `rotate` reads another page of the file each time (DS41_ENGRAM_KEEPALIVE_ROTATE).
// `record` measures how late the ticks are and how long their reads take (DS41_ENGRAM_STALL_LOG).
class EngramApstKeepalive {
public:
    EngramApstKeepalive() = default;
    ~EngramApstKeepalive() { stop(); }

    EngramApstKeepalive(const EngramApstKeepalive&)            = delete;
    EngramApstKeepalive& operator=(const EngramApstKeepalive&) = delete;

    static int clamp_interval_ms(int interval_ms) noexcept {
        if (interval_ms < kMinApstIntervalMs) return kMinApstIntervalMs;
        if (interval_ms > kMaxApstIntervalMs) return kMaxApstIntervalMs;
        return interval_ms;
    }

    bool start(const std::string& path,
               int interval_ms = kDefaultApstIntervalMs,
               bool allow_o_direct_fallback = true,
               int pin_cpu = -1,
               bool rotate = false,
               bool record = false,
               bool active_inference_only = false) {
        // P0-10: Serialize entire start()/stop() lifecycle transitions under lifecycle_mu_.
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        stop_locked();

        const int clamped_ms = clamp_interval_ms(interval_ms);

        int  flags        = O_RDONLY;
        bool o_direct_ok  = false;
#if defined(__linux__) && defined(O_DIRECT)
        flags |= O_DIRECT;
        o_direct_ok = true;
#endif
        int fd = ::open(path.c_str(), flags);
#if defined(__linux__) && defined(O_DIRECT)
        if (fd < 0 && allow_o_direct_fallback && (errno == EINVAL || errno == EOPNOTSUPP)) {
            o_direct_ok = false;
            fd          = ::open(path.c_str(), O_RDONLY);
        }
#else
        (void)allow_o_direct_fallback;
#endif
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) < 0 || st.st_size < static_cast<off_t>(kPageBytes)) {
            ::close(fd);
            return false;
        }
        const uint64_t aligned_file_bytes =
            static_cast<uint64_t>(st.st_size) & ~(static_cast<uint64_t>(kPageBytes) - 1u);

        void* buf = nullptr;
        if (::posix_memalign(&buf, kSlabAlignBytes, kPageBytes) != 0 || !buf) {
            ::close(fd);
            return false;
        }
        std::memset(buf, 0, kPageBytes);

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            fd_                 = fd;
            buf_                = buf;
            aligned_file_bytes_ = aligned_file_bytes;
            interval_ms_        = clamped_ms;
            pin_cpu_            = pin_cpu;
            o_direct_active_       = o_direct_ok;
            rotate_                = rotate;
            record_                = record;
            active_inference_only_ = active_inference_only;
            inference_active_refs_ = active_inference_only ? 0u : 1u;
            stop_requested_        = false;
            last_io_ns_.store(0u, std::memory_order_release);
            last_offset_.store(0u, std::memory_order_release);
            running_.store(true, std::memory_order_release);
            ticks_completed_.store(0u, std::memory_order_release);
            read_errors_.store(0u, std::memory_order_release);
        }

        // P0-10: Roll back allocated fd_/buf_ cleanly if std::thread construction throws!
        if (cpu_dma_latency_zero_enabled_from_env()) {
            (void)dma_latency_guard_.acquire();
        }
        try {
            worker_ = std::thread(&EngramApstKeepalive::run_loop, this);
        } catch (...) {
            stop_locked();
            return false;
        }
        return true;
    }

    void stop() noexcept {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        stop_locked();
    }

    // Active-inference-only APST gating (Credit: MiaAI-Lab 0057):
    // When `active_inference_only == true`, sleeps cleanly on condvar while idle (zero SSD ticks)
    // and wakes immediately on `set_inference_active(true)`.
    void set_inference_active(bool active) noexcept {
        if (!active_inference_only_.load(std::memory_order_acquire)) return; // nobody waits for it, and this runs in every step
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (active) {
                ++inference_active_refs_;
            } else if (inference_active_refs_ > 0u) {
                --inference_active_refs_;
            }
        }
        cv_.notify_all();
    }

    void note_io_activity() noexcept {
        last_io_ns_.store(engram_stall::now_ns(), std::memory_order_release);
    }

    bool is_active_inference_only() const noexcept {
        std::lock_guard<std::mutex> lk(state_mu_);
        return active_inference_only_;
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool is_o_direct() const noexcept {
        std::lock_guard<std::mutex> lk(state_mu_);
        return o_direct_active_;
    }
    int interval_ms() const noexcept {
        std::lock_guard<std::mutex> lk(state_mu_);
        return interval_ms_;
    }
    uint64_t ticks_completed() const noexcept { return ticks_completed_.load(std::memory_order_acquire); }
    uint64_t read_errors() const noexcept { return read_errors_.load(std::memory_order_acquire); }
    // File offset of the page read last.
    uint64_t last_offset() const noexcept { return last_offset_.load(std::memory_order_acquire); }
    // Stays empty unless start() was told to record.
    engram_stall::KeepaliveClock& clock() noexcept { return clock_; }

private:
    // Requires lifecycle_mu_ held.
    void stop_locked() noexcept {
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            stop_requested_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        std::lock_guard<std::mutex> lk(state_mu_);
        running_.store(false, std::memory_order_release);
        dma_latency_guard_.release();
        if (buf_) {
            std::free(buf_);
            buf_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        o_direct_active_    = false;
        aligned_file_bytes_ = 0u;
    }

    void run_loop() noexcept {
        if (pin_cpu_ >= 0) {
            (void)pin_thread_x925(pin_cpu_, 0);
        }

        const uint64_t num_pages =
            (aligned_file_bytes_ >= kPageBytes) ? (aligned_file_bytes_ / kPageBytes) : 1u;
        engram_stall::PageRotation rotation(num_pages);
#if defined(__linux__)
        // Buffered fallback: no read-ahead around the pages of the rotation.
        if (rotate_ && !o_direct_active_) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
        auto tick = [&]() { do_keepalive_read(rotate_ ? rotation.next() * kPageBytes : 0u); };

        // Issue an immediate initial 4 KiB read so the drive wakes to PS0 right on start()
        // ONLY when not in active-inference-only mode (idle engine sleeps with 0 ticks!).
        bool start_idle = false;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            start_idle = active_inference_only_ && (inference_active_refs_ == 0u);
        }
        if (!start_idle) {
            tick();
        }

        const uint64_t interval_ns = static_cast<uint64_t>(interval_ms_) * 1000000u;
        std::unique_lock<std::mutex> lk(state_mu_);
        while (!stop_requested_) {
            if (active_inference_only_ && inference_active_refs_ == 0u) {
                clock_.disarm();
                cv_.wait(lk, [this]() { return stop_requested_ || inference_active_refs_ > 0u; });
                if (stop_requested_) break;
                // Woke for active inference: fire immediate wakeup tick if idle >= interval_ns.
                const uint64_t now_w = engram_stall::now_ns();
                const uint64_t last_w = last_io_ns_.load(std::memory_order_acquire);
                if (last_w == 0u || (now_w >= last_w && (now_w - last_w) >= interval_ns)) {
                    lk.unlock();
                    tick();
                    lk.lock();
                }
                continue;
            }
            if (record_) clock_.arm(engram_stall::now_ns() + interval_ns);
            if (cv_.wait_for(lk, std::chrono::milliseconds(interval_ms_), [this]() {
                    return stop_requested_ || (active_inference_only_ && inference_active_refs_ == 0u);
                })) {
                continue;
            }
            const uint64_t now_t = engram_stall::now_ns();
            const uint64_t last_t = last_io_ns_.load(std::memory_order_acquire);
            if (active_inference_only_ && last_t > 0u && now_t >= last_t && (now_t - last_t) < interval_ns) {
                // Real NVMe I/O ran within the last 7 ms -> skip redundant keepalive read!
                continue;
            }
            lk.unlock();
            if (record_) clock_.fired(engram_stall::now_ns());
            tick();
            lk.lock();
        }
        clock_.disarm();
        running_.store(false, std::memory_order_release);
    }

    // One 4 KiB read with O_DIRECT: goes through the drive's queues and so resets its idle timer.
    void do_keepalive_read(uint64_t offset) noexcept {
        const uint64_t t0 = record_ ? engram_stall::now_ns() : 0u;
        ssize_t r = 0;
        do {
            r = ::pread(fd_, buf_, kPageBytes, static_cast<off_t>(offset));
        } while (r < 0 && errno == EINTR);
        if (record_) clock_.read_took(engram_stall::now_ns() - t0);
#if defined(__linux__)
        // Buffered fallback: drop the page again, or the rotation would slowly fill the page cache.
        if (rotate_ && !o_direct_active_) {
            (void)::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(kPageBytes), POSIX_FADV_DONTNEED);
        }
#endif
        last_offset_.store(offset, std::memory_order_release);

        if (r == static_cast<ssize_t>(kPageBytes)) {
            last_io_ns_.store(engram_stall::now_ns(), std::memory_order_release);
            ticks_completed_.fetch_add(1u, std::memory_order_release);
        } else {
            read_errors_.fetch_add(1u, std::memory_order_release);
        }
    }

    // Lock ordering: lifecycle_mu_ is always acquired before state_mu_; worker only locks state_mu_.
    mutable std::mutex      lifecycle_mu_;
    mutable std::mutex      state_mu_;
    std::condition_variable cv_;
    std::thread             worker_;
    int                     fd_                 = -1;
    void*                   buf_                = nullptr;
    uint64_t                aligned_file_bytes_ = 0u;
    int                     interval_ms_        = kDefaultApstIntervalMs;
    int                     pin_cpu_            = -1;
    bool                    o_direct_active_    = false;
    bool                    rotate_                = false;
    bool                    record_                = false;
    std::atomic<bool>       active_inference_only_{false};
    uint32_t                inference_active_refs_ = 0u;
    bool                    stop_requested_        = true;
    std::atomic<bool>       running_{false};
    std::atomic<uint64_t>   ticks_completed_{0u};
    std::atomic<uint64_t>   read_errors_{0u};
    std::atomic<uint64_t>   last_offset_{0u};
    std::atomic<uint64_t>   last_io_ns_{0u};
    engram_stall::KeepaliveClock clock_;
    CpuDmaLatencyGuard      dma_latency_guard_{false};
};

// ============================================================================
// Pass 12E: Cold 4K/8K Engram Physical-Offset Sorting, Contiguous Run
//           Coalescing & Deadline-Ordered Scatter (100% Lossless / 0-ULP)
// ============================================================================
inline constexpr uint32_t kDefaultCoalesceMaxRunBytes = 256u * 1024u;
// Tuned on live DGX Spark NVMe (Samsung MZALC4T0HBL1-00B07, 24.41 GiB engram_L1_rank0.bin):
// gap=1 (4 KiB) wins Zipf s=1.07 (1.12x, -39.4% IOPS), clustered (1.27x, -70.6% IOPS),
// and contiguous (3.23x, -96.9% IOPS) with only +0.36% read amp on uniform full-shard cold misses.
// (gap=2 reaches 1.35x / -83.8% IOPS on dense clustered bands; configurable via DS41_ENGRAM_COALESCE_GAP_PAGES.)
inline constexpr uint32_t kDefaultCoalesceGapPages    = 1u;
inline constexpr uint32_t kMaxCoalesceGapPages        = 64u;

struct CoalescedPageTask {
    uint64_t page_offset = 0u; // 4 KiB-aligned NVMe file offset of the page
    uint32_t raw_idx     = 0u; // Destination row index in dst_raw_rows
    uint16_t in_page     = 0u; // Byte offset within the 4 KiB page [0, kPageBytes)
    uint16_t deadline    = 0u; // Optional deadline/stripe key (smaller = earlier)
};
static_assert(std::is_trivially_copyable<CoalescedPageTask>::value,
              "CoalescedPageTask must be trivially copyable");

struct CoalescedReadRun {
    uint64_t file_offset = 0u; // 4 KiB-aligned start file offset
    uint32_t byte_len    = 0u; // Page-aligned byte length (<= max_run_bytes)
    uint32_t task_begin  = 0u; // Start index in sorted_tasks()
    uint32_t task_end    = 0u; // Exclusive end index in sorted_tasks()
};

struct CoalescedStripeRange {
    uint32_t stripe_id  = 0u;
    uint32_t run_begin  = 0u;
    uint32_t run_end    = 0u;
    uint32_t task_begin = 0u;
    uint32_t task_end   = 0u;
};

struct CoalescePlanStats {
    size_t   input_tasks      = 0u;
    size_t   unique_pages     = 0u;
    size_t   coalesced_runs   = 0u;
    uint64_t total_read_bytes = 0u;
    uint64_t gap_pages_read   = 0u;
    uint32_t stripe_count     = 0u;
};

// Parses DS41_ENGRAM_COALESCE (default = true).
inline bool parse_engram_coalesce_enabled(const char* val) noexcept {
    if (!val || val[0] == '\0') return true;
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 || std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "off") == 0 || std::strcmp(val, "OFF") == 0 ||
        std::strcmp(val, "no") == 0 || std::strcmp(val, "NO") == 0) {
        return false;
    }
    if (std::strcmp(val, "1") == 0 ||
        std::strcmp(val, "true") == 0 || std::strcmp(val, "TRUE") == 0 ||
        std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0 ||
        std::strcmp(val, "yes") == 0 || std::strcmp(val, "YES") == 0) {
        return true;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(val, &end, 10);
    if (errno == 0 && end != val && *end == '\0') {
        return parsed != 0;
    }
    return true;
}

inline bool engram_coalesce_enabled_from_env() noexcept {
    return parse_engram_coalesce_enabled(std::getenv("DS41_ENGRAM_COALESCE"));
}

// Parses DS41_ENGRAM_COALESCE_GAP_PAGES (default = kDefaultCoalesceGapPages, clamped to [0, kMaxCoalesceGapPages]).
inline uint32_t parse_engram_coalesce_gap_pages(const char* val,
                                                uint32_t default_gap = kDefaultCoalesceGapPages) noexcept {
    if (!val || val[0] == '\0') return default_gap;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(val, &end, 10);
    if (errno != 0 || end == val || *end != '\0' || parsed < 0) {
        return default_gap;
    }
    const uint64_t u = static_cast<uint64_t>(parsed);
    return (u > static_cast<uint64_t>(kMaxCoalesceGapPages))
               ? kMaxCoalesceGapPages
               : static_cast<uint32_t>(u);
}

inline uint32_t engram_coalesce_gap_pages_from_env(uint32_t default_gap = kDefaultCoalesceGapPages) noexcept {
    return parse_engram_coalesce_gap_pages(std::getenv("DS41_ENGRAM_COALESCE_GAP_PAGES"), default_gap);
}

// Reusable physical-offset sorting, run-coalescing, and slab-paged scatter planner.
// Zero per-step heap allocations once warmed via reserve() or a prior call.
class EngramCoalescingPlan {
public:
    EngramCoalescingPlan() = default;

    void reserve(size_t max_tasks, size_t max_runs = 0u) {
        const size_t run_cap = (max_runs > 0u) ? max_runs : max_tasks;
        sorted_tasks_.reserve(max_tasks);
        radix_scratch_.reserve(max_tasks);
        runs_.reserve(run_cap);
        stripes_.reserve(16u);
        reqs_scratch_.reserve(run_cap);
        slab_offsets_scratch_.reserve(run_cap);
    }

    void clear() noexcept {
        sorted_tasks_.clear();
        runs_.clear();
        stripes_.clear();
        stats_ = CoalescePlanStats{};
    }

    // Zero-copy task scratch buffer for callers that populate tasks directly
    // before invoking build_from_scratch() / build_striped(stripe_rows, ...).
    std::vector<CoalescedPageTask>& mutable_tasks() noexcept { return sorted_tasks_; }

    bool build(const CoalescedPageTask* tasks,
               size_t n_tasks,
               uint32_t max_run_bytes = kDefaultCoalesceMaxRunBytes,
               uint32_t max_gap_pages = 0u) {
        if (!validate_max_run_bytes(max_run_bytes)) {
            clear();
            return false;
        }
        if (n_tasks == 0u) {
            clear();
            return true;
        }
        if (!tasks) {
            clear();
            return false;
        }
        sorted_tasks_.resize(n_tasks);
        std::memcpy(sorted_tasks_.data(), tasks, n_tasks * sizeof(CoalescedPageTask));
        return build_internal(0u, max_run_bytes, max_gap_pages);
    }

    bool build_from_scratch(uint32_t max_run_bytes = kDefaultCoalesceMaxRunBytes,
                            uint32_t max_gap_pages = 0u) {
        return build_internal(0u, max_run_bytes, max_gap_pages);
    }

    // Partition tasks into deadline stripes (stripe_id = task.deadline / stripe_rows),
    // sorting and coalescing strictly within each stripe so earlier stripes execute first.
    bool build_striped(const CoalescedPageTask* tasks,
                       size_t n_tasks,
                       uint32_t stripe_rows,
                       uint32_t max_run_bytes = kDefaultCoalesceMaxRunBytes,
                       uint32_t max_gap_pages = 0u) {
        if (!validate_max_run_bytes(max_run_bytes)) {
            clear();
            return false;
        }
        if (n_tasks == 0u) {
            clear();
            return true;
        }
        if (!tasks) {
            clear();
            return false;
        }
        sorted_tasks_.resize(n_tasks);
        std::memcpy(sorted_tasks_.data(), tasks, n_tasks * sizeof(CoalescedPageTask));
        return build_internal(stripe_rows, max_run_bytes, max_gap_pages);
    }

    // Re-partition tasks currently loaded in mutable_tasks() / sorted_tasks() by deadline stripe.
    bool build_striped(uint32_t stripe_rows,
                       uint32_t max_run_bytes = kDefaultCoalesceMaxRunBytes,
                       uint32_t max_gap_pages = 0u) {
        return build_internal(stripe_rows, max_run_bytes, max_gap_pages);
    }

    // Execute all planned read runs using `reader` + `lease` and scatter exact `slice_bytes`
    // for every task to `dst_raw_rows + task.raw_idx * row_bytes`.
    // Safely pages across multiple read_batch calls when total read bytes exceed `lease.bytes()`,
    // and enforces exact 4 KiB O_DIRECT alignment and bounds checks.
    bool execute_and_scatter(RawUringEngramReader& reader,
                             SlabLease& lease,
                             uint8_t* dst_raw_rows,
                             size_t row_bytes,
                             uint32_t slice_bytes,
                             ReadMode mode = ReadMode::Auto,
                             size_t dst_row_capacity = std::numeric_limits<size_t>::max(),
                             RawUringEngramReader::SubmitNotifyFn on_first_submit = nullptr,
                             void* on_first_submit_ctx = nullptr) {
        return execute_run_range_and_scatter(
            0u, runs_.size(), reader, lease, dst_raw_rows, row_bytes, slice_bytes, mode,
            dst_row_capacity, on_first_submit, on_first_submit_ctx, nullptr);
    }

    // Pass 18E: Zero-copy pointer-table scatter (`dst_row_ptrs[task.raw_idx]`), eliminating
    // intermediate `raw_rows` buffer + pack copy on Sparse A2A with GPU dequant!
    bool execute_and_scatter_ptrs(RawUringEngramReader& reader,
                                  SlabLease& lease,
                                  uint8_t* const* dst_row_ptrs,
                                  uint32_t slice_bytes,
                                  ReadMode mode = ReadMode::Auto,
                                  size_t dst_row_capacity = std::numeric_limits<size_t>::max(),
                                  RawUringEngramReader::SubmitNotifyFn on_first_submit = nullptr,
                                  void* on_first_submit_ctx = nullptr) {
        if (!dst_row_ptrs && !runs_.empty()) return false;
        return execute_run_range_and_scatter(
            0u, runs_.size(), reader, lease, nullptr, static_cast<size_t>(slice_bytes), slice_bytes, mode,
            dst_row_capacity, on_first_submit, on_first_submit_ctx, dst_row_ptrs);
    }

    // Execute and scatter a single deadline stripe (index in [0, stripes().size())).
    bool execute_stripe_and_scatter(size_t stripe_idx,
                                    RawUringEngramReader& reader,
                                    SlabLease& lease,
                                    uint8_t* dst_raw_rows,
                                    size_t row_bytes,
                                    uint32_t slice_bytes,
                                    ReadMode mode = ReadMode::Auto,
                                    size_t dst_row_capacity = std::numeric_limits<size_t>::max()) {
        if (stripe_idx >= stripes_.size()) return false;
        const CoalescedStripeRange& sr = stripes_[stripe_idx];
        return execute_run_range_and_scatter(
            sr.run_begin, sr.run_end, reader, lease, dst_raw_rows, row_bytes, slice_bytes, mode, dst_row_capacity);
    }

    // Called before every batch of reads with the part of the runs that is done. It may wait, not fail. Null: no gate.
    using BatchGate = std::function<void(size_t done, size_t total)>;
    void set_batch_gate(BatchGate gate) { gate_ = std::move(gate); }

    const std::vector<CoalescedPageTask>&    sorted_tasks() const noexcept { return sorted_tasks_; }
    const std::vector<CoalescedReadRun>&     runs() const noexcept { return runs_; }
    const std::vector<CoalescedStripeRange>& stripes() const noexcept { return stripes_; }
    const CoalescePlanStats&                 stats() const noexcept { return stats_; }
    bool                                     empty() const noexcept { return runs_.empty(); }

private:
    static bool validate_max_run_bytes(uint32_t max_run_bytes) noexcept {
        return max_run_bytes >= kPageBytes && (max_run_bytes % kPageBytes) == 0u;
    }

    bool build_internal(uint32_t stripe_rows, uint32_t max_run_bytes, uint32_t max_gap_pages) {
        runs_.clear();
        stripes_.clear();
        stats_ = CoalescePlanStats{};

        if (!validate_max_run_bytes(max_run_bytes)) {
            sorted_tasks_.clear();
            return false;
        }
        const size_t n = sorted_tasks_.size();
        if (n == 0u) return true;
        if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            sorted_tasks_.clear();
            return false;
        }

        // Validate 4 KiB page alignment, in-page offset bounds, and uint64 offset safety.
        uint64_t max_page_idx  = 0u;
        uint32_t max_stripe_id = 0u;
        for (size_t i = 0u; i < n; ++i) {
            const CoalescedPageTask& t = sorted_tasks_[i];
            if ((t.page_offset % kPageBytes) != 0u ||
                static_cast<size_t>(t.in_page) >= kPageBytes ||
                t.page_offset > (std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(kPageBytes))) {
                sorted_tasks_.clear();
                return false;
            }
            const uint64_t pidx = t.page_offset >> 12u;
            if (pidx > max_page_idx) max_page_idx = pidx;
            if (stripe_rows > 0u) {
                const uint32_t sid = static_cast<uint32_t>(t.deadline) / stripe_rows;
                if (sid > max_stripe_id) max_stripe_id = sid;
            }
        }

        auto cmp_tie = [](const CoalescedPageTask& a, const CoalescedPageTask& b) noexcept {
            if (a.in_page != b.in_page) return a.in_page < b.in_page;
            if (a.raw_idx != b.raw_idx) return a.raw_idx < b.raw_idx;
            return a.deadline < b.deadline;
        };

        auto stripe_of = [stripe_rows](const CoalescedPageTask& t) noexcept -> uint32_t {
            return (stripe_rows == 0u) ? 0u : (static_cast<uint32_t>(t.deadline) / stripe_rows);
        };

        if (n < 256u) {
            if (stripe_rows == 0u) {
                std::sort(sorted_tasks_.begin(), sorted_tasks_.end(),
                          [&](const CoalescedPageTask& a, const CoalescedPageTask& b) noexcept {
                              if (a.page_offset != b.page_offset) return a.page_offset < b.page_offset;
                              return cmp_tie(a, b);
                          });
            } else {
                std::sort(sorted_tasks_.begin(), sorted_tasks_.end(),
                          [&](const CoalescedPageTask& a, const CoalescedPageTask& b) noexcept {
                              const uint32_t sa = stripe_of(a);
                              const uint32_t sb = stripe_of(b);
                              if (sa != sb) return sa < sb;
                              if (a.page_offset != b.page_offset) return a.page_offset < b.page_offset;
                              return cmp_tie(a, b);
                          });
            }
        } else {
            // Adaptive O(N) 8-bit LSD radix sort using reusable radix_scratch_ (zero heap churn once warmed).
            radix_scratch_.resize(n);
            CoalescedPageTask* src = sorted_tasks_.data();
            CoalescedPageTask* dst = radix_scratch_.data();

            uint32_t page_passes = 0u;
            for (uint64_t tmp = max_page_idx; tmp > 0u; tmp >>= 8u) {
                ++page_passes;
            }
            for (uint32_t pass = 0u; pass < page_passes; ++pass) {
                const uint32_t shift = 12u + pass * 8u;
                uint32_t counts[256] = {};
                for (size_t i = 0u; i < n; ++i) {
                    ++counts[(src[i].page_offset >> shift) & 0xFFu];
                }
                bool single_bucket = false;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    if (counts[b] == n) {
                        single_bucket = true;
                        break;
                    }
                }
                if (single_bucket) continue;
                uint32_t offs[256];
                uint32_t sum = 0u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    offs[b] = sum;
                    sum += counts[b];
                }
                for (size_t i = 0u; i < n; ++i) {
                    const uint32_t bucket = static_cast<uint32_t>((src[i].page_offset >> shift) & 0xFFu);
                    dst[offs[bucket]++] = src[i];
                }
                std::swap(src, dst);
            }

            if (stripe_rows > 0u && max_stripe_id > 0u) {
                const uint32_t stripe_passes = (max_stripe_id >= 256u) ? 2u : 1u;
                for (uint32_t pass = 0u; pass < stripe_passes; ++pass) {
                    const uint32_t shift = pass * 8u;
                    uint32_t counts[256] = {};
                    for (size_t i = 0u; i < n; ++i) {
                        ++counts[(stripe_of(src[i]) >> shift) & 0xFFu];
                    }
                    bool single_bucket = false;
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        if (counts[b] == n) {
                            single_bucket = true;
                            break;
                        }
                    }
                    if (single_bucket) continue;
                    uint32_t offs[256];
                    uint32_t sum = 0u;
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        offs[b] = sum;
                        sum += counts[b];
                    }
                    for (size_t i = 0u; i < n; ++i) {
                        const uint32_t bucket = (stripe_of(src[i]) >> shift) & 0xFFu;
                        dst[offs[bucket]++] = src[i];
                    }
                    std::swap(src, dst);
                }
            }

            if (src != sorted_tasks_.data()) {
                std::memcpy(sorted_tasks_.data(), src, n * sizeof(CoalescedPageTask));
            }

            // Deterministically sort intra-page tie groups by (in_page, raw_idx, deadline).
            size_t g = 0u;
            while (g < n) {
                const uint64_t p_key = sorted_tasks_[g].page_offset;
                const uint32_t s_key = stripe_of(sorted_tasks_[g]);
                size_t g_end = g + 1u;
                while (g_end < n &&
                       sorted_tasks_[g_end].page_offset == p_key &&
                       stripe_of(sorted_tasks_[g_end]) == s_key) {
                    ++g_end;
                }
                if (g_end - g > 1u) {
                    std::sort(sorted_tasks_.begin() + static_cast<std::ptrdiff_t>(g),
                              sorted_tasks_.begin() + static_cast<std::ptrdiff_t>(g_end),
                              cmp_tie);
                }
                g = g_end;
            }
        }

        size_t i = 0u;
        while (i < n) {
            const uint32_t cur_stripe        = stripe_of(sorted_tasks_[i]);
            const uint32_t stripe_task_begin = static_cast<uint32_t>(i);
            const uint32_t stripe_run_begin  = static_cast<uint32_t>(runs_.size());

            CoalescedReadRun cur_run{};
            cur_run.file_offset = sorted_tasks_[i].page_offset;
            cur_run.byte_len    = static_cast<uint32_t>(kPageBytes);
            cur_run.task_begin  = static_cast<uint32_t>(i);
            cur_run.task_end    = static_cast<uint32_t>(i + 1u);

            uint64_t last_page = cur_run.file_offset;
            uint64_t run_end   = cur_run.file_offset + static_cast<uint64_t>(kPageBytes);
            ++stats_.unique_pages;
            ++i;

            while (i < n && stripe_of(sorted_tasks_[i]) == cur_stripe) {
                const uint64_t p = sorted_tasks_[i].page_offset;
                if (p == last_page) {
                    // Duplicate page within run: share ONE 4 KiB read!
                    cur_run.task_end = static_cast<uint32_t>(i + 1u);
                } else {
                    ++stats_.unique_pages;
                    const uint64_t gap_bytes = p - run_end;
                    const uint64_t gap_pages = gap_bytes / static_cast<uint64_t>(kPageBytes);
                    const uint64_t cand_end  = p + static_cast<uint64_t>(kPageBytes);
                    const uint64_t cand_len  = cand_end - cur_run.file_offset;

                    if (gap_pages <= static_cast<uint64_t>(max_gap_pages) &&
                        cand_len <= static_cast<uint64_t>(max_run_bytes)) {
                        cur_run.byte_len = static_cast<uint32_t>(cand_len);
                        cur_run.task_end = static_cast<uint32_t>(i + 1u);
                        stats_.gap_pages_read += gap_pages;
                        last_page = p;
                        run_end   = cand_end;
                    } else {
                        runs_.push_back(cur_run);
                        stats_.total_read_bytes += static_cast<uint64_t>(cur_run.byte_len);

                        cur_run.file_offset = p;
                        cur_run.byte_len    = static_cast<uint32_t>(kPageBytes);
                        cur_run.task_begin  = static_cast<uint32_t>(i);
                        cur_run.task_end    = static_cast<uint32_t>(i + 1u);
                        last_page = p;
                        run_end   = p + static_cast<uint64_t>(kPageBytes);
                    }
                }
                ++i;
            }

            runs_.push_back(cur_run);
            stats_.total_read_bytes += static_cast<uint64_t>(cur_run.byte_len);

            CoalescedStripeRange sr{};
            sr.stripe_id  = cur_stripe;
            sr.run_begin  = stripe_run_begin;
            sr.run_end    = static_cast<uint32_t>(runs_.size());
            sr.task_begin = stripe_task_begin;
            sr.task_end   = static_cast<uint32_t>(i);
            stripes_.push_back(sr);
        }

        stats_.input_tasks    = n;
        stats_.coalesced_runs = runs_.size();
        stats_.stripe_count   = static_cast<uint32_t>(stripes_.size());
        return true;
    }

    bool execute_run_range_and_scatter(size_t run_begin,
                                       size_t run_end,
                                       RawUringEngramReader& reader,
                                       SlabLease& lease,
                                       uint8_t* dst_raw_rows,
                                       size_t row_bytes,
                                       uint32_t slice_bytes,
                                       ReadMode mode,
                                       size_t dst_row_capacity,
                                       RawUringEngramReader::SubmitNotifyFn on_first_submit = nullptr,
                                       void* on_first_submit_ctx = nullptr,
                                       uint8_t* const* dst_row_ptrs = nullptr) {
        if (run_begin > run_end || run_end > runs_.size()) return false;
        if (run_begin == run_end) {
            if (on_first_submit) on_first_submit(on_first_submit_ctx);
            return true;
        }

        if (!reader.is_open() || reader.is_ring_poisoned()) return false;
        if (!lease || lease.bytes() < kPageBytes) return false;
        if ((!dst_raw_rows && !dst_row_ptrs) || row_bytes == 0u || slice_bytes == 0u) return false;
        if (static_cast<size_t>(slice_bytes) > row_bytes ||
            static_cast<size_t>(slice_bytes) > kPageBytes) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(lease.data()) % kPageBytes) != 0u) {
            return false;
        }

        const size_t slab_cap = lease.bytes() & ~(kPageBytes - 1u);
        if (slab_cap < kPageBytes) return false;

        const uint64_t fsize = reader.file_size();
        const size_t max_safe_row_idx = std::numeric_limits<size_t>::max() / row_bytes;

        // Pre-validate every run and task before issuing I/O or touching destination buffers.
        for (size_t ri = run_begin; ri < run_end; ++ri) {
            const CoalescedReadRun& run = runs_[ri];
            if (run.byte_len < kPageBytes ||
                (run.byte_len % kPageBytes) != 0u ||
                (run.file_offset % kPageBytes) != 0u ||
                run.task_begin >= run.task_end ||
                run.task_end > sorted_tasks_.size()) {
                return false;
            }
            if (fsize > 0u &&
                (run.file_offset > fsize || static_cast<uint64_t>(run.byte_len) > (fsize - run.file_offset))) {
                return false;
            }
            const uint64_t run_end_off = run.file_offset + static_cast<uint64_t>(run.byte_len);
            for (uint32_t ti = run.task_begin; ti < run.task_end; ++ti) {
                const CoalescedPageTask& t = sorted_tasks_[ti];
                if (t.page_offset < run.file_offset ||
                    (t.page_offset + static_cast<uint64_t>(kPageBytes)) > run_end_off ||
                    (static_cast<size_t>(t.in_page) + static_cast<size_t>(slice_bytes)) > kPageBytes ||
                    static_cast<size_t>(t.raw_idx) >= dst_row_capacity ||
                    (!dst_row_ptrs && static_cast<size_t>(t.raw_idx) > max_safe_row_idx) ||
                    (dst_row_ptrs && dst_row_ptrs[t.raw_idx] == nullptr)) {
                    return false;
                }
            }
        }

        const auto* slab_base = static_cast<const uint8_t*>(lease.data());
        size_t r = run_begin;
        while (r < run_end) {
            if (runs_[r].byte_len <= slab_cap) {
                reqs_scratch_.clear();
                slab_offsets_scratch_.clear();
                size_t slab_used = 0u;
                size_t r_end     = r;
                while (r_end < run_end &&
                       reqs_scratch_.size() < static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                    const uint32_t rlen = runs_[r_end].byte_len;
                    if (rlen > slab_cap - slab_used) break;
                    void* dst = lease.slice(slab_used, rlen);
                    if (!dst || !is_o_direct_aligned(runs_[r_end].file_offset, dst, rlen)) {
                        return false;
                    }
                    ReadRequest req{};
                    req.file_offset = runs_[r_end].file_offset;
                    req.dst_buf     = dst;
                    req.byte_len    = rlen;
                    reqs_scratch_.push_back(req);
                    slab_offsets_scratch_.push_back(slab_used);
                    slab_used += static_cast<size_t>(rlen);
                    ++r_end;
                }

                if (reqs_scratch_.empty()) return false;
                if (gate_) gate_(r - run_begin, run_end - run_begin);
                const bool fire_cb = (on_first_submit != nullptr && r == run_begin);
                if (!reader.read_batch(reqs_scratch_.data(),
                                       static_cast<uint32_t>(reqs_scratch_.size()),
                                       mode,
                                       fire_cb ? on_first_submit : nullptr,
                                       fire_cb ? on_first_submit_ctx : nullptr)) {
                    return false;
                }

                for (size_t ri = r; ri < r_end; ++ri) {
                    const CoalescedReadRun& run     = runs_[ri];
                    const uint8_t*          run_buf = slab_base + slab_offsets_scratch_[ri - r];
                    for (uint32_t ti = run.task_begin; ti < run.task_end; ++ti) {
                        const CoalescedPageTask& t        = sorted_tasks_[ti];
                        const size_t             rel_page = static_cast<size_t>(t.page_offset - run.file_offset);
                        const uint8_t*           src      = run_buf + rel_page + static_cast<size_t>(t.in_page);
                        uint8_t* dst = dst_row_ptrs
                            ? dst_row_ptrs[t.raw_idx]
                            : (dst_raw_rows + static_cast<size_t>(t.raw_idx) * row_bytes);
                        std::memcpy(dst, src, slice_bytes);
                    }
                }
                r = r_end;
            } else {
                // Single run exceeds slab capacity: page it in slab-aligned windows.
                const CoalescedReadRun& run = runs_[r];
                uint32_t ti = run.task_begin;
                while (ti < run.task_end) {
                    const uint64_t win_start = sorted_tasks_[ti].page_offset;
                    uint64_t       win_end   = win_start + static_cast<uint64_t>(kPageBytes);
                    uint32_t       tj        = ti + 1u;
                    while (tj < run.task_end) {
                        const uint64_t next_end = sorted_tasks_[tj].page_offset + static_cast<uint64_t>(kPageBytes);
                        if ((next_end - win_start) > static_cast<uint64_t>(slab_cap)) break;
                        if (next_end > win_end) win_end = next_end;
                        ++tj;
                    }
                    const uint32_t win_len  = static_cast<uint32_t>(win_end - win_start);
                    void*          dst_slab = lease.slice(0u, win_len);
                    if (!dst_slab || !is_o_direct_aligned(win_start, dst_slab, win_len)) {
                        return false;
                    }
                    ReadRequest req{win_start, dst_slab, win_len};
                    const bool fire_cb = (on_first_submit != nullptr && r == run_begin && ti == run.task_begin);
                    if (!reader.read_batch(&req, 1u, mode,
                                           fire_cb ? on_first_submit : nullptr,
                                           fire_cb ? on_first_submit_ctx : nullptr)) {
                        return false;
                    }
                    for (uint32_t k = ti; k < tj; ++k) {
                        const CoalescedPageTask& t        = sorted_tasks_[k];
                        const size_t             rel_page = static_cast<size_t>(t.page_offset - win_start);
                        const uint8_t*           src      = slab_base + rel_page + static_cast<size_t>(t.in_page);
                        uint8_t* dst = dst_row_ptrs
                            ? dst_row_ptrs[t.raw_idx]
                            : (dst_raw_rows + static_cast<size_t>(t.raw_idx) * row_bytes);
                        std::memcpy(dst, src, slice_bytes);
                    }
                    ti = tj;
                }
                ++r;
            }
        }
        return true;
    }

    BatchGate gate_;
    std::vector<CoalescedPageTask>    sorted_tasks_;
    std::vector<CoalescedPageTask>    radix_scratch_;
    std::vector<CoalescedReadRun>     runs_;
    std::vector<CoalescedStripeRange> stripes_;
    CoalescePlanStats                 stats_{};
    std::vector<ReadRequest>          reqs_scratch_;
    std::vector<size_t>               slab_offsets_scratch_;
};

} // namespace engram
} // namespace ds41
