#pragma once

// ============================================================================
// ds41_tp2_nvme_uring.hpp — Production GB10 io_uring O_DIRECT Fixed-Buffer
//                           NVMe Engine, Multi-Ring Arbiter & Boot Verifier
//
// Hardware calibration & safety invariants:
//   - Raw Linux kernel io_uring syscalls (flags=0, io_poll=0, zero liburing):
//       * O_DIRECT + IORING_REGISTER_BUFFERS (<= 1 GiB per iovec!)
//       * IORING_REGISTER_FILES + IORING_OP_READ_FIXED
//       * Bounded userspace CQ spin (8 ms decode / 2 ms async prefill) ->
//         IORING_ENTER_GETEVENTS with 15 s IORING_ENTER_EXT_ARG timeout
//       * ARM64 `dmb osh` host-to-GPU DMA fence before atomic publish
//       * Dedicated 7 ms APST keepalive (eliminates 25 ms & 120 ms SSD cliffs)
//   - 9.000 MiB (9,437,184 B = 72 x 128 KiB = 9 x 8 SQEs) expert slots satisfy
//     128 KiB hardware MDTS, 64 KiB TMA alignment, and mod-8 IRQ coalescing.
//   - 1 GiB registered-buffer split: Mode B uses 4 x 1,008 MiB slabs/layer
//     (112 slots = 504 x 2 MiB hugepages each); Mode A registers the HOST_NUMA
//     staging ring + double-buffered prefill banks + optional probation ring.
//   - Generation-tagged user_data = ((gen & 0x7FFFFFFF) << 32) | slot_or_len;
//     bit 63 reserved for mod-8 dummy 4 KiB pad sentinel (kPadTag).
//   - Fail-closed fault contract: re-checks ring_faulted_ & fd_ < 0 on EVERY
//     method including post-prefetch-drain; sticky is_faulted() + rank-symmetric
//     post-step fault vote contract.
//   - Portable SimUringBackend runs the identical chunking, alignment, 1 GiB
//     registration, generation-tag, and fault-injection logic on macOS & Linux.
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_experts_format.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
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
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// GB10 NVMe Constants, Generation Tagging & Architecture Barriers
// ============================================================================

inline constexpr uint32_t kRingEntries           = 1024u;
inline constexpr uint32_t kApstKeepaliveMs       = 7u;   // Strictly < 25 ms Stage-1 APST cliff!
inline constexpr uint32_t kMinApstKeepaliveMs    = 5u;
inline constexpr uint32_t kMaxApstKeepaliveMs    = 10u;
inline constexpr uint64_t kApstKeepaliveNs       = uint64_t(kApstKeepaliveMs) * 1000000ULL;
inline constexpr uint64_t kApstSkipRecentNs      = 5000000ULL;  // Skip tick if I/O ran < 5 ms ago
inline constexpr uint64_t kDecodeCqSpinNs        = 8000000ULL;  // 8 ms bounded CQ spin
inline constexpr uint64_t kAsyncCqSpinNs         = 2000000ULL;  // 2 ms bounded async CQ spin
inline constexpr uint32_t kDefaultEnterTimeoutMs = 15000u;      // 15 s IORING_ENTER_EXT_ARG timeout
inline constexpr uint32_t kFlushSqTimeoutMs      = 30000u;      // 30 s bounded flushSq() backoff (MiaAI-Lab 0048/0113)
inline constexpr uint32_t kReapReadyMaxBatch     = 512u;        // 512-entry reapReady split (TensorFold espa_expert_stream)
inline constexpr uint32_t kMaxSqeBytes           = 0x7FFFF000u; // Largest 4 KiB-aligned < 2 GiB SQE len (prevents INT_MAX wrap)
inline constexpr uint64_t kBlkMqMaxInflightBytes = 96ULL * 1024ULL * 1024ULL; // 96 MiB Samsung blk-mq inflight ceiling (< 128 MiB cliff)
inline constexpr uint32_t kBlkMqMaxInflightMdts  = static_cast<uint32_t>(kBlkMqMaxInflightBytes / kMdtsBytes); // 768 x 128 KiB
inline constexpr uint64_t kPadTag                = (1ULL << 63); // Bit 63 sentinel for mod-8 pad reads

static_assert(kApstKeepaliveMs >= kMinApstKeepaliveMs && kApstKeepaliveMs <= kMaxApstKeepaliveMs,
              "APST keepalive must be in [5, 10] ms (never 25 ms!)");
static_assert(kApstKeepaliveMs < 25u, "25 ms APST keepalive sits inside Stage-1 SSD sleep cliff");
static_assert((kRingEntries & (kRingEntries - 1u)) == 0u && kRingEntries >= 128u,
              "io_uring entries must be a power of two >= 128");
static_assert(kBlkMqMaxInflightBytes == 96ULL * 1024ULL * 1024ULL && kBlkMqMaxInflightMdts == 768u,
              "Samsung blk-mq inflight cap must be exact 96 MiB (768 x 128 KiB)");
static_assert((kMaxSqeBytes % kPageBytes) == 0u && kMaxSqeBytes <= 0x7FFFF000u,
              "max_sqe_bytes must be 4 KiB aligned and <= 0x7FFFF000");

// Generation-tagged user_data:
//   Bit 63      : 0 for real reads, 1 (kPadTag) for mod-8 dummy pad reads
//   Bits 32..62 : 31-bit non-zero monotonic batch generation
//   Bits  0..31 : slot_or_len payload (e.g., expected byte length or packed slot/chunk ID)
inline constexpr uint32_t kMaxUserDataGen = 0x7FFFFFFFu;

inline constexpr uint64_t encode_user_data(uint32_t gen, uint32_t slot_or_len) noexcept {
    const uint32_t g = (gen & kMaxUserDataGen);
    return (static_cast<uint64_t>(g == 0u ? 1u : g) << 32u) | static_cast<uint64_t>(slot_or_len);
}

inline constexpr bool user_data_is_pad(uint64_t ud) noexcept {
    return ud == kPadTag;
}

inline constexpr uint32_t user_data_gen(uint64_t ud) noexcept {
    return static_cast<uint32_t>((ud >> 32u) & kMaxUserDataGen);
}

inline constexpr uint32_t user_data_payload(uint64_t ud) noexcept {
    return static_cast<uint32_t>(ud & 0xFFFFFFFFULL);
}

inline constexpr uint32_t next_generation(uint32_t cur) noexcept {
    const uint32_t n = (cur + 1u) & kMaxUserDataGen;
    return (n == 0u) ? 1u : n;
}

inline bool is_o_direct_aligned(uint64_t file_offset, const void* dst, uint32_t byte_len) noexcept {
    if (byte_len == 0u) return true;
    if (!dst) return false;
    return ((file_offset % kPageBytes) == 0ULL) &&
           ((byte_len % kPageBytes) == 0u) &&
           ((reinterpret_cast<uintptr_t>(dst) % kPageBytes) == 0u);
}

inline uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Best-effort Cortex-X925 core pinning & SCHED_FIFO elevation (Linux only).
bool pin_io_thread(int cpu_id, int sched_fifo_prio = 45) noexcept;

// ============================================================================
// HOST_NUMA VMM / 64 KiB Aligned Slab Wrapper (CUDA VMM on GB10, posix on host)
// ============================================================================

class Tp2HostNumaSlab {
public:
    Tp2HostNumaSlab() = default;
    ~Tp2HostNumaSlab() { free(); }

    Tp2HostNumaSlab(const Tp2HostNumaSlab&)            = delete;
    Tp2HostNumaSlab& operator=(const Tp2HostNumaSlab&) = delete;

    Tp2HostNumaSlab(Tp2HostNumaSlab&& other) noexcept;
    Tp2HostNumaSlab& operator=(Tp2HostNumaSlab&& other) noexcept;

    bool alloc(size_t req_bytes, bool zero_init = true, bool for_uring_register = false) noexcept;
    void free() noexcept;

    // Quarantines the slab (intentionally retains backing allocation on teardown) if
    // IORING_UNREGISTER_BUFFERS returned -EBUSY so in-flight kernel DMA cannot cause UAF.
    void quarantine() noexcept { quarantined_ = true; }
    bool is_quarantined() const noexcept { return quarantined_; }

    void*       data() noexcept { return ptr_; }
    const void* data() const noexcept { return ptr_; }
    uint8_t*    bytes_ptr() noexcept { return static_cast<uint8_t*>(ptr_); }
    const uint8_t* bytes_ptr() const noexcept { return static_cast<const uint8_t*>(ptr_); }
    size_t      requested_bytes() const noexcept { return req_bytes_; }
    size_t      alloc_bytes() const noexcept { return alloc_bytes_; }
    bool        is_cuda_vmm() const noexcept { return is_cuda_vmm_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr && alloc_bytes_ > 0u; }

private:
    void*    ptr_         = nullptr;
    size_t   req_bytes_   = 0u;
    size_t   alloc_bytes_ = 0u;
    uint64_t vmm_handle_  = 0ULL;
    bool     is_cuda_vmm_ = false;
    bool     quarantined_ = false;
};

// ============================================================================
// Registered Fixed-Buffer Table Layout (Enforces Linux <= 1 GiB per iovec)
// ============================================================================

struct RegisteredBufDesc {
    void*  base  = nullptr;
    size_t bytes = 0u;
};

struct RegisteredBufLayout {
    PoolBackingMode                mode = PoolBackingMode::HybridCudaMallocHostNuma;
    std::vector<RegisteredBufDesc> bufs;
    uint16_t                       demand_staging_buf_idx = 0u; // Mode A only
    uint16_t                       prefill_buf_idx_base   = 0u; // 2 consecutive banks
    uint16_t                       probation_buf_idx      = 0u; // Optional (0xFFFF if disabled)
    uint16_t                       pad_buf_idx            = 0u; // 4 KiB mod-8 dummy pad buf

    static constexpr uint16_t kUnusedBufIdx = 0xFFFFu;
};

inline bool validate_registered_buffers(
    const std::vector<RegisteredBufDesc>& bufs,
    std::string* err_out = nullptr
) {
    if (err_out) err_out->clear();
    if (bufs.empty()) {
        if (err_out) *err_out = "registered buffer list is empty";
        return false;
    }
    if (bufs.size() > 1024u) {
        if (err_out) *err_out = "registered buffer count exceeds Linux 1024 iovec limit";
        return false;
    }
    for (size_t i = 0u; i < bufs.size(); ++i) {
        const auto& b = bufs[i];
        if (!b.base || b.bytes == 0u) {
            if (err_out) *err_out = "registered buffer has null base or zero length";
            return false;
        }
        if (static_cast<uint64_t>(b.bytes) > kMaxRegisteredBufBytes) {
            if (err_out) {
                char msg[160];
                std::snprintf(msg, sizeof(msg),
                              "registered buffer[%zu] size %zu exceeds 1 GiB IORING_REGISTER_BUFFERS limit",
                              i, b.bytes);
                *err_out = msg;
            }
            return false;
        }
        if ((b.bytes % kPageBytes) != 0u ||
            (reinterpret_cast<uintptr_t>(b.base) % kPageBytes) != 0u) {
            if (err_out) *err_out = "registered buffer is not 4 KiB O_DIRECT aligned";
            return false;
        }
    }
    return true;
}

// Per-sub-slab byte sizes for Mode B, split by expert_slab_layout(slot_bytes): 112 slots per slab at 9 MiB, 56 at
// 18 MiB. Fails if a slab would exceed 1 GiB, or if `N` slabs cannot hold the layer (18 MiB slots need 7).
template <size_t N>
inline bool plan_mode_b_layer_slab_sizes(
    const std::array<uint32_t, kNumLayers>& layer_caps,
    uint64_t slot_bytes,
    std::array<std::array<uint64_t, N>, kNumLayers>& out_slab_bytes,
    uint32_t* out_active_slabs = nullptr
) noexcept {
    const ExpertSlabLayout layout = expert_slab_layout(slot_bytes);
    if (!layout.valid()) return false;
    uint32_t active = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        uint32_t rem = std::min<uint32_t>(layer_caps[l], kNumExperts);
        for (size_t k = 0u; k < N; ++k) {
            const uint32_t slots = std::min<uint32_t>(rem, layout.split_slots);
            const uint64_t bytes = static_cast<uint64_t>(slots) * slot_bytes;
            if (bytes > kMaxRegisteredBufBytes) return false;
            out_slab_bytes[l][k] = bytes;
            if (slots > 0u) ++active;
            rem -= slots;
        }
        if (rem != 0u) return false;
    }
    if (out_active_slabs) *out_active_slabs = active;
    return true;
}

// ============================================================================
// Fault Codes & Rank-Symmetric Post-Step Fault Vote Contract
// ============================================================================

enum class NvmeFaultCode : uint32_t {
    None             = 0u,
    IoError          = 1u,
    ShortRead        = 2u,
    Timeout          = 3u,
    ForeignCqe       = 4u,
    RingClosed       = 5u,
    BadAlign         = 6u,
    BufRange         = 7u,
    OverCap          = 8u,
    RingSetupFailed  = 9u,
    BadFileHeader    = 10u,
    Sha256Mismatch   = 11u,
    Aborted          = 12u,
};

// Bounded 30 s flushSq() backoff loop for EAGAIN/EBUSY/EINTR transient submission stalls
// (Credits: MiaAI-Lab 0048/0113, Ash Hart / TensorFold `espa_expert_stream`).
// `submit_once(remaining, out_errno)` returns > 0 (SQEs consumed), 0 (the kernel sees no entry: a fault), or < 0 with
// `out_errno`.
template <typename SubmitOnceFn>
inline bool flush_sq_bounded(
    uint32_t count,
    uint32_t timeout_ms,
    SubmitOnceFn&& submit_once,
    uint32_t& out_submitted,
    NvmeFaultCode& out_fault
) noexcept {
    out_submitted = 0u;
    out_fault     = NvmeFaultCode::None;
    if (count == 0u) return true;

    const uint64_t eff_ms = (timeout_ms > 0u) ? static_cast<uint64_t>(timeout_ms)
                                              : static_cast<uint64_t>(kFlushSqTimeoutMs);
    const uint64_t deadline_ns = steady_now_ns() + eff_ms * 1000000ULL;

    uint32_t to_submit = count;
    uint32_t retry_iter = 0u;
    while (to_submit > 0u) {
        int err = 0;
        const int rc = submit_once(to_submit, err);
        if (rc > 0) {
            const uint32_t s = std::min<uint32_t>(static_cast<uint32_t>(rc), to_submit);
            out_submitted += s;
            to_submit     -= s;
            retry_iter     = 0u;
            continue;
        }
        if (rc < 0 && (err == EAGAIN || err == EBUSY || err == EINTR)) {
            if (steady_now_ns() >= deadline_ns) {
                out_fault = NvmeFaultCode::Timeout;
                return false;
            }
            if (retry_iter < 64u) {
                cpu_relax();
            } else if (retry_iter < 256u) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            } else if (retry_iter < 512u) {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            ++retry_iter;
            continue;
        }
        out_fault = NvmeFaultCode::IoError;
        return false;
    }
    return true;
}

inline const char* fault_code_name(NvmeFaultCode code) noexcept {
    switch (code) {
        case NvmeFaultCode::None:            return "none";
        case NvmeFaultCode::IoError:         return "eio";
        case NvmeFaultCode::ShortRead:       return "short_read";
        case NvmeFaultCode::Timeout:         return "timeout";
        case NvmeFaultCode::ForeignCqe:      return "foreign_cqe";
        case NvmeFaultCode::RingClosed:      return "ring_closed";
        case NvmeFaultCode::BadAlign:        return "bad_align";
        case NvmeFaultCode::BufRange:        return "buf_range";
        case NvmeFaultCode::OverCap:         return "over_cap";
        case NvmeFaultCode::RingSetupFailed: return "ring_setup_failed";
        case NvmeFaultCode::BadFileHeader:   return "bad_file_header";
        case NvmeFaultCode::Sha256Mismatch:  return "sha256_mismatch";
        case NvmeFaultCode::Aborted:         return "aborted";
        default:                             return "unknown";
    }
}

struct RankFaultVote {
    uint32_t      rank    = 0u;
    bool          faulted = false;
    NvmeFaultCode code    = NvmeFaultCode::None;
};

// Mandatory rank-symmetric post-step fault vote across both TP=2 ranks.
// Returns true iff BOTH ranks report faulted == false && code == None.
inline bool agree_post_step_ok(
    const RankFaultVote& r0,
    const RankFaultVote& r1,
    RankFaultVote* merged_out = nullptr
) noexcept {
    const bool f0 = r0.faulted || (r0.code != NvmeFaultCode::None);
    const bool f1 = r1.faulted || (r1.code != NvmeFaultCode::None);
    const bool any_fault = f0 || f1;
    if (merged_out) {
        merged_out->rank    = f0 ? r0.rank : (f1 ? r1.rank : 0u);
        merged_out->faulted = any_fault;
        if (f0) {
            merged_out->code = (r0.code != NvmeFaultCode::None) ? r0.code : NvmeFaultCode::IoError;
        } else if (f1) {
            merged_out->code = (r1.code != NvmeFaultCode::None) ? r1.code : NvmeFaultCode::IoError;
        } else {
            merged_out->code = NvmeFaultCode::None;
        }
    }
    return !any_fault;
}

// ============================================================================
// Multi-Ring Isolation & Unified 4-Priority NVMe Arbiter (`<= 96 MiB` blk-mq)
//
// Credits:
//   - MiaAI-Lab (`0046`, `0048`, `0051`, `0057`, `0113`)
//   - Ash Hart / TensorFold (`espa_expert_stream`)
//   - Christopher Owen (`spark-ds41f` `_reader.c`, `_kv_uring.c`)
//
// Unified 4 strict priorities under the `96 MiB` (`768 x 128 KiB`) Samsung
// `blk-mq` inflight ceiling:
//   - `P0_W13`                  : Active layer MoE Role-0 W13 (`6.000 MiB`)
//   - `P1_W2_L1Engram`          : Active layer MoE Role-1 W2 (`3.000 MiB`) + L1 Engram
//   - `P2_L14Engram_Lookahead`  : 12-layer L14 Engram lookahead + cross-layer MoE lookahead (`<= 16 MiB`, preemptible)
//   - `P3_KvL2`                 : Deferred NVMe KV L2 stores (`write_qd = 2`, paused whenever `expert_demand_active != 0`)
// ============================================================================

enum class IoPriority : uint8_t {
    DemandMiss   = 0u, // Highest priority: decode cold expert misses
    Engram       = 1u, // L1 / L14 Engram lookups (guaranteed reserved MDTS floor)
    PrefillSweep = 2u, // Double-buffered prefill cold sweeps
    Lookahead    = 3u, // Strictly subordinate: NEVER allowed to invert demand/prefill
};

enum class NvmePriority : uint8_t {
    P0_W13                 = 0u, // Critical Path: MoE Role-0 W13 (6.000 MiB)
    P1_W2_L1Engram         = 1u, // Immediate Overlap: MoE Role-1 W2 (3.000 MiB) + L1 Engram
    P2_L14Engram_Lookahead = 2u, // Background Speculative (preemptible): L14 Engram + Cross-Layer MoE Lookahead
    P3_KvL2                = 3u, // Deferred Writeback: NVMe KV L2 stores (write_qd=2, paused on expert demand)
};

// Distinguishes non-fatal preemption/deferral of background P2/P3/Lookahead work
// from critical-path Fatal faults so a deferred arbiter wait NEVER poisons `ring_faulted_`!
enum class ArbiterAcquireStatus : uint8_t {
    Acquired   = 0u,
    WouldBlock = 1u, // Non-fatal preemption/deferral (P2/P3/Lookahead)
    Fatal      = 2u, // Critical-path timeout, invalid cap, or already-faulted ring
};

inline constexpr bool is_background_preemptible(NvmePriority prio) noexcept {
    return prio == NvmePriority::P2_L14Engram_Lookahead || prio == NvmePriority::P3_KvL2;
}

inline constexpr bool is_background_preemptible(IoPriority prio) noexcept {
    return prio == IoPriority::Lookahead;
}

class NvmeArbiter {
public:
    static constexpr uint32_t kMaxInflightMdts         = 128u; // Legacy single-ring 16 MiB cap (preserved for Stage A)
    static constexpr uint32_t kEngramReservedMdts      = 16u;  // 2 MiB strictly reserved for Engram
    static constexpr uint32_t kPrefillYieldCap         = 32u;  // 4 MiB cap while Engram L1/L14 active
    static constexpr uint64_t kBlkMqMaxInflightBytes   = ds41::tp2::kBlkMqMaxInflightBytes; // 96 MiB
    static constexpr uint32_t kBlkMqMaxInflightMdts    = ds41::tp2::kBlkMqMaxInflightMdts;  // 768 x 128 KiB
    static constexpr uint64_t kP2LookaheadMaxBytes     = 16ULL * 1024ULL * 1024ULL;         // 16 MiB cap for P2
    static constexpr uint32_t kP2LookaheadMaxMdts      = 128u;                              // 128 x 128 KiB
    static constexpr uint32_t kP3KvL2MaxWriteQd        = 2u;                                // write_qd = 2

    NvmeArbiter() = default;

    // Active-decode write-pause gate for ds41_kv_nvme_l2 background writes.
    void enter_active_decode() noexcept {
        decode_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_active_decode() noexcept {
        dec_saturating(decode_active_);
    }

    // Demand miss queue priority signal (immediately blocks lookahead, prefill, and KV-L2 writes).
    void enter_demand() noexcept {
        demand_pending_.fetch_add(1u, std::memory_order_acq_rel);
        expert_demand_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_demand() noexcept {
        dec_saturating(demand_pending_);
        dec_saturating(expert_demand_active_);
    }

    // Explicit atomic `expert_demand_active` signal for KV-L2 write pacing (`10b_nvme_kv.cuh`).
    void enter_expert_demand() noexcept {
        expert_demand_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_expert_demand() noexcept {
        dec_saturating(expert_demand_active_);
    }
    bool is_expert_demand_active() const noexcept {
        return expert_demand_active_.load(std::memory_order_acquire) != 0u;
    }
    uint32_t expert_demand_count() const noexcept {
        return expert_demand_active_.load(std::memory_order_acquire);
    }

    // P0 W13 pending/active signal (instantly preempts P1 new starts, P2 lookahead, and P3 KV-L2).
    void enter_p0_w13() noexcept {
        p0_waiting_.fetch_add(1u, std::memory_order_acq_rel);
        expert_demand_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_p0_w13() noexcept {
        dec_saturating(p0_waiting_);
        dec_saturating(expert_demand_active_);
    }

    void enter_prefill() noexcept {
        prefill_active_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_prefill() noexcept {
        dec_saturating(prefill_active_);
    }
    // The layer whose experts the prefill stream reads for the GPU, -1 before the first one.
    void set_prefill_layer(int layer) noexcept { prefill_layer_.store(layer, std::memory_order_release); }
    int  prefill_layer() const noexcept { return prefill_layer_.load(std::memory_order_acquire); }

    void enter_engram_critical() noexcept {
        engram_critical_.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_engram_critical() noexcept {
        dec_saturating(engram_critical_);
    }

    // Strictly pauses ds41_kv_nvme_l2 background writes during active decode, expert demand, or live reads.
    bool kv_l2_writes_allowed() const noexcept {
        return expert_demand_active_.load(std::memory_order_acquire) == 0u &&
               decode_active_.load(std::memory_order_acquire) == 0u &&
               demand_pending_.load(std::memory_order_acquire) == 0u &&
               p0_waiting_.load(std::memory_order_acquire) == 0u &&
               inflight_p0_bytes_.load(std::memory_order_acquire) == 0ULL &&
               inflight_p1_bytes_.load(std::memory_order_acquire) == 0ULL &&
               inflight_p2_bytes_.load(std::memory_order_acquire) == 0ULL &&
               inflight_engram_.load(std::memory_order_acquire) == 0u &&
               inflight_weight_.load(std::memory_order_acquire) == 0u;
    }

    // P2 speculative work (12-layer L14 Engram lookahead & cross-layer MoE lookahead) permitted iff
    // zero P0/P1/demand/prefill/critical-engram pressure exists.
    // `behind_demand`: asked by the demand read itself, whose W13 has landed and whose last W2 bytes are on their way.
    bool p2_permitted(bool behind_demand = false) const noexcept {
        return p0_waiting_.load(std::memory_order_acquire) == 0u &&
               demand_pending_.load(std::memory_order_acquire) <= (behind_demand ? 1u : 0u) &&
               prefill_active_.load(std::memory_order_acquire) == 0u &&
               engram_critical_.load(std::memory_order_acquire) == 0u &&
               (behind_demand || inflight_p0_bytes_.load(std::memory_order_acquire) == 0ULL) &&
               inflight_p1_bytes_.load(std::memory_order_acquire) == 0ULL &&
               inflight_weight_.load(std::memory_order_acquire) == 0u;
    }

    bool lookahead_permitted(bool behind_demand = false) const noexcept {
        return p2_permitted(behind_demand);
    }

    // Unified 4-priority byte-granular acquisition strictly enforcing `total_inflight_bytes <= 96 MiB`
    // AND strict preemption `P0_W13 > P1_W2_L1Engram > P2_L14Engram_Lookahead > P3_KvL2`.
    // `behind_demand` matters for P2 only, see p2_permitted().
    bool try_acquire_bytes(NvmePriority prio, uint64_t bytes, bool behind_demand = false) noexcept {
        if (bytes == 0ULL) return true;
        if (bytes > kBlkMqMaxInflightBytes) return false;

        if (prio == NvmePriority::P3_KvL2) {
            if (!kv_l2_writes_allowed()) {
                p3_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            uint32_t qd = kv_write_qd_.load(std::memory_order_acquire);
            while (true) {
                if (!kv_l2_writes_allowed() || qd >= kP3KvL2MaxWriteQd) {
                    p3_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                    return false;
                }
                if (kv_write_qd_.compare_exchange_weak(qd, qd + 1u, std::memory_order_acq_rel)) {
                    break;
                }
            }
            if (!try_add_total_bytes(bytes)) {
                dec_saturating(kv_write_qd_);
                p3_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            inflight_p3_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
            return true;
        }

        if (prio == NvmePriority::P2_L14Engram_Lookahead) {
            if (!p2_permitted(behind_demand)) {
                p2_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            uint64_t cur_p2 = inflight_p2_bytes_.load(std::memory_order_acquire);
            while (true) {
                if (!p2_permitted(behind_demand) || cur_p2 + bytes > kP2LookaheadMaxBytes) {
                    p2_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                    lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                    return false;
                }
                if (inflight_p2_bytes_.compare_exchange_weak(cur_p2, cur_p2 + bytes, std::memory_order_acq_rel)) {
                    break;
                }
            }
            if (!try_add_total_bytes(bytes)) {
                sub_saturating_u64(inflight_p2_bytes_, bytes);
                p2_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            // Re-check P0/P1 arrival after claiming bytes to eliminate preemption window.
            if (!p2_permitted(behind_demand)) {
                sub_saturating_u64(total_inflight_bytes_, bytes);
                sub_saturating_u64(inflight_p2_bytes_, bytes);
                p2_preempted_.fetch_add(1ULL, std::memory_order_relaxed);
                lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            return true;
        }

        if (prio == NvmePriority::P1_W2_L1Engram) {
            // Strictly yield to waiting P0_W13 demand!
            if (p0_waiting_.load(std::memory_order_acquire) > 0u) {
                p1_yielded_to_p0_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            if (!try_add_total_bytes(bytes)) return false;
            inflight_p1_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
            return true;
        }

        // NvmePriority::P0_W13: highest critical-path priority under the 96 MiB blk-mq ceiling.
        if (!try_add_total_bytes(bytes)) return false;
        inflight_p0_bytes_.fetch_add(bytes, std::memory_order_acq_rel);
        return true;
    }

    ArbiterAcquireStatus try_acquire_bytes_status(NvmePriority prio, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return ArbiterAcquireStatus::Acquired;
        if (bytes > kBlkMqMaxInflightBytes) return ArbiterAcquireStatus::Fatal;
        if (try_acquire_bytes(prio, bytes)) return ArbiterAcquireStatus::Acquired;
        return ArbiterAcquireStatus::WouldBlock;
    }

    ArbiterAcquireStatus try_acquire_status(IoPriority prio, uint32_t mdts_units) noexcept {
        if (mdts_units == 0u) return ArbiterAcquireStatus::Acquired;
        if (mdts_units > kMaxInflightMdts) return ArbiterAcquireStatus::Fatal;
        if (try_acquire(prio, mdts_units)) return ArbiterAcquireStatus::Acquired;
        return ArbiterAcquireStatus::WouldBlock;
    }

    void release_bytes(NvmePriority prio, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return;
        sub_saturating_u64(total_inflight_bytes_, bytes);
        switch (prio) {
            case NvmePriority::P0_W13:
                sub_saturating_u64(inflight_p0_bytes_, bytes);
                break;
            case NvmePriority::P1_W2_L1Engram:
                sub_saturating_u64(inflight_p1_bytes_, bytes);
                break;
            case NvmePriority::P2_L14Engram_Lookahead:
                sub_saturating_u64(inflight_p2_bytes_, bytes);
                break;
            case NvmePriority::P3_KvL2:
                sub_saturating_u64(inflight_p3_bytes_, bytes);
                dec_saturating(kv_write_qd_);
                break;
        }
    }

    bool try_acquire_prio(NvmePriority prio, uint32_t mdts_units) noexcept {
        if (mdts_units == 0u) return true;
        return try_acquire_bytes(prio, static_cast<uint64_t>(mdts_units) * kMdtsBytes);
    }

    void release_prio(NvmePriority prio, uint32_t mdts_units) noexcept {
        if (mdts_units == 0u) return;
        release_bytes(prio, static_cast<uint64_t>(mdts_units) * kMdtsBytes);
    }

    // Convenience KV-L2 `write_qd = 2` slot acquisition (4 KiB minimal byte charge or caller block bytes).
    bool try_acquire_kv_write_slot(uint64_t block_bytes = kPageBytes) noexcept {
        return try_acquire_bytes(NvmePriority::P3_KvL2, block_bytes);
    }
    void release_kv_write_slot(uint64_t block_bytes = kPageBytes) noexcept {
        release_bytes(NvmePriority::P3_KvL2, block_bytes);
    }

    // Lock-free MDTS credit acquisition enforcing Demand > Engram > Prefill > Lookahead
    // AND accounting against the global `96 MiB` (`768 x 128 KiB`) blk-mq ceiling.
    bool try_acquire(IoPriority prio, uint32_t mdts_units) noexcept {
        if (mdts_units == 0u) return true;
        const uint64_t req_bytes = static_cast<uint64_t>(mdts_units) * kMdtsBytes;
        if (prio == IoPriority::Lookahead) {
            if (!lookahead_permitted()) {
                lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
            const uint32_t cap = kMaxInflightMdts - kEngramReservedMdts;
            if (mdts_units > cap) return false;
            uint32_t cur_w = inflight_weight_.load(std::memory_order_acquire);
            while (true) {
                if (!lookahead_permitted()) {
                    lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t cur_e = inflight_engram_.load(std::memory_order_acquire);
                if (cur_w != 0u || cur_w + cur_e + mdts_units > cap) {
                    lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                    return false;
                }
                if (inflight_weight_.compare_exchange_weak(
                        cur_w, cur_w + mdts_units, std::memory_order_acq_rel)) {
                    if (!try_add_total_bytes(req_bytes)) {
                        sub_saturating_u32(inflight_weight_, mdts_units);
                        lookahead_rejected_.fetch_add(1ULL, std::memory_order_relaxed);
                        return false;
                    }
                    return true;
                }
            }
        }

        if (prio == IoPriority::Engram) {
            uint32_t cur_e = inflight_engram_.load(std::memory_order_acquire);
            while (true) {
                const uint32_t cur_w = inflight_weight_.load(std::memory_order_acquire);
                if (cur_e + cur_w + mdts_units > kMaxInflightMdts) return false;
                if (inflight_engram_.compare_exchange_weak(
                        cur_e, cur_e + mdts_units, std::memory_order_acq_rel)) {
                    if (!try_add_total_bytes(req_bytes)) {
                        sub_saturating_u32(inflight_engram_, mdts_units);
                        return false;
                    }
                    return true;
                }
            }
        }

        if (prio == IoPriority::PrefillSweep) {
            if (demand_pending_.load(std::memory_order_acquire) > 0u ||
                p0_waiting_.load(std::memory_order_acquire) > 0u) return false;
            const uint32_t base_cap = kMaxInflightMdts - kEngramReservedMdts;
            uint32_t cur_w = inflight_weight_.load(std::memory_order_acquire);
            while (true) {
                if (demand_pending_.load(std::memory_order_acquire) > 0u ||
                    p0_waiting_.load(std::memory_order_acquire) > 0u) return false;
                const uint32_t limit = (engram_critical_.load(std::memory_order_acquire) > 0u)
                                           ? std::min<uint32_t>(kPrefillYieldCap, base_cap)
                                           : base_cap;
                const uint32_t cur_e = inflight_engram_.load(std::memory_order_acquire);
                if (cur_w + mdts_units > limit || cur_w + cur_e + mdts_units > kMaxInflightMdts) {
                    return false;
                }
                if (inflight_weight_.compare_exchange_weak(
                        cur_w, cur_w + mdts_units, std::memory_order_acq_rel)) {
                    if (!try_add_total_bytes(req_bytes)) {
                        sub_saturating_u32(inflight_weight_, mdts_units);
                        return false;
                    }
                    return true;
                }
            }
        }

        // IoPriority::DemandMiss: always leaves Engram's reserved floor intact; never silently clamps weight.
        const uint32_t weight_cap = kMaxInflightMdts - kEngramReservedMdts;
        if (mdts_units > weight_cap) return false;
        uint32_t cur_w = inflight_weight_.load(std::memory_order_acquire);
        while (true) {
            const uint32_t cur_e = inflight_engram_.load(std::memory_order_acquire);
            if (cur_w + mdts_units > weight_cap || cur_w + cur_e + mdts_units > kMaxInflightMdts) {
                return false;
            }
            if (inflight_weight_.compare_exchange_weak(
                    cur_w, cur_w + mdts_units, std::memory_order_acq_rel)) {
                if (!try_add_total_bytes(req_bytes)) {
                    sub_saturating_u32(inflight_weight_, mdts_units);
                    return false;
                }
                return true;
            }
        }
    }

    void release(IoPriority prio, uint32_t mdts_units) noexcept {
        if (mdts_units == 0u) return;
        sub_saturating_u64(total_inflight_bytes_, static_cast<uint64_t>(mdts_units) * kMdtsBytes);
        if (prio == IoPriority::Engram) {
            sub_saturating_u32(inflight_engram_, mdts_units);
            return;
        }
        sub_saturating_u32(inflight_weight_, mdts_units);
    }

    uint32_t inflight_engram_mdts() const noexcept { return inflight_engram_.load(std::memory_order_acquire); }
    uint32_t inflight_weight_mdts() const noexcept { return inflight_weight_.load(std::memory_order_acquire); }
    uint32_t demand_pending() const noexcept       { return demand_pending_.load(std::memory_order_acquire); }
    uint32_t prefill_active() const noexcept       { return prefill_active_.load(std::memory_order_acquire); }
    uint32_t decode_active() const noexcept        { return decode_active_.load(std::memory_order_acquire); }
    uint64_t lookahead_rejected() const noexcept   { return lookahead_rejected_.load(std::memory_order_relaxed); }

    uint64_t total_inflight_bytes() const noexcept { return total_inflight_bytes_.load(std::memory_order_acquire); }
    uint64_t peak_inflight_bytes() const noexcept  { return peak_inflight_bytes_.load(std::memory_order_acquire); }
    uint64_t inflight_p0_bytes() const noexcept    { return inflight_p0_bytes_.load(std::memory_order_acquire); }
    uint64_t inflight_p1_bytes() const noexcept    { return inflight_p1_bytes_.load(std::memory_order_acquire); }
    uint64_t inflight_p2_bytes() const noexcept    { return inflight_p2_bytes_.load(std::memory_order_acquire); }
    uint64_t inflight_p3_bytes() const noexcept    { return inflight_p3_bytes_.load(std::memory_order_acquire); }
    uint32_t kv_write_qd() const noexcept          { return kv_write_qd_.load(std::memory_order_acquire); }
    uint64_t p1_yielded_to_p0() const noexcept     { return p1_yielded_to_p0_.load(std::memory_order_relaxed); }
    uint64_t p2_preempted() const noexcept         { return p2_preempted_.load(std::memory_order_relaxed); }
    uint64_t p3_preempted() const noexcept         { return p3_preempted_.load(std::memory_order_relaxed); }

    struct ActiveDecodeGuard {
        NvmeArbiter* arb = nullptr;
        explicit ActiveDecodeGuard(NvmeArbiter* a) noexcept : arb(a) {
            if (arb) arb->enter_active_decode();
        }
        ~ActiveDecodeGuard() noexcept {
            if (arb) arb->exit_active_decode();
        }
        ActiveDecodeGuard(const ActiveDecodeGuard&)            = delete;
        ActiveDecodeGuard& operator=(const ActiveDecodeGuard&) = delete;
    };

    struct DemandGuard {
        NvmeArbiter* arb = nullptr;
        explicit DemandGuard(NvmeArbiter* a) noexcept : arb(a) {
            if (arb) arb->enter_demand();
        }
        ~DemandGuard() noexcept {
            if (arb) arb->exit_demand();
        }
        DemandGuard(const DemandGuard&)            = delete;
        DemandGuard& operator=(const DemandGuard&) = delete;
    };

    struct P0W13Guard {
        NvmeArbiter* arb = nullptr;
        explicit P0W13Guard(NvmeArbiter* a) noexcept : arb(a) {
            if (arb) arb->enter_p0_w13();
        }
        ~P0W13Guard() noexcept {
            if (arb) arb->exit_p0_w13();
        }
        P0W13Guard(const P0W13Guard&)            = delete;
        P0W13Guard& operator=(const P0W13Guard&) = delete;
    };

private:
    static void dec_saturating(std::atomic<uint32_t>& a) noexcept {
        uint32_t cur = a.load(std::memory_order_acquire);
        while (cur > 0u && !a.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
    }

    static void sub_saturating_u32(std::atomic<uint32_t>& a, uint32_t n) noexcept {
        uint32_t cur = a.load(std::memory_order_acquire);
        while (cur > 0u) {
            const uint32_t next = (cur > n) ? (cur - n) : 0u;
            if (a.compare_exchange_weak(cur, next, std::memory_order_acq_rel)) break;
        }
    }

    static void sub_saturating_u64(std::atomic<uint64_t>& a, uint64_t n) noexcept {
        uint64_t cur = a.load(std::memory_order_acquire);
        while (cur > 0ULL) {
            const uint64_t next = (cur > n) ? (cur - n) : 0ULL;
            if (a.compare_exchange_weak(cur, next, std::memory_order_acq_rel)) break;
        }
    }

    bool try_add_total_bytes(uint64_t bytes) noexcept {
        uint64_t cur = total_inflight_bytes_.load(std::memory_order_acquire);
        while (true) {
            if (bytes > kBlkMqMaxInflightBytes || cur > kBlkMqMaxInflightBytes - bytes) {
                return false;
            }
            const uint64_t next = cur + bytes;
            if (total_inflight_bytes_.compare_exchange_weak(cur, next, std::memory_order_acq_rel)) {
                uint64_t pk = peak_inflight_bytes_.load(std::memory_order_relaxed);
                while (next > pk && !peak_inflight_bytes_.compare_exchange_weak(
                                        pk, next, std::memory_order_relaxed)) {}
                return true;
            }
        }
    }

    std::atomic<uint32_t> inflight_engram_{0u};
    std::atomic<uint32_t> inflight_weight_{0u};
    std::atomic<uint32_t> demand_pending_{0u};
    std::atomic<uint32_t> expert_demand_active_{0u};
    std::atomic<uint32_t> p0_waiting_{0u};
    std::atomic<uint32_t> prefill_active_{0u};
    std::atomic<int>      prefill_layer_{-1};
    std::atomic<uint32_t> decode_active_{0u};
    std::atomic<uint32_t> engram_critical_{0u};
    std::atomic<uint32_t> kv_write_qd_{0u};
    std::atomic<uint64_t> total_inflight_bytes_{0ULL};
    std::atomic<uint64_t> peak_inflight_bytes_{0ULL};
    std::atomic<uint64_t> inflight_p0_bytes_{0ULL};
    std::atomic<uint64_t> inflight_p1_bytes_{0ULL};
    std::atomic<uint64_t> inflight_p2_bytes_{0ULL};
    std::atomic<uint64_t> inflight_p3_bytes_{0ULL};
    std::atomic<uint64_t> lookahead_rejected_{0ULL};
    std::atomic<uint64_t> p1_yielded_to_p0_{0ULL};
    std::atomic<uint64_t> p2_preempted_{0ULL};
    std::atomic<uint64_t> p3_preempted_{0ULL};
};

// ============================================================================
// MDTS + Mod-8 SQE Chunking Planner
// ============================================================================

enum class StripePolicy : uint8_t {
    // Splits every read strictly into <= max_sqe_bytes (128 KiB MDTS).
    // For a 9.000 MiB TP=2 expert, produces exactly 72 x 128 KiB = 9 x 8 SQEs!
    Mdts128K  = 0u,
    // k=1 -> 72 x 128 KiB, k=2 -> 2 x 24 x 384 KiB (48 SQEs), k>=3 -> 8 x 1,152 KiB/expert
    // (always exact 128 KiB MDTS multiples AND always exact mod-8!).
    Adaptive  = 1u,
    // Single large O_DIRECT SQE per ExpertReadOp up to kMaxSqeBytes (1x6 MiB W13,
    // 1x3 MiB W2, 1x9 MiB prefill). Linux blk-mq splits into 48/24/72 hardware 128 KiB
    // BIOs automatically -> 11.44-12.91 GB/s on GB10 NVMe (>2.1x faster than Mdts128K).
    // Whole raw experts need no pad reads; compact ones and rests of a read-ahead do (append_irq_pads).
    LargeRole = 2u,
};

inline const char* stripe_policy_name(StripePolicy p) noexcept {
    switch (p) {
        case StripePolicy::Mdts128K:  return "mdts128k";
        case StripePolicy::Adaptive:  return "adaptive";
        case StripePolicy::LargeRole: return "large";
        default:                      return "unknown";
    }
}

inline StripePolicy parse_stripe_policy(const char* val, StripePolicy fallback = StripePolicy::LargeRole) noexcept {
    if (!val || val[0] == '\0') return fallback;
    auto eq_ci = [](const char* a, const char* b) noexcept -> bool {
        while (*a && *b) {
            char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
            if (ca != cb) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(val, "large") || eq_ci(val, "large_role") || eq_ci(val, "largerole")) {
        return StripePolicy::LargeRole;
    }
    if (eq_ci(val, "adaptive")) {
        return StripePolicy::Adaptive;
    }
    if (eq_ci(val, "mdts128k") || eq_ci(val, "128k") || eq_ci(val, "mdts")) {
        return StripePolicy::Mdts128K;
    }
    return fallback;
}

inline StripePolicy resolve_stripe_policy_env(StripePolicy fallback = StripePolicy::LargeRole) noexcept {
    return parse_stripe_policy(std::getenv("DS41_TP2_NVME_STRIPE_POLICY"), fallback);
}

struct ExpertReadOp {
    uint64_t file_offset = 0ULL;
    void*    dst         = nullptr;
    uint32_t byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
    uint16_t buf_index   = 0u;
    uint32_t slot_tag    = 0u; // Optional caller-defined tag
    uint32_t ready_bytes = 0u; // Role-major reads only: leading bytes the read-ahead lane has put, or is putting, at dst
};

struct UringReadSqe {
    uint64_t file_offset = 0ULL;
    void*    dst         = nullptr;
    uint32_t len         = 0u;
    uint16_t buf_index   = 0u;
    uint64_t user_data   = 0ULL;
    bool     is_pad      = false;
};

struct UringCqe {
    uint64_t user_data = 0ULL;
    int32_t  res       = 0;
};

// Drive commands of one read: the kernel splits an SQE at `mdts_bytes`.
inline constexpr uint32_t nvme_commands(uint32_t bytes, uint32_t mdts_bytes) noexcept {
    return std::max<uint32_t>(1u, static_cast<uint32_t>((uint64_t{bytes} + mdts_bytes - 1u) / mdts_bytes));
}

// The drive raises an interrupt after every 8th finished command, or when a timer runs out about 0.1 ms later. So a
// batch whose commands are no multiple of 8 gets up to 7 reads of the first page of the file, and its last bytes do not
// wait for the timer. `ahead_commands` are in flight already. Appends to `sqes` and returns the number of pad reads, 0
// if they do not fit in the ring.
inline uint32_t append_irq_pads(
    std::vector<UringReadSqe>& sqes, uint32_t mdts_bytes, uint32_t ring_entries, void* pad_buf, uint16_t pad_buf_index,
    uint32_t ahead_commands = 0u
) {
    if (pad_buf == nullptr || sqes.empty()) return 0u;
    uint64_t commands = ahead_commands;
    for (const UringReadSqe& s : sqes) commands += nvme_commands(s.len, mdts_bytes);
    const uint32_t pads = static_cast<uint32_t>((kIrqModulus - commands % kIrqModulus) % kIrqModulus);
    if (sqes.size() + pads > ring_entries) return 0u;
    UringReadSqe pad{};
    pad.dst       = pad_buf;
    pad.len       = kPageBytes;
    pad.buf_index = pad_buf_index;
    pad.user_data = kPadTag;
    pad.is_pad    = true;
    sqes.insert(sqes.end(), pads, pad);
    return pads;
}

// Splits ExpertReadOp[0..count-1] into MDTS-aligned SQEs tagged with generation `gen`.
// Returns false on invalid arguments, misalignment, or offset overflow.
inline bool plan_expert_read_sqes(
    const ExpertReadOp* ops,
    uint32_t count,
    uint32_t gen,
    StripePolicy stripe_policy,
    uint32_t mdts_bytes,
    bool pad_mod8_enabled,
    void* pad_buf,
    uint16_t pad_buf_index,
    uint32_t ring_entries,
    std::vector<UringReadSqe>& out_sqes,
    uint32_t* out_real_sqes = nullptr,
    uint32_t* out_pad_sqes = nullptr
) {
    out_sqes.clear();
    if (out_real_sqes) *out_real_sqes = 0u;
    if (out_pad_sqes)  *out_pad_sqes  = 0u;
    if (mdts_bytes < kPageBytes || (mdts_bytes % kPageBytes) != 0u ||
        mdts_bytes > kMaxSqeBytes || ring_entries == 0u) {
        return false;
    }
    if (count == 0u) return true;
    if (!ops) return false;

    uint32_t stripe_bytes = mdts_bytes;
    if (stripe_policy == StripePolicy::LargeRole) {
        stripe_bytes = kMaxSqeBytes;            // 1 SQE per op up to kMaxSqeBytes (blk-mq splits into 128 KiB BIOs)
    } else if (stripe_policy == StripePolicy::Adaptive) {
        if (count == 1u) {
            stripe_bytes = mdts_bytes;          // 128 KiB -> 72 SQEs for 9 MiB (9 x 8)
        } else if (count == 2u) {
            stripe_bytes = mdts_bytes * 3u;     // 384 KiB -> 48 SQEs for 2 x 9 MiB (6 x 8)
        } else {
            stripe_bytes = mdts_bytes * 9u;     // 1,152 KiB -> 8 SQEs/expert for 9 MiB (mod-8!)
        }
    }

    for (uint32_t i = 0u; i < count; ++i) {
        const auto& op = ops[i];
        if (op.byte_len == 0u) continue;
        if (!is_o_direct_aligned(op.file_offset, op.dst, op.byte_len)) return false;
        if (op.file_offset > std::numeric_limits<uint64_t>::max() - op.byte_len) return false;

        auto* dst_bytes = static_cast<uint8_t*>(op.dst);
        uint32_t pos = 0u;
        uint32_t rem = op.byte_len;
        while (rem > 0u) {
            const uint32_t clen = std::min<uint32_t>(rem, stripe_bytes);
            UringReadSqe sqe{};
            sqe.file_offset = op.file_offset + pos;
            sqe.dst         = dst_bytes + pos;
            sqe.len         = clen;
            sqe.buf_index   = op.buf_index;
            sqe.user_data   = encode_user_data(gen, clen);
            sqe.is_pad      = false;
            out_sqes.push_back(sqe);
            pos += clen;
            rem -= clen;
        }
    }

    const uint32_t real_cnt = static_cast<uint32_t>(out_sqes.size());
    const uint32_t pad_cnt =
        pad_mod8_enabled ? append_irq_pads(out_sqes, mdts_bytes, ring_entries, pad_buf, pad_buf_index) : 0u;
    if (out_real_sqes) *out_real_sqes = real_cnt;
    if (out_pad_sqes)  *out_pad_sqes  = pad_cnt;
    return true;
}

// Largest merged read: ten experts of 9 MiB (W=2) or five of 18 MiB (W=1). This bounds one SQE, not what is in
// flight. The merged reads of a prefill bank are submitted together: with the default bank sizes up to 432 MiB (24
// slots of 18 MiB) at W=1 and 360 MiB (40 slots of 9 MiB) at W=2. The arbiter counts such a bank as at most 14 MiB
// (kMaxInflightMdts minus the Engram reserve), so its 96 MiB ceiling does not cover prefill banks.
inline constexpr uint64_t kMaxCoalescedSqeBytes = kBlkMqMaxInflightBytes;
static_assert(kMaxCoalescedSqeBytes <= kMaxSqeBytes);

// Coalesces contiguous (file_offset, dst, buf_index) O_DIRECT-aligned ExpertReadOps
// up to kMaxCoalescedSqeBytes so sequential bank runs become single large READ_FIXED SQEs.
inline bool coalesce_contiguous_read_ops(
    const ExpertReadOp* ops,
    uint32_t count,
    std::vector<ExpertReadOp>& out_ops
) {
    out_ops.clear();
    if (count == 0u) return true;
    if (!ops) return false;
    out_ops.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const auto& op = ops[i];
        if (op.byte_len == 0u) continue;
        if (!op.dst || !is_o_direct_aligned(op.file_offset, op.dst, op.byte_len)) {
            out_ops.clear();
            return false;
        }
        if (op.file_offset > std::numeric_limits<uint64_t>::max() - op.byte_len) {
            out_ops.clear();
            return false;
        }
        if (!out_ops.empty()) {
            ExpertReadOp& prev = out_ops.back();
            const uint64_t merged_len =
                static_cast<uint64_t>(prev.byte_len) + static_cast<uint64_t>(op.byte_len);
            const bool same_buf = (prev.buf_index == op.buf_index);
            const bool adj_off  = (op.file_offset == prev.file_offset + static_cast<uint64_t>(prev.byte_len));
            const bool adj_dst  = (static_cast<const uint8_t*>(op.dst) ==
                                   static_cast<const uint8_t*>(prev.dst) + prev.byte_len);
            if (same_buf && adj_off && adj_dst && merged_len <= kMaxCoalescedSqeBytes) {
                prev.byte_len = static_cast<uint32_t>(merged_len);
                continue;
            }
        }
        out_ops.push_back(op);
    }
    return true;
}

// ============================================================================
// Backend Interface (Linux Raw io_uring vs Portable SimUringBackend)
// ============================================================================

struct UringBackendConfig {
    uint32_t ring_entries    = kRingEntries;
    uint32_t enter_timeout_ms = kDefaultEnterTimeoutMs; // 15 s IORING_ENTER_EXT_ARG timeout
    uint64_t decode_spin_ns  = kDecodeCqSpinNs;
    uint64_t async_spin_ns   = kAsyncCqSpinNs;
    bool     spin_cq         = true;
    bool     use_o_direct    = true;
};

class INvmeUringBackend {
public:
    virtual ~INvmeUringBackend() = default;

    virtual bool init(
        const UringBackendConfig& cfg,
        const std::vector<RegisteredBufDesc>& bufs,
        int data_fd
    ) = 0;

    virtual void close_ring() noexcept = 0;
    virtual bool is_open() const noexcept = 0;
    virtual bool has_registered_files() const noexcept = 0;
    virtual uint32_t ring_entries() const noexcept = 0;

    virtual bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& out_fault) = 0;

    // Blocking wait until `want_count` CQEs are reaped (bounded spin -> GETEVENTS w/ timeout).
    virtual bool wait_cqes(
        uint32_t want_count,
        bool use_decode_spin,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) = 0;

    // The same with the end of the wait (steady_now_ns()) from the caller, for a read that waits more than once.
    virtual bool wait_cqes_until(
        uint64_t /*deadline_ns*/,
        uint32_t want_count,
        bool use_decode_spin,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) {
        return wait_cqes(want_count, use_decode_spin, out_cqes, out_fault);
    }

    // Non-blocking poll (0 syscalls on Linux) reaping any ready CQEs up to `max_count`.
    virtual bool poll_cqes(
        uint32_t max_count,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) = 0;

    // Best-effort cancellation + CQE reaping on fault/shutdown.
    virtual void cancel_all_inflight() noexcept {}

    // True if IORING_UNREGISTER_BUFFERS returned -EBUSY on teardown and registered slabs
    // must be quarantined rather than freed/unmapped.
    virtual bool buffers_quarantined() const noexcept { return false; }
};

// Creates a raw Linux kernel io_uring backend (implemented in src/tp2_expert_offload.cpp).
// Returns nullptr on non-Linux hosts.
std::unique_ptr<INvmeUringBackend> create_linux_uring_backend();

// ============================================================================
// Portable SimUringBackend (Full Ring Semantics + Fault Injection on macOS/CI)
// ============================================================================

class SimUringBackend final : public INvmeUringBackend {
public:
    // Optional custom data source: fills `len` bytes at `file_offset` into `dst`.
    // If unset, reads from POSIX `data_fd` (if >= 0) or from `backing_mem` if supplied.
    using ReadSourceFn = std::function<bool(uint64_t file_offset, void* dst, uint32_t len)>;

    SimUringBackend() = default;
    explicit SimUringBackend(ReadSourceFn src) : read_source_(std::move(src)) {}
    ~SimUringBackend() override { close_ring(); }

    void set_read_source(ReadSourceFn src) {
        std::lock_guard<std::mutex> lk(mu_);
        read_source_ = std::move(src);
    }

    // Programmable fault injection hooks for exhaustive fail-closed testing
    void inject_eio_next(uint32_t count = 1u) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_eio_skip_      = 0u;
        inject_eio_remaining_ = count;
    }
    void inject_eio_after_n_sqes(uint32_t skip_real_sqes, uint32_t count = 1u) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_eio_skip_      = skip_real_sqes;
        inject_eio_remaining_ = count;
    }
    void inject_short_read_next(uint32_t short_by_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_short_bytes_ = short_by_bytes;
    }
    void inject_timeout_next() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_timeout_next_ = true;
    }
    void inject_foreign_cqe_gen_next(uint32_t bogus_gen) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_foreign_gen_ = bogus_gen;
    }
    void inject_extra_pad_cqe_next() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        inject_extra_pad_ = true;
    }
    void set_simulated_latency_us(uint32_t us) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        sim_latency_us_ = us;
    }

    uint64_t total_sqes_submitted() const noexcept { return sqes_submitted_.load(std::memory_order_acquire); }
    uint64_t total_pad_sqes() const noexcept       { return pad_sqes_.load(std::memory_order_acquire); }
    uint64_t total_bytes_read() const noexcept     { return bytes_read_.load(std::memory_order_acquire); }
    uint64_t total_submit_calls() const noexcept   { return submit_calls_.load(std::memory_order_acquire); }

    bool init(
        const UringBackendConfig& cfg,
        const std::vector<RegisteredBufDesc>& bufs,
        int data_fd
    ) override {
        std::lock_guard<std::mutex> lk(mu_);
        close_ring_locked();
        if (cfg.ring_entries == 0u) return false;
        if (!validate_registered_buffers(bufs)) return false;

        cfg_              = cfg;
        bufs_             = bufs;
        data_fd_          = data_fd;
        registered_files_ = (data_fd >= 0);
        open_             = true;
        cq_queue_.clear();
        return true;
    }

    void close_ring() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        close_ring_locked();
    }

    bool is_open() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return open_;
    }

    bool has_registered_files() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return registered_files_;
    }

    uint32_t ring_entries() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_.ring_entries;
    }

    bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& out_fault) override {
        out_fault = NvmeFaultCode::None;
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (count == 0u) return true;
        if (!sqes || count > cfg_.ring_entries) {
            out_fault = NvmeFaultCode::BufRange;
            return false;
        }
        submit_calls_.fetch_add(1ULL, std::memory_order_relaxed);

        for (uint32_t i = 0u; i < count; ++i) {
            const auto& s = sqes[i];
            if (!is_o_direct_aligned(s.file_offset, s.dst, s.len) || s.len > kMaxSqeBytes) {
                out_fault = NvmeFaultCode::BadAlign;
                return false;
            }
            if (s.buf_index >= bufs_.size()) {
                out_fault = NvmeFaultCode::BufRange;
                return false;
            }
            const auto& b = bufs_[s.buf_index];
            const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b.base);
            const uintptr_t b_hi = b_lo + b.bytes;
            const uintptr_t d_lo = reinterpret_cast<uintptr_t>(s.dst);
            const uintptr_t d_hi = d_lo + s.len;
            if (d_lo < b_lo || d_hi > b_hi || d_hi < d_lo) {
                out_fault = NvmeFaultCode::BufRange;
                return false;
            }

            sqes_submitted_.fetch_add(1ULL, std::memory_order_relaxed);
            if (s.is_pad || user_data_is_pad(s.user_data)) {
                pad_sqes_.fetch_add(1ULL, std::memory_order_relaxed);
            }

            UringCqe cqe{};
            cqe.user_data = s.user_data;

            if (inject_extra_pad_ && !s.is_pad) {
                cqe.user_data = kPadTag;
                inject_extra_pad_ = false;
                cqe.res = static_cast<int32_t>(kPageBytes);
                cq_queue_.push_back(cqe);
                continue;
            }
            if (inject_foreign_gen_ != 0u && !s.is_pad) {
                cqe.user_data = encode_user_data(inject_foreign_gen_, s.len);
                inject_foreign_gen_ = 0u;
                cqe.res = static_cast<int32_t>(s.len);
                cq_queue_.push_back(cqe);
                continue;
            }
            if (inject_eio_remaining_ > 0u && !s.is_pad) {
                if (inject_eio_skip_ > 0u) {
                    --inject_eio_skip_;
                } else {
                    --inject_eio_remaining_;
                    cqe.res = -EIO;
                    cq_queue_.push_back(cqe);
                    continue;
                }
            }
            if (inject_short_bytes_ > 0u && !s.is_pad && s.len > inject_short_bytes_) {
                const uint32_t got = s.len - inject_short_bytes_;
                inject_short_bytes_ = 0u;
                cqe.res = static_cast<int32_t>(got);
                cq_queue_.push_back(cqe);
                continue;
            }

            bool ok = true;
            if (s.is_pad) {
                std::memset(s.dst, 0, s.len);
            } else if (read_source_) {
                ok = read_source_(s.file_offset, s.dst, s.len);
            } else if (data_fd_ >= 0) {
                ok = pread_exact(data_fd_, s.dst, s.len, s.file_offset);
            } else {
                std::memset(s.dst, 0xA5, s.len);
            }

            if (ok) {
                cqe.res = static_cast<int32_t>(s.len);
                if (!s.is_pad) bytes_read_.fetch_add(s.len, std::memory_order_relaxed);
            } else {
                cqe.res = -EIO;
            }
            cq_queue_.push_back(cqe);
        }
        return true;
    }

    bool wait_cqes(
        uint32_t want_count,
        bool /*use_decode_spin*/,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        uint32_t lat_us = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!open_) {
                out_fault = NvmeFaultCode::RingClosed;
                return false;
            }
            if (inject_timeout_next_) {
                inject_timeout_next_ = false;
                out_fault = NvmeFaultCode::Timeout;
                return false;
            }
            lat_us = sim_latency_us_;
        }
        if (lat_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(lat_us));
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (cq_queue_.size() < want_count) {
            out_fault = NvmeFaultCode::Timeout;
            return false;
        }
        out_cqes.assign(cq_queue_.begin(), cq_queue_.begin() + want_count);
        cq_queue_.erase(cq_queue_.begin(), cq_queue_.begin() + want_count);
        return true;
    }

    bool poll_cqes(
        uint32_t max_count,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (inject_timeout_next_) {
            inject_timeout_next_ = false;
            out_fault = NvmeFaultCode::Timeout;
            return false;
        }
        const uint32_t take = std::min<uint32_t>(max_count, static_cast<uint32_t>(cq_queue_.size()));
        if (take > 0u) {
            out_cqes.assign(cq_queue_.begin(), cq_queue_.begin() + take);
            cq_queue_.erase(cq_queue_.begin(), cq_queue_.begin() + take);
        }
        return true;
    }

    void cancel_all_inflight() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        cq_queue_.clear();
    }

private:
    static bool pread_exact(int fd, void* dst, uint32_t len, uint64_t off) noexcept;

    void close_ring_locked() noexcept {
        open_             = false;
        registered_files_ = false;
        data_fd_          = -1;
        cq_queue_.clear();
        bufs_.clear();
    }

    mutable std::mutex             mu_;
    bool                           open_                 = false;
    bool                           registered_files_     = false;
    int                            data_fd_              = -1;
    UringBackendConfig             cfg_{};
    std::vector<RegisteredBufDesc> bufs_;
    std::vector<UringCqe>          cq_queue_;
    ReadSourceFn                   read_source_{};
    uint32_t                       inject_eio_skip_      = 0u;
    uint32_t                       inject_eio_remaining_ = 0u;
    uint32_t                       inject_short_bytes_   = 0u;
    bool                           inject_timeout_next_  = false;
    uint32_t                       inject_foreign_gen_   = 0u;
    bool                           inject_extra_pad_     = false;
    uint32_t                       sim_latency_us_       = 0u;

    std::atomic<uint64_t>          sqes_submitted_{0ULL};
    std::atomic<uint64_t>          pad_sqes_{0ULL};
    std::atomic<uint64_t>          bytes_read_{0ULL};
    std::atomic<uint64_t>          submit_calls_{0ULL};
};

// ============================================================================
// Tp2NvmeUringEngine — Hardened Multi-Mode Fixed-Buffer Engine
// ============================================================================

// Read-ahead lane: background reads for experts that a later layer will probably need. A demand read never waits
// for them. It goes out at once and shares the drive with the few chunks in flight, which is what an io_uring request
// that is already on the drive costs, because it cannot be called back.
//
// DS41_OFFLOAD_READ_AHEAD_TAIL=1, opt-in: the lane of decode starts while the last W2 bytes of a
// demand read are still on their way, so the drive does not run empty in between, and it holds 8 chunks. The drive
// needs 4 MiB in flight for its full speed (12.8 GB/s; 10.5 at 2 MiB); more only delays the next demand read.
inline constexpr uint32_t kReadAheadChunkBytes = 512u * 1024u;
inline constexpr uint32_t kReadAheadMaxChunks  = 4u;
inline constexpr uint32_t kReadAheadTailChunks = 8u;
inline constexpr uint32_t kReadAheadLane       = 16u; // what a ring can be configured to
inline constexpr uint64_t kReadAheadTailBytes  = 6ULL * 1024ULL * 1024ULL; // W2 of one expert at W=1, of two at W=2

inline bool resolve_read_ahead_tail(const char* env) noexcept {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

// DS41_OFFLOAD_READ_WINDOW=1, opt-in: a demand read that does not fit under the 96 MiB ceiling (six experts at W=1,
// twelve at W=2) keeps the drive full: the next request goes out as soon as an earlier one has landed. Without it, such
// a read waits for the read-ahead chunks, reads all W13, waits until the drive is empty, and then reads W2.
inline bool resolve_read_window(const char* env) noexcept {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

struct Tp2NvmeEngineConfig {
    UringBackendConfig backend_cfg{};
    StripePolicy       stripe_policy              = resolve_stripe_policy_env(StripePolicy::LargeRole);
    uint32_t           mdts_bytes                 = kMdtsBytes;
    bool               pad_mod8_enabled           = true;
    uint32_t           apst_keepalive_ms          = kApstKeepaliveMs;       // Clamped to [5, 10] ms
    bool               enable_apst_keepalive      = false;                  // Enable on real SSD fd
    bool               apst_active_inference_only = false;                  // When true: sleeps cleanly on condvar while idle (MiaAI-Lab 0057)
    uint32_t           arbiter_timeout_ms         = kDefaultEnterTimeoutMs; // Bounded arbiter wait deadline
    // The read-ahead lane, see try_read_ahead(). Without `read_ahead_budget` its bytes are not taken from the arbiter:
    // for a ring whose owner announces its reads itself (ds41_tp2_prefill_stream.hpp).
    uint32_t           read_ahead_chunk_bytes     = kReadAheadChunkBytes;
    uint32_t           read_ahead_chunks          = kReadAheadMaxChunks; // up to kReadAheadLane
    bool               read_ahead_budget          = true;
    bool               read_window                = resolve_read_window(std::getenv("DS41_OFFLOAD_READ_WINDOW"));
};

struct Tp2NvmeEngineStats {
    uint64_t sync_batches              = 0ULL;
    uint64_t role_major_batches        = 0ULL;
    uint64_t combined_role_major_batches = 0ULL;
    uint64_t windowed_role_major_batches = 0ULL; // of the combined ones: did not go out in one piece
    uint64_t w13_phases_done           = 0ULL;
    uint64_t w2_phases_done            = 0ULL;
    uint64_t async_batches             = 0ULL;
    uint64_t experts_read              = 0ULL;
    uint64_t sqes_submitted            = 0ULL;
    uint64_t pad_sqes_submitted        = 0ULL;
    uint64_t bytes_read                = 0ULL;
    uint64_t keepalive_ticks           = 0ULL;
    uint64_t arbiter_would_block       = 0ULL;
    uint64_t read_ahead_chunks         = 0ULL;
    uint64_t read_ahead_bytes          = 0ULL; // landed; not part of bytes_read
    uint64_t read_ahead_failed         = 0ULL;
};

struct ReadAheadResult {
    uint32_t slot_tag = 0u;
    uint32_t bytes    = 0u;
    bool     ok       = false;
};

struct ReadAheadChunk {
    enum class State : uint8_t { Free, InFlight, Landed, Failed };
    State          state       = State::Free;
    bool           needed      = false; // the running demand read counts on these bytes
    bool           needed_w2   = false; // ... for W2 only: the W13 signal does not wait for them
    uint32_t       gen         = 0u;
    uint32_t       bytes       = 0u;
    uint32_t       slot_tag    = 0u;
    const uint8_t* dst         = nullptr;
    uint64_t       deadline_ns = 0ULL; // set at submission: polling does not extend it
};

struct AsyncReadFlight {
    uint32_t gen              = 0u;
    uint32_t total_sqes       = 0u;
    uint32_t real_sqes        = 0u;
    uint32_t pad_sqes         = 0u;
    uint32_t reaped_real      = 0u;
    uint32_t reaped_pad       = 0u;
    uint32_t num_experts      = 0u;
    uint32_t mdts_units       = 0u;
    IoPriority priority       = IoPriority::PrefillSweep;
    bool     active           = false;
    bool     fault_detected   = false;
    NvmeFaultCode fault_code  = NvmeFaultCode::None;
};

class Tp2NvmeUringEngine {
public:
    Tp2NvmeUringEngine() = default;
    ~Tp2NvmeUringEngine() { shutdown(); }

    Tp2NvmeUringEngine(const Tp2NvmeUringEngine&)            = delete;
    Tp2NvmeUringEngine& operator=(const Tp2NvmeUringEngine&) = delete;

    // Initialize with an explicit backend (LinuxUringBackend or SimUringBackend),
    // registered buffer list (every entry <= 1 GiB), and optional data_fd / keepalive_fd.
    bool init(
        const Tp2NvmeEngineConfig& cfg,
        std::unique_ptr<INvmeUringBackend> backend,
        const std::vector<RegisteredBufDesc>& bufs,
        uint16_t pad_buf_index,
        void* pad_buf_ptr,
        int data_fd = -1,
        int keepalive_fd = -1,
        NvmeArbiter* arbiter = nullptr
    ) {
        shutdown();
        std::lock_guard<std::mutex> lk(io_mu_);
        ring_faulted_.store(false, std::memory_order_release);
        last_fault_code_.store(static_cast<uint32_t>(NvmeFaultCode::None), std::memory_order_release);
        buffers_quarantined_.store(false, std::memory_order_release);

        if (!backend) {
            latch_fault_locked(NvmeFaultCode::RingSetupFailed);
            return false;
        }
        if (cfg.mdts_bytes < kPageBytes || (cfg.mdts_bytes % kPageBytes) != 0u ||
            cfg.mdts_bytes > kMaxSqeBytes) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (!validate_registered_buffers(bufs)) {
            latch_fault_locked(NvmeFaultCode::BufRange);
            return false;
        }

        cfg_ = cfg;
        cfg_.apst_keepalive_ms = std::clamp<uint32_t>(
            cfg_.apst_keepalive_ms, kMinApstKeepaliveMs, kMaxApstKeepaliveMs);

        int owned_keepalive_fd = -1;
        if (keepalive_fd >= 0) {
#if defined(F_DUPFD_CLOEXEC)
            owned_keepalive_fd = ::fcntl(keepalive_fd, F_DUPFD_CLOEXEC, 0);
#endif
            if (owned_keepalive_fd < 0) {
                owned_keepalive_fd = ::dup(keepalive_fd);
            }
            if (owned_keepalive_fd < 0 && cfg_.enable_apst_keepalive) {
                latch_fault_locked(NvmeFaultCode::RingSetupFailed);
                return false;
            }
        }

        if (!backend->init(cfg_.backend_cfg, bufs, data_fd)) {
            if (owned_keepalive_fd >= 0) ::close(owned_keepalive_fd);
            latch_fault_locked(NvmeFaultCode::RingSetupFailed);
            return false;
        }

        backend_       = std::move(backend);
        pad_buf_index_ = pad_buf_index;
        pad_buf_ptr_   = pad_buf_ptr;
        data_fd_       = data_fd;
        keepalive_fd_  = owned_keepalive_fd;
        arbiter_       = arbiter;
        next_gen_      = 1u;
        flight_        = AsyncReadFlight{};
        read_ahead_    = {};
        stats_         = Tp2NvmeEngineStats{};
        last_io_ns_.store(steady_now_ns(), std::memory_order_release);

        if (cfg_.enable_apst_keepalive && keepalive_fd_ >= 0) {
            start_keepalive_locked();
        }
        return true;
    }

    void shutdown() noexcept {
        stop_keepalive();
        std::lock_guard<std::mutex> lk(io_mu_);
        if (flight_.active && arbiter_ && flight_.mdts_units > 0u) {
            arbiter_->release(flight_.priority, flight_.mdts_units);
        }
        flight_ = AsyncReadFlight{};
        reset_read_ahead_locked();
        if (backend_) {
            backend_->close_ring();
            if (backend_->buffers_quarantined()) {
                buffers_quarantined_.store(true, std::memory_order_release);
            }
            backend_.reset();
        }
        if (keepalive_fd_ >= 0) {
            ::close(keepalive_fd_);
            keepalive_fd_ = -1;
        }
        data_fd_     = -1;
        pad_buf_ptr_ = nullptr;
        arbiter_     = nullptr;
    }

    bool buffers_quarantined() const noexcept {
        return buffers_quarantined_.load(std::memory_order_acquire);
    }

    bool is_faulted() const noexcept {
        return ring_faulted_.load(std::memory_order_acquire);
    }

    NvmeFaultCode last_fault_code() const noexcept {
        return static_cast<NvmeFaultCode>(last_fault_code_.load(std::memory_order_acquire));
    }

    ArbiterAcquireStatus last_arbiter_status() const noexcept {
        return static_cast<ArbiterAcquireStatus>(last_arbiter_status_.load(std::memory_order_acquire));
    }

    NvmeArbiter* arbiter() const noexcept {
        return arbiter_;
    }

    const Tp2NvmeEngineConfig& config() const noexcept {
        return cfg_;
    }

    bool is_ready() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return !ring_faulted_.load(std::memory_order_acquire) && backend_ && backend_->is_open();
    }

    bool has_inflight_async() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return flight_.active;
    }

    Tp2NvmeEngineStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return stats_;
    }

    // Active-inference gating for `apst_active_inference_only` keepalive (MiaAI-Lab 0057):
    // When idle (`active == false`), the keepalive thread sleeps cleanly on condvar with 0 SSD reads!
    void set_inference_active(bool active) noexcept {
        {
            std::lock_guard<std::mutex> lk(keepalive_mu_);
            if (active) {
                ++inference_active_refs_;
            } else if (inference_active_refs_ > 0u) {
                --inference_active_refs_;
            }
        }
        keepalive_cv_.notify_all();
    }

    bool is_inference_active() const noexcept {
        std::lock_guard<std::mutex> lk(keepalive_mu_);
        return inference_active_refs_ > 0u;
    }

    struct InferenceActivityGuard {
        Tp2NvmeUringEngine* eng = nullptr;
        explicit InferenceActivityGuard(Tp2NvmeUringEngine* e) noexcept : eng(e) {
            if (eng) eng->set_inference_active(true);
        }
        ~InferenceActivityGuard() noexcept {
            if (eng) eng->set_inference_active(false);
        }
        InferenceActivityGuard(const InferenceActivityGuard&)            = delete;
        InferenceActivityGuard& operator=(const InferenceActivityGuard&) = delete;
    };

    // The read-ahead lane as the end of a demand read lends it out: same rules, without the lock that the read holds.
    class TailLane {
    public:
        bool start(const ExpertReadOp& op) { return engine_.start_read_ahead_locked(op, /*behind_demand=*/true); }
        void collect(std::vector<ReadAheadResult>& out) { engine_.take_finished_read_ahead_locked(out); }

    private:
        friend class Tp2NvmeUringEngine;
        explicit TailLane(Tp2NvmeUringEngine& engine) noexcept : engine_(engine) {}
        Tp2NvmeUringEngine& engine_;
    };

    // Role-Major Two-Phase Pipelined Read (`W13` -> `on_w13_ready` -> `W2`; 6 + 3 MiB at W=2, 12 + 6 MiB at W=1):
    //   Credit: Christopher Owen (`spark-ds41f` `_reader.c` ABI v5).
    //   - Phase 0 (`NvmePriority::P0_W13`): reads `[0, w13_bytes)` (48 or 96 x 128 KiB, mod-8 SQEs
    //     per expert) for ALL `count` experts FIRST under the `<= 96 MiB` (`768 x 128 KiB`) blk-mq cap.
    //     Issues ARM64 `dmb osh` and invokes `on_w13_ready()` the microsecond all W13 CQEs complete so
    //     GPU launches cold `W13 + SwiGLU` immediately!
    //   - Phase 1 (`NvmePriority::P1_W2_L1Engram`): streams `[w13_bytes, w13_bytes + w2_bytes)`
    //     (24 or 48 x 128 KiB, mod-8 SQEs per expert) in parallel with GPU `W13 + SwiGLU`, issues
    //     ARM64 `dmb osh`, and returns true so caller publishes `done_seq` (`w2_done_seq`).
    //   - Fail-closed on EIO / ShortRead / Timeout / ForeignCqe in EITHER phase!
    //   - An op with `ready_bytes` skips that part: W13 first, then W2. `on_w13_ready()` then also waits for the
    //     read-ahead chunks that are still writing W13, the return for those of W2, and one of them failing fails the
    //     read. Other chunks stay in the background.
    //   - `on_tail` (optional) is called with the read-ahead lane while W13 is there and at most kReadAheadTailBytes
    //     of W2 are missing. It may start chunks; the read does not wait for them. Not called for a read in waves.
    bool read_experts_role_major_sync(
        const ExpertReadOp* ops,
        uint32_t count,
        const std::function<void()>& on_w13_ready,
        uint32_t w13_block_bytes,
        uint32_t w2_block_bytes,
        const std::function<void(TailLane&)>& on_tail = {}
    ) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            latch_fault_locked(NvmeFaultCode::RingClosed);
            return false;
        }
        if (count == 0u) {
            if (on_w13_ready) on_w13_ready();
            return true;
        }
        if (!ops || w13_block_bytes == 0u || w2_block_bytes == 0u ||
            (w13_block_bytes % kPageBytes) != 0u || (w2_block_bytes % kPageBytes) != 0u ||
            w13_block_bytes > kMaxSqeBytes || w2_block_bytes > kMaxSqeBytes) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }

        // Drain any in-flight async batch FIRST and IMMEDIATELY re-check fault state!
        if (flight_.active) {
            if (!drain_inflight_locked(/*blocking=*/true)) return false;
            if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
                return false;
            }
        }

        const uint64_t total_role_bytes = static_cast<uint64_t>(w13_block_bytes) + static_cast<uint64_t>(w2_block_bytes);
        sorted_ops_scratch_.clear();
        sorted_ops_scratch_.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            const auto& op = ops[i];
            if (op.byte_len < total_role_bytes || !op.dst ||
                op.ready_bytes > total_role_bytes || (op.ready_bytes % kPageBytes) != 0u ||
                !is_o_direct_aligned(op.file_offset, op.dst, op.byte_len) ||
                op.file_offset > std::numeric_limits<uint64_t>::max() - op.byte_len) {
                latch_fault_locked(NvmeFaultCode::BadAlign);
                return false;
            }
            sorted_ops_scratch_.push_back(op);
        }

        // LBA-sort ops by file_offset ascending before building W13 and W2 ops so NVMe
        // sequential read-ahead and blk-mq dispatch stay monotonically ordered!
        if (sorted_ops_scratch_.size() > 1u) {
            std::sort(sorted_ops_scratch_.begin(), sorted_ops_scratch_.end(),
                      [](const ExpertReadOp& a, const ExpertReadOp& b) noexcept {
                          if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
                          return a.slot_tag < b.slot_tag;
                      });
        }

        w13_ops_scratch_.clear();
        w2_ops_scratch_.clear();
        w13_ops_scratch_.reserve(count);
        w2_ops_scratch_.reserve(count);

        uint64_t w13_bytes = 0ULL;
        uint64_t w2_bytes  = 0ULL;
        for (const auto& op : sorted_ops_scratch_) {
            auto* base_ptr = static_cast<uint8_t*>(op.dst);
            const uint32_t ready_w13 = std::min<uint32_t>(op.ready_bytes, w13_block_bytes);
            const uint32_t ready_w2  = op.ready_bytes - ready_w13;
            ExpertReadOp w13{};
            w13.file_offset = op.file_offset + ready_w13;
            w13.dst         = base_ptr + ready_w13;
            w13.byte_len    = w13_block_bytes - ready_w13;
            w13_bytes += w13.byte_len;
            w13.buf_index   = op.buf_index;
            w13.slot_tag    = op.slot_tag;
            w13_ops_scratch_.push_back(w13);

            ExpertReadOp w2{};
            w2.file_offset = op.file_offset + static_cast<uint64_t>(w13_block_bytes) + ready_w2;
            w2.dst         = base_ptr + w13_block_bytes + ready_w2;
            w2.byte_len    = w2_block_bytes - ready_w2;
            w2_bytes += w2.byte_len;
            w2.buf_index   = op.buf_index;
            w2.slot_tag    = op.slot_tag;
            w2_ops_scratch_.push_back(w2);
        }

        // Continuous Zero-Bubble W13+W2 Single-io_uring_enter Pipeline:
        // When all W13 + W2 SQEs fit in ring_entries AND total_bytes <= 96 MiB blk-mq ceiling
        // (holds for decode batches of <= 10 experts at 9 MiB, <= 5 at 18 MiB), submit W13 (gen_w13) AND W2 (gen_w2)
        // in ONE io_uring_enter and fire on_w13_ready() the microsecond W13 finishes while W2
        // is ALREADY in flight on NVMe! A larger one goes through the same pipeline in a sliding window
        // (`read_window`), or falls back cleanly to 2-phase waves.
        const uint32_t qd          = backend_->ring_entries();
        const uint32_t gen_w13     = alloc_generation_locked();
        const uint32_t gen_w2      = alloc_generation_locked();
        const uint64_t total_bytes = w13_bytes + w2_bytes;

        uint32_t w13_real = 0u, w13_pad = 0u;
        uint32_t w2_real  = 0u, w2_pad  = 0u;
        if (!plan_expert_read_sqes(w13_ops_scratch_.data(), count, gen_w13, cfg_.stripe_policy,
                                   cfg_.mdts_bytes, /*pad_mod8_enabled=*/false, nullptr, 0u, qd,
                                   sqe_scratch_, &w13_real, &w13_pad) ||
            !plan_expert_read_sqes(w2_ops_scratch_.data(), count, gen_w2, cfg_.stripe_policy,
                                   cfg_.mdts_bytes, /*pad_mod8_enabled=*/false, nullptr, 0u, qd,
                                   w2_sqe_scratch_, &w2_real, &w2_pad)) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }

        const uint32_t combined_real = w13_real + w2_real;

        // Also with nothing left to read: chunks that are still landing then finish the read.
        const bool window   = cfg_.read_window;
        const bool combined = window || (combined_real <= qd && total_bytes <= kBlkMqMaxInflightBytes);

        // The read-ahead chunks stay in flight next to a combined read. A batch that would not fit with them, or that
        // needs waves of its own, lets them land first. The window counts them instead.
        uint32_t ahead_rem = 0u, ahead_w2_rem = 0u;
        if (!mark_needed_read_ahead_locked(sorted_ops_scratch_, w13_block_bytes, ahead_rem, ahead_w2_rem)) return false;
        if (!window && (!combined || combined_real + read_ahead_inflight_locked() + kIrqModulus > qd ||
                        total_bytes + read_ahead_inflight_bytes_locked() > kBlkMqMaxInflightBytes)) {
            if (!reap_read_ahead_locked(/*blocking=*/true) ||
                !mark_needed_read_ahead_locked(sorted_ops_scratch_, w13_block_bytes, ahead_rem, ahead_w2_rem)) {
                return false;
            }
        }

        if (combined) {
            wave_scratch_.clear();
            wave_scratch_.reserve(combined_real + kIrqModulus);
            wave_scratch_.insert(wave_scratch_.end(), sqe_scratch_.begin(), sqe_scratch_.end());
            wave_scratch_.insert(wave_scratch_.end(), w2_sqe_scratch_.begin(), w2_sqe_scratch_.end());
            const uint32_t combined_pad  = append_pads_locked(wave_scratch_);
            const uint32_t combined_sqes = combined_real + combined_pad;

            // Hold P0_W13 priority while W13 is pending/in-flight; release w13_bytes + p0_waiting
            // the microsecond W13 completes so P1 L1 Engram can proceed while W2 finishes, while
            // w2_bytes remains charged (blocking P2/P3) until W2 finishes.
            struct CombinedArbGuard {
                NvmeArbiter* arb        = nullptr;
                bool         p0_entered = false;
                uint64_t     held_bytes = 0ULL;

                void release(uint64_t bytes) noexcept {
                    if (!arb) return;
                    const uint64_t rel = std::min<uint64_t>(held_bytes, bytes);
                    if (rel > 0ULL) {
                        arb->release_bytes(NvmePriority::P0_W13, rel);
                        held_bytes -= rel;
                    }
                }
                void release_w13(uint64_t w13_b) noexcept {
                    if (!arb) return;
                    release(w13_b);
                    if (p0_entered) {
                        arb->exit_p0_w13();
                        p0_entered = false;
                    }
                }
                void release_all() noexcept {
                    if (!arb) return;
                    if (held_bytes > 0ULL) {
                        arb->release_bytes(NvmePriority::P0_W13, held_bytes);
                        held_bytes = 0ULL;
                    }
                    if (p0_entered) {
                        arb->exit_p0_w13();
                        p0_entered = false;
                    }
                }
                ~CombinedArbGuard() noexcept { release_all(); }
            } arb_guard{arbiter_, false, 0ULL};

            if (arbiter_) {
                arbiter_->enter_p0_w13();
                arb_guard.p0_entered = true;
            }

            NvmeFaultCode fault = NvmeFaultCode::None;
            uint32_t sent           = 0u; // of `combined_sqes`, in order: W13, W2, pads
            uint32_t reads_inflight = 0u;
            uint64_t bytes_inflight = 0ULL;
            // Sends the next requests: all of them without the window, else as many as fit under the ceiling. The pads go
            // out with the last read. With reads in flight it never waits for the arbiter: their landing brings it back.
            const auto send_next = [&]() {
                uint32_t end   = combined_real;
                uint64_t bytes = total_bytes;
                const uint32_t others = read_ahead_inflight_locked();
                if (window) {
                    const uint64_t ours = bytes_inflight + read_ahead_inflight_bytes_locked();
                    const uint64_t used = std::max<uint64_t>(ours, arbiter_ ? arbiter_->total_inflight_bytes() : 0u);
                    bytes = 0ULL;
                    for (end = sent; end < combined_real; ++end) {
                        const uint64_t len = wave_scratch_[end].len;
                        if (reads_inflight + others + (end - sent) >= qd || used + bytes + len > kBlkMqMaxInflightBytes) break;
                        bytes += len;
                    }
                    if (end == sent && combined_real > 0u) {
                        if (reads_inflight + others > 0u) return true;
                        bytes = wave_scratch_[end++].len; // the drive is ours but for the arbiter: wait for it below
                    }
                }
                if (arbiter_) {
                    ArbiterAcquireStatus ast = ArbiterAcquireStatus::Acquired;
                    if (reads_inflight == 0u) {
                        ast = acquire_arbiter_prio_blocking(NvmePriority::P0_W13, bytes);
                    } else if (!arbiter_->try_acquire_bytes(NvmePriority::P0_W13, bytes)) {
                        return true; // someone else was faster
                    }
                    last_arbiter_status_.store(static_cast<uint8_t>(ast), std::memory_order_release);
                    if (ast != ArbiterAcquireStatus::Acquired) {
                        arb_guard.release_all();
                        latch_fault_locked(NvmeFaultCode::Timeout);
                        return false;
                    }
                    arb_guard.held_bytes += bytes;
                }
                const uint32_t reads = end - sent;
                if (end == combined_real) end = combined_sqes;
                if (!backend_->submit_sqes(wave_scratch_.data() + sent, end - sent, fault)) {
                    arb_guard.release_all();
                    latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                    return false;
                }
                sent = end;
                reads_inflight += reads;
                bytes_inflight += bytes;
                return true;
            };
            if (!send_next()) return false;
            const bool in_pieces = sent < combined_sqes;

            uint32_t w13_rem      = w13_real;
            uint32_t w2_rem       = w2_real;
            uint32_t pad_rem      = combined_pad;
            uint64_t verified_bytes = 0ULL;

            // Every W13 byte is at its place: release its budget, emit ARM64 `dmb osh` and wake the GPU while the W2
            // SQEs are already in flight.
            bool w13_notified = false;
            auto notify_w13 = [&]() {
                if (w13_notified || w13_rem > 0u || ahead_rem > 0u) return;
                w13_notified = true;
                arb_guard.release_w13(in_pieces ? 0ULL : w13_bytes); // in pieces, every read gave its bytes back itself
                host_to_gpu_dma_fence();
                ++stats_.w13_phases_done;
                if (on_w13_ready) on_w13_ready();
            };
            notify_w13(); // read ahead in full

            const uint64_t eff_timeout_ms = (cfg_.backend_cfg.enter_timeout_ms > 0u)
                                                ? static_cast<uint64_t>(cfg_.backend_cfg.enter_timeout_ms)
                                                : static_cast<uint64_t>(kDefaultEnterTimeoutMs);
            const uint64_t deadline_ns = steady_now_ns() + eff_timeout_ms * 1000000ULL;

            // Lends the read-ahead lane out near the end. Returns true while that lasts: then the loop polls and does
            // not sleep, because the guesses may come at any moment.
            const auto lend_tail = [&]() {
                if (!on_tail || !w13_notified || w2_rem == 0u || sent < combined_sqes || total_bytes - verified_bytes > kReadAheadTailBytes) return false;
                TailLane lane(*this);
                on_tail(lane);
                return true;
            };

            while (w13_rem > 0u || ahead_rem > 0u || w2_rem > 0u || ahead_w2_rem > 0u || pad_rem > 0u) {
                if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
                    arb_guard.release_all();
                    latch_fault_locked(NvmeFaultCode::RingClosed);
                    return false;
                }

                // While W13 is still pending, cap zero-syscall poll at w13_rem so we fire
                // on_w13_ready() at the earliest possible CQE boundary without over-reaping W2.
                const uint32_t total_rem = w13_rem + w2_rem + pad_rem + read_ahead_inflight_locked();
                const uint32_t reap_cap  = (w13_rem + ahead_rem > 0u) ? (w13_rem + ahead_rem) : total_rem;

                if (!backend_->poll_cqes(reap_cap, cqe_scratch_, fault)) {
                    arb_guard.release_all();
                    last_io_ns_.store(steady_now_ns(), std::memory_order_release);
                    latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                    return false;
                }
                if (cqe_scratch_.empty()) {
                    // Also before a wait that finds something at once: single bytes that keep coming must not put off
                    // the end of the whole read again and again.
                    if (steady_now_ns() >= deadline_ns) {
                        arb_guard.release_all();
                        latch_fault_locked(NvmeFaultCode::Timeout);
                        return false;
                    }
                    if (!lend_tail() &&
                        !backend_->wait_cqes_until(deadline_ns, 1u, /*use_decode_spin=*/true, cqe_scratch_, fault)) {
                        arb_guard.release_all();
                        last_io_ns_.store(steady_now_ns(), std::memory_order_release);
                        latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::Timeout);
                        return false;
                    }
                    if (cqe_scratch_.empty()) {
                        cpu_relax();
                        continue;
                    }
                }

                for (const auto& cqe : cqe_scratch_) {
                    if (user_data_is_pad(cqe.user_data)) {
                        if (pad_rem == 0u) {
                            arb_guard.release_all();
                            latch_fault_locked(NvmeFaultCode::ForeignCqe);
                            return false;
                        }
                        --pad_rem;
                        continue;
                    }

                    const uint32_t g       = user_data_gen(cqe.user_data);
                    const uint32_t exp_len = user_data_payload(cqe.user_data);
                    if (g != gen_w13 && g != gen_w2) {
                        const ReadAheadChunk* chunk = finish_read_ahead_locked(cqe);
                        if (chunk == nullptr) {
                            arb_guard.release_all();
                            latch_fault_locked(NvmeFaultCode::ForeignCqe);
                            return false;
                        }
                        if (chunk->needed) {
                            if (chunk->state != ReadAheadChunk::State::Landed) {
                                arb_guard.release_all();
                                latch_fault_locked(cqe.res < 0 ? NvmeFaultCode::IoError : NvmeFaultCode::ShortRead);
                                return false;
                            }
                            --(chunk->needed_w2 ? ahead_w2_rem : ahead_rem);
                            notify_w13();
                        }
                        continue;
                    }
                    if (cqe.res < 0) {
                        arb_guard.release_all();
                        latch_fault_locked(NvmeFaultCode::IoError);
                        return false;
                    }
                    if (static_cast<uint32_t>(cqe.res) != exp_len) {
                        arb_guard.release_all();
                        latch_fault_locked(NvmeFaultCode::ShortRead);
                        return false;
                    }

                    uint32_t& rem = g == gen_w13 ? w13_rem : w2_rem;
                    if (rem == 0u || reads_inflight == 0u) {
                        arb_guard.release_all();
                        latch_fault_locked(NvmeFaultCode::ForeignCqe);
                        return false;
                    }
                    --rem;
                    --reads_inflight;
                    bytes_inflight -= exp_len;
                    verified_bytes += exp_len;
                    if (in_pieces) arb_guard.release(exp_len);
                    if (g == gen_w13) notify_w13();
                }
                if (sent < combined_sqes && !send_next()) return false;
            }

            arb_guard.release_all();
            last_io_ns_.store(steady_now_ns(), std::memory_order_release);
            host_to_gpu_dma_fence();

            stats_.sqes_submitted              += combined_sqes;
            stats_.pad_sqes_submitted          += combined_pad;
            stats_.bytes_read                  += verified_bytes;
            ++stats_.w2_phases_done;
            ++stats_.role_major_batches;
            ++stats_.combined_role_major_batches;
            stats_.windowed_role_major_batches += in_pieces ? 1u : 0u;
            ++stats_.sync_batches;
            stats_.experts_read                += count;
            return true;
        }

        // Large-batch fallback (> qd or > 96 MiB blk-mq ceiling): two-phase wave submission
        // strictly preserving <= 96 MiB inflight ceiling.
        {
            NvmeArbiter::P0W13Guard p0_guard(arbiter_);
            if (!execute_sync_role_waves_locked(
                    w13_ops_scratch_.data(), static_cast<uint32_t>(w13_ops_scratch_.size()),
                    NvmePriority::P0_W13, /*use_decode_spin=*/true)) {
                return false;
            }
        }

        // ARM64 `dmb osh` guarantees every W13 byte is globally visible across C2C BEFORE publishing `w13_done_seq`!
        host_to_gpu_dma_fence();
        ++stats_.w13_phases_done;
        if (on_w13_ready) {
            on_w13_ready();
        }

        // Phase 1: Role-1 W2 at `P1_W2_L1Engram`!
        if (!execute_sync_role_waves_locked(
                w2_ops_scratch_.data(), static_cast<uint32_t>(w2_ops_scratch_.size()),
                NvmePriority::P1_W2_L1Engram, /*use_decode_spin=*/true)) {
            return false;
        }

        host_to_gpu_dma_fence();
        ++stats_.w2_phases_done;
        ++stats_.role_major_batches;
        ++stats_.sync_batches;
        stats_.experts_read += count;
        return true;
    }

    // Synchronous read under explicit 4-priority NvmeArbiter class (`P0_W13`..`P3_KvL2`).
    // For background preemptible priorities (`P2_L14Engram_Lookahead`, `P3_KvL2`), arbiter
    // preemption returns `false` with `last_arbiter_status() == WouldBlock` and NEVER
    // latches `ring_faulted_`!
    bool read_experts_prio_sync(
        const ExpertReadOp* ops,
        uint32_t count,
        NvmePriority prio
    ) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            latch_fault_locked(NvmeFaultCode::RingClosed);
            return false;
        }
        if (count == 0u) return true;
        if (!ops) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (!settle_ring_locked()) return false;
        sorted_ops_scratch_.assign(ops, ops + count);
        if (sorted_ops_scratch_.size() > 1u) {
            std::sort(sorted_ops_scratch_.begin(), sorted_ops_scratch_.end(),
                      [](const ExpertReadOp& a, const ExpertReadOp& b) noexcept {
                          if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
                          return a.slot_tag < b.slot_tag;
                      });
        }
        const bool use_decode_spin = (prio == NvmePriority::P0_W13 || prio == NvmePriority::P1_W2_L1Engram);
        if (!execute_sync_role_waves_locked(
                sorted_ops_scratch_.data(), count, prio, use_decode_spin)) {
            return false;
        }
        host_to_gpu_dma_fence();
        ++stats_.sync_batches;
        stats_.experts_read += count;
        return true;
    }

    // Synchronous demand / blocking read with automatic wave splitting (<= ring_entries),
    // MDTS alignment, mod-8 padding, generation-tagged CQE verification, and ARM64 dmb osh.
    bool read_experts_sync(
        const ExpertReadOp* ops,
        uint32_t count,
        IoPriority priority = IoPriority::DemandMiss
    ) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            latch_fault_locked(NvmeFaultCode::RingClosed);
            return false;
        }
        if (count == 0u) return true;
        if (!ops) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }

        if (!settle_ring_locked()) return false;

        const uint32_t qd = backend_->ring_entries();
        const uint32_t gen = alloc_generation_locked();
        uint32_t real_sqes = 0u;
        uint32_t pad_sqes  = 0u;
        // Split all ops into MDTS-aligned SQEs first without pad, then wave-submit <= qd with per-wave mod-8 pad.
        if (!plan_expert_read_sqes(ops, count, gen, cfg_.stripe_policy, cfg_.mdts_bytes,
                                   /*pad_mod8_enabled=*/false, nullptr, 0u, qd,
                                   sqe_scratch_, &real_sqes, &pad_sqes)) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (real_sqes == 0u) return true;

        const uint32_t arb_weight_cap = NvmeArbiter::kMaxInflightMdts - NvmeArbiter::kEngramReservedMdts; // 112 (exact mod-8!)
        const uint32_t raw_wave_cap   = (qd >= kIrqModulus) ? (qd - (qd % kIrqModulus)) : qd;
        const uint32_t wave_cap       = arbiter_ ? std::min<uint32_t>(raw_wave_cap, arb_weight_cap) : raw_wave_cap;
        const uint32_t wave_mdts_cap  = arbiter_ ? arb_weight_cap : std::numeric_limits<uint32_t>::max();
        size_t pos = 0u;
        while (pos < sqe_scratch_.size()) {
            // Re-check before every wave (prevents dereferencing closed ring after mid-batch fault)
            if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
                return false;
            }

            // Build wave keeping BOTH chunk <= wave_cap AND wave_mdts <= arb_weight_cap (112 MDTS = 14 MiB)
            // so acquired and released arbiter weights ALWAYS match identically!
            const uint32_t wave_gen = (pos == 0u) ? gen : alloc_generation_locked();
            wave_scratch_.clear();
            wave_scratch_.reserve(wave_cap + kIrqModulus);
            uint32_t chunk     = 0u;
            uint32_t wave_mdts = 0u;
            while (pos + chunk < sqe_scratch_.size() && chunk < wave_cap) {
                const uint32_t sqe_mdts = std::max<uint32_t>(
                    1u, (sqe_scratch_[pos + chunk].len + cfg_.mdts_bytes - 1u) / cfg_.mdts_bytes);
                if (chunk > 0u && wave_mdts + sqe_mdts > wave_mdts_cap) break;
                UringReadSqe s = sqe_scratch_[pos + chunk];
                s.user_data = encode_user_data(wave_gen, s.len);
                wave_scratch_.push_back(s);
                wave_mdts += sqe_mdts;
                ++chunk;
            }
            if (chunk == 0u) {
                latch_fault_locked(NvmeFaultCode::BufRange);
                return false;
            }

            const uint32_t wave_pad   = append_pads_locked(wave_scratch_);
            const uint32_t total_wave = chunk + wave_pad;
            uint32_t acquired_weight = 0u;
            if (arbiter_) {
                const ArbiterAcquireStatus ast = acquire_arbiter_blocking(priority, wave_mdts, acquired_weight);
                last_arbiter_status_.store(static_cast<uint8_t>(ast), std::memory_order_release);
                if (ast == ArbiterAcquireStatus::WouldBlock) {
                    // Non-fatal preemption/deferral of background Lookahead: NEVER latch ring_faulted_!
                    ++stats_.arbiter_would_block;
                    return false;
                }
                if (ast != ArbiterAcquireStatus::Acquired) {
                    latch_fault_locked(NvmeFaultCode::Timeout);
                    return false;
                }
            }

            NvmeFaultCode fault = NvmeFaultCode::None;
            const bool sub_ok = backend_->submit_sqes(wave_scratch_.data(), total_wave, fault);
            if (!sub_ok) {
                if (arbiter_ && acquired_weight > 0u) arbiter_->release(priority, acquired_weight);
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                return false;
            }

            const bool wait_ok = backend_->wait_cqes(
                total_wave, priority == IoPriority::DemandMiss, cqe_scratch_, fault);
            if (arbiter_ && acquired_weight > 0u) arbiter_->release(priority, acquired_weight);
            last_io_ns_.store(steady_now_ns(), std::memory_order_release);

            if (!wait_ok) {
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::Timeout);
                return false;
            }

            uint64_t wave_bytes = 0ULL;
            if (!validate_cqes_locked(cqe_scratch_, wave_gen, chunk, wave_pad, wave_bytes, fault)) {
                latch_fault_locked(fault);
                return false;
            }

            stats_.sqes_submitted     += total_wave;
            stats_.pad_sqes_submitted += wave_pad;
            stats_.bytes_read         += wave_bytes;
            pos += chunk;
        }

        host_to_gpu_dma_fence();
        ++stats_.sync_batches;
        stats_.experts_read += count;
        return true;
    }

    // Non-blocking async submission (used for double-buffered prefill banks & lookahead probation).
    // Returns false if rejected by arbiter (lookahead subordinate) or on fault; distinguish via is_faulted().
    bool submit_experts_async(
        const ExpertReadOp* ops,
        uint32_t count,
        IoPriority priority
    ) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            latch_fault_locked(NvmeFaultCode::RingClosed);
            return false;
        }
        if (flight_.active) return false;
        if (count == 0u) return true;
        if (!ops) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }

        if (!coalesce_contiguous_read_ops(ops, count, coalesced_ops_scratch_)) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (coalesced_ops_scratch_.empty()) return true;
        if (!reap_read_ahead_locked(/*blocking=*/true)) return false;
        const ExpertReadOp* eff_ops = coalesced_ops_scratch_.data();
        const uint32_t eff_count    = static_cast<uint32_t>(coalesced_ops_scratch_.size());

        const uint32_t qd = backend_->ring_entries();
        const uint32_t gen = alloc_generation_locked();
        uint32_t real_sqes = 0u;
        uint32_t pad_sqes  = 0u;
        // For async prefill/lookahead batches that exceed qd under Mdts128K, automatically switch to Adaptive
        // so the entire async batch fits in one ring submission while remaining exact 128 KiB MDTS aligned!
        StripePolicy pol = cfg_.stripe_policy;
        if (!plan_expert_read_sqes(eff_ops, eff_count, gen, pol, cfg_.mdts_bytes,
                                   cfg_.pad_mod8_enabled, pad_buf_ptr_, pad_buf_index_, qd,
                                   sqe_scratch_, &real_sqes, &pad_sqes)) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (sqe_scratch_.size() > qd && pol == StripePolicy::Mdts128K) {
            if (!plan_expert_read_sqes(eff_ops, eff_count, gen, StripePolicy::Adaptive, cfg_.mdts_bytes,
                                       cfg_.pad_mod8_enabled, pad_buf_ptr_, pad_buf_index_, qd,
                                       sqe_scratch_, &real_sqes, &pad_sqes)) {
                latch_fault_locked(NvmeFaultCode::BadAlign);
                return false;
            }
        }
        // Final fallback for wide prefill banks (e.g. 64 experts): 1 READ_FIXED SQE per coalesced extent.
        if (sqe_scratch_.size() > qd) {
            sqe_scratch_.clear();
            real_sqes = 0u;
            pad_sqes  = 0u;
            for (uint32_t i = 0u; i < eff_count; ++i) {
                if (eff_ops[i].byte_len == 0u) continue;
                if (!is_o_direct_aligned(eff_ops[i].file_offset, eff_ops[i].dst, eff_ops[i].byte_len)) {
                    latch_fault_locked(NvmeFaultCode::BadAlign);
                    return false;
                }
                UringReadSqe s{};
                s.file_offset = eff_ops[i].file_offset;
                s.dst         = eff_ops[i].dst;
                s.len         = eff_ops[i].byte_len;
                s.buf_index   = eff_ops[i].buf_index;
                s.user_data   = encode_user_data(gen, eff_ops[i].byte_len);
                sqe_scratch_.push_back(s);
                ++real_sqes;
            }
            pad_sqes = append_pads_locked(sqe_scratch_);
        }

        const uint32_t total_sqes = static_cast<uint32_t>(sqe_scratch_.size());
        if (total_sqes == 0u) return true;
        if (total_sqes > qd) {
            latch_fault_locked(NvmeFaultCode::BufRange);
            return false;
        }

        uint32_t mdts_units = 0u;
        for (uint32_t i = 0u; i < real_sqes; ++i) {
            mdts_units += std::max<uint32_t>(1u, (sqe_scratch_[i].len + cfg_.mdts_bytes - 1u) / cfg_.mdts_bytes);
        }
        mdts_units = std::min<uint32_t>(mdts_units, NvmeArbiter::kMaxInflightMdts - NvmeArbiter::kEngramReservedMdts);

        if (arbiter_) {
            if (!arbiter_->try_acquire(priority, mdts_units)) {
                // Non-fatal arbiter rejection for subordinate Lookahead / busy prefill!
                last_arbiter_status_.store(static_cast<uint8_t>(ArbiterAcquireStatus::WouldBlock),
                                           std::memory_order_release);
                ++stats_.arbiter_would_block;
                return false;
            }
            last_arbiter_status_.store(static_cast<uint8_t>(ArbiterAcquireStatus::Acquired),
                                       std::memory_order_release);
        }

        NvmeFaultCode fault = NvmeFaultCode::None;
        if (!backend_->submit_sqes(sqe_scratch_.data(), total_sqes, fault)) {
            if (arbiter_) arbiter_->release(priority, mdts_units);
            latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
            return false;
        }

        flight_ = AsyncReadFlight{};
        flight_.gen            = gen;
        flight_.total_sqes     = total_sqes;
        flight_.real_sqes      = real_sqes;
        flight_.pad_sqes       = pad_sqes;
        flight_.num_experts    = count;
        flight_.mdts_units     = mdts_units;
        flight_.priority       = priority;
        flight_.active         = true;
        stats_.sqes_submitted     += total_sqes;
        stats_.pad_sqes_submitted += pad_sqes;
        return true;
    }

    // Drain or non-blocking poll an in-flight async batch.
    // Returns true if completed cleanly (or idle); returns false on fault OR still in-flight (when !blocking).
    // Call `is_faulted()` to distinguish fault vs still-pending on non-blocking poll.
    bool poll_or_wait_async(bool blocking, bool* out_completed = nullptr) {
        if (out_completed) *out_completed = false;
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            if (flight_.active) {
                release_flight_arbiter_locked();
                flight_.active = false;
            }
            return false;
        }
        if (!flight_.active) {
            if (out_completed) *out_completed = true;
            return true;
        }
        const bool ok = drain_inflight_locked(blocking);
        // Re-check ring_faulted_ IMMEDIATELY after drain (prevents post-drain unmapped ring deref!)
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
            return false;
        }
        if (!flight_.active && ok) {
            if (out_completed) *out_completed = true;
            return true;
        }
        return ok;
    }

    // Starts one read-ahead chunk of up to kReadAheadChunkBytes. Never waits: false means "not now" (all chunks in
    // flight, an async batch on the ring, or the arbiter has work that comes first) or a faulted ring.
    bool try_read_ahead(const ExpertReadOp& op) {
        std::lock_guard<std::mutex> lk(io_mu_);
        return start_read_ahead_locked(op, /*behind_demand=*/false);
    }

    // Appends the read-ahead chunks that finished since the last call, without a syscall unless `wait` asks to let
    // all of them land. A failed chunk is only a result here. Returns false on a faulted ring.
    bool collect_read_ahead(std::vector<ReadAheadResult>& out, bool wait = false) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (ring_faulted_.load(std::memory_order_acquire) || !reap_read_ahead_locked(wait)) return false;
        take_finished_read_ahead_locked(out);
        return true;
    }

    // Cancel & fail-close the ring cleanly (for fault injection / abort wakeup).
    void force_fault(NvmeFaultCode code = NvmeFaultCode::Aborted) noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        latch_fault_locked(code);
    }

private:
    uint64_t enter_timeout_ns() const noexcept {
        const uint32_t ms = cfg_.backend_cfg.enter_timeout_ms > 0u ? cfg_.backend_cfg.enter_timeout_ms
                                                                   : kDefaultEnterTimeoutMs;
        return static_cast<uint64_t>(ms) * 1000000ULL;
    }

    uint32_t alloc_generation_locked() noexcept {
        const uint32_t g = next_gen_;
        next_gen_ = next_generation(next_gen_);
        return g;
    }

    ArbiterAcquireStatus acquire_arbiter_prio_blocking(
        NvmePriority prio,
        uint64_t bytes
    ) noexcept {
        if (!arbiter_ || bytes == 0ULL) return ArbiterAcquireStatus::Acquired;
        if (ring_faulted_.load(std::memory_order_acquire)) return ArbiterAcquireStatus::Fatal;
        if (bytes > NvmeArbiter::kBlkMqMaxInflightBytes) return ArbiterAcquireStatus::Fatal;

        // Background preemptible priorities (P2 lookahead, P3 KV-L2) MUST NEVER block
        // into a Fatal timeout or poison `ring_faulted_` when preempted by P0/P1!
        if (is_background_preemptible(prio)) {
            return arbiter_->try_acquire_bytes(prio, bytes)
                       ? ArbiterAcquireStatus::Acquired
                       : ArbiterAcquireStatus::WouldBlock;
        }

        const uint64_t timeout_ms = (cfg_.arbiter_timeout_ms > 0u)
                                        ? static_cast<uint64_t>(cfg_.arbiter_timeout_ms)
                                        : static_cast<uint64_t>(kDefaultEnterTimeoutMs);
        const uint64_t deadline_ns = steady_now_ns() + timeout_ms * 1000000ULL;

        uint32_t iter = 0u;
        while (true) {
            if (ring_faulted_.load(std::memory_order_acquire)) return ArbiterAcquireStatus::Fatal;
            if (arbiter_->try_acquire_bytes(prio, bytes)) {
                return ArbiterAcquireStatus::Acquired;
            }
            if (steady_now_ns() >= deadline_ns) return ArbiterAcquireStatus::Fatal;
            if (iter < 256u) {
                cpu_relax();
            } else {
                const uint32_t sleep_us = (iter < 512u) ? 50u : 200u;
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
            ++iter;
        }
    }

    // Shared wave-submission loop for Role-Major W13 (`P0_W13`), W2 (`P1_W2_L1Engram`), and
    // priority-aware reads, strictly enforcing `<= 96 MiB` (`768 x 128 KiB`) `blk-mq` inflight ceiling!
    bool execute_sync_role_waves_locked(
        const ExpertReadOp* ops,
        uint32_t count,
        NvmePriority prio,
        bool use_decode_spin
    ) {
        const uint32_t qd = backend_->ring_entries();
        const uint32_t gen = alloc_generation_locked();
        uint32_t real_sqes = 0u;
        uint32_t pad_sqes  = 0u;
        if (!plan_expert_read_sqes(ops, count, gen, cfg_.stripe_policy, cfg_.mdts_bytes,
                                   /*pad_mod8_enabled=*/false, nullptr, 0u, qd,
                                   sqe_scratch_, &real_sqes, &pad_sqes)) {
            latch_fault_locked(NvmeFaultCode::BadAlign);
            return false;
        }
        if (real_sqes == 0u) return true;

        const uint32_t raw_wave_cap = (qd >= kIrqModulus) ? (qd - (qd % kIrqModulus)) : qd;
        const uint64_t wave_byte_cap = (prio == NvmePriority::P2_L14Engram_Lookahead)
                                           ? NvmeArbiter::kP2LookaheadMaxBytes
                                           : kBlkMqMaxInflightBytes;
        size_t pos = 0u;
        while (pos < sqe_scratch_.size()) {
            if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
                return false;
            }
            const uint32_t wave_gen = (pos == 0u) ? gen : alloc_generation_locked();
            wave_scratch_.clear();
            wave_scratch_.reserve(raw_wave_cap + kIrqModulus);
            uint32_t chunk      = 0u;
            uint64_t wave_bytes = 0ULL;
            while (pos + chunk < sqe_scratch_.size() && chunk < raw_wave_cap) {
                const uint64_t slen = static_cast<uint64_t>(sqe_scratch_[pos + chunk].len);
                if (chunk > 0u && wave_bytes + slen > wave_byte_cap) break;
                UringReadSqe s = sqe_scratch_[pos + chunk];
                s.user_data = encode_user_data(wave_gen, s.len);
                wave_scratch_.push_back(s);
                wave_bytes += slen;
                ++chunk;
            }
            if (chunk == 0u) {
                latch_fault_locked(NvmeFaultCode::BufRange);
                return false;
            }

            const uint32_t wave_pad   = append_pads_locked(wave_scratch_);
            const uint32_t total_wave = chunk + wave_pad;
            if (arbiter_) {
                const ArbiterAcquireStatus ast = acquire_arbiter_prio_blocking(prio, wave_bytes);
                last_arbiter_status_.store(static_cast<uint8_t>(ast), std::memory_order_release);
                if (ast == ArbiterAcquireStatus::WouldBlock) {
                    // Non-fatal preemption/deferral of P2/P3 background work: NEVER latch ring_faulted_!
                    ++stats_.arbiter_would_block;
                    return false;
                }
                if (ast != ArbiterAcquireStatus::Acquired) {
                    latch_fault_locked(NvmeFaultCode::Timeout);
                    return false;
                }
            }

            NvmeFaultCode fault = NvmeFaultCode::None;
            const bool sub_ok = backend_->submit_sqes(wave_scratch_.data(), total_wave, fault);
            if (!sub_ok) {
                if (arbiter_) arbiter_->release_bytes(prio, wave_bytes);
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                return false;
            }

            const bool wait_ok = backend_->wait_cqes(total_wave, use_decode_spin, cqe_scratch_, fault);
            if (arbiter_) arbiter_->release_bytes(prio, wave_bytes);
            last_io_ns_.store(steady_now_ns(), std::memory_order_release);

            if (!wait_ok) {
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::Timeout);
                return false;
            }

            uint64_t verified_bytes = 0ULL;
            if (!validate_cqes_locked(cqe_scratch_, wave_gen, chunk, wave_pad, verified_bytes, fault)) {
                latch_fault_locked(fault);
                return false;
            }

            stats_.sqes_submitted     += total_wave;
            stats_.pad_sqes_submitted += wave_pad;
            stats_.bytes_read         += verified_bytes;
            pos += chunk;
        }
        return true;
    }

    ArbiterAcquireStatus acquire_arbiter_blocking(
        IoPriority prio,
        uint32_t mdts_units,
        uint32_t& out_acquired_weight
    ) noexcept {
        out_acquired_weight = 0u;
        if (!arbiter_) return ArbiterAcquireStatus::Acquired;
        if (ring_faulted_.load(std::memory_order_acquire)) return ArbiterAcquireStatus::Fatal;
        const uint32_t weight_cap = NvmeArbiter::kMaxInflightMdts - NvmeArbiter::kEngramReservedMdts;
        const uint32_t req = std::min<uint32_t>(mdts_units, weight_cap);
        if (req == 0u) return ArbiterAcquireStatus::Acquired;

        // Background speculative Lookahead MUST return WouldBlock (non-fatal) when preempted!
        if (is_background_preemptible(prio)) {
            if (arbiter_->try_acquire(prio, req)) {
                out_acquired_weight = req;
                return ArbiterAcquireStatus::Acquired;
            }
            return ArbiterAcquireStatus::WouldBlock;
        }

        const uint64_t timeout_ms = (cfg_.arbiter_timeout_ms > 0u)
                                        ? static_cast<uint64_t>(cfg_.arbiter_timeout_ms)
                                        : static_cast<uint64_t>(kDefaultEnterTimeoutMs);
        const uint64_t deadline_ns = steady_now_ns() + timeout_ms * 1000000ULL;

        uint32_t iter = 0u;
        while (true) {
            if (ring_faulted_.load(std::memory_order_acquire)) return ArbiterAcquireStatus::Fatal;
            if (arbiter_->try_acquire(prio, req)) {
                out_acquired_weight = req;
                return ArbiterAcquireStatus::Acquired;
            }
            if (steady_now_ns() >= deadline_ns) return ArbiterAcquireStatus::Fatal;
            if (iter < 256u) {
                cpu_relax();
            } else {
                const uint32_t sleep_us = (iter < 512u) ? 50u : 200u;
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
            ++iter;
        }
    }

    void release_flight_arbiter_locked() noexcept {
        if (arbiter_ && flight_.mdts_units > 0u) {
            arbiter_->release(flight_.priority, flight_.mdts_units);
            flight_.mdts_units = 0u;
        }
    }

    bool validate_cqes_locked(
        const std::vector<UringCqe>& cqes,
        uint32_t expected_gen,
        uint32_t expected_real,
        uint32_t expected_pad,
        uint64_t& out_bytes,
        NvmeFaultCode& out_fault
    ) noexcept {
        out_bytes = 0ULL;
        out_fault = NvmeFaultCode::None;
        uint32_t got_real = 0u;
        uint32_t got_pad  = 0u;

        for (const auto& cqe : cqes) {
            if (user_data_is_pad(cqe.user_data)) {
                if (got_pad >= expected_pad) {
                    out_fault = NvmeFaultCode::ForeignCqe;
                    return false;
                }
                ++got_pad;
                continue;
            }
            if (user_data_gen(cqe.user_data) != expected_gen) {
                out_fault = NvmeFaultCode::ForeignCqe;
                return false;
            }
            const uint32_t expected_len = user_data_payload(cqe.user_data);
            if (cqe.res < 0) {
                out_fault = NvmeFaultCode::IoError;
                return false;
            }
            if (static_cast<uint32_t>(cqe.res) != expected_len) {
                out_fault = NvmeFaultCode::ShortRead;
                return false;
            }
            out_bytes += static_cast<uint64_t>(cqe.res);
            ++got_real;
        }

        if (got_real != expected_real || got_pad != expected_pad) {
            out_fault = NvmeFaultCode::ShortRead;
            return false;
        }
        return true;
    }

    bool drain_inflight_locked(bool blocking) {
        if (!flight_.active) return true;

        const uint64_t deadline_ns = steady_now_ns() + enter_timeout_ns();

        do {
            if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) {
                latch_fault_locked(NvmeFaultCode::RingClosed);
                return false;
            }

            const uint32_t reaped_total = flight_.reaped_real + flight_.reaped_pad;
            const uint32_t remaining = (flight_.total_sqes > reaped_total)
                                           ? (flight_.total_sqes - reaped_total)
                                           : 0u;
            if (remaining == 0u) break;

            NvmeFaultCode fault = NvmeFaultCode::None;
            const bool ok = blocking
                                ? backend_->wait_cqes(remaining, /*use_decode_spin=*/false, cqe_scratch_, fault)
                                : backend_->poll_cqes(remaining, cqe_scratch_, fault);
            if (!ok) {
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                return false;
            }

            for (const auto& cqe : cqe_scratch_) {
                if (user_data_is_pad(cqe.user_data)) {
                    if (flight_.reaped_pad >= flight_.pad_sqes) {
                        // Unexpected extra pad CQE: immediately latch ForeignCqe & clear flight_.active!
                        latch_fault_locked(NvmeFaultCode::ForeignCqe);
                        return false;
                    }
                    ++flight_.reaped_pad;
                    continue;
                }
                if (user_data_gen(cqe.user_data) != flight_.gen) {
                    // Stale/foreign generation CQE: immediately latch ForeignCqe & clear flight_.active!
                    latch_fault_locked(NvmeFaultCode::ForeignCqe);
                    return false;
                }
                const uint32_t exp_len = user_data_payload(cqe.user_data);
                if (cqe.res < 0) {
                    latch_fault_locked(NvmeFaultCode::IoError);
                    return false;
                }
                if (static_cast<uint32_t>(cqe.res) != exp_len) {
                    latch_fault_locked(NvmeFaultCode::ShortRead);
                    return false;
                }
                stats_.bytes_read += static_cast<uint64_t>(cqe.res);
                ++flight_.reaped_real;
            }

            const bool done = (flight_.reaped_real + flight_.reaped_pad) >= flight_.total_sqes;
            if (done) {
                release_flight_arbiter_locked();
                last_io_ns_.store(steady_now_ns(), std::memory_order_release);
                const bool bad = flight_.fault_detected ||
                                 flight_.reaped_real != flight_.real_sqes ||
                                 flight_.reaped_pad != flight_.pad_sqes;
                const NvmeFaultCode fcode = flight_.fault_detected
                                                ? flight_.fault_code
                                                : NvmeFaultCode::ShortRead;
                const uint32_t nexp = flight_.num_experts;
                flight_.active = false;
                if (bad) {
                    latch_fault_locked(fcode);
                    return false;
                }
                host_to_gpu_dma_fence();
                ++stats_.async_batches;
                stats_.experts_read += nexp;
                return true;
            }

            if (blocking) {
                if (steady_now_ns() >= deadline_ns) {
                    latch_fault_locked(NvmeFaultCode::Timeout);
                    return false;
                }
                if (cqe_scratch_.empty()) {
                    cpu_relax();
                }
            }
        } while (blocking && flight_.active);

        return true;
    }

    bool start_read_ahead_locked(const ExpertReadOp& op, bool behind_demand) {
        if (ring_faulted_.load(std::memory_order_acquire) || !backend_ || !backend_->is_open()) return false;
        if (op.byte_len == 0u || op.byte_len > cfg_.read_ahead_chunk_bytes ||
            !is_o_direct_aligned(op.file_offset, op.dst, op.byte_len) ||
            op.file_offset > std::numeric_limits<uint64_t>::max() - op.byte_len) {
            return false;
        }
        if (flight_.active) return false;
        const auto lane = read_ahead_.begin() + std::min(cfg_.read_ahead_chunks, kReadAheadLane);
        const auto chunk = std::find_if(read_ahead_.begin(), lane, [](const ReadAheadChunk& c) noexcept {
            return c.state == ReadAheadChunk::State::Free;
        });
        if (chunk == lane) return false;
        NvmeArbiter* const arbiter_ = cfg_.read_ahead_budget ? this->arbiter_ : nullptr;
        if (arbiter_ &&
            !arbiter_->try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, op.byte_len, behind_demand)) {
            ++stats_.arbiter_would_block;
            return false;
        }

        const uint32_t gen = alloc_generation_locked();
        UringReadSqe sqe{};
        sqe.file_offset = op.file_offset;
        sqe.dst         = op.dst;
        sqe.len         = op.byte_len;
        sqe.buf_index   = op.buf_index;
        sqe.user_data   = encode_user_data(gen, op.byte_len);
        NvmeFaultCode fault = NvmeFaultCode::None;
        if (!backend_->submit_sqes(&sqe, 1u, fault)) {
            if (arbiter_) arbiter_->release_bytes(NvmePriority::P2_L14Engram_Lookahead, op.byte_len);
            latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
            return false;
        }
        chunk->state    = ReadAheadChunk::State::InFlight;
        chunk->needed   = false;
        chunk->gen      = gen;
        chunk->bytes    = op.byte_len;
        chunk->slot_tag = op.slot_tag;
        chunk->dst      = static_cast<const uint8_t*>(op.dst);
        chunk->deadline_ns = steady_now_ns() + enter_timeout_ns();
        ++stats_.read_ahead_chunks;
        ++stats_.sqes_submitted;
        return true;
    }

    void take_finished_read_ahead_locked(std::vector<ReadAheadResult>& out) {
        for (ReadAheadChunk& c : read_ahead_) {
            if (c.state != ReadAheadChunk::State::Landed && c.state != ReadAheadChunk::State::Failed) continue;
            out.push_back({c.slot_tag, c.bytes, c.state == ReadAheadChunk::State::Landed});
            c = ReadAheadChunk{};
        }
    }

    // Pad reads for the batch in `sqes`, which goes to the drive behind the read-ahead chunks in flight.
    uint32_t append_pads_locked(std::vector<UringReadSqe>& sqes) const {
        if (!cfg_.pad_mod8_enabled) return 0u;
        uint32_t ahead_commands = 0u, ahead_sqes = 0u;
        for (const ReadAheadChunk& c : read_ahead_) {
            if (c.state != ReadAheadChunk::State::InFlight) continue;
            ahead_commands += nvme_commands(c.bytes, cfg_.mdts_bytes);
            ++ahead_sqes;
        }
        return append_irq_pads(sqes, cfg_.mdts_bytes, backend_->ring_entries() - ahead_sqes, pad_buf_ptr_, pad_buf_index_,
                               ahead_commands);
    }

    uint32_t read_ahead_inflight_locked() const noexcept {
        uint32_t n = 0u;
        for (const ReadAheadChunk& c : read_ahead_) n += (c.state == ReadAheadChunk::State::InFlight) ? 1u : 0u;
        return n;
    }

    uint64_t read_ahead_inflight_bytes_locked() const noexcept {
        uint64_t n = 0ULL;
        for (const ReadAheadChunk& c : read_ahead_) n += (c.state == ReadAheadChunk::State::InFlight) ? c.bytes : 0u;
        return n;
    }

    bool read_ahead_overdue_locked() const noexcept {
        const uint64_t now = steady_now_ns();
        return std::any_of(read_ahead_.begin(), read_ahead_.end(), [now](const ReadAheadChunk& c) noexcept {
            return c.state == ReadAheadChunk::State::InFlight && now >= c.deadline_ns;
        });
    }

    // Books the completion of a read-ahead chunk. Returns nullptr when the CQE belongs to none.
    const ReadAheadChunk* finish_read_ahead_locked(const UringCqe& cqe) noexcept {
        if (user_data_is_pad(cqe.user_data)) return nullptr;
        for (ReadAheadChunk& c : read_ahead_) {
            if (c.state != ReadAheadChunk::State::InFlight || c.gen != user_data_gen(cqe.user_data)) continue;
            const bool ok = cqe.res >= 0 && static_cast<uint32_t>(cqe.res) == c.bytes;
            c.state = ok ? ReadAheadChunk::State::Landed : ReadAheadChunk::State::Failed;
            if (arbiter_ && cfg_.read_ahead_budget) arbiter_->release_bytes(NvmePriority::P2_L14Engram_Lookahead, c.bytes);
            if (ok) stats_.read_ahead_bytes += c.bytes;
            else    ++stats_.read_ahead_failed;
            return &c;
        }
        return nullptr;
    }

    // Takes finished chunks off the completion queue. Only valid while nothing else is in flight.
    bool reap_read_ahead_locked(bool blocking) {
        for (uint32_t left = read_ahead_inflight_locked(); left > 0u; left = read_ahead_inflight_locked()) {
            NvmeFaultCode fault = NvmeFaultCode::None;
            const bool ok = blocking ? backend_->wait_cqes(left, /*use_decode_spin=*/true, cqe_scratch_, fault)
                                     : backend_->poll_cqes(left, cqe_scratch_, fault);
            if (!ok) {
                latch_fault_locked(fault != NvmeFaultCode::None ? fault : NvmeFaultCode::IoError);
                return false;
            }
            if (cqe_scratch_.empty()) {
                // A chunk that never lands must not keep its arbiter share for good. Its slot is still a DMA target,
                // so the ring fails closed, as for a blocking wait.
                if (!blocking && !read_ahead_overdue_locked()) return true;
                latch_fault_locked(NvmeFaultCode::Timeout);
                return false;
            }
            for (const UringCqe& cqe : cqe_scratch_) {
                if (finish_read_ahead_locked(cqe) == nullptr) {
                    latch_fault_locked(NvmeFaultCode::ForeignCqe);
                    return false;
                }
            }
            last_io_ns_.store(steady_now_ns(), std::memory_order_release);
            host_to_gpu_dma_fence();
            // Also when others land: a chunk that is still out after its deadline must not hide behind them. One that
            // did arrive is complete, however late we looked.
            if (read_ahead_overdue_locked()) {
                latch_fault_locked(NvmeFaultCode::Timeout);
                return false;
            }
            if (!blocking) return true;
        }
        return true;
    }

    // Finds the chunks that still write into the `ready_bytes` of these ops. A chunk in there that has failed since
    // the caller last collected fails the read: the caller already counts its bytes as present.
    bool mark_needed_read_ahead_locked(
        const std::vector<ExpertReadOp>& ops, uint32_t w13_block_bytes, uint32_t& out_w13, uint32_t& out_w2
    ) noexcept {
        out_w13 = out_w2 = 0u;
        for (ReadAheadChunk& c : read_ahead_) {
            if (c.state == ReadAheadChunk::State::Free) continue;
            const auto op = std::find_if(ops.begin(), ops.end(), [&c](const ExpertReadOp& o) noexcept {
                const uint8_t* lo = static_cast<const uint8_t*>(o.dst);
                return o.ready_bytes > 0u && c.dst >= lo && c.dst + c.bytes <= lo + o.ready_bytes;
            });
            c.needed    = op != ops.end();
            c.needed_w2 = c.needed && c.dst >= static_cast<const uint8_t*>(op->dst) + w13_block_bytes;
            if (!c.needed) continue;
            if (c.state == ReadAheadChunk::State::Failed) {
                latch_fault_locked(NvmeFaultCode::IoError);
                return false;
            }
            if (c.state == ReadAheadChunk::State::InFlight) ++(c.needed_w2 ? out_w2 : out_w13);
        }
        return true;
    }

    // Gives the budget of chunks in flight back and forgets all of them; the ring is about to be closed.
    void reset_read_ahead_locked() noexcept {
        if (const uint64_t bytes = read_ahead_inflight_bytes_locked(); arbiter_ && cfg_.read_ahead_budget && bytes > 0ULL) {
            arbiter_->release_bytes(NvmePriority::P2_L14Engram_Lookahead, bytes);
        }
        read_ahead_ = {};
    }

    // A blocking read owns the completion queue: the async batch and the read-ahead chunks finish first.
    bool settle_ring_locked() {
        if (flight_.active && !drain_inflight_locked(/*blocking=*/true)) return false;
        return reap_read_ahead_locked(/*blocking=*/true) && !ring_faulted_.load(std::memory_order_acquire) &&
               backend_ && backend_->is_open();
    }

    void latch_fault_locked(NvmeFaultCode code) noexcept {
        const uint32_t prev = last_fault_code_.load(std::memory_order_acquire);
        if (prev == static_cast<uint32_t>(NvmeFaultCode::None)) {
            last_fault_code_.store(static_cast<uint32_t>(code), std::memory_order_release);
        }
        ring_faulted_.store(true, std::memory_order_release);
        release_flight_arbiter_locked();
        flight_.active = false;
        reset_read_ahead_locked();
        if (backend_) {
            backend_->cancel_all_inflight();
            backend_->close_ring();
            if (backend_->buffers_quarantined()) {
                buffers_quarantined_.store(true, std::memory_order_release);
            }
        }
    }

    void start_keepalive_locked();
    void stop_keepalive() noexcept;
    void keepalive_loop();

    mutable std::mutex                 io_mu_;
    Tp2NvmeEngineConfig                cfg_{};
    std::unique_ptr<INvmeUringBackend> backend_;
    uint16_t                           pad_buf_index_ = 0u;
    void*                              pad_buf_ptr_   = nullptr;
    int                                data_fd_       = -1;
    int                                keepalive_fd_  = -1;
    NvmeArbiter*                       arbiter_       = nullptr;
    uint32_t                           next_gen_      = 1u;
    AsyncReadFlight                    flight_{};
    std::array<ReadAheadChunk, kReadAheadLane> read_ahead_{};
    Tp2NvmeEngineStats                 stats_{};
    std::vector<UringReadSqe>          sqe_scratch_;
    std::vector<UringReadSqe>          w2_sqe_scratch_;
    std::vector<UringReadSqe>          wave_scratch_;
    std::vector<UringCqe>              cqe_scratch_;
    std::vector<ExpertReadOp>          sorted_ops_scratch_;
    std::vector<ExpertReadOp>          coalesced_ops_scratch_;
    std::vector<ExpertReadOp>          w13_ops_scratch_;
    std::vector<ExpertReadOp>          w2_ops_scratch_;

    std::atomic<bool>                  ring_faulted_{false};
    std::atomic<bool>                  buffers_quarantined_{false};
    std::atomic<uint32_t>              last_fault_code_{0u};
    std::atomic<uint8_t>               last_arbiter_status_{0u};
    std::atomic<uint64_t>              last_io_ns_{0ULL};

    mutable std::mutex                 keepalive_mu_;
    std::condition_variable            keepalive_cv_;
    uint32_t                           inference_active_refs_ = 0u;
    std::atomic<bool>                  keepalive_stop_{false};
    std::thread                        keepalive_thread_;
    Tp2HostNumaSlab                    keepalive_buf_;
};

// ============================================================================
// Self-Contained FIPS 180-4 SHA-256 & rank{r}.experts.bin Boot Stream Verifier
// ============================================================================

struct Sha256Digest {
    std::array<uint8_t, 32> bytes{};
    bool operator==(const Sha256Digest& o) const noexcept { return bytes == o.bytes; }
    bool operator!=(const Sha256Digest& o) const noexcept { return bytes != o.bytes; }
};

class Sha256Hasher {
public:
    Sha256Hasher() noexcept { reset(); }
    void reset() noexcept;
    void update(const uint8_t* data, size_t len) noexcept;
    Sha256Digest finish() noexcept;

private:
    void transform(const uint8_t block[64]) noexcept;

    uint32_t state_[8]{};
    uint64_t bitlen_ = 0ULL;
    uint8_t  buf_[64]{};
    size_t   buflen_ = 0u;
};

Sha256Digest sha256_bytes(const uint8_t* data, size_t len) noexcept;

// Opens rank{r}.experts.bin with O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECT
// and verifies S_ISREG (falling back to buffered O_RDONLY | O_NOFOLLOW | O_CLOEXEC only if allowed).
int open_experts_file_direct(
    const std::string& path,
    bool allow_buffered_fallback,
    bool* out_o_direct_active = nullptr
) noexcept;

} // namespace ds41::tp2
