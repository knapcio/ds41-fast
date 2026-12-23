#pragma once

// ============================================================================
// ds41_tp2_nvme_proxy.hpp — Lock-Free In-Graph HOST_NUMA Doorbell Proxy,
//                           Double-Buffered Prefill Bank Controller &
//                           Opt-In Isolated 16-Slot Probation Lookahead
//
// Zero CUDA Graph breaks:
//   - GPU posts (layer_idx, hot_bm[6], cold_bm[6], gen_seq) into a cacheline-
//     aligned HOST_NUMA doorbell (Tp2ProxyDoorbell) via st.release.sys.global.u64.
//   - Pinned CPU I/O thread services demand misses FIRST via Tp2NvmeUringEngine
//     (O_DIRECT READ_FIXED), issues ARM64 `dmb osh`, atomically publishes
//     slot_ptrs[L][e] (release), and completes doorbell->done_seq (release).
//   - Supports BOTH GB10 Hybrid Pool modes:
//       * Mode A (HybridCudaMallocHostNuma, recommended): cold misses DMA into
//         HOST_NUMA staging ring -> immediate GPU compute (251.7 GB/s) -> async
//         D2D promotion into cudaMalloc victim slot (1,453.5 GB/s L2) hidden in
//         L+1 Attention!
//       * Mode B (DirectHostNumaVmm, A/B mode): direct zero-copy READ_FIXED into
//         4 < 1 GiB HOST_NUMA VMM sub-slabs/layer (buf_index = 4*L + s/112).
//   - Double-buffered prefill cold-sweep controller (2 x 64 or 2 x 48 slots)
//     with automatic sparse-tile demand fallback when < 25% of cold experts are
//     touched (protects short 8K TTFT) and ZERO decode directory mutation.
//   - Opt-in (default OFF, 0 B RAM) 16-slot isolated probation ring lookahead
//     using TSan-clean atomic seqlock payload and strictly subordinate to demand.
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// GB10 Device-Side System-Scope Coherency Primitives (CUDA Device Only)
// ============================================================================

#if defined(__CUDA_ARCH__)
__device__ __forceinline__ uint64_t gpu_ld_acquire_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t gpu_ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void gpu_st_release_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ const uint8_t* gpu_ld_relaxed_sys_ptr(const uint8_t* const* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return reinterpret_cast<const uint8_t*>(v);
}

__device__ __forceinline__ void gpu_fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}
#endif

// ============================================================================
// Cacheline-Aligned Lock-Free HOST_NUMA Proxy Doorbell
// ============================================================================

inline constexpr uint32_t kDoorbellCacheLine     = 128u; // GB10 128-byte coherence granule
inline constexpr uint32_t kMaxInlinePromotions   = 112u; // Covers full < 1 GiB staging slab width
inline constexpr uint32_t kLookaheadMaxK         = 4u;   // Max speculative cold reads per hint
inline constexpr uint32_t kProbationSlots        = 16u;  // 16 x 9 MiB = 144 MiB (0 B when OFF)
inline constexpr uint32_t kDefaultDemandStaging  = 64u;  // 64 x 9 MiB = 576 MiB < 1 GiB
inline constexpr uint32_t kPrefillScratchBanks   = 2u;   // Double-buffered A/B banks
inline constexpr uint32_t kDefaultPrefillSlots   = 64u;  // 64 x 9 MiB = 576 MiB < 1 GiB (or 48 = 432 MiB)

static_assert(uint64_t(kProbationSlots) * kExpertSlotBytes < kMaxRegisteredBufBytes,
              "Probation ring must fit < 1 GiB IORING_REGISTER_BUFFERS limit");
static_assert(uint64_t(kDefaultDemandStaging) * kExpertSlotBytes < kMaxRegisteredBufBytes,
              "Demand staging ring must fit < 1 GiB IORING_REGISTER_BUFFERS limit");
static_assert(uint64_t(kDefaultPrefillSlots) * kExpertSlotBytes < kMaxRegisteredBufBytes,
              "Prefill scratch bank must fit < 1 GiB IORING_REGISTER_BUFFERS limit");

static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) &&
              std::atomic<uint64_t>::is_always_lock_free,
              "std::atomic<uint64_t> must be lock-free 8-byte layout for HOST_NUMA doorbell");
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) &&
              std::atomic<uint32_t>::is_always_lock_free,
              "std::atomic<uint32_t> must be lock-free 4-byte layout for HOST_NUMA doorbell");

enum DoorbellFlags : uint32_t {
    DOORBELL_FLAG_NONE            = 0u,
    DOORBELL_FLAG_NO_ADMIT        = 1u << 0, // Stage-only without mutating decode directory
    DOORBELL_FLAG_SCRATCH_SUBPASS = 1u << 1, // Wide batch (M*6 > min_layer_cap) sub-pass
};

// Mode A post-compute D2D promotion descriptor emitted by CPU before done_seq release.
struct PromotionRecord {
    uint32_t       layer            = 0u;
    uint16_t       expert_id        = kInvalidExpert;
    int16_t        staging_slot     = -1;
    int32_t        resident_slot_id = kNotResident;
    const uint8_t* src_staging_ptr  = nullptr;
    uint8_t*       dst_resident_ptr = nullptr;
};

struct alignas(kDoorbellCacheLine) Tp2ProxyDoorbell {
    // Cache line 0: GPU -> CPU request doorbell
    alignas(kDoorbellCacheLine) std::atomic<uint64_t> req_seq{0ULL};

    // Cache line 1: CPU -> GPU completion & sticky fault doorbell
    alignas(kDoorbellCacheLine) std::atomic<uint64_t> done_seq{0ULL};
    std::atomic<uint32_t> fault{0u};
    std::atomic<uint32_t> fault_code{0u};

    // Cache line 2: GPU -> CPU demand payload (strictly ordered by done_seq -> req_seq!)
    alignas(kDoorbellCacheLine) uint32_t layer_idx{0u};
    uint32_t gen_seq{0u};
    uint32_t num_hot{0u};
    uint32_t num_cold{0u};
    uint32_t flags{0u};
    uint32_t _pad_payload{0u};
    uint64_t hot_bm[kBitmapWords]{};  // 48 B: 384-bit mask of hot active experts
    uint64_t cold_bm[kBitmapWords]{}; // 48 B: 384-bit mask of cold active experts

    // Cache line 3+: CPU -> GPU Mode A promotion descriptors (ordered by req_seq -> done_seq!)
    alignas(kDoorbellCacheLine) uint32_t out_num_promotions{0u};
    uint32_t out_cold_served{0u};
    uint32_t out_probation_hits{0u};
    uint32_t _pad_out{0u};
    PromotionRecord out_promotions[kMaxInlinePromotions]{};

    // Separate cache line: GPU -> CPU non-blocking lookahead seqlock (all atomic -> TSan clean!)
    // Odd prefetch_seq = writer active, even = committed snapshot.
    alignas(kDoorbellCacheLine) std::atomic<uint64_t> prefetch_seq{0ULL};
    std::atomic<uint32_t> prefetch_layer{0u};
    std::atomic<uint32_t> prefetch_count{0u};
    std::atomic<uint32_t> prefetch_eids[kLookaheadMaxK]{};

    void reset() noexcept {
        req_seq.store(0ULL, std::memory_order_relaxed);
        done_seq.store(0ULL, std::memory_order_relaxed);
        fault.store(0u, std::memory_order_relaxed);
        fault_code.store(0u, std::memory_order_relaxed);
        layer_idx = 0u;
        gen_seq   = 0u;
        num_hot   = 0u;
        num_cold  = 0u;
        flags     = 0u;
        std::memset(hot_bm, 0, sizeof(hot_bm));
        std::memset(cold_bm, 0, sizeof(cold_bm));
        out_num_promotions = 0u;
        out_cold_served    = 0u;
        out_probation_hits = 0u;
        prefetch_seq.store(0ULL, std::memory_order_relaxed);
        prefetch_layer.store(0u, std::memory_order_relaxed);
        prefetch_count.store(0u, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kLookaheadMaxK; ++i) {
            prefetch_eids[i].store(0u, std::memory_order_relaxed);
        }
    }
};

// ============================================================================
// Hybrid / Direct-VMM Expert Pool Memory Handle Abstraction
// ============================================================================

struct Tp2PoolBacking {
    PoolBackingMode mode               = PoolBackingMode::HybridCudaMallocHostNuma;
    uint64_t        slot_bytes         = kExpertSlotBytes;
    uint64_t        file_data_offset   = kTmaAlignBytes;

    // Mode A (Hybrid):
    //   - resident_layer_bases[L]: cudaMalloc (or host sim) contiguous layer slab [layer_cap * slot_bytes]
    //   - demand_staging_base: HOST_NUMA VMM staging ring [demand_staging_slots * slot_bytes]
    std::array<uint8_t*, kNumLayers> resident_layer_bases{};
    uint8_t*                         demand_staging_base  = nullptr;
    uint32_t                         demand_staging_slots = 0u;
    uint16_t                         demand_staging_buf_idx = 0u;

    // Mode B (Direct-to-VMM):
    //   - direct_vmm_slabs[L][0..3]: up to 4 < 1 GiB HOST_NUMA VMM sub-slabs/layer
    //     registered at buf_index = 4 * L + sub_slab
    std::array<std::array<uint8_t*, kSlabsPerLayer>, kNumLayers> direct_vmm_slabs{};

    // Optional 16-slot HOST_NUMA probation ring (nullptr / 0 when lookahead OFF -> 0 B RAM!)
    uint8_t* probation_base     = nullptr;
    uint32_t probation_slots    = 0u;
    uint16_t probation_buf_idx  = RegisteredBufLayout::kUnusedBufIdx;

    uint8_t* resident_slot_ptr(uint32_t layer, uint32_t slot) const noexcept {
        if (layer >= kNumLayers || slot >= kNumExperts) return nullptr;
        if (mode == PoolBackingMode::HybridCudaMallocHostNuma) {
            uint8_t* base = resident_layer_bases[layer];
            return base ? (base + static_cast<uint64_t>(slot) * slot_bytes) : nullptr;
        }
        const uint32_t sub = slot_sub_slab(slot);
        if (sub >= kSlabsPerLayer) return nullptr;
        uint8_t* base = direct_vmm_slabs[layer][sub];
        return base ? (base + slot_offset_in_slab(slot, slot_bytes)) : nullptr;
    }

    uint8_t* demand_staging_ptr(uint32_t st_slot) const noexcept {
        if (!demand_staging_base || st_slot >= demand_staging_slots) return nullptr;
        return demand_staging_base + static_cast<uint64_t>(st_slot) * slot_bytes;
    }

    uint8_t* probation_slot_ptr(uint32_t p_slot) const noexcept {
        if (!probation_base || p_slot >= probation_slots) return nullptr;
        return probation_base + static_cast<uint64_t>(p_slot) * slot_bytes;
    }

    uint64_t expert_file_offset(uint32_t layer, uint16_t eid) const noexcept {
        return file_data_offset +
               (static_cast<uint64_t>(layer) * static_cast<uint64_t>(kNumExperts) +
                static_cast<uint64_t>(eid)) * slot_bytes;
    }
};

// ============================================================================
// Lock-Free In-Graph NVMe Proxy Thread (Demand-First + Optional Probation)
// ============================================================================

struct Tp2NvmeProxyConfig {
    uint32_t rank              = 0u;
    int      pin_cpu           = -1;      // >= 0 pins proxy thread on Linux (e.g. Cortex-X925)
    int      sched_fifo_prio   = 45;
    uint32_t lookahead_max     = 0u;      // DEFAULT OFF (0 = zero probation I/O, zero queue inversion)
    uint64_t spin_budget_ns    = 2000000ULL; // 2 ms hot spin before short sleep
    uint32_t idle_sleep_us     = 50u;
};

struct Tp2NvmeProxyStats {
    uint64_t requests_handled  = 0ULL;
    uint64_t total_lookups     = 0ULL;
    uint64_t total_cold_misses = 0ULL;
    uint64_t lookahead_issued  = 0ULL;
    uint64_t probation_hits    = 0ULL;
    uint64_t promotions_emitted = 0ULL;
    uint64_t fault_events      = 0ULL;
};

class Tp2NvmeProxy {
public:
    Tp2NvmeProxy() = default;
    ~Tp2NvmeProxy() { stop(); }

    Tp2NvmeProxy(const Tp2NvmeProxy&)            = delete;
    Tp2NvmeProxy& operator=(const Tp2NvmeProxy&) = delete;

    bool init(
        const Tp2NvmeProxyConfig& cfg,
        Tp2ExpertCacheDir* cache,
        Tp2NvmeUringEngine* engine,
        NvmeArbiter* arbiter,
        Tp2ProxyDoorbell* doorbell,
        Tp2SlotPtrTable* slot_table,
        const Tp2PoolBacking& backing
    ) {
        stop();
        if (!cache || !cache->is_initialized() || !engine || !doorbell || !slot_table) {
            return false;
        }
        if (backing.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
            (!backing.demand_staging_base || backing.demand_staging_slots == 0u)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(io_mu_);
        cfg_        = cfg;
        cache_      = cache;
        engine_     = engine;
        arbiter_    = arbiter;
        doorbell_   = doorbell;
        slot_table_ = slot_table;
        backing_    = backing;

        lookahead_enabled_ = (cfg_.lookahead_max > 0u &&
                              backing_.probation_base != nullptr &&
                              backing_.probation_slots > 0u &&
                              backing_.probation_buf_idx != RegisteredBufLayout::kUnusedBufIdx);
        if (lookahead_enabled_) {
            cfg_.lookahead_max = std::min<uint32_t>(cfg_.lookahead_max, kLookaheadMaxK);
        } else {
            cfg_.lookahead_max = 0u;
        }

        probation_.assign(lookahead_enabled_ ? backing_.probation_slots : 0u, ProbationEntry{});
        probation_tick_  = 0ULL;
        la_inflight_     = false;
        la_layer_        = 0u;
        la_count_        = 0u;
        staging_cursor_  = 0u;
        ring_faulted_.store(false, std::memory_order_release);
        abort_requested_.store(false, std::memory_order_release);
        stats_ = Tp2NvmeProxyStats{};

        // Publish initial boot-resident slot_ptrs into slot_table_
        slot_table_->clear();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t cap = cache_->layer_cap(l);
            for (uint32_t s = 0u; s < cap; ++s) {
                const uint16_t eid = cache_->layer(l).eid_of_slot(s);
                if (eid != kInvalidExpert) {
                    const uint8_t* ptr = backing_.resident_slot_ptr(l, s);
                    slot_table_->publish(l, eid, ptr, static_cast<int32_t>(s));
                }
            }
        }
        host_to_gpu_dma_fence();
        initialized_ = true;
        return true;
    }

    bool start() {
        if (!initialized_ || is_faulted()) return false;
        if (running_.load(std::memory_order_acquire)) return true;
        stop_flag_.store(false, std::memory_order_release);
        last_seq_.store(doorbell_->done_seq.load(std::memory_order_acquire), std::memory_order_release);
        last_pf_seq_.store(doorbell_->prefetch_seq.load(std::memory_order_acquire), std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { proxy_loop(); });
        return true;
    }

    void stop() noexcept {
        if (running_.load(std::memory_order_acquire)) {
            stop_flag_.store(true, std::memory_order_release);
            if (worker_.joinable()) worker_.join();
            running_.store(false, std::memory_order_release);
        }
        std::lock_guard<std::mutex> lk(io_mu_);
        if (la_inflight_ && engine_) {
            drain_lookahead_locked(/*blocking=*/true);
        }
    }

    void wait_idle() const noexcept {
        if (!doorbell_ || !running_.load(std::memory_order_acquire)) return;
        const uint64_t req = doorbell_->req_seq.load(std::memory_order_acquire);
        while (doorbell_->done_seq.load(std::memory_order_acquire) < req) {
            if (!running_.load(std::memory_order_acquire)) break;
            cpu_relax();
        }
    }

    // Immediate sticky fail-stop abort (wakes any waiting GPU/producer cleanly with fault=1).
    void abort_on_fault(NvmeFaultCode code = NvmeFaultCode::Aborted) noexcept {
        abort_requested_.store(true, std::memory_order_release);
        ring_faulted_.store(true, std::memory_order_release);
        if (engine_) engine_->force_fault(code);
        if (doorbell_) {
            doorbell_->fault_code.store(static_cast<uint32_t>(code), std::memory_order_release);
            doorbell_->fault.store(1u, std::memory_order_release);
        }
    }

    // Consolidated sticky fault check (reads ring_faulted_, engine_->is_faulted(), AND doorbell_->fault!).
    bool is_faulted() const noexcept {
        if (ring_faulted_.load(std::memory_order_acquire)) return true;
        if (engine_ && engine_->is_faulted()) return true;
        if (doorbell_ && doorbell_->fault.load(std::memory_order_acquire) != 0u) return true;
        return false;
    }

    NvmeFaultCode fault_code() const noexcept {
        if (doorbell_) {
            const uint32_t c = doorbell_->fault_code.load(std::memory_order_acquire);
            if (c != 0u) return static_cast<NvmeFaultCode>(c);
        }
        if (engine_) return engine_->last_fault_code();
        return NvmeFaultCode::None;
    }

    RankFaultVote local_fault_vote() const noexcept {
        return RankFaultVote{cfg_.rank, is_faulted(), fault_code()};
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool lookahead_enabled() const noexcept { return lookahead_enabled_; }

    Tp2NvmeProxyStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        return stats_;
    }

    std::mutex& io_mutex() noexcept { return io_mu_; }

    // Host/GPU-side helper: submits a demand layer doorbell, waits for done_seq,
    // verifies zero fault, and (in Mode A) runs D2D promotions into resident slots.
    bool submit_and_wait_layer(
        uint32_t layer_idx,
        const uint16_t* active_eids,
        size_t active_count,
        uint32_t gen_seq,
        uint32_t flags,
        bool execute_mode_a_promotions = true,
        uint32_t timeout_ms = 10000u
    ) {
        if (!initialized_ || !doorbell_ || !slot_table_ || layer_idx >= kNumLayers) return false;
        if (is_faulted()) return false;

        // 1. Wait for previous request completion before reusing doorbell payload
        const uint64_t prev_seq = doorbell_->req_seq.load(std::memory_order_acquire);
        const uint64_t t0 = steady_now_ns();
        const uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;
        while (doorbell_->done_seq.load(std::memory_order_acquire) < prev_seq) {
            if (steady_now_ns() - t0 > timeout_ns) {
                abort_on_fault(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }

        // 2. Partition active experts using atomic acquire reads of slot_ptrs (mirrors GPU kernel!)
        uint64_t hot_bm[kBitmapWords]{};
        uint64_t cold_bm[kBitmapWords]{};
        uint32_t nh = 0u;
        uint32_t nc = 0u;
        uint64_t seen[kBitmapWords]{};
        if (active_eids) {
            for (size_t i = 0u; i < active_count; ++i) {
                const uint16_t e = active_eids[i];
                if (e >= kNumExperts) continue;
                const uint64_t bit = 1ULL << (e & 63u);
                if ((seen[e >> 6u] & bit) != 0ULL) continue;
                seen[e >> 6u] |= bit;
                if (slot_table_->load_ptr_acquire(layer_idx, e) != nullptr) {
                    hot_bm[e >> 6u] |= bit;
                    ++nh;
                } else {
                    cold_bm[e >> 6u] |= bit;
                    ++nc;
                }
            }
        }

        // 3. Write demand payload & publish req_seq (release)
        doorbell_->layer_idx = layer_idx;
        doorbell_->gen_seq   = gen_seq;
        doorbell_->num_hot   = nh;
        doorbell_->num_cold  = nc;
        doorbell_->flags     = flags;
        std::memcpy(doorbell_->hot_bm,  hot_bm,  sizeof(hot_bm));
        std::memcpy(doorbell_->cold_bm, cold_bm, sizeof(cold_bm));

        const uint64_t seq = prev_seq + 1ULL;
        doorbell_->req_seq.store(seq, std::memory_order_release);

        // 4. Wait for CPU proxy done_seq >= seq (acquire)
        while (doorbell_->done_seq.load(std::memory_order_acquire) < seq) {
            if (!running_.load(std::memory_order_acquire)) {
                return false;
            }
            if (steady_now_ns() - t0 > timeout_ns) {
                abort_on_fault(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }

        if (doorbell_->fault.load(std::memory_order_acquire) != 0u) {
            return false;
        }

        // 5. Mode A post-compute D2D promotion: copy staging -> resident cudaMalloc victim
        //    and flip slot_ptrs[L][e] to resident pointer before layer L runs again!
        if (execute_mode_a_promotions &&
            backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
            doorbell_->out_num_promotions > 0u) {
            const uint32_t np = std::min<uint32_t>(doorbell_->out_num_promotions, kMaxInlinePromotions);
            for (uint32_t i = 0u; i < np; ++i) {
                const auto& pr = doorbell_->out_promotions[i];
                if (pr.src_staging_ptr && pr.dst_resident_ptr && pr.expert_id < kNumExperts) {
                    std::memcpy(pr.dst_resident_ptr, pr.src_staging_ptr,
                                static_cast<size_t>(backing_.slot_bytes));
                    slot_table_->publish(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
                }
            }
        }
        return true;
    }

    // Host/GPU-side helper: non-blocking atomic seqlock lookahead hint publish (100% TSan clean!).
    void publish_lookahead_hint(
        uint32_t target_layer,
        const uint32_t* eids,
        uint32_t count
    ) noexcept {
        if (!doorbell_ || !lookahead_enabled_ || count == 0u || target_layer >= kNumLayers || !eids) {
            return;
        }
        const uint32_t n = std::min<uint32_t>(count, kLookaheadMaxK);
        const uint64_t base = doorbell_->prefetch_seq.load(std::memory_order_relaxed);
        doorbell_->prefetch_seq.store(base + 1ULL, std::memory_order_release); // Odd: writing
        doorbell_->prefetch_layer.store(target_layer, std::memory_order_relaxed);
        doorbell_->prefetch_count.store(n, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kLookaheadMaxK; ++i) {
            doorbell_->prefetch_eids[i].store((i < n) ? eids[i] : 0u, std::memory_order_relaxed);
        }
        doorbell_->prefetch_seq.store(base + 2ULL, std::memory_order_release); // Even: committed
    }

private:
    struct ProbationEntry {
        uint32_t layer = 0xFFFFFFFFu;
        uint16_t eid   = kInvalidExpert;
        uint64_t tick  = 0ULL;
        bool     valid = false;
    };

    int32_t find_probation_locked(uint32_t layer, uint16_t eid) const noexcept {
        for (uint32_t s = 0u; s < probation_.size(); ++s) {
            if (probation_[s].valid && probation_[s].layer == layer && probation_[s].eid == eid) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    void drain_lookahead_locked(bool blocking) {
        if (!la_inflight_) return;
        bool completed = false;
        const bool ok = engine_->poll_or_wait_async(blocking, &completed);
        if (!ok || engine_->is_faulted()) {
            la_inflight_ = false;
            la_count_    = 0u;
            latch_proxy_fault_locked(engine_->last_fault_code());
            return;
        }
        if (completed) {
            for (uint32_t i = 0u; i < la_count_; ++i) {
                const uint32_t ps = la_slots_[i];
                if (ps < probation_.size()) {
                    probation_[ps].layer = la_layer_;
                    probation_[ps].eid   = la_eids_[i];
                    probation_[ps].tick  = ++probation_tick_;
                    probation_[ps].valid = true;
                }
            }
            la_inflight_ = false;
            la_count_    = 0u;
        }
    }

    void start_lookahead_locked(uint32_t target_layer, const uint32_t* eids, uint32_t count) {
        if (!lookahead_enabled_ || is_faulted() || target_layer >= kNumLayers || count == 0u) return;
        if (arbiter_ && !arbiter_->lookahead_permitted()) return;
        if (la_inflight_) {
            drain_lookahead_locked(/*blocking=*/false);
            if (la_inflight_ || is_faulted()) return;
        }

        const uint32_t max_k = std::min<uint32_t>(count, cfg_.lookahead_max);
        uint16_t to_pf[kLookaheadMaxK]{};
        uint32_t np = 0u;
        for (uint32_t i = 0u; i < max_k; ++i) {
            if (eids[i] >= kNumExperts) continue;
            const uint16_t e = static_cast<uint16_t>(eids[i]);
            if (cache_->is_expert_resident(target_layer, e)) continue;
            bool dup = false;
            for (uint32_t j = 0u; j < np; ++j) {
                if (to_pf[j] == e) { dup = true; break; }
            }
            if (dup) continue;
            const int32_t ex = find_probation_locked(target_layer, e);
            if (ex >= 0) {
                probation_[static_cast<size_t>(ex)].tick = ++probation_tick_;
                continue;
            }
            to_pf[np++] = e;
        }
        if (np == 0u) return;

        // Pick LRU probation slots and invalidate BEFORE DMA begins
        uint32_t chosen[kLookaheadMaxK]{};
        ExpertReadOp ops[kLookaheadMaxK]{};
        for (uint32_t i = 0u; i < np; ++i) {
            uint32_t best = 0u;
            uint64_t best_key = std::numeric_limits<uint64_t>::max();
            for (uint32_t s = 0u; s < probation_.size(); ++s) {
                bool taken = false;
                for (uint32_t j = 0u; j < i; ++j) {
                    if (chosen[j] == s) { taken = true; break; }
                }
                if (taken) continue;
                const uint64_t key = probation_[s].valid ? probation_[s].tick : 0ULL;
                if (key < best_key) {
                    best_key = key;
                    best     = s;
                }
            }
            probation_[best].valid = false;
            chosen[i] = best;

            ops[i].file_offset = backing_.expert_file_offset(target_layer, to_pf[i]);
            ops[i].dst         = backing_.probation_slot_ptr(best);
            ops[i].byte_len    = static_cast<uint32_t>(backing_.slot_bytes);
            ops[i].buf_index   = backing_.probation_buf_idx;
            ops[i].slot_tag    = best;
        }

        if (!engine_->submit_experts_async(ops, np, IoPriority::Lookahead)) {
            if (engine_->is_faulted()) {
                latch_proxy_fault_locked(engine_->last_fault_code());
            }
            return;
        }

        la_inflight_ = true;
        la_layer_    = target_layer;
        la_count_    = np;
        for (uint32_t i = 0u; i < np; ++i) {
            la_eids_[i]  = to_pf[i];
            la_slots_[i] = chosen[i];
        }
        stats_.lookahead_issued += np;
    }

    void latch_proxy_fault_locked(NvmeFaultCode code) noexcept {
        const NvmeFaultCode c = (code != NvmeFaultCode::None) ? code : NvmeFaultCode::IoError;
        ring_faulted_.store(true, std::memory_order_release);
        if (doorbell_) {
            const uint32_t prev = doorbell_->fault_code.load(std::memory_order_acquire);
            if (prev == 0u) {
                doorbell_->fault_code.store(static_cast<uint32_t>(c), std::memory_order_release);
            }
            doorbell_->fault.store(1u, std::memory_order_release);
        }
        ++stats_.fault_events;
    }

    void proxy_loop() {
        if (cfg_.pin_cpu >= 0) {
            (void)pin_io_thread(cfg_.pin_cpu, cfg_.sched_fifo_prio);
        }
        uint64_t last_seq = last_seq_.load(std::memory_order_acquire);
        uint64_t last_active = steady_now_ns();

        while (!stop_flag_.load(std::memory_order_acquire)) {
            // 1. Real demand requests ALWAYS take absolute priority!
            const uint64_t req = doorbell_->req_seq.load(std::memory_order_acquire);
            if (req > last_seq) {
                handle_demand_request(req);
                last_seq = req;
                last_seq_.store(last_seq, std::memory_order_release);
                last_active = steady_now_ns();
                continue;
            }

            // 2. Non-blocking reap of any in-flight lookahead prefetch (0 syscalls)
            if (lookahead_enabled_ && !is_faulted()) {
                std::unique_lock<std::mutex> lk(io_mu_, std::try_to_lock);
                if (lk.owns_lock() && la_inflight_) {
                    drain_lookahead_locked(/*blocking=*/false);
                    if (!la_inflight_) last_active = steady_now_ns();
                }
            }

            // 3. Opportunistic lookahead ONLY when idle, fault-free, and arbiter permits!
            if (lookahead_enabled_ && !is_faulted() &&
                (!arbiter_ || arbiter_->lookahead_permitted())) {
                const uint64_t last_pf = last_pf_seq_.load(std::memory_order_acquire);
                const uint64_t s1 = doorbell_->prefetch_seq.load(std::memory_order_acquire);
                if (s1 > last_pf && (s1 & 1ULL) == 0ULL) {
                    const uint32_t pl = doorbell_->prefetch_layer.load(std::memory_order_relaxed);
                    const uint32_t pc = doorbell_->prefetch_count.load(std::memory_order_relaxed);
                    uint32_t pe[kLookaheadMaxK]{};
                    for (uint32_t i = 0u; i < kLookaheadMaxK; ++i) {
                        pe[i] = doorbell_->prefetch_eids[i].load(std::memory_order_relaxed);
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint64_t s2      = doorbell_->prefetch_seq.load(std::memory_order_acquire);
                    const uint64_t req_now = doorbell_->req_seq.load(std::memory_order_acquire);
                    if (s1 == s2 && req_now == last_seq) {
                        last_pf_seq_.store(s2, std::memory_order_release);
                        if (pl < kNumLayers && pc > 0u && pc <= kLookaheadMaxK) {
                            std::unique_lock<std::mutex> lk(io_mu_, std::try_to_lock);
                            if (lk.owns_lock() && (!arbiter_ || arbiter_->lookahead_permitted())) {
                                start_lookahead_locked(pl, pe, pc);
                                last_active = steady_now_ns();
                            }
                        }
                        continue;
                    }
                }
            }

            if (steady_now_ns() - last_active < cfg_.spin_budget_ns) {
                cpu_relax();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(cfg_.idle_sleep_us));
            }
        }
    }

    void handle_demand_request(uint64_t req_seq) {
        NvmeArbiter::ActiveDecodeGuard dec_guard(arbiter_);
        NvmeArbiter::DemandGuard       dem_guard(arbiter_);

        std::lock_guard<std::mutex> lk(io_mu_);
        doorbell_->out_num_promotions = 0u;
        doorbell_->out_cold_served    = 0u;
        doorbell_->out_probation_hits = 0u;

        // Always drain any in-flight lookahead FIRST and IMMEDIATELY re-check fault state!
        if (la_inflight_) {
            drain_lookahead_locked(/*blocking=*/true);
        }

        const uint32_t layer = doorbell_->layer_idx;
        if (is_faulted() || abort_requested_.load(std::memory_order_acquire) || layer >= kNumLayers) {
            latch_proxy_fault_locked(is_faulted() ? fault_code() : NvmeFaultCode::Aborted);
            doorbell_->done_seq.store(req_seq, std::memory_order_release);
            return;
        }

        // Union hot_bm and cold_bm into one canonical active bitmap
        uint64_t active_bm[kBitmapWords]{};
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            active_bm[w] = doorbell_->hot_bm[w] | doorbell_->cold_bm[w];
        }

        const bool admit_cold = (doorbell_->flags & DOORBELL_FLAG_NO_ADMIT) == 0u &&
                                (doorbell_->flags & DOORBELL_FLAG_SCRATCH_SUBPASS) == 0u;

        LayerReservation res{};
        const bool res_ok = cache_->reserve_decode_bitmap(layer, active_bm, res, admit_cold);
        if (!res_ok) {
            const NvmeFaultCode fc = res.needs_scratch_subpass ? NvmeFaultCode::OverCap : NvmeFaultCode::Aborted;
            latch_proxy_fault_locked(fc);
            doorbell_->done_seq.store(req_seq, std::memory_order_release);
            return;
        }

        ++stats_.requests_handled;
        stats_.total_lookups     += (res.hot_eids.size() + res.cold_eids.size());
        stats_.total_cold_misses += res.cold_eids.size();

        if (res.cold_eids.empty()) {
            (void)cache_->commit_reservation(res);
            doorbell_->done_seq.store(req_seq, std::memory_order_release);
            return;
        }

        const uint32_t nm = static_cast<uint32_t>(res.admissions.size());

        // Mode A: DMA into HOST_NUMA staging ring slots; emit promotions to cudaMalloc victim slots.
        // Mode B: Null victim slot_ptrs first, then direct zero-copy DMA into VMM victim slots.
        if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma && nm > backing_.demand_staging_slots) {
            cache_->abort_reservation(res);
            latch_proxy_fault_locked(NvmeFaultCode::OverCap);
            doorbell_->done_seq.store(req_seq, std::memory_order_release);
            return;
        }

        // Clear evicted victims' slot_ptrs BEFORE DMA starts so GPU never reads an evicted/overwritten slot!
        for (const auto& adm : res.admissions) {
            if (adm.victim_eid >= 0) {
                slot_table_->clear_entry(layer, static_cast<uint16_t>(adm.victim_eid));
            }
        }

        std::vector<ExpertReadOp> nvme_ops;
        nvme_ops.reserve(nm);
        std::vector<uint8_t*> dst_ptrs(nm, nullptr);
        std::vector<int16_t>  st_slots(nm, -1);
        uint32_t prob_hits = 0u;

        for (uint32_t i = 0u; i < nm; ++i) {
            const auto& adm = res.admissions[i];
            uint8_t* dst = nullptr;
            uint16_t bidx = 0u;
            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
                const uint32_t st = staging_cursor_ % backing_.demand_staging_slots;
                ++staging_cursor_;
                dst         = backing_.demand_staging_ptr(st);
                bidx        = backing_.demand_staging_buf_idx;
                st_slots[i] = static_cast<int16_t>(st);
            } else {
                if (adm.ram_slot == kNotResident) {
                    // Fallback to staging slot if dynamic pool is empty (e.g. pin == cap)
                    if (!backing_.demand_staging_base || backing_.demand_staging_slots == 0u) {
                        cache_->abort_reservation_invalidate_victims(res);
                        latch_proxy_fault_locked(NvmeFaultCode::OverCap);
                        doorbell_->done_seq.store(req_seq, std::memory_order_release);
                        return;
                    }
                    const uint32_t st = staging_cursor_ % backing_.demand_staging_slots;
                    ++staging_cursor_;
                    dst         = backing_.demand_staging_ptr(st);
                    bidx        = backing_.demand_staging_buf_idx;
                    st_slots[i] = static_cast<int16_t>(st);
                } else {
                    const uint32_t vs = static_cast<uint32_t>(adm.ram_slot);
                    dst  = backing_.resident_slot_ptr(layer, vs);
                    bidx = static_cast<uint16_t>(direct_vmm_buf_index(layer, vs));
                }
            }
            dst_ptrs[i] = dst;

            // Check probation ring hit first (avoids NVMe read completely!)
            const int32_t ps = lookahead_enabled_ ? find_probation_locked(layer, adm.expert_id) : -1;
            if (ps >= 0 && dst != nullptr) {
                std::memcpy(dst, backing_.probation_slot_ptr(static_cast<uint32_t>(ps)),
                            static_cast<size_t>(backing_.slot_bytes));
                probation_[static_cast<size_t>(ps)].valid = false;
                ++prob_hits;
            } else {
                ExpertReadOp op{};
                op.file_offset = backing_.expert_file_offset(layer, adm.expert_id);
                op.dst         = dst;
                op.byte_len    = static_cast<uint32_t>(backing_.slot_bytes);
                op.buf_index   = bidx;
                op.slot_tag    = i;
                nvme_ops.push_back(op);
            }
        }

        bool io_ok = true;
        if (!nvme_ops.empty()) {
            io_ok = engine_->read_experts_sync(
                nvme_ops.data(), static_cast<uint32_t>(nvme_ops.size()), IoPriority::DemandMiss);
        }

        if (!io_ok || engine_->is_faulted()) {
            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
                cache_->abort_reservation(res);
                // Re-publish any victims we optimistically cleared since cudaMalloc slots are intact
                for (const auto& adm : res.admissions) {
                    if (adm.victim_eid >= 0 && adm.ram_slot != kNotResident) {
                        slot_table_->publish(
                            layer, static_cast<uint16_t>(adm.victim_eid),
                            backing_.resident_slot_ptr(layer, static_cast<uint32_t>(adm.ram_slot)),
                            adm.ram_slot);
                    }
                }
            } else {
                cache_->abort_reservation_invalidate_victims(res);
            }
            latch_proxy_fault_locked(engine_->last_fault_code());
            doorbell_->done_seq.store(req_seq, std::memory_order_release);
            return;
        }

        // Issue outer-shareable DMA coherence fence before publishing slot_ptrs + done_seq!
        host_to_gpu_dma_fence();

        (void)cache_->commit_reservation(res);

        uint32_t n_promos = 0u;
        for (uint32_t i = 0u; i < nm; ++i) {
            const auto& adm = res.admissions[i];
            slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);

            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
                adm.ram_slot != kNotResident && n_promos < kMaxInlinePromotions) {
                PromotionRecord pr{};
                pr.layer            = layer;
                pr.expert_id        = adm.expert_id;
                pr.staging_slot     = st_slots[i];
                pr.resident_slot_id = adm.ram_slot;
                pr.src_staging_ptr  = dst_ptrs[i];
                pr.dst_resident_ptr = backing_.resident_slot_ptr(layer, static_cast<uint32_t>(adm.ram_slot));
                doorbell_->out_promotions[n_promos++] = pr;
            }
        }

        doorbell_->out_num_promotions = n_promos;
        doorbell_->out_cold_served    = nm;
        doorbell_->out_probation_hits = prob_hits;
        stats_.probation_hits        += prob_hits;
        stats_.promotions_emitted    += n_promos;

        doorbell_->done_seq.store(req_seq, std::memory_order_release);
    }

    bool                initialized_       = false;
    bool                lookahead_enabled_ = false;
    Tp2NvmeProxyConfig  cfg_{};
    Tp2ExpertCacheDir*  cache_             = nullptr;
    Tp2NvmeUringEngine* engine_            = nullptr;
    NvmeArbiter*        arbiter_           = nullptr;
    Tp2ProxyDoorbell*   doorbell_          = nullptr;
    Tp2SlotPtrTable*    slot_table_        = nullptr;
    Tp2PoolBacking      backing_{};

    mutable std::mutex  io_mu_;
    std::thread         worker_;
    std::atomic<bool>   running_{false};
    std::atomic<bool>   stop_flag_{false};
    std::atomic<bool>   ring_faulted_{false};
    std::atomic<bool>   abort_requested_{false};
    std::atomic<uint64_t> last_seq_{0ULL};
    std::atomic<uint64_t> last_pf_seq_{0ULL};

    uint32_t                    staging_cursor_ = 0u;
    std::vector<ProbationEntry> probation_;
    uint64_t                    probation_tick_ = 0ULL;
    bool                        la_inflight_    = false;
    uint32_t                    la_layer_       = 0u;
    uint32_t                    la_count_       = 0u;
    std::array<uint16_t, kLookaheadMaxK> la_eids_{};
    std::array<uint32_t, kLookaheadMaxK> la_slots_{};
    Tp2NvmeProxyStats           stats_{};
};

// ============================================================================
// Double-Buffered Prefill Cold-Sweep Bank Controller (2x64 or 2x48 Slots)
// ============================================================================

enum class PrefillSweepMode : uint8_t {
    AllHot         = 0u, // Zero cold experts touched
    SparseDemand   = 1u, // < 25% of layer cold experts touched -> read ONLY touched cold experts!
    ContiguousBulk = 2u, // >= 25% cold touched -> stream full cold tail in double-buffered banks
};

struct PrefillBankConfig {
    uint32_t slots_per_bank       = kDefaultPrefillSlots; // 64 (or 48) slots/bank
    float    sparse_tile_thresh   = 0.25f;                // < 25% cold touched -> sparse demand fallback
    uint64_t slot_bytes           = kExpertSlotBytes;
    uint64_t file_data_offset     = kTmaAlignBytes;
    std::array<uint8_t*, kPrefillScratchBanks> bank_bases{};
    std::array<uint16_t, kPrefillScratchBanks> bank_buf_indices{};
};

struct PrefillSweepPlan {
    uint32_t              layer            = 0u;
    PrefillSweepMode      mode             = PrefillSweepMode::AllHot;
    float                 cold_touch_ratio = 0.0f;
    std::vector<uint16_t> hot_eids;
    std::vector<int32_t>  hot_slots;
    std::vector<uint16_t> cold_to_fetch;   // Exact list of cold experts to stream across banks
    uint32_t              num_chunks       = 0u;
};

struct PrefillBankHandle {
    uint32_t              bank      = 0u;
    uint32_t              layer     = 0u;
    bool                  in_flight = false;
    std::vector<uint16_t> eids;
};

class PrefillColdBankController {
public:
    PrefillColdBankController() = default;

    bool init(
        const PrefillBankConfig& cfg,
        const Tp2ExpertCacheDir* cache,
        Tp2NvmeUringEngine* engine,
        NvmeArbiter* arbiter = nullptr
    ) {
        if (!cache || !cache->is_initialized() || !engine) return false;
        if (cfg.slots_per_bank == 0u || cfg.slots_per_bank > kSlabSplitSlots) return false;
        if (static_cast<uint64_t>(cfg.slots_per_bank) * cfg.slot_bytes > kMaxRegisteredBufBytes) {
            return false;
        }
        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            if (!cfg.bank_bases[b]) return false;
        }
        cfg_         = cfg;
        cache_       = cache;
        engine_      = engine;
        arbiter_     = arbiter;
        initialized_ = true;
        clear_bank_ptrs(0u);
        clear_bank_ptrs(1u);
        return true;
    }

    // Plans prefill cold streaming WITHOUT mutating the decode cache directory!
    // Automatically chooses SparseDemand (< 25% cold touched) vs ContiguousBulk (>= 25%).
    bool plan_layer_sweep(
        uint32_t layer,
        const uint16_t* active_eids,
        size_t active_count,
        PrefillSweepPlan& out_plan,
        PrefillRoutingHistogram* hist = nullptr
    ) const {
        out_plan = PrefillSweepPlan{};
        out_plan.layer = layer;
        if (!initialized_ || layer >= kNumLayers) return false;

        if (hist && active_eids && active_count > 0u) {
            hist->record_batch(layer, active_eids, active_count);
        }

        std::vector<uint16_t> touched_cold;
        if (!cache_->classify_prefill_batch(layer, active_eids, active_count,
                                            out_plan.hot_eids, out_plan.hot_slots, touched_cold)) {
            return false;
        }

        if (touched_cold.empty()) {
            out_plan.mode             = PrefillSweepMode::AllHot;
            out_plan.cold_touch_ratio = 0.0f;
            out_plan.num_chunks       = 0u;
            return true;
        }

        const uint32_t layer_cap = cache_->layer_cap(layer);
        const uint32_t total_cold = (kNumExperts > layer_cap) ? (kNumExperts - layer_cap) : 0u;
        const float ratio = (total_cold > 0u)
                                ? (static_cast<float>(touched_cold.size()) / static_cast<float>(total_cold))
                                : 1.0f;
        out_plan.cold_touch_ratio = ratio;

        if (ratio < cfg_.sparse_tile_thresh) {
            // Short-prompt TTFT protection: stream ONLY the sparse touched cold experts!
            out_plan.mode          = PrefillSweepMode::SparseDemand;
            out_plan.cold_to_fetch = std::move(touched_cold);
        } else {
            // Dense prefill chunk: sweep ALL non-resident experts of layer L in sorted disk order!
            out_plan.mode = PrefillSweepMode::ContiguousBulk;
            out_plan.cold_to_fetch.reserve(total_cold);
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                if (!cache_->is_expert_resident(layer, e)) {
                    out_plan.cold_to_fetch.push_back(e);
                }
            }
        }

        out_plan.num_chunks = static_cast<uint32_t>(
            (out_plan.cold_to_fetch.size() + cfg_.slots_per_bank - 1u) / cfg_.slots_per_bank);
        return true;
    }

    // Submit chunk `chunk_idx` of `plan` asynchronously into scratch `bank` (0 or 1).
    bool start_chunk_async(
        const PrefillSweepPlan& plan,
        uint32_t chunk_idx,
        uint32_t bank,
        PrefillBankHandle& h
    ) {
        h = PrefillBankHandle{};
        h.bank  = bank;
        h.layer = plan.layer;
        if (!initialized_ || bank >= kPrefillScratchBanks || plan.layer >= kNumLayers) return false;
        if (engine_->is_faulted()) return false;

        const size_t start = static_cast<size_t>(chunk_idx) * cfg_.slots_per_bank;
        if (start >= plan.cold_to_fetch.size()) return true;
        const size_t end   = std::min<size_t>(plan.cold_to_fetch.size(), start + cfg_.slots_per_bank);
        const uint32_t n   = static_cast<uint32_t>(end - start);

        clear_bank_ptrs(bank);
        h.eids.assign(plan.cold_to_fetch.begin() + static_cast<std::ptrdiff_t>(start),
                      plan.cold_to_fetch.begin() + static_cast<std::ptrdiff_t>(end));

        std::vector<ExpertReadOp> ops(n);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint16_t eid = h.eids[i];
            ops[i].file_offset = cfg_.file_data_offset +
                                 (static_cast<uint64_t>(plan.layer) * kNumExperts + eid) * cfg_.slot_bytes;
            ops[i].dst         = cfg_.bank_bases[bank] + static_cast<uint64_t>(i) * cfg_.slot_bytes;
            ops[i].byte_len    = static_cast<uint32_t>(cfg_.slot_bytes);
            ops[i].buf_index   = cfg_.bank_buf_indices[bank];
            ops[i].slot_tag    = i;
        }

        if (arbiter_) arbiter_->enter_prefill();
        if (!engine_->submit_experts_async(ops.data(), n, IoPriority::PrefillSweep)) {
            if (arbiter_) arbiter_->exit_prefill();
            return false;
        }
        h.in_flight = true;
        return true;
    }

    // Wait for bank async DMA completion, verify integrity, emit dmb osh, publish bank pointers.
    bool finish_chunk_async(PrefillBankHandle& h) {
        if (!h.in_flight) return true;
        h.in_flight = false;

        bool completed = false;
        const bool ok = engine_->poll_or_wait_async(/*blocking=*/true, &completed);
        if (arbiter_) arbiter_->exit_prefill();
        if (!ok || !completed || engine_->is_faulted()) return false;

        host_to_gpu_dma_fence();
        for (uint32_t i = 0u; i < h.eids.size(); ++i) {
            const uint16_t eid = h.eids[i];
            const uint8_t* ptr = cfg_.bank_bases[h.bank] + static_cast<uint64_t>(i) * cfg_.slot_bytes;
            bank_ptrs_[h.bank][eid].store(ptr, std::memory_order_release);
        }
        return true;
    }

    const uint8_t* bank_expert_ptr(uint32_t bank, uint16_t eid) const noexcept {
        if (bank >= kPrefillScratchBanks || eid >= kNumExperts) return nullptr;
        return bank_ptrs_[bank][eid].load(std::memory_order_acquire);
    }

    uint32_t slots_per_bank() const noexcept { return cfg_.slots_per_bank; }

private:
    void clear_bank_ptrs(uint32_t bank) noexcept {
        if (bank >= kPrefillScratchBanks) return;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            bank_ptrs_[bank][e].store(nullptr, std::memory_order_relaxed);
        }
    }

    bool                      initialized_ = false;
    PrefillBankConfig         cfg_{};
    const Tp2ExpertCacheDir*  cache_       = nullptr;
    Tp2NvmeUringEngine*       engine_      = nullptr;
    NvmeArbiter*              arbiter_     = nullptr;
    std::array<std::array<std::atomic<const uint8_t*>, kNumExperts>, kPrefillScratchBanks> bank_ptrs_{};
};

} // namespace ds41::tp2
