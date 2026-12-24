#pragma once

// ============================================================================
// ds41_tp2_nvme_proxy.hpp — Lock-Free In-Graph HOST_NUMA 4-Slot Ring Doorbell
//                           Proxy, Double-Buffered Prefill Bank Controller &
//                           Opt-In Isolated 16-Slot Probation Lookahead
//
// Zero CUDA Graph breaks:
//   - GPU posts `(layer, hot_bm[6], cold_bm[6], ...)` into canonical 4-slot
//     ring `Tp2DoorbellAbi::slots[seq & 3]` (`ds41_tp2_doorbell_abi.hpp`) with
//     producer backpressure (`done_seq >= seq - 4`) and `st.release.sys`.
//   - Pinned CPU I/O thread processes sequences strictly sequentially
//     (`last_seq + 1`), services demand misses FIRST via `Tp2NvmeUringEngine`
//     (`O_DIRECT` `READ_FIXED`), publishes clean split `hot_slot_ptrs` vs
//     transient `cold_staging_ptrs`, emits `Tp2PromotionRecord`s for in-graph
//     GPU D2D promotion (NEVER CPU `std::memcpy` onto `cudaMalloc`!), issues
//     ARM64 `dmb osh` right BEFORE `done_seq` release store, and gates staging
//     slot reuse on GPU `promo_done_seq`!
//   - Supports BOTH GB10 Hybrid Pool modes:
//       * Mode A (HybridCudaMallocHostNuma, recommended): cold misses DMA into
//         HOST_NUMA staging ring -> immediate GPU Phase B compute -> in-graph
//         GPU D2D promotion (`rt_tp2_promote_staging_to_resident_kernel`) into
//         `cudaMalloc` victim slot + `promo_done_seq` release!
//       * Mode B (DirectHostNumaVmm, A/B mode): direct zero-copy `READ_FIXED`
//         into 4 < 1 GiB HOST_NUMA VMM sub-slabs/layer (`buf_index = 4*L + s/112`).
//   - Explicit `disk_slot_of` / `expert_byte_offset_of` permutation lookup for
//     both demand reads and strictly ascending sequential prefill sweeps.
// ============================================================================

#include "ds41_tp2_cross_layer_lookahead.hpp"
#include "ds41_tp2_doorbell_abi.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// GB10 Device-Side System-Scope Coherency Primitives (CUDA Device Only)
// ============================================================================

#if defined(__CUDA_ARCH__)
__device__ __forceinline__ uint64_t gpu_ld_acquire_sys_u64(const uint64_t* p) {
    return abi_dev_ld_acquire_sys_u64(p);
}

__device__ __forceinline__ uint32_t gpu_ld_acquire_sys_u32(const uint32_t* p) {
    return abi_dev_ld_acquire_sys_u32(p);
}

__device__ __forceinline__ void gpu_st_release_sys_u64(uint64_t* p, uint64_t v) {
    abi_dev_st_release_sys_u64(p, v);
}

__device__ __forceinline__ const uint8_t* gpu_ld_acquire_sys_ptr(const uint8_t* const* p) {
    return abi_dev_ld_acquire_sys_ptr(p);
}

__device__ __forceinline__ const uint8_t* gpu_ld_relaxed_sys_ptr(const uint8_t* const* p) {
    return abi_dev_ld_acquire_sys_ptr(p);
}

__device__ __forceinline__ void gpu_fence_acq_rel_sys() {
    abi_dev_fence_acq_rel_sys();
}
#endif

// ============================================================================
// Canonical 4-Slot Ring HOST_NUMA Proxy Doorbell Aliases & Pool Constants
// ============================================================================

inline constexpr uint32_t kDoorbellCacheLine     = kTp2DoorbellCacheLine;     // 128 B
inline constexpr uint32_t kMaxInlinePromotions   = kTp2DoorbellMaxPromotions; // 100 (fits 4 KiB page)
inline constexpr uint32_t kLookaheadMaxK         = kTp2DoorbellLookaheadMaxK; // 4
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
static_assert(kDefaultDemandStaging <= kMaxInlinePromotions,
              "Default demand staging ring must fit inline promotions array");

enum DoorbellFlags : uint32_t {
    DOORBELL_FLAG_NONE             = kTp2DoorbellFlagNone,
    DOORBELL_FLAG_NO_ADMIT         = kTp2DoorbellFlagNoAdmit,
    DOORBELL_FLAG_SCRATCH_SUBPASS  = kTp2DoorbellFlagScratchSubpass,
    DOORBELL_FLAG_LRU_ONLY         = kTp2DoorbellFlagLruOnly,
    DOORBELL_FLAG_ROLE_MAJOR_SPLIT = kTp2DoorbellFlagRoleMajorSplit,
};

using PromotionRecord  = Tp2PromotionRecord;
using Tp2ProxyDoorbell = Tp2DoorbellAbi;

// ============================================================================
// Hybrid / Direct-VMM Expert Pool Memory Handle Abstraction
// ============================================================================

struct Tp2PoolBacking {
    using ModeAPromoteFn = bool(*)(uint8_t* dst_resident, const uint8_t* src_staging,
                                   size_t bytes, void* user_ctx);

    PoolBackingMode mode               = PoolBackingMode::HybridCudaMallocHostNuma;
    uint64_t        slot_bytes         = kExpertSlotBytes;
    uint64_t        file_data_offset   = kTmaAlignBytes;

    // Optional explicit DS41EXPB disk permutation / exact byte-offset tables
    // (`[kNumLayers * kNumExperts]` flat row-major: `layer * kNumExperts + eid`).
    //   - `expert_byte_offset_of` takes highest precedence when non-null.
    //   - Otherwise `disk_slot_of` maps logical `eid` -> physical `disk_slot` in [0..383].
    //   - When both are null, falls back to identity (`disk_slot == eid`).
    const uint32_t* disk_slot_of          = nullptr;
    const uint64_t* expert_byte_offset_of = nullptr;

    // Mode A (Hybrid):
    //   - resident_layer_bases[L]: cudaMalloc (or host sim) contiguous layer slab [layer_cap * slot_bytes]
    //   - demand_staging_base: HOST_NUMA VMM staging ring [demand_staging_slots * slot_bytes]
    std::array<uint8_t*, kNumLayers> resident_layer_bases{};
    uint8_t*                         demand_staging_base    = nullptr;
    uint32_t                         demand_staging_slots   = 0u;
    uint16_t                         demand_staging_buf_idx = 0u;

    // Optional Mode A promotion copy hook for synchronous host callers.
    // On real GB10 CUDA builds (`resident_is_device_mem == true`), CPU `std::memcpy`
    // onto `resident_layer_bases` is strictly FORBIDDEN (causes SIGSEGV on cudaMalloc);
    // promotions execute on GPU via `rt_tp2_promote_staging_to_resident_kernel` (or via
    // an explicit `mode_a_promote_fn` using `cudaMemcpyAsync`).
    ModeAPromoteFn mode_a_promote_fn  = nullptr;
    void*          mode_a_promote_ctx = nullptr;
#if defined(__CUDACC__) || defined(DS41_ENABLE_CUDA_VMM)
    bool           resident_is_device_mem = true;
#else
    bool           resident_is_device_mem = false;
#endif

    // Mode B (Direct-to-VMM):
    //   - direct_vmm_slabs[L][k]: HOST_NUMA VMM sub-slabs of < 1 GiB, split by slab_layout()
    //     (4 x 112 slots at 9 MiB, 7 x 56 slots at 18 MiB) and registered at resident_buf_index(L, slot)
    std::array<std::array<uint8_t*, kMaxSlabsPerLayer>, kNumLayers> direct_vmm_slabs{};

    // Optional Mode A overflow demand staging slabs (reuses idle prefill cold banks during decode!)
    // Misses [demand_staging_slots .. demand_staging_slots + overflow_staging_total_slots - 1]
    // execute compute-only (NO_ADMIT / zero promotion records emitted).
    static constexpr uint32_t kMaxOverflowStagingBanks = kPrefillScratchBanks;
    std::array<uint8_t*, kMaxOverflowStagingBanks> overflow_staging_bases{};
    std::array<uint32_t, kMaxOverflowStagingBanks> overflow_staging_slots_per_bank{};
    std::array<uint16_t, kMaxOverflowStagingBanks> overflow_staging_buf_idxs{
        RegisteredBufLayout::kUnusedBufIdx, RegisteredBufLayout::kUnusedBufIdx};
    uint32_t overflow_staging_total_slots = 0u;

    // Optional 16-slot HOST_NUMA probation ring (nullptr / 0 when lookahead OFF -> 0 B RAM!)
    uint8_t* probation_base     = nullptr;
    uint32_t probation_slots    = 0u;
    uint16_t probation_buf_idx  = RegisteredBufLayout::kUnusedBufIdx;

    ExpertSlabLayout slab_layout() const noexcept { return expert_slab_layout(slot_bytes); }

    // Mode B: registered-buffer index of the sub-slab that holds this resident slot.
    uint16_t resident_buf_index(uint32_t layer, uint32_t slot) const noexcept {
        return static_cast<uint16_t>(direct_vmm_buf_index(layer, slot, slot_bytes));
    }

    uint8_t* resident_slot_ptr(uint32_t layer, uint32_t slot) const noexcept {
        if (layer >= kNumLayers || slot >= kNumExperts) return nullptr;
        if (mode == PoolBackingMode::HybridCudaMallocHostNuma) {
            uint8_t* base = resident_layer_bases[layer];
            return base ? (base + static_cast<uint64_t>(slot) * slot_bytes) : nullptr;
        }
        const uint32_t sub = slot_sub_slab(slot, slot_bytes);
        if (sub >= kMaxSlabsPerLayer) return nullptr;
        uint8_t* base = direct_vmm_slabs[layer][sub];
        return base ? (base + slot_offset_in_slab(slot, slot_bytes)) : nullptr;
    }

    uint8_t* demand_staging_ptr(uint32_t st_slot) const noexcept {
        if (!demand_staging_base || st_slot >= demand_staging_slots) return nullptr;
        return demand_staging_base + static_cast<uint64_t>(st_slot) * slot_bytes;
    }

    uint8_t* overflow_staging_ptr(uint32_t ov_slot, uint16_t* out_buf_idx = nullptr) const noexcept {
        uint32_t rem = ov_slot;
        for (uint32_t b = 0u; b < kMaxOverflowStagingBanks; ++b) {
            const uint32_t n = overflow_staging_slots_per_bank[b];
            if (overflow_staging_bases[b] == nullptr || n == 0u ||
                overflow_staging_buf_idxs[b] == RegisteredBufLayout::kUnusedBufIdx) {
                continue;
            }
            if (rem < n) {
                if (out_buf_idx) *out_buf_idx = overflow_staging_buf_idxs[b];
                return overflow_staging_bases[b] + static_cast<uint64_t>(rem) * slot_bytes;
            }
            rem -= n;
        }
        if (out_buf_idx) *out_buf_idx = RegisteredBufLayout::kUnusedBufIdx;
        return nullptr;
    }

    uint8_t* probation_slot_ptr(uint32_t p_slot) const noexcept {
        if (!probation_base || p_slot >= probation_slots) return nullptr;
        return probation_base + static_cast<uint64_t>(p_slot) * slot_bytes;
    }

    uint64_t expert_file_offset(
        uint32_t layer,
        uint16_t eid,
        const uint32_t* disk_slot_override = nullptr,
        const uint64_t* byte_offset_override = nullptr
    ) const noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return file_data_offset;
        const size_t flat = static_cast<size_t>(layer) * static_cast<size_t>(kNumExperts) +
                            static_cast<size_t>(eid);
        const uint64_t* boff = byte_offset_override ? byte_offset_override : expert_byte_offset_of;
        if (boff != nullptr) {
            return boff[flat];
        }
        const uint32_t* dslot = disk_slot_override ? disk_slot_override : disk_slot_of;
        const uint32_t phys_slot = (dslot != nullptr && dslot[flat] < kNumExperts)
            ? dslot[flat]
            : static_cast<uint32_t>(eid);
        return file_data_offset +
               (static_cast<uint64_t>(layer) * static_cast<uint64_t>(kNumExperts) +
                static_cast<uint64_t>(phys_slot)) * slot_bytes;
    }
};

// ============================================================================
// Lock-Free In-Graph NVMe Proxy Thread (Demand-First + Optional Probation)
// ============================================================================

// Resolve default NVMe proxy CPU pinning:
//   - Unset or "auto": highest online CPU core (`sysconf(_SC_NPROCESSORS_ONLN) - 1`,
//     typically CPU 19 Cortex-X925 on GB10).
//   - `DS41_TP2_NVME_PIN_CPU=-1` (or "off"/"none"): disables CPU pinning (-1).
//   - `DS41_TP2_NVME_PIN_CPU=<N>`: pins to CPU N (clamped to online range).
inline int resolve_default_nvme_pin_cpu() noexcept {
    const long nprocs   = ::sysconf(_SC_NPROCESSORS_ONLN);
    const int  auto_cpu = (nprocs > 0L) ? static_cast<int>(nprocs - 1L) : -1;
    const char* env     = std::getenv("DS41_TP2_NVME_PIN_CPU");
    if (!env || env[0] == '\0') {
        return auto_cpu;
    }
    if (std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return auto_cpu;
    }
    if (std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "none") == 0 || std::strcmp(env, "NONE") == 0) {
        return -1;
    }
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(env, &end, 10);
    if (errno != 0 || end == env || (end && *end != '\0')) {
        return auto_cpu;
    }
    if (v < 0L) return -1;
    if (nprocs > 0L && v >= nprocs) return static_cast<int>(nprocs - 1L);
    return static_cast<int>(v);
}

inline bool nvme_profile_env_enabled() noexcept {
    const char* env = std::getenv("DS41_TP2_PROFILE_NVME");
    if (!env || env[0] == '\0') return false;
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
           std::strcmp(env, "TRUE") == 0 || std::strcmp(env, "yes") == 0;
}

struct Tp2NvmeProxyConfig {
    uint32_t rank                        = 0u;
    int      pin_cpu                     = resolve_default_nvme_pin_cpu(); // Auto-selects highest online core (CPU 19 Cortex-X925 on GB10); -1 disables
    int      sched_fifo_prio             = 45;
    uint32_t lookahead_max               = 0u;      // DEFAULT OFF (0 = zero probation I/O, zero queue inversion)
    bool     enable_role_major_pipeline  = true;    // Stage B W2: two-phase W13 (6 MiB) -> W2 (3 MiB) early wakeup
    bool     enable_cross_layer_lookahead = false;  // Opt-in DS41_TP2_LOOKAHEAD=1 (default OFF)
    uint64_t spin_budget_ns              = 2000000ULL; // 2 ms hot spin before short sleep
    uint32_t idle_sleep_us               = 50u;
    uint32_t promo_wait_ms               = 10000u;  // Bounded wait for GPU promo_done_seq before staging reuse
};

struct Tp2NvmeProxyStats {
    uint64_t requests_handled       = 0ULL;
    uint64_t lru_only_requests      = 0ULL;
    uint64_t role_major_pipelined   = 0ULL;
    uint64_t w13_early_wakeups      = 0ULL;
    uint64_t total_lookups          = 0ULL;
    uint64_t total_cold_misses      = 0ULL;
    uint64_t total_cold_experts_read = 0ULL;
    uint64_t total_cold_bytes_read  = 0ULL;
    uint64_t total_nvme_wait_ns     = 0ULL;
    uint64_t total_w13_wait_ns      = 0ULL;
    uint64_t nvme_read_calls        = 0ULL;
    uint64_t lookahead_issued       = 0ULL;
    uint64_t probation_hits         = 0ULL;
    uint64_t promotions_emitted     = 0ULL;
    uint64_t fault_events           = 0ULL;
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
        Tp2DoorbellAbi* doorbell,
        Tp2SlotPtrTable* slot_table,
        const Tp2PoolBacking& backing,
        Tp2SplitSlotTable* split_table = nullptr,
        uint32_t* ring_fault_ptr = nullptr,
        Tp2CrossLayerPredictor* cross_layer_predictor = nullptr
    ) {
        stop();
        if (!cache || !cache->is_initialized() || !engine || !doorbell ||
            (!slot_table && !split_table)) {
            return false;
        }
        if (backing.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
            (!backing.demand_staging_base || backing.demand_staging_slots == 0u)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(io_mu_);
        cfg_            = cfg;
        cache_          = cache;
        engine_         = engine;
        arbiter_        = arbiter;
        doorbell_       = doorbell;
        slot_table_     = slot_table;
        split_table_    = split_table;
        ring_fault_ptr_ = ring_fault_ptr;
        predictor_      = cross_layer_predictor;
        backing_        = backing;

        const bool want_cross_la = cfg_.enable_cross_layer_lookahead && (predictor_ != nullptr);
        const uint32_t eff_la_max = (cfg_.lookahead_max > 0u)
                                        ? cfg_.lookahead_max
                                        : (want_cross_la ? kCrossLayerMaxPredict : 0u);
        lookahead_enabled_ = (eff_la_max > 0u &&
                              backing_.probation_base != nullptr &&
                              backing_.probation_slots > 0u &&
                              backing_.probation_buf_idx != RegisteredBufLayout::kUnusedBufIdx);
        if (lookahead_enabled_) {
            cfg_.lookahead_max = std::min<uint32_t>(eff_la_max, kLookaheadMaxK);
        } else {
            cfg_.lookahead_max = 0u;
        }

        probation_.assign(lookahead_enabled_ ? backing_.probation_slots : 0u, ProbationEntry{});
        probation_tick_  = 0ULL;
        la_inflight_     = false;
        la_layer_        = 0u;
        la_count_        = 0u;
        staging_cursor_  = 0u;
        staging_slot_seq_.assign(backing_.demand_staging_slots, 0ULL);
        last_promo_seq_  = 0ULL;
        ring_faulted_.store(false, std::memory_order_release);
        abort_requested_.store(false, std::memory_order_release);
        stats_ = Tp2NvmeProxyStats{};
        prof_cold_experts_read_.store(0ULL, std::memory_order_relaxed);
        prof_cold_bytes_read_.store(0ULL, std::memory_order_relaxed);
        prof_nvme_wait_ns_.store(0ULL, std::memory_order_relaxed);
        prof_w13_wait_ns_.store(0ULL, std::memory_order_relaxed);
        prof_nvme_read_calls_.store(0ULL, std::memory_order_relaxed);
        profile_nvme_ = nvme_profile_env_enabled();

        // Publish initial boot-resident slot_ptrs into hot_slot_ptrs (and legacy slot_table_).
        if (slot_table_)  slot_table_->clear();
        if (split_table_) split_table_->clear();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t cap = cache_->layer_cap(l);
            for (uint32_t s = 0u; s < cap; ++s) {
                const uint16_t eid = cache_->layer(l).eid_of_slot(s);
                if (eid != kInvalidExpert) {
                    const uint8_t* ptr = backing_.resident_slot_ptr(l, s);
                    if (slot_table_)  slot_table_->publish(l, eid, ptr, static_cast<int32_t>(s));
                    if (split_table_) split_table_->publish_hot(l, eid, ptr, static_cast<int32_t>(s));
                }
            }
        }
        abi_host_to_gpu_dma_fence();
        initialized_ = true;
        return true;
    }

    bool start() {
        if (!initialized_ || is_faulted()) return false;
        if (running_.load(std::memory_order_acquire)) return true;
        stop_flag_.store(false, std::memory_order_release);
        last_seq_.store(doorbell_->load_done_seq_acquire(), std::memory_order_release);
        last_pf_seq_.store(abi_host_load_acquire_u64(&doorbell_->prefetch_seq), std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { proxy_loop(); });
        return true;
    }

    void stop() noexcept {
        const bool was_running = running_.load(std::memory_order_acquire);
        if (was_running) {
            stop_flag_.store(true, std::memory_order_release);
            if (worker_.joinable()) worker_.join();
            running_.store(false, std::memory_order_release);
        }
        std::lock_guard<std::mutex> lk(io_mu_);
        if (la_inflight_ && engine_) {
            drain_lookahead_locked(/*blocking=*/true);
        }
        if (was_running && profile_nvme_ &&
            (stats_.requests_handled > 0ULL ||
             prof_nvme_read_calls_.load(std::memory_order_relaxed) > 0ULL)) {
            print_profile_summary_locked(stderr);
        }
    }

    void wait_idle() const noexcept {
        if (!doorbell_ || !running_.load(std::memory_order_acquire)) return;
        const uint64_t req = doorbell_->load_req_seq_acquire();
        while (doorbell_->load_done_seq_acquire() < req) {
            if (!running_.load(std::memory_order_acquire)) break;
            cpu_relax();
        }
    }

    // Immediate sticky fail-stop abort (wakes any waiting GPU/producer cleanly with fault != 0).
    void abort_on_fault(NvmeFaultCode code = NvmeFaultCode::Aborted) noexcept {
        abort_requested_.store(true, std::memory_order_release);
        ring_faulted_.store(true, std::memory_order_release);
        if (engine_) engine_->force_fault(code);
        if (ring_fault_ptr_) {
            __atomic_fetch_or(ring_fault_ptr_, kTp2RingStatusTransportFailed, __ATOMIC_RELEASE);
        }
        if (doorbell_) {
            doorbell_->store_fault_code_release(static_cast<uint32_t>(code));
            doorbell_->store_fault_release(map_doorbell_fault(code));
            abi_host_to_gpu_dma_fence();
        }
    }

    // Consolidated sticky fault check (reads ring_faulted_, engine_->is_faulted(), AND doorbell_->fault!).
    bool is_faulted() const noexcept {
        if (ring_faulted_.load(std::memory_order_acquire)) return true;
        if (engine_ && engine_->is_faulted()) return true;
        if (doorbell_ && doorbell_->load_fault_acquire() != kTp2FaultNone) return true;
        return false;
    }

    NvmeFaultCode fault_code() const noexcept {
        if (doorbell_) {
            const uint32_t c = doorbell_->load_fault_code_acquire();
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
    int  effective_pin_cpu() const noexcept { return cfg_.pin_cpu; }

    Tp2NvmeProxyStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(io_mu_);
        Tp2NvmeProxyStats out = stats_;
        out.total_cold_experts_read = prof_cold_experts_read_.load(std::memory_order_relaxed);
        out.total_cold_bytes_read   = prof_cold_bytes_read_.load(std::memory_order_relaxed);
        out.total_nvme_wait_ns      = prof_nvme_wait_ns_.load(std::memory_order_relaxed);
        out.total_w13_wait_ns       = prof_w13_wait_ns_.load(std::memory_order_relaxed);
        out.nvme_read_calls         = prof_nvme_read_calls_.load(std::memory_order_relaxed);
        return out;
    }

    // Lock-free atomic timing/volume counters (safe to poll from telemetry threads)
    uint64_t total_cold_experts_read() const noexcept {
        return prof_cold_experts_read_.load(std::memory_order_relaxed);
    }
    uint64_t total_cold_bytes_read() const noexcept {
        return prof_cold_bytes_read_.load(std::memory_order_relaxed);
    }
    uint64_t total_nvme_wait_ns() const noexcept {
        return prof_nvme_wait_ns_.load(std::memory_order_relaxed);
    }
    uint64_t total_w13_wait_ns() const noexcept {
        return prof_w13_wait_ns_.load(std::memory_order_relaxed);
    }

    void print_profile_summary(FILE* out = stderr) const noexcept {
        if (!out) return;
        std::lock_guard<std::mutex> lk(io_mu_);
        print_profile_summary_locked(out);
    }

    std::mutex& io_mutex() noexcept { return io_mu_; }

    // Explicitly clears transient `cold_staging_ptrs` for `layer` and releases
    // `promo_done_seq = seq` back to the proxy thread (host equivalent of the
    // epilogue in `rt_tp2_promote_staging_to_resident_kernel`).
    void release_layer_staging(uint32_t layer, uint64_t seq) noexcept {
        if (split_table_ && layer < kNumLayers) {
            split_table_->clear_layer_cold_staging(layer);
        }
        if (doorbell_) {
            abi_host_to_gpu_dma_fence();
            const uint64_t cur = doorbell_->load_promo_done_seq_acquire();
            if (seq > cur) {
                doorbell_->store_promo_done_seq_release(seq);
            }
        }
    }

    // Non-blocking / backpressure-enforced 4-slot ring enqueue (mirrors GPU Step 0
    // `rt_tp2_split_hot_cold_csr_kernel` producer backpressure `done_seq >= seq - 4`).
    bool submit_layer_ring_slot(
        uint32_t layer_idx,
        const uint16_t* active_eids,
        size_t active_count,
        uint32_t gen_seq,
        uint32_t flags,
        uint64_t* out_seq = nullptr,
        uint32_t* out_num_cold = nullptr,
        uint32_t timeout_ms = 10000u
    ) {
        if (!initialized_ || !doorbell_ || layer_idx >= kNumLayers) return false;
        if (is_faulted()) return false;

        const uint64_t prev_seq = doorbell_->load_req_seq_acquire();
        const uint64_t seq      = prev_seq + 1ULL;
        const uint64_t t0       = steady_now_ns();
        const uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;

        // Enforce 4-slot ring producer backpressure (`done_seq >= seq - 4`) before writing slots[seq & 3]!
        if (seq > static_cast<uint64_t>(kTp2DoorbellRingSlots)) {
            const uint64_t min_done = seq - static_cast<uint64_t>(kTp2DoorbellRingSlots);
            while (doorbell_->load_done_seq_acquire() < min_done) {
                if (is_faulted() || !running_.load(std::memory_order_acquire)) return false;
                if (steady_now_ns() - t0 > timeout_ns) {
                    abort_on_fault(NvmeFaultCode::Timeout);
                    return false;
                }
                cpu_relax();
            }
        }

        // Partition active experts using atomic acquire reads of hot_slot_ptrs (mirrors GPU kernel!).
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
                const uint8_t* hptr = split_table_
                    ? split_table_->load_hot_ptr_acquire(layer_idx, e)
                    : slot_table_->load_ptr_acquire(layer_idx, e);
                if (hptr != nullptr) {
                    hot_bm[e >> 6u] |= bit;
                    ++nh;
                } else {
                    cold_bm[e >> 6u] |= bit;
                    ++nc;
                }
            }
        }

        Tp2DoorbellSlot& slot = doorbell_->slot_for_seq(seq);
        slot.step_id         = static_cast<uint64_t>(gen_seq);
        slot.layer           = layer_idx;
        slot.flags           = (nc == 0u) ? (flags | DOORBELL_FLAG_LRU_ONLY) : flags;
        slot.phase_kind      = kTp2PhaseDecodeSplit;
        slot.bank_half       = 0u;
        slot.num_hot         = static_cast<uint16_t>(nh);
        slot.num_cold        = static_cast<uint16_t>(nc);
        slot.num_nvme_misses = static_cast<uint16_t>(nc);
        slot.reserved0       = 0u;
        slot.gen_seq         = gen_seq;
        std::memcpy(slot.hot_bm,  hot_bm,  sizeof(hot_bm));
        std::memcpy(slot.cold_bm, cold_bm, sizeof(cold_bm));

        abi_host_to_gpu_dma_fence();
        doorbell_->store_req_seq_release(seq);

        if (out_seq)      *out_seq      = seq;
        if (out_num_cold) *out_num_cold = nc;
        return true;
    }

    // Host/simulation helper for Stage B W2 two-phase Role-Major pipelining:
    // Waits on `w13_done_seq` FIRST, invokes `on_w13_observed(seq)` while `W2` streams in parallel,
    // then waits on `done_seq` (`w2_done_seq`), verifies zero fault, and optionally executes promotions.
    bool submit_and_wait_layer_pipelined(
        uint32_t layer_idx,
        const uint16_t* active_eids,
        size_t active_count,
        uint32_t gen_seq,
        uint32_t flags,
        const std::function<void(uint64_t seq)>& on_w13_observed,
        bool execute_mode_a_promotions = true,
        uint32_t timeout_ms = 10000u
    ) {
        const uint64_t t0         = steady_now_ns();
        const uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;

        uint64_t seq = 0ULL;
        uint32_t nc  = 0u;
        if (!submit_layer_ring_slot(layer_idx, active_eids, active_count, gen_seq,
                                    flags | DOORBELL_FLAG_ROLE_MAJOR_SPLIT,
                                    &seq, &nc, timeout_ms)) {
            return false;
        }

        // Phase 0 wait: wake the microsecond Role-0 W13 (6 MiB at W=2, 12 MiB at W=1) completes!
        while (doorbell_->load_w13_done_seq_acquire() < seq) {
            if (!running_.load(std::memory_order_acquire)) return false;
            if (steady_now_ns() - t0 > timeout_ns) {
                abort_on_fault(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }
        if (doorbell_->load_fault_acquire() != kTp2FaultNone) {
            // Wait for proxy to finish fault cleanup and publish done_seq >= seq.
            while (doorbell_->load_done_seq_acquire() < seq && running_.load(std::memory_order_acquire)) {
                if (steady_now_ns() - t0 > timeout_ns) break;
                cpu_relax();
            }
            return false;
        }
        if (on_w13_observed) {
            on_w13_observed(seq);
        }

        // Phase 1 wait: wait for Role-1 W2 (3 MiB at W=2, 6 MiB at W=1) completion (`done_seq >= seq`).
        while (doorbell_->load_done_seq_acquire() < seq) {
            if (!running_.load(std::memory_order_acquire)) return false;
            if (steady_now_ns() - t0 > timeout_ns) {
                abort_on_fault(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }
        if (doorbell_->load_fault_acquire() != kTp2FaultNone) {
            return false;
        }

        if (!execute_mode_a_promotions) {
            return true;
        }
        if (!execute_host_promotions_if_needed(seq)) {
            return false;
        }
        if (slot_table_ && nc > 0u && active_eids) {
            for (size_t i = 0u; i < active_count; ++i) {
                const uint16_t e = active_eids[i];
                if (e < kNumExperts && slot_table_->load_slot_id_acquire(layer_idx, e) == kNotResident) {
                    slot_table_->clear_entry(layer_idx, e);
                }
            }
        }
        release_layer_staging(layer_idx, seq);
        return true;
    }

    // Host/simulation helper: submits a demand layer doorbell into the 4-slot ring,
    // waits for done_seq, verifies zero fault, executes Mode A promotions ONLY via
    // an explicit copy callback or host-only simulation (NEVER CPU std::memcpy onto
    // device `cudaMalloc`!), clears transient `cold_staging_ptrs`, and releases
    // `promo_done_seq`.
    bool submit_and_wait_layer(
        uint32_t layer_idx,
        const uint16_t* active_eids,
        size_t active_count,
        uint32_t gen_seq,
        uint32_t flags,
        bool execute_mode_a_promotions = true,
        uint32_t timeout_ms = 10000u
    ) {
        const uint64_t t0         = steady_now_ns();
        const uint64_t timeout_ns = static_cast<uint64_t>(timeout_ms) * 1000000ULL;

        uint64_t seq = 0ULL;
        uint32_t nc  = 0u;
        if (!submit_layer_ring_slot(layer_idx, active_eids, active_count, gen_seq, flags,
                                    &seq, &nc, timeout_ms)) {
            return false;
        }

        // Wait for CPU proxy done_seq >= seq (acquire)
        while (doorbell_->load_done_seq_acquire() < seq) {
            if (!running_.load(std::memory_order_acquire)) {
                return false;
            }
            if (steady_now_ns() - t0 > timeout_ns) {
                abort_on_fault(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }

        if (doorbell_->load_fault_acquire() != kTp2FaultNone) {
            return false;
        }

        if (!execute_mode_a_promotions) {
            // Caller will run GPU Phase B + `rt_tp2_promote_staging_to_resident_kernel`
            // (or explicit `release_layer_staging`) before releasing staging slots.
            return true;
        }

        // Mode A post-compute promotion: NEVER call CPU `std::memcpy` onto a `cudaMalloc` pointer!
        if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
            doorbell_->out_promo_seq == seq &&
            doorbell_->out_num_promotions > 0u) {
            const uint32_t np = std::min<uint32_t>(doorbell_->out_num_promotions, kMaxInlinePromotions);
            for (uint32_t i = 0u; i < np; ++i) {
                const auto& pr = doorbell_->out_promotions[i];
                if (!pr.src_staging_ptr || !pr.dst_resident_ptr || pr.expert_id >= kNumExperts) continue;
                if (backing_.mode_a_promote_fn != nullptr) {
                    if (!backing_.mode_a_promote_fn(pr.dst_resident_ptr, pr.src_staging_ptr,
                                                    static_cast<size_t>(backing_.slot_bytes),
                                                    backing_.mode_a_promote_ctx)) {
                        abort_on_fault(NvmeFaultCode::Aborted);
                        return false;
                    }
                } else if (backing_.resident_is_device_mem) {
                    // Fail closed: device `cudaMalloc` resident slots MUST be promoted on GPU via
                    // `rt_tp2_promote_staging_to_resident_kernel` (or an explicit `mode_a_promote_fn`)!
                    abort_on_fault(NvmeFaultCode::Aborted);
                    return false;
                } else {
#if !defined(__CUDACC__) && !defined(DS41_ENABLE_CUDA_VMM)
                    // Pure host-only unit-test simulation buffer (non-CUDA build).
                    std::memcpy(pr.dst_resident_ptr, pr.src_staging_ptr,
                                static_cast<size_t>(backing_.slot_bytes));
#else
                    abort_on_fault(NvmeFaultCode::Aborted);
                    return false;
#endif
                }
                if (split_table_) {
                    split_table_->publish_hot(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
                }
                if (slot_table_) {
                    slot_table_->publish(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
                }
            }
        }

        // Clear any transient `kNotResident` pointers in legacy `slot_table_` (e.g. NO_ADMIT / subpass)
        // and always clear transient `cold_staging_ptrs[layer_idx]` + release `promo_done_seq`!
        if (slot_table_ && nc > 0u && active_eids) {
            for (size_t i = 0u; i < active_count; ++i) {
                const uint16_t e = active_eids[i];
                if (e < kNumExperts && slot_table_->load_slot_id_acquire(layer_idx, e) == kNotResident) {
                    slot_table_->clear_entry(layer_idx, e);
                }
            }
        }
        release_layer_staging(layer_idx, seq);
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
        const uint32_t n    = std::min<uint32_t>(count, kLookaheadMaxK);
        const uint64_t base = abi_host_load_relaxed_u64(&doorbell_->prefetch_seq);
        abi_host_store_release_u64(&doorbell_->prefetch_seq, base + 1ULL); // Odd: writing
        abi_host_store_relaxed_u32(&doorbell_->prefetch_layer, target_layer);
        abi_host_store_relaxed_u32(&doorbell_->prefetch_count, n);
        for (uint32_t i = 0u; i < kLookaheadMaxK; ++i) {
            abi_host_store_relaxed_u32(&doorbell_->prefetch_eids[i], (i < n) ? eids[i] : 0u);
        }
        abi_host_store_release_u64(&doorbell_->prefetch_seq, base + 2ULL); // Even: committed
    }

private:
    static constexpr uint32_t map_doorbell_fault(NvmeFaultCode code) noexcept {
        switch (code) {
            case NvmeFaultCode::None:    return kTp2FaultNone;
            case NvmeFaultCode::Timeout: return kTp2FaultTimeout;
            case NvmeFaultCode::OverCap: return kTp2FaultOverCap;
            case NvmeFaultCode::Aborted: return kTp2FaultAborted;
            default:                     return kTp2FaultIoError;
        }
    }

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

    bool wait_promo_done_locked(uint64_t target_seq) noexcept {
        if (target_seq == 0ULL || !doorbell_) return true;
        if (doorbell_->load_promo_done_seq_acquire() >= target_seq) return true;
        const uint64_t t0         = steady_now_ns();
        const uint64_t timeout_ns = static_cast<uint64_t>(cfg_.promo_wait_ms) * 1000000ULL;
        while (doorbell_->load_promo_done_seq_acquire() < target_seq) {
            if (stop_flag_.load(std::memory_order_acquire) ||
                abort_requested_.load(std::memory_order_acquire) ||
                is_faulted()) {
                return false;
            }
            if (steady_now_ns() - t0 > timeout_ns) {
                latch_proxy_fault_locked(NvmeFaultCode::Timeout);
                return false;
            }
            cpu_relax();
        }
        return true;
    }

    void publish_w13_done_seq_locked(uint64_t req_seq) noexcept {
        // Explicit ARM64 `dmb osh` immediately BEFORE releasing `w13_done_seq` so W13 DMA bytes
        // and cold staging pointers are globally visible across C2C before GPU launches Cold W13+SwiGLU!
        abi_host_to_gpu_dma_fence();
        doorbell_->store_w13_done_seq_release(req_seq);
    }

    void publish_done_seq_locked(uint64_t req_seq) noexcept {
        // Explicit ARM64 `dmb osh` immediately BEFORE releasing `done_seq` (`w2_done_seq`) so every
        // preceding pointer-table, promotion-record, and fault store is globally visible
        // across Grace-Blackwell C2C before GPU observes `done_seq >= req_seq`!
        abi_host_to_gpu_dma_fence();
        if (doorbell_->load_w13_done_seq_acquire() < req_seq) {
            doorbell_->store_w13_done_seq_release(req_seq);
        }
        doorbell_->store_done_seq_release(req_seq);
    }

    bool execute_host_promotions_if_needed(uint64_t seq) noexcept {
        if (backing_.mode != PoolBackingMode::HybridCudaMallocHostNuma ||
            doorbell_->out_promo_seq != seq ||
            doorbell_->out_num_promotions == 0u) {
            return true;
        }
        const uint32_t np = std::min<uint32_t>(doorbell_->out_num_promotions, kMaxInlinePromotions);
        for (uint32_t i = 0u; i < np; ++i) {
            const auto& pr = doorbell_->out_promotions[i];
            if (!pr.src_staging_ptr || !pr.dst_resident_ptr || pr.expert_id >= kNumExperts) continue;
            if (backing_.mode_a_promote_fn != nullptr) {
                if (!backing_.mode_a_promote_fn(pr.dst_resident_ptr, pr.src_staging_ptr,
                                                static_cast<size_t>(backing_.slot_bytes),
                                                backing_.mode_a_promote_ctx)) {
                    abort_on_fault(NvmeFaultCode::Aborted);
                    return false;
                }
            } else if (backing_.resident_is_device_mem) {
                abort_on_fault(NvmeFaultCode::Aborted);
                return false;
            } else {
#if !defined(__CUDACC__) && !defined(DS41_ENABLE_CUDA_VMM)
                std::memcpy(pr.dst_resident_ptr, pr.src_staging_ptr,
                            static_cast<size_t>(backing_.slot_bytes));
#else
                abort_on_fault(NvmeFaultCode::Aborted);
                return false;
#endif
            }
            if (split_table_) {
                split_table_->publish_hot(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
            }
            if (slot_table_) {
                slot_table_->publish(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
            }
        }
        return true;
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

        if (np > 1u) {
            std::sort(ops, ops + np, [](const ExpertReadOp& a, const ExpertReadOp& b) noexcept {
                if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
                return a.slot_tag < b.slot_tag;
            });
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
        if (ring_fault_ptr_) {
            __atomic_fetch_or(ring_fault_ptr_, kTp2RingStatusTransportFailed, __ATOMIC_RELEASE);
        }
        if (doorbell_) {
            const uint32_t prev = doorbell_->load_fault_code_acquire();
            if (prev == 0u) {
                doorbell_->store_fault_code_release(static_cast<uint32_t>(c));
            }
            doorbell_->store_fault_release(map_doorbell_fault(c));
        }
        ++stats_.fault_events;
    }

    void proxy_loop() {
        if (cfg_.pin_cpu >= 0) {
            (void)pin_io_thread(cfg_.pin_cpu, cfg_.sched_fifo_prio);
        }
        uint64_t last_seq    = last_seq_.load(std::memory_order_acquire);
        uint64_t last_active = steady_now_ns();

        while (!stop_flag_.load(std::memory_order_acquire)) {
            // 1. Real demand requests ALWAYS take absolute priority and execute strictly
            //    one-by-one (`last_seq + 1`) across the 4-slot ring so zero LRU updates
            //    are ever skipped between Rank 0 and Rank 1!
            const uint64_t req = doorbell_->load_req_seq_acquire();
            if (req > last_seq) {
                const uint64_t next_seq = last_seq + 1ULL;
                handle_demand_request(next_seq);
                last_seq = next_seq;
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
                const uint64_t s1      = abi_host_load_acquire_u64(&doorbell_->prefetch_seq);
                if (s1 > last_pf && (s1 & 1ULL) == 0ULL) {
                    const uint32_t pl = abi_host_load_relaxed_u32(&doorbell_->prefetch_layer);
                    const uint32_t pc = abi_host_load_relaxed_u32(&doorbell_->prefetch_count);
                    uint32_t pe[kLookaheadMaxK]{};
                    for (uint32_t i = 0u; i < kLookaheadMaxK; ++i) {
                        pe[i] = abi_host_load_relaxed_u32(&doorbell_->prefetch_eids[i]);
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const uint64_t s2      = abi_host_load_acquire_u64(&doorbell_->prefetch_seq);
                    const uint64_t req_now = doorbell_->load_req_seq_acquire();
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

        // Snapshot the canonical 4-slot ring descriptor for `req_seq`.
        const Tp2DoorbellSlot req_slot = doorbell_->slot_for_seq(req_seq);

        // Always drain any in-flight lookahead FIRST and IMMEDIATELY re-check fault state!
        if (la_inflight_) {
            drain_lookahead_locked(/*blocking=*/true);
        }

        const uint32_t layer = req_slot.layer;
        if (is_faulted() || abort_requested_.load(std::memory_order_acquire) || layer >= kNumLayers) {
            latch_proxy_fault_locked(is_faulted() ? fault_code() : NvmeFaultCode::Aborted);
            publish_done_seq_locked(req_seq);
            return;
        }

        // Union hot_bm and cold_bm into one canonical active bitmap
        uint64_t active_bm[kBitmapWords]{};
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            active_bm[w] = req_slot.hot_bm[w] | req_slot.cold_bm[w];
        }

        const bool admit_cold = (req_slot.flags & DOORBELL_FLAG_NO_ADMIT) == 0u &&
                                (req_slot.flags & DOORBELL_FLAG_SCRATCH_SUBPASS) == 0u;

        LayerReservation res{};
        const bool res_ok = cache_->reserve_decode_bitmap(layer, active_bm, res, admit_cold);
        if (!res_ok) {
            const NvmeFaultCode fc = res.needs_scratch_subpass ? NvmeFaultCode::OverCap : NvmeFaultCode::Aborted;
            latch_proxy_fault_locked(fc);
            publish_done_seq_locked(req_seq);
            return;
        }

        ++stats_.requests_handled;
        stats_.total_lookups     += (res.hot_eids.size() + res.cold_eids.size());
        stats_.total_cold_misses += res.cold_eids.size();

        if (res.cold_eids.empty()) {
            // All-hot LRU update: commit lockstep cache timestamps without touching
            // `out_promotions[]` (a prior cold layer's GPU promotion may still be reading it!).
            ++stats_.lru_only_requests;
            (void)cache_->commit_reservation(res);
            publish_done_seq_locked(req_seq);
            return;
        }

        const uint32_t nm = static_cast<uint32_t>(res.admissions.size());

        // Mode A: misses 0..demand_staging_slots-1 use demand staging (with promotion records up to
        // kMaxInlinePromotions); misses beyond demand_staging_slots stage into idle overflow banks
        // (e.g. prefill cold banks) strictly compute-only (NO_ADMIT / zero promotion records).
        // Mode B: Null victim slot_ptrs first, then direct zero-copy DMA into VMM victim slots.
        const uint32_t mode_a_stage_cap =
            backing_.demand_staging_slots + backing_.overflow_staging_total_slots;
        if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
            (nm > mode_a_stage_cap ||
             (backing_.overflow_staging_total_slots == 0u && nm > kMaxInlinePromotions))) {
            cache_->abort_reservation(res);
            latch_proxy_fault_locked(NvmeFaultCode::OverCap);
            publish_done_seq_locked(req_seq);
            return;
        }

        // Before overwriting `doorbell_->out_promotions[]`, ensure the GPU has finished
        // reading the previous cold request's promotion records!
        if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma && last_promo_seq_ != 0ULL) {
            if (!wait_promo_done_locked(last_promo_seq_)) {
                cache_->abort_reservation(res);
                if (!is_faulted()) latch_proxy_fault_locked(NvmeFaultCode::Aborted);
                publish_done_seq_locked(req_seq);
                return;
            }
        }

        // Allocate staging / destination slots FIRST (waiting on `promo_done_seq` before
        // reusing any staging or overflow slot so DMA never overwrites an in-flight expert!).
        std::vector<ExpertReadOp> nvme_ops;
        nvme_ops.reserve(nm);
        std::vector<uint8_t*> dst_ptrs(nm, nullptr);
        std::vector<uint16_t> dst_buf_idxs(nm, backing_.demand_staging_buf_idx);
        std::vector<int16_t>  st_slots(nm, -1);
        uint32_t              tmp_cursor    = staging_cursor_;
        bool                  used_overflow = false;

        for (uint32_t i = 0u; i < nm; ++i) {
            auto& adm = res.admissions[i];
            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma ||
                adm.ram_slot == kNotResident) {
                if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma &&
                    i >= backing_.demand_staging_slots) {
                    if (!used_overflow && overflow_in_use_seq_ != 0ULL) {
                        if (!wait_promo_done_locked(overflow_in_use_seq_)) {
                            cache_->abort_reservation(res);
                            if (!is_faulted()) latch_proxy_fault_locked(NvmeFaultCode::Aborted);
                            publish_done_seq_locked(req_seq);
                            return;
                        }
                    }
                    uint16_t ov_bidx = RegisteredBufLayout::kUnusedBufIdx;
                    uint8_t* ov_ptr  = backing_.overflow_staging_ptr(
                        i - backing_.demand_staging_slots, &ov_bidx);
                    if (!ov_ptr || ov_bidx == RegisteredBufLayout::kUnusedBufIdx) {
                        cache_->abort_reservation(res);
                        latch_proxy_fault_locked(NvmeFaultCode::OverCap);
                        publish_done_seq_locked(req_seq);
                        return;
                    }
                    // Strictly compute-only (NO_ADMIT): never evict a victim or falsely mark resident.
                    adm.ram_slot    = kNotResident;
                    adm.victim_eid  = -1;
                    st_slots[i]     = -1;
                    dst_ptrs[i]     = ov_ptr;
                    dst_buf_idxs[i] = ov_bidx;
                    used_overflow   = true;
                    continue;
                }
                if (!backing_.demand_staging_base || backing_.demand_staging_slots == 0u) {
                    cache_->abort_reservation(res);
                    latch_proxy_fault_locked(NvmeFaultCode::OverCap);
                    publish_done_seq_locked(req_seq);
                    return;
                }
                const uint32_t st = tmp_cursor % backing_.demand_staging_slots;
                if (st < staging_slot_seq_.size() && staging_slot_seq_[st] != 0ULL) {
                    if (!wait_promo_done_locked(staging_slot_seq_[st])) {
                        cache_->abort_reservation(res);
                        if (!is_faulted()) latch_proxy_fault_locked(NvmeFaultCode::Aborted);
                        publish_done_seq_locked(req_seq);
                        return;
                    }
                }
                st_slots[i]     = static_cast<int16_t>(st);
                dst_ptrs[i]     = backing_.demand_staging_ptr(st);
                dst_buf_idxs[i] = backing_.demand_staging_buf_idx;
                ++tmp_cursor;
            } else {
                const uint32_t vs = static_cast<uint32_t>(adm.ram_slot);
                dst_ptrs[i]     = backing_.resident_slot_ptr(layer, vs);
                dst_buf_idxs[i] = backing_.resident_buf_index(layer, vs);
            }
        }
        staging_cursor_ = tmp_cursor;

        // Clear evicted victims' hot pointers BEFORE DMA starts so GPU never reads an evicted/overwritten slot!
        for (const auto& adm : res.admissions) {
            if (adm.victim_eid >= 0) {
                const uint16_t ve = static_cast<uint16_t>(adm.victim_eid);
                if (split_table_) split_table_->clear_hot(layer, ve);
                if (slot_table_)  slot_table_->clear_entry(layer, ve);
            }
        }

        uint32_t prob_hits = 0u;
        for (uint32_t i = 0u; i < nm; ++i) {
            const auto& adm = res.admissions[i];
            uint8_t* dst    = dst_ptrs[i];
            uint16_t bidx   = dst_buf_idxs[i];

            // Check probation ring hit first (avoids NVMe read completely! Both probation and dst are HOST_NUMA.)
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

        // LBA-sort cold NVMe read ops by physical file_offset ascending for sequential SSD dispatch!
        if (nvme_ops.size() > 1u) {
            std::sort(nvme_ops.begin(), nvme_ops.end(),
                      [](const ExpertReadOp& a, const ExpertReadOp& b) noexcept {
                          if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
                          return a.slot_tag < b.slot_tag;
                      });
        }

        bool io_ok = true;
        // W13 / W2 split of this slot size: 12 + 6 MiB at W=1, 6 + 3 MiB at W=2, none for any other stride.
        const ds41::tp::OffloadBlobOffsets role_split =
            ds41::tp::offload_blob_offsets_for_slot_bytes(backing_.slot_bytes);
        const bool use_role_major =
            cfg_.enable_role_major_pipeline && (role_split.slot_bytes != 0ULL) && !nvme_ops.empty();

        // Helper publishing staging/direct pointers for all cold misses (called right after W13 lands
        // in Role-Major pipelined mode so GPU can read W1/W3/S1/S3 while W2 streams!).
        auto publish_cold_ptrs_for_w13 = [&]() noexcept {
            for (uint32_t i = 0u; i < nm; ++i) {
                const auto& adm = res.admissions[i];
                if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
                    if (split_table_) {
                        split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], st_slots[i]);
                    }
                    if (slot_table_) {
                        slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);
                    }
                } else {
                    if (adm.ram_slot != kNotResident) {
                        if (split_table_) {
                            split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], -1);
                        }
                        if (slot_table_) {
                            slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);
                        }
                    } else {
                        if (split_table_) {
                            split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], st_slots[i]);
                        }
                        if (slot_table_) {
                            slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], kNotResident);
                        }
                    }
                }
            }
        };

        bool w13_published = false;
        if (!nvme_ops.empty()) {
            const uint64_t io_t0 = steady_now_ns();
            uint64_t w13_ns = 0ULL;
            if (use_role_major) {
                io_ok = engine_->read_experts_role_major_sync(
                    nvme_ops.data(),
                    static_cast<uint32_t>(nvme_ops.size()),
                    [&]() noexcept {
                        // All Role-0 W13 CQEs complete & fenced with `dmb osh`!
                        // Publish cold pointers & release `w13_done_seq` IMMEDIATELY so GPU
                        // overlaps Cold W13+SwiGLU with Role-1 W2 NVMe DMA!
                        w13_ns = steady_now_ns() - io_t0;
                        publish_cold_ptrs_for_w13();
                        publish_w13_done_seq_locked(req_seq);
                        w13_published = true;
                        ++stats_.w13_early_wakeups;
                    },
                    static_cast<uint32_t>(role_split.w13_block_bytes),
                    static_cast<uint32_t>(role_split.w2_block_bytes));
                if (io_ok) {
                    ++stats_.role_major_pipelined;
                }
            } else {
                io_ok = engine_->read_experts_sync(
                    nvme_ops.data(), static_cast<uint32_t>(nvme_ops.size()), IoPriority::DemandMiss);
            }
            const uint64_t io_dt = steady_now_ns() - io_t0;
            prof_nvme_wait_ns_.fetch_add(io_dt, std::memory_order_relaxed);
            prof_nvme_read_calls_.fetch_add(1ULL, std::memory_order_relaxed);
            if (w13_ns > 0ULL) {
                prof_w13_wait_ns_.fetch_add(w13_ns, std::memory_order_relaxed);
            }
            if (io_ok) {
                const uint64_t n_ops = static_cast<uint64_t>(nvme_ops.size());
                uint64_t op_bytes = 0ULL;
                for (const auto& op : nvme_ops) op_bytes += static_cast<uint64_t>(op.byte_len);
                prof_cold_experts_read_.fetch_add(n_ops, std::memory_order_relaxed);
                prof_cold_bytes_read_.fetch_add(op_bytes, std::memory_order_relaxed);
            }
        }

        if (!io_ok || engine_->is_faulted()) {
            // Clear any transient staging pointers we published at W13 before rolling back.
            if (w13_published && split_table_) {
                split_table_->clear_layer_cold_staging(layer);
            }
            if (w13_published && slot_table_) {
                for (uint32_t i = 0u; i < nm; ++i) {
                    slot_table_->clear_entry(layer, res.admissions[i].expert_id);
                }
            }
            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
                cache_->abort_reservation(res);
                // Re-publish any victims we optimistically cleared since cudaMalloc slots are intact
                for (const auto& adm : res.admissions) {
                    if (adm.victim_eid >= 0 && adm.ram_slot != kNotResident) {
                        const uint16_t ve = static_cast<uint16_t>(adm.victim_eid);
                        const uint8_t* rp = backing_.resident_slot_ptr(layer, static_cast<uint32_t>(adm.ram_slot));
                        if (split_table_) split_table_->publish_hot(layer, ve, rp, adm.ram_slot);
                        if (slot_table_)  slot_table_->publish(layer, ve, rp, adm.ram_slot);
                    }
                }
            } else {
                cache_->abort_reservation_invalidate_victims(res);
            }
            latch_proxy_fault_locked(engine_->last_fault_code());
            publish_done_seq_locked(req_seq);
            return;
        }

        // First DMA barrier: order NVMe writes before publishing pointer tables & promotion records.
        abi_host_to_gpu_dma_fence();

        (void)cache_->commit_reservation(res);

        // Optional Signal A update for cross-layer lookahead predictor (NEVER mutates cache_!).
        if (predictor_ != nullptr && cfg_.enable_cross_layer_lookahead) {
            predictor_->record_observed_cold(req_slot.step_id, layer, req_slot.cold_bm);
        }

        uint32_t n_promos = 0u;
        bool used_staging = false;
        for (uint32_t i = 0u; i < nm; ++i) {
            const auto& adm = res.admissions[i];
            if (st_slots[i] >= 0) {
                used_staging = true;
                const uint32_t st = static_cast<uint32_t>(st_slots[i]);
                if (st < staging_slot_seq_.size()) staging_slot_seq_[st] = req_seq;
            }

            if (backing_.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
                // Mode A: publish transient staging pointer ONLY into `cold_staging_ptrs`
                // (never pollute `hot_slot_ptrs`!). GPU promotion kernel flips `hot_slot_ptrs`
                // after D2D copy into `cudaMalloc`.
                if (split_table_) {
                    split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], st_slots[i]);
                }
                if (slot_table_) {
                    slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);
                }
                if (adm.ram_slot != kNotResident && n_promos < kMaxInlinePromotions) {
                    Tp2PromotionRecord pr{};
                    pr.layer            = layer;
                    pr.expert_id        = adm.expert_id;
                    pr.staging_slot     = st_slots[i];
                    pr.resident_slot_id = adm.ram_slot;
                    pr.victim_eid       = adm.victim_eid;
                    pr.src_staging_ptr  = dst_ptrs[i];
                    pr.dst_resident_ptr = backing_.resident_slot_ptr(layer, static_cast<uint32_t>(adm.ram_slot));
                    doorbell_->out_promotions[n_promos++] = pr;
                }
            } else {
                // Mode B: direct-to-VMM resident slot (or transient staging fallback when kNotResident).
                if (adm.ram_slot != kNotResident) {
                    if (split_table_) {
                        split_table_->publish_hot(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);
                        split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], -1);
                    }
                    if (slot_table_) {
                        slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], adm.ram_slot);
                    }
                } else {
                    if (split_table_) {
                        split_table_->publish_cold_staging(layer, adm.expert_id, dst_ptrs[i], st_slots[i]);
                    }
                    if (slot_table_) {
                        slot_table_->publish(layer, adm.expert_id, dst_ptrs[i], kNotResident);
                    }
                }
            }
        }

        doorbell_->out_num_promotions = n_promos;
        doorbell_->out_cold_served    = nm;
        doorbell_->out_probation_hits = prob_hits;
        doorbell_->out_promo_seq      = req_seq;
        if (used_overflow) {
            used_staging         = true;
            overflow_in_use_seq_ = req_seq;
        }
        if (n_promos > 0u || used_staging) {
            last_promo_seq_ = req_seq;
        }
        stats_.probation_hits     += prob_hits;
        stats_.promotions_emitted += n_promos;

        // Second explicit ARM64 `dmb osh` immediately BEFORE releasing `done_seq`!
        publish_done_seq_locked(req_seq);
        if (profile_nvme_ && (stats_.requests_handled % 4000ULL) == 0ULL) {
            print_profile_summary_locked(stderr);
        }
    }

    void print_profile_summary_locked(FILE* out) const noexcept {
        const uint64_t cold_exp  = prof_cold_experts_read_.load(std::memory_order_relaxed);
        const uint64_t cold_b    = prof_cold_bytes_read_.load(std::memory_order_relaxed);
        const uint64_t wait_ns   = prof_nvme_wait_ns_.load(std::memory_order_relaxed);
        const uint64_t w13_ns    = prof_w13_wait_ns_.load(std::memory_order_relaxed);
        const double   cold_mib  = static_cast<double>(cold_b) / (1024.0 * 1024.0);
        const double   wait_ms   = static_cast<double>(wait_ns) / 1e6;
        const double   gbps      = (wait_ns > 0ULL) ? (static_cast<double>(cold_b) / static_cast<double>(wait_ns)) : 0.0;
        const double   avg_w13   = (stats_.w13_early_wakeups > 0ULL)
                                       ? (static_cast<double>(w13_ns) / (1e6 * static_cast<double>(stats_.w13_early_wakeups)))
                                       : 0.0;
        std::fprintf(out,
                     "[ds41_tp2_nvme_proxy] rank=%u pin_cpu=%d reqs=%llu lru_only=%llu "
                     "cold_exp=%llu cold_mib=%.1f nvme_wait_ms=%.2f eff_gbps=%.2f "
                     "avg_w13_ms=%.3f role_major=%llu prob_hits=%llu\n",
                     cfg_.rank, cfg_.pin_cpu,
                     static_cast<unsigned long long>(stats_.requests_handled),
                     static_cast<unsigned long long>(stats_.lru_only_requests),
                     static_cast<unsigned long long>(cold_exp),
                     cold_mib, wait_ms, gbps, avg_w13,
                     static_cast<unsigned long long>(stats_.role_major_pipelined),
                     static_cast<unsigned long long>(stats_.probation_hits));
    }

    bool                initialized_       = false;
    bool                lookahead_enabled_ = false;
    bool                profile_nvme_      = false;
    Tp2NvmeProxyConfig  cfg_{};
    Tp2ExpertCacheDir*  cache_             = nullptr;
    Tp2NvmeUringEngine* engine_            = nullptr;
    NvmeArbiter*        arbiter_           = nullptr;
    Tp2DoorbellAbi*     doorbell_          = nullptr;
    Tp2SlotPtrTable*        slot_table_        = nullptr;
    Tp2SplitSlotTable*      split_table_       = nullptr;
    uint32_t*               ring_fault_ptr_    = nullptr;
    Tp2CrossLayerPredictor* predictor_         = nullptr;
    Tp2PoolBacking          backing_{};

    mutable std::mutex  io_mu_;
    std::thread         worker_;
    std::atomic<bool>   running_{false};
    std::atomic<bool>   stop_flag_{false};
    std::atomic<bool>   ring_faulted_{false};
    std::atomic<bool>   abort_requested_{false};
    std::atomic<uint64_t> last_seq_{0ULL};
    std::atomic<uint64_t> last_pf_seq_{0ULL};

    uint32_t                    staging_cursor_ = 0u;
    std::vector<uint64_t>       staging_slot_seq_;
    uint64_t                    last_promo_seq_      = 0ULL;
    uint64_t                    overflow_in_use_seq_ = 0ULL;
    std::vector<ProbationEntry> probation_;
    uint64_t                    probation_tick_ = 0ULL;
    bool                        la_inflight_    = false;
    uint32_t                    la_layer_       = 0u;
    uint32_t                    la_count_       = 0u;
    std::array<uint16_t, kLookaheadMaxK> la_eids_{};
    std::array<uint32_t, kLookaheadMaxK> la_slots_{};
    Tp2NvmeProxyStats           stats_{};
    std::atomic<uint64_t>       prof_cold_experts_read_{0ULL};
    std::atomic<uint64_t>       prof_cold_bytes_read_{0ULL};
    std::atomic<uint64_t>       prof_nvme_wait_ns_{0ULL};
    std::atomic<uint64_t>       prof_w13_wait_ns_{0ULL};
    std::atomic<uint64_t>       prof_nvme_read_calls_{0ULL};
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
    // Optional explicit DS41EXPB disk permutation / exact byte-offset tables (`[40 * 384]`).
    const uint32_t* disk_slot_of          = nullptr;
    const uint64_t* expert_byte_offset_of = nullptr;
    std::array<uint8_t*, kPrefillScratchBanks> bank_bases{};
    std::array<uint16_t, kPrefillScratchBanks> bank_buf_indices{};
};

struct PrefillSweepPlan {
    uint32_t              layer            = 0u;
    PrefillSweepMode      mode             = PrefillSweepMode::AllHot;
    float                 cold_touch_ratio = 0.0f;
    std::vector<uint16_t> hot_eids;
    std::vector<int32_t>  hot_slots;
    std::vector<uint16_t> cold_to_fetch;     // Sorted in ascending physical disk-offset order!
    std::vector<uint64_t> cold_file_offsets; // Exact per-expert file byte offset matching cold_to_fetch
    uint32_t              num_chunks       = 0u;
};

struct PrefillBankHandle {
    uint32_t              bank      = 0u;
    uint32_t              layer     = 0u;
    bool                  in_flight = false;
    uint64_t              submit_ns = 0ULL;
    std::vector<uint16_t> eids;
};

struct PrefillBankStats {
    uint64_t all_hot_sweeps          = 0ULL;
    uint64_t sparse_sweeps           = 0ULL;
    uint64_t bulk_sweeps             = 0ULL;
    uint64_t chunks_completed        = 0ULL;
    uint64_t total_cold_experts_read = 0ULL;
    uint64_t total_cold_bytes_read   = 0ULL;
    uint64_t total_nvme_wait_ns      = 0ULL;
};

class PrefillColdBankController {
public:
    PrefillColdBankController() = default;
    ~PrefillColdBankController() {
        if (profile_nvme_ &&
            (chunks_completed_.load(std::memory_order_relaxed) > 0ULL ||
             sparse_sweeps_.load(std::memory_order_relaxed) > 0ULL ||
             bulk_sweeps_.load(std::memory_order_relaxed) > 0ULL)) {
            print_profile_summary(stderr);
        }
    }

    bool init(
        const PrefillBankConfig& cfg,
        const Tp2ExpertCacheDir* cache,
        Tp2NvmeUringEngine* engine,
        NvmeArbiter* arbiter = nullptr
    ) {
        if (!cache || !cache->is_initialized() || !engine) return false;
        if (cfg.slots_per_bank == 0u || cfg.slots_per_bank > expert_slab_layout(cfg.slot_bytes).split_slots) {
            return false;
        }
        if (static_cast<uint64_t>(cfg.slots_per_bank) * cfg.slot_bytes > kMaxRegisteredBufBytes) {
            return false;
        }
        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            if (!cfg.bank_bases[b]) return false;
        }
        cfg_          = cfg;
        cache_        = cache;
        engine_       = engine;
        arbiter_      = arbiter;
        initialized_  = true;
        profile_nvme_ = nvme_profile_env_enabled();
        all_hot_sweeps_.store(0ULL, std::memory_order_relaxed);
        sparse_sweeps_.store(0ULL, std::memory_order_relaxed);
        bulk_sweeps_.store(0ULL, std::memory_order_relaxed);
        chunks_completed_.store(0ULL, std::memory_order_relaxed);
        total_cold_experts_read_.store(0ULL, std::memory_order_relaxed);
        total_cold_bytes_read_.store(0ULL, std::memory_order_relaxed);
        total_nvme_wait_ns_.store(0ULL, std::memory_order_relaxed);
        clear_bank_ptrs(0u);
        clear_bank_ptrs(1u);
        return true;
    }

    // Resolves physical file byte offset for `(layer, eid)` using explicit byte_offset_of,
    // explicit disk_slot_of, config tables, or identity fallback.
    uint64_t expert_file_offset(
        uint32_t layer,
        uint16_t eid,
        const uint32_t* disk_slot_override = nullptr,
        const uint64_t* byte_offset_override = nullptr
    ) const noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return cfg_.file_data_offset;
        const size_t flat = static_cast<size_t>(layer) * static_cast<size_t>(kNumExperts) +
                            static_cast<size_t>(eid);
        const uint64_t* boff = byte_offset_override ? byte_offset_override : cfg_.expert_byte_offset_of;
        if (boff != nullptr) {
            return boff[flat];
        }
        const uint32_t* dslot = disk_slot_override ? disk_slot_override : cfg_.disk_slot_of;
        const uint32_t phys_slot = (dslot != nullptr && dslot[flat] < kNumExperts)
            ? dslot[flat]
            : static_cast<uint32_t>(eid);
        return cfg_.file_data_offset +
               (static_cast<uint64_t>(layer) * static_cast<uint64_t>(kNumExperts) +
                static_cast<uint64_t>(phys_slot)) * cfg_.slot_bytes;
    }

    // Plans prefill cold streaming WITHOUT mutating the decode cache directory!
    // Automatically chooses SparseDemand (< 25% cold touched) vs ContiguousBulk (>= 25%),
    // and sorts `cold_to_fetch` in strictly ascending physical disk-offset order using
    // `disk_slot_of` / `byte_offset_of` (preserving sequential NVMe throughput!).
    bool plan_layer_sweep(
        uint32_t layer,
        const uint16_t* active_eids,
        size_t active_count,
        PrefillSweepPlan& out_plan,
        PrefillRoutingHistogram* hist = nullptr,
        const uint32_t* disk_slot_of = nullptr,
        const uint64_t* byte_offset_of = nullptr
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
            all_hot_sweeps_.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }

        const uint32_t layer_cap  = cache_->layer_cap(layer);
        const uint32_t total_cold = (kNumExperts > layer_cap) ? (kNumExperts - layer_cap) : 0u;
        const float ratio = (total_cold > 0u)
                                ? (static_cast<float>(touched_cold.size()) / static_cast<float>(total_cold))
                                : 1.0f;
        out_plan.cold_touch_ratio = ratio;

        if (ratio < cfg_.sparse_tile_thresh) {
            // Short-prompt TTFT protection: stream ONLY the sparse touched cold experts!
            out_plan.mode          = PrefillSweepMode::SparseDemand;
            out_plan.cold_to_fetch = std::move(touched_cold);
            sparse_sweeps_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            // Dense prefill chunk: sweep ALL non-resident experts of layer L in ascending disk order!
            out_plan.mode = PrefillSweepMode::ContiguousBulk;
            bulk_sweeps_.fetch_add(1ULL, std::memory_order_relaxed);
            out_plan.cold_to_fetch.reserve(total_cold);
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                if (!cache_->is_expert_resident(layer, e)) {
                    out_plan.cold_to_fetch.push_back(e);
                }
            }
        }

        // Order cold_to_fetch by ascending physical file offset (disk_slot order) for sequential NVMe bandwidth!
        std::sort(out_plan.cold_to_fetch.begin(), out_plan.cold_to_fetch.end(),
                  [&](uint16_t a, uint16_t b) noexcept {
                      const uint64_t oa = expert_file_offset(layer, a, disk_slot_of, byte_offset_of);
                      const uint64_t ob = expert_file_offset(layer, b, disk_slot_of, byte_offset_of);
                      if (oa != ob) return oa < ob;
                      return a < b;
                  });

        out_plan.cold_file_offsets.resize(out_plan.cold_to_fetch.size());
        for (size_t i = 0u; i < out_plan.cold_to_fetch.size(); ++i) {
            out_plan.cold_file_offsets[i] =
                expert_file_offset(layer, out_plan.cold_to_fetch[i], disk_slot_of, byte_offset_of);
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
        PrefillBankHandle& h,
        const uint32_t* disk_slot_of = nullptr,
        const uint64_t* byte_offset_of = nullptr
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
        const bool has_precomputed = (plan.cold_file_offsets.size() == plan.cold_to_fetch.size()) &&
                                     !disk_slot_of && !byte_offset_of;

        std::vector<uint16_t> eids(
            plan.cold_to_fetch.begin() + static_cast<std::ptrdiff_t>(start),
            plan.cold_to_fetch.begin() + static_cast<std::ptrdiff_t>(end));
        std::vector<uint64_t> offsets(n, 0ULL);
        for (uint32_t i = 0u; i < n; ++i) {
            offsets[i] = has_precomputed
                ? plan.cold_file_offsets[start + i]
                : expert_file_offset(plan.layer, eids[i], disk_slot_of, byte_offset_of);
        }
        return submit_bank_ops_async_(plan.layer, chunk_idx, bank, h, eids, offsets);
    }

    // Submit an explicit (typically LBA-sorted) cold expert list directly into `bank_idx` (0 or 1).
    bool start_eids_async(
        uint32_t layer,
        const uint16_t* eids_lba,
        uint32_t count,
        uint32_t bank_idx,
        PrefillBankHandle& out_h,
        const uint32_t* disk_slot_of = nullptr,
        const uint64_t* byte_offset_of = nullptr
    ) {
        out_h = PrefillBankHandle{};
        out_h.bank  = bank_idx;
        out_h.layer = layer;
        if (!initialized_ || bank_idx >= kPrefillScratchBanks || layer >= kNumLayers) return false;
        if (engine_->is_faulted()) return false;
        if (count == 0u) {
            clear_bank_ptrs(bank_idx);
            return true;
        }
        if (!eids_lba || count > cfg_.slots_per_bank) return false;

        std::vector<uint16_t> eids(count);
        std::vector<uint64_t> offsets(count, 0ULL);
        for (uint32_t i = 0u; i < count; ++i) {
            const uint16_t eid = eids_lba[i];
            if (eid >= kNumExperts) return false;
            eids[i]    = eid;
            offsets[i] = expert_file_offset(layer, eid, disk_slot_of, byte_offset_of);
        }
        return submit_bank_ops_async_(layer, /*chunk_tag=*/0xFFFFu, bank_idx, out_h, eids, offsets);
    }

    // Wait for bank async DMA completion, verify integrity, emit dmb osh, publish bank pointers.
    bool finish_chunk_async(PrefillBankHandle& h) {
        if (!h.in_flight) return true;
        h.in_flight = false;

        const uint64_t wait_t0 = steady_now_ns();
        bool completed = false;
        const bool ok = engine_->poll_or_wait_async(/*blocking=*/true, &completed);
        const uint64_t wait_dt = steady_now_ns() - wait_t0;
        total_nvme_wait_ns_.fetch_add(wait_dt, std::memory_order_relaxed);
        if (arbiter_) arbiter_->exit_prefill();
        if (!ok || !completed || engine_->is_faulted()) return false;

        abi_host_to_gpu_dma_fence();
        for (uint32_t i = 0u; i < h.eids.size(); ++i) {
            const uint16_t eid = h.eids[i];
            const uint8_t* ptr = cfg_.bank_bases[h.bank] + static_cast<uint64_t>(i) * cfg_.slot_bytes;
            bank_ptrs_[h.bank][eid].store(ptr, std::memory_order_release);
        }
        abi_host_to_gpu_dma_fence();

        const uint64_t n_exp = static_cast<uint64_t>(h.eids.size());
        chunks_completed_.fetch_add(1ULL, std::memory_order_relaxed);
        total_cold_experts_read_.fetch_add(n_exp, std::memory_order_relaxed);
        total_cold_bytes_read_.fetch_add(n_exp * cfg_.slot_bytes, std::memory_order_relaxed);
        return true;
    }

    PrefillBankStats stats() const noexcept {
        PrefillBankStats s{};
        s.all_hot_sweeps          = all_hot_sweeps_.load(std::memory_order_relaxed);
        s.sparse_sweeps           = sparse_sweeps_.load(std::memory_order_relaxed);
        s.bulk_sweeps             = bulk_sweeps_.load(std::memory_order_relaxed);
        s.chunks_completed        = chunks_completed_.load(std::memory_order_relaxed);
        s.total_cold_experts_read = total_cold_experts_read_.load(std::memory_order_relaxed);
        s.total_cold_bytes_read   = total_cold_bytes_read_.load(std::memory_order_relaxed);
        s.total_nvme_wait_ns      = total_nvme_wait_ns_.load(std::memory_order_relaxed);
        return s;
    }

    void print_profile_summary(FILE* out = stderr) const noexcept {
        if (!out) return;
        const PrefillBankStats s = stats();
        const double mib     = static_cast<double>(s.total_cold_bytes_read) / (1024.0 * 1024.0);
        const double wait_ms = static_cast<double>(s.total_nvme_wait_ns) / 1e6;
        const double gbps    = (s.total_nvme_wait_ns > 0ULL)
                                   ? (static_cast<double>(s.total_cold_bytes_read) /
                                      static_cast<double>(s.total_nvme_wait_ns))
                                   : 0.0;
        std::fprintf(out,
                     "[ds41_tp2_prefill_nvme] sweeps(all_hot=%llu sparse=%llu bulk=%llu) "
                     "chunks=%llu cold_exp=%llu cold_mib=%.1f nvme_wait_ms=%.2f eff_gbps=%.2f\n",
                     static_cast<unsigned long long>(s.all_hot_sweeps),
                     static_cast<unsigned long long>(s.sparse_sweeps),
                     static_cast<unsigned long long>(s.bulk_sweeps),
                     static_cast<unsigned long long>(s.chunks_completed),
                     static_cast<unsigned long long>(s.total_cold_experts_read),
                     mib, wait_ms, gbps);
    }

    const uint8_t* bank_expert_ptr(uint32_t bank, uint16_t eid) const noexcept {
        if (bank >= kPrefillScratchBanks || eid >= kNumExperts) return nullptr;
        return bank_ptrs_[bank][eid].load(std::memory_order_acquire);
    }

    uint32_t slots_per_bank() const noexcept { return cfg_.slots_per_bank; }

private:
    bool submit_bank_ops_async_(
        uint32_t layer,
        uint32_t chunk_tag,
        uint32_t bank,
        PrefillBankHandle& h,
        const std::vector<uint16_t>& eids,
        const std::vector<uint64_t>& offsets
    ) {
        const uint32_t n = static_cast<uint32_t>(eids.size());
        clear_bank_ptrs(bank);
        h.eids = eids;

        std::vector<ExpertReadOp> ops(n);
        for (uint32_t i = 0u; i < n; ++i) {
            ops[i].file_offset = offsets[i];
            ops[i].dst         = cfg_.bank_bases[bank] + static_cast<uint64_t>(i) * cfg_.slot_bytes;
            ops[i].byte_len    = static_cast<uint32_t>(cfg_.slot_bytes);
            ops[i].buf_index   = cfg_.bank_buf_indices[bank];
            ops[i].slot_tag    = i;
        }

        if (arbiter_) arbiter_->enter_prefill();
        const uint64_t sub_t0 = steady_now_ns();
        constexpr uint64_t kPrefillArbiterTimeoutNs = 15000000000ULL; // 15 s fail-closed bound
        uint32_t wait_iter = 0u;
        bool submitted = false;
        while (true) {
            if (engine_->submit_experts_async(ops.data(), n, IoPriority::PrefillSweep)) {
                submitted = true;
                break;
            }
            if (engine_->is_faulted() ||
                engine_->last_arbiter_status() != ArbiterAcquireStatus::WouldBlock) {
                break;
            }
            if (steady_now_ns() - sub_t0 > kPrefillArbiterTimeoutNs) {
                std::fprintf(stderr,
                    "[ds41_tp2_prefill_nvme] FATAL: start_chunk_async(layer=%u, chunk=%u, n=%u) arbiter wait timed out\n",
                    layer, chunk_tag, n);
                break;
            }
            if (wait_iter < 128u) {
                cpu_relax();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ++wait_iter;
        }
        if (!submitted) {
            std::fprintf(stderr,
                "[ds41_tp2_prefill_nvme] start_chunk_async FAILED: layer=%u chunk=%u bank=%u n=%u faulted=%d fault=%u arb_status=%u\n",
                layer, chunk_tag, bank, n, engine_->is_faulted() ? 1 : 0,
                static_cast<unsigned>(engine_->last_fault_code()),
                static_cast<unsigned>(engine_->last_arbiter_status()));
            if (arbiter_) arbiter_->exit_prefill();
            return false;
        }
        h.submit_ns = sub_t0;
        h.in_flight = true;
        return true;
    }

    void clear_bank_ptrs(uint32_t bank) noexcept {
        if (bank >= kPrefillScratchBanks) return;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            bank_ptrs_[bank][e].store(nullptr, std::memory_order_relaxed);
        }
    }

    bool                      initialized_  = false;
    bool                      profile_nvme_ = false;
    PrefillBankConfig         cfg_{};
    const Tp2ExpertCacheDir*  cache_        = nullptr;
    Tp2NvmeUringEngine*       engine_       = nullptr;
    NvmeArbiter*              arbiter_      = nullptr;
    mutable std::atomic<uint64_t> all_hot_sweeps_{0ULL};
    mutable std::atomic<uint64_t> sparse_sweeps_{0ULL};
    mutable std::atomic<uint64_t> bulk_sweeps_{0ULL};
    std::atomic<uint64_t>     chunks_completed_{0ULL};
    std::atomic<uint64_t>     total_cold_experts_read_{0ULL};
    std::atomic<uint64_t>     total_cold_bytes_read_{0ULL};
    std::atomic<uint64_t>     total_nvme_wait_ns_{0ULL};
    std::array<std::array<std::atomic<const uint8_t*>, kNumExperts>, kPrefillScratchBanks> bank_ptrs_{};
};

} // namespace ds41::tp2
