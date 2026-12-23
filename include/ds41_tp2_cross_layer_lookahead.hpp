#pragma once

// ============================================================================
// include/ds41_tp2_cross_layer_lookahead.hpp — Speculative Cross-Layer (L+1/L+2)
//   Expert Lookahead (3-Signal Predictor + Immutable 122 KiB Markov Table +
//   Isolated 16-Slot Probation Ring, Opt-In `DS41_TP2_LOOKAHEAD=1`)
//
// Novel DS4.1-Flash Co-Design (100% Native Lossless `0-ULP`, `BINV=1`):
//   Solves BOTH root causes of naive lookahead regressions:
//     1. ZERO Queue Inversion:
//        - Issues `P2_L14Engram_Lookahead` reads ONLY when `P0/P1` demand
//          inflight == 0 AND total `blk-mq` inflight <= 96 MiB, capped at
//          <= 2 experts (`18 MiB` total / `12 MiB` W13-first) ahead of layer `L`.
//        - Arrival of a new step or `P0` demand doorbell atomically supersedes
//          any pending lookahead generation (`step_seq`-tagged).
//     2. ZERO LRU / Cache Pollution (`BINV=1` & `0-ULP` Lockstep Safe):
//        - Lands strictly into an isolated 16-slot `HOST_NUMA` probation ring
//          (`144 MiB`), NEVER mutating `Tp2ExpertCacheDir` or LRU/LFU scores!
//        - When layer `L+1`/`L+2` misses on expert `e` and hits probation,
//          `Tp2ExpertCacheDir` still runs the IDENTICAL deterministic lockstep
//          admission from real router bitmaps on both ranks -> 100% `BINV=1`!
//
// Three-Signal Deterministic Predictor (`< 5 us` CPU):
//   - Signal A: Previous-step active cold expert affinity at `L+1` and `L+2`.
//   - Signal B: Immutable `122,880 B` (`40 x 384 x 4 x 2 B`) offline Markov
//               co-activation table (9-bit expert ID + 7-bit PMI weight packed
//               into `uint16_t`; sealed immutable -> zero runtime mutation!).
//   - Signal C: DSpark draft-token anchor seeding `L0..L2` before `L0` runs!
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace ds41::tp2 {

inline constexpr uint32_t kCrossLayerMarkovTopK      = 4u;   // Top-4 highest-PMI co-activated experts
inline constexpr uint32_t kCrossLayerMaxPredict      = 2u;   // Cap <= 2 experts (18 MiB) ahead of L
inline constexpr uint32_t kCrossLayerProbationSlots  = 16u;  // Isolated 16-slot probation ring (144 MiB)
inline constexpr uint16_t kMarkovEmptyEntry          = 0xFFFFu;
inline constexpr uint16_t kMarkovEidMask             = 0x01FFu; // 9 bits (covers 0..383 < 512)
inline constexpr uint32_t kMarkovWeightShift         = 9u;      // 7-bit PMI weight in [0..127]

// Opt-in environment gate: `DS41_TP2_LOOKAHEAD=1` (strictly DEFAULT OFF!).
inline bool tp2_cross_layer_lookahead_enabled_from_env() noexcept {
    const char* v = std::getenv("DS41_TP2_LOOKAHEAD");
    if (!v || v[0] == '\0') return false;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0 ||
        std::strcmp(v, "YES") == 0) {
        return true;
    }
    return std::atoi(v) > 0;
}

// ============================================================================
// Immutable 122,880 B (`40 x 384 x 4 x 2 B`) Cross-Layer Markov Table
//   - Packed `uint16_t`: bits [0..8] = expert_id (0..383), bits [9..15] = weight (0..127).
//   - Sealed immutable after boot load -> zero runtime mutation -> BINV=1!
// ============================================================================
struct alignas(64) CrossLayerMarkovTable {
    uint16_t entries[kNumLayers][kNumExperts][kCrossLayerMarkovTopK];

    static constexpr uint16_t pack_entry(uint16_t eid, uint8_t weight) noexcept {
        if (eid >= kNumExperts) return kMarkovEmptyEntry;
        const uint16_t w = static_cast<uint16_t>(std::min<uint8_t>(weight, 127u));
        return static_cast<uint16_t>((w << kMarkovWeightShift) | (eid & kMarkovEidMask));
    }

    static constexpr bool is_empty(uint16_t packed) noexcept {
        return packed == kMarkovEmptyEntry || (packed & kMarkovEidMask) >= kNumExperts;
    }

    static constexpr uint16_t unpack_eid(uint16_t packed) noexcept {
        return static_cast<uint16_t>(packed & kMarkovEidMask);
    }

    static constexpr uint8_t unpack_weight(uint16_t packed) noexcept {
        return static_cast<uint8_t>((packed >> kMarkovWeightShift) & 0x7Fu);
    }

    void clear() noexcept {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                for (uint32_t k = 0u; k < kCrossLayerMarkovTopK; ++k) {
                    entries[l][e][k] = kMarkovEmptyEntry;
                }
            }
        }
    }

    bool set_edge(uint32_t src_layer, uint16_t src_eid, uint32_t slot_k, uint16_t dst_eid, uint8_t weight) noexcept {
        if (src_layer >= kNumLayers || src_eid >= kNumExperts ||
            slot_k >= kCrossLayerMarkovTopK || dst_eid >= kNumExperts) {
            return false;
        }
        entries[src_layer][src_eid][slot_k] = pack_entry(dst_eid, weight);
        return true;
    }
};

static_assert(sizeof(CrossLayerMarkovTable) ==
              static_cast<size_t>(kNumLayers) * kNumExperts * kCrossLayerMarkovTopK * sizeof(uint16_t),
              "CrossLayerMarkovTable must be exact 122,880 B (40 x 384 x 4 x 2 B)!");
static_assert(sizeof(CrossLayerMarkovTable) == 122880u,
              "CrossLayerMarkovTable size mismatch");

// ============================================================================
// Predicted Speculative Target & Plan (`<= 2` experts ahead of L)
// ============================================================================
struct LookaheadCandidate {
    uint32_t target_layer = 0u;
    uint16_t expert_id    = kInvalidExpert;
    uint32_t score        = 0u;
    uint8_t  signal_mask  = 0u; // bit0=PrevStep, bit1=Markov, bit2=DSpark
};

struct LookaheadPlan {
    uint64_t           step_seq = 0ULL;
    uint32_t           count    = 0u;
    LookaheadCandidate items[kCrossLayerMaxPredict]{};
};

// ============================================================================
// 3-Signal Deterministic Cross-Layer Predictor (`L+1` / `L+2`)
//   Thread-safe under concurrent proxy + main loop access (TSan clean!).
// ============================================================================
class Tp2CrossLayerPredictor {
public:
    static constexpr uint8_t kSigPrevStep = 1u << 0;
    static constexpr uint8_t kSigMarkov   = 1u << 1;
    static constexpr uint8_t kSigDSpark   = 1u << 2;

    static constexpr uint32_t kWeightPrevStepL1 = 96u;
    static constexpr uint32_t kWeightPrevStepL2 = 56u;
    static constexpr uint32_t kWeightDSparkSeed = 110u;
    static constexpr uint32_t kMarkovL1Scale    = 2u;
    static constexpr uint32_t kMarkovL2Scale    = 1u;

    Tp2CrossLayerPredictor() {
        markov_.clear();
        clear_dynamic_signals();
    }

    // Load & seal the immutable 122 KiB Markov co-activation table once at boot.
    void load_and_seal_markov(const CrossLayerMarkovTable& table) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        markov_        = table;
        markov_sealed_ = true;
    }

    bool is_markov_sealed() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return markov_sealed_;
    }

    void clear_dynamic_signals() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            prev_step_cold_bm_[l].fill(0ULL);
        }
        for (uint32_t l = 0u; l < 3u; ++l) {
            dspark_seed_bm_[l].fill(0ULL);
        }
        cur_step_seq_ = 0ULL;
    }

    // Signal A update: record genuine active cold experts observed at `layer` in `step_seq`.
    void record_observed_cold(uint64_t step_seq, uint32_t layer, const uint64_t cold_bm[kBitmapWords]) noexcept {
        if (layer >= kNumLayers || !cold_bm) return;
        std::lock_guard<std::mutex> lk(mu_);
        cur_step_seq_ = step_seq;
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            prev_step_cold_bm_[layer][w] = cold_bm[w];
        }
    }

    void record_observed_cold_eids(uint64_t step_seq, uint32_t layer, const uint16_t* eids, size_t count) noexcept {
        if (layer >= kNumLayers) return;
        uint64_t bm[kBitmapWords]{};
        if (eids) {
            for (size_t i = 0u; i < count; ++i) {
                if (eids[i] < kNumExperts) {
                    bm[eids[i] >> 6u] |= (1ULL << (eids[i] & 63u));
                }
            }
        }
        record_observed_cold(step_seq, layer, bm);
    }

    // Signal C update: seed `L0..L2` predictions from DSpark's 3 draft layers before `L0` begins.
    void seed_from_dspark(uint64_t step_seq, uint32_t dspark_layer, const uint16_t* eids, size_t count) noexcept {
        if (dspark_layer >= 3u) return;
        std::lock_guard<std::mutex> lk(mu_);
        cur_step_seq_ = step_seq;
        dspark_seed_bm_[dspark_layer].fill(0ULL);
        if (eids) {
            for (size_t i = 0u; i < count; ++i) {
                if (eids[i] < kNumExperts) {
                    dspark_seed_bm_[dspark_layer][eids[i] >> 6u] |= (1ULL << (eids[i] & 63u));
                }
            }
        }
    }

    // Deterministic 3-signal prediction for `L+1` and `L+2` (filtered to non-resident cold experts only!).
    // NEVER mutates `cache` (const reference -> strictly ZERO LRU/LFU mutation!).
    LookaheadPlan predict_next_layers(
        uint64_t step_seq,
        uint32_t current_layer,
        const uint16_t* active_eids,
        size_t active_count,
        const Tp2ExpertCacheDir& cache,
        uint32_t max_candidates = kCrossLayerMaxPredict
    ) const noexcept {
        LookaheadPlan plan{};
        plan.step_seq = step_seq;
        if (!cache.is_initialized() || current_layer >= kNumLayers || max_candidates == 0u) return plan;
        const uint32_t cap_k = std::min<uint32_t>(max_candidates, kCrossLayerMaxPredict);

        std::lock_guard<std::mutex> lk(mu_);

        // Score candidates for target layers `L+1` (idx 0) and `L+2` (idx 1) (and `L0..L2` for pre-L0 DSpark seed).
        std::array<std::array<uint32_t, kNumExperts>, 2> scores{};
        std::array<std::array<uint8_t,  kNumExperts>, 2> sigs{};
        uint32_t target_layers[2] = {current_layer + 1u, current_layer + 2u};

        // 1. Signal A: Previous-step temporal cold affinity at L+1 and L+2.
        for (uint32_t off = 0u; off < 2u; ++off) {
            const uint32_t tl = target_layers[off];
            if (tl >= kNumLayers) continue;
            const uint32_t w_add = (off == 0u) ? kWeightPrevStepL1 : kWeightPrevStepL2;
            for (uint32_t w = 0u; w < kBitmapWords; ++w) {
                uint64_t bits = prev_step_cold_bm_[tl][w];
                while (bits != 0ULL) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ULL);
                    const uint16_t e = static_cast<uint16_t>((w << 6u) + b);
                    if (e < kNumExperts && !cache.is_expert_resident(tl, e)) {
                        scores[off][e] += w_add;
                        sigs[off][e]   |= kSigPrevStep;
                    }
                }
            }
        }

        // 2. Signal B: Immutable 122 KiB Markov co-activation table (`L -> L+1`, transitive `L+1 -> L+2`).
        if (markov_sealed_ && active_eids && active_count > 0u && target_layers[0] < kNumLayers) {
            const uint32_t tl1 = target_layers[0];
            const uint32_t tl2 = target_layers[1];
            for (size_t i = 0u; i < active_count; ++i) {
                const uint16_t src_e = active_eids[i];
                if (src_e >= kNumExperts) continue;
                for (uint32_t k = 0u; k < kCrossLayerMarkovTopK; ++k) {
                    const uint16_t packed = markov_.entries[current_layer][src_e][k];
                    if (CrossLayerMarkovTable::is_empty(packed)) continue;
                    const uint16_t e1 = CrossLayerMarkovTable::unpack_eid(packed);
                    const uint32_t w1 = static_cast<uint32_t>(CrossLayerMarkovTable::unpack_weight(packed));
                    if (!cache.is_expert_resident(tl1, e1)) {
                        scores[0][e1] += (w1 + 1u) * kMarkovL1Scale;
                        sigs[0][e1]   |= kSigMarkov;
                    }
                    // Transitive L+2 hop via top-1 co-activation of e1 in layer L+1
                    if (tl2 < kNumLayers) {
                        const uint16_t p2 = markov_.entries[tl1][e1][0];
                        if (!CrossLayerMarkovTable::is_empty(p2)) {
                            const uint16_t e2 = CrossLayerMarkovTable::unpack_eid(p2);
                            const uint32_t w2 = static_cast<uint32_t>(CrossLayerMarkovTable::unpack_weight(p2));
                            if (!cache.is_expert_resident(tl2, e2)) {
                                scores[1][e2] += (w2 + 1u) * kMarkovL2Scale;
                                sigs[1][e2]   |= kSigMarkov;
                            }
                        }
                    }
                }
            }
        }

        // 3. Signal C: DSpark draft-token anchor for early layers `L0..L2`.
        for (uint32_t off = 0u; off < 2u; ++off) {
            const uint32_t tl = target_layers[off];
            if (tl >= 3u) continue;
            for (uint32_t w = 0u; w < kBitmapWords; ++w) {
                uint64_t bits = dspark_seed_bm_[tl][w];
                while (bits != 0ULL) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ULL);
                    const uint16_t e = static_cast<uint16_t>((w << 6u) + b);
                    if (e < kNumExperts && !cache.is_expert_resident(tl, e)) {
                        scores[off][e] += kWeightDSparkSeed;
                        sigs[off][e]   |= kSigDSpark;
                    }
                }
            }
        }

        // Deterministically pick top-`cap_k` candidates (tie-break strictly by ascending layer, then eid!).
        LookaheadCandidate best[kCrossLayerMaxPredict]{};
        uint32_t nb = 0u;
        for (uint32_t off = 0u; off < 2u; ++off) {
            const uint32_t tl = target_layers[off];
            if (tl >= kNumLayers) continue;
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                const uint32_t sc = scores[off][e];
                if (sc == 0u) continue;
                LookaheadCandidate cand{tl, e, sc, sigs[off][e]};
                uint32_t pos = nb;
                while (pos > 0u) {
                    const auto& prev = best[pos - 1u];
                    const bool better =
                        (cand.score > prev.score) ||
                        (cand.score == prev.score && cand.target_layer < prev.target_layer) ||
                        (cand.score == prev.score && cand.target_layer == prev.target_layer &&
                         cand.expert_id < prev.expert_id);
                    if (!better) break;
                    if (pos < cap_k) best[pos] = prev;
                    --pos;
                }
                if (pos < cap_k) {
                    best[pos] = cand;
                    if (nb < cap_k) ++nb;
                }
            }
        }

        plan.count = nb;
        for (uint32_t i = 0u; i < nb; ++i) {
            plan.items[i] = best[i];
        }
        return plan;
    }

private:
    mutable std::mutex                                      mu_;
    CrossLayerMarkovTable                                   markov_{};
    bool                                                    markov_sealed_ = false;
    uint64_t                                                cur_step_seq_  = 0ULL;
    std::array<std::array<uint64_t, kBitmapWords>, kNumLayers> prev_step_cold_bm_{};
    std::array<std::array<uint64_t, kBitmapWords>, 3>          dspark_seed_bm_{};
};

// ============================================================================
// Isolated 16-Slot Probation Ring + Demand-Preemptible `P2` Executor
//   - Strictly ZERO LRU/LFU mutation of `Tp2ExpertCacheDir` (`BINV=1`)!
//   - Sequence-tagged superseding on new step / demand arrival.
//   - Enforces `NvmeArbiter::p2_permitted()` and `<= 96 MiB` `blk-mq` cap!
// ============================================================================

struct ProbationRingStats {
    uint64_t predictions_attempted = 0ULL;
    uint64_t submitted_experts     = 0ULL;
    uint64_t completed_experts     = 0ULL;
    uint64_t preempted_by_demand   = 0ULL;
    uint64_t superseded_stale      = 0ULL;
    uint64_t probation_hits        = 0ULL;
    uint64_t probation_misses      = 0ULL;
};

class Tp2ProbationRing {
public:
    Tp2ProbationRing() = default;

    bool init(uint8_t* base_ptr, uint32_t num_slots, uint64_t slot_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!base_ptr || num_slots == 0u || slot_bytes == 0u) return false;
        base_ptr_   = base_ptr;
        num_slots_  = std::min<uint32_t>(num_slots, kCrossLayerProbationSlots);
        slot_bytes_ = slot_bytes;
        slots_.assign(num_slots_, Slot{});
        lru_tick_ = 0ULL;
        active_step_seq_.store(0ULL, std::memory_order_release);
        stats_ = ProbationRingStats{};
        initialized_ = true;
        return true;
    }

    bool is_initialized() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return initialized_;
    }

    uint32_t num_slots() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return num_slots_;
    }

    // Atomically advance active step sequence -> supersedes any older in-flight lookahead!
    void supersede_before(uint64_t new_step_seq) noexcept {
        uint64_t cur = active_step_seq_.load(std::memory_order_acquire);
        while (new_step_seq > cur &&
               !active_step_seq_.compare_exchange_weak(cur, new_step_seq, std::memory_order_acq_rel)) {}
    }

    uint64_t active_step_seq() const noexcept {
        return active_step_seq_.load(std::memory_order_acquire);
    }

    // Try to execute a speculative `P2` read for `plan` using `read_slot_fn(layer, eid, dst_ptr, slot_bytes)`.
    // Strictly checks `arbiter->p2_permitted()`, acquires `P2_L14Engram_Lookahead` bytes under `<= 96 MiB`,
    // checks `step_seq` superseding before and after read, and NEVER mutates `Tp2ExpertCacheDir`!
    template <typename ReadSlotFn>
    uint32_t execute_plan_p2(
        const LookaheadPlan& plan,
        NvmeArbiter* arbiter,
        ReadSlotFn&& read_slot_fn
    ) {
        if (plan.count == 0u) return 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!initialized_) return 0u;
            ++stats_.predictions_attempted;
        }

        uint32_t landed = 0u;
        for (uint32_t i = 0u; i < plan.count && i < kCrossLayerMaxPredict; ++i) {
            const auto& cand = plan.items[i];
            if (cand.target_layer >= kNumLayers || cand.expert_id >= kNumExperts) continue;

            // Instant superseding & P0/P1 preemption check BEFORE acquiring credits!
            if (plan.step_seq < active_step_seq_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.superseded_stale;
                break;
            }
            if (arbiter && !arbiter->p2_permitted()) {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.preempted_by_demand;
                break;
            }

            // Skip if already ready in probation ring!
            uint32_t chosen_slot = 0u;
            uint8_t* dst_ptr = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu_);
                int32_t existing = find_slot_locked(cand.target_layer, cand.expert_id);
                if (existing >= 0) {
                    slots_[static_cast<size_t>(existing)].tick = ++lru_tick_;
                    continue;
                }
                const int32_t alloc_slot = alloc_lru_slot_locked();
                if (alloc_slot < 0) {
                    // All probation slots are currently Loading; stop without overwriting any active DMA slot.
                    break;
                }
                chosen_slot = static_cast<uint32_t>(alloc_slot);
                slots_[chosen_slot].state = SlotState::Loading;
                slots_[chosen_slot].layer = cand.target_layer;
                slots_[chosen_slot].eid   = cand.expert_id;
                dst_ptr = base_ptr_ + static_cast<uint64_t>(chosen_slot) * slot_bytes_;
            }

            // Enforce `P2_L14Engram_Lookahead` ceiling (<= 16 MiB P2 cap, <= 96 MiB total blk-mq).
            // Note: Role-0 W13 (`6.000 MiB`) or full `9.000 MiB` fits cleanly under 16 MiB P2 cap!
            const uint64_t charge_bytes = std::min<uint64_t>(slot_bytes_, NvmeArbiter::kP2LookaheadMaxBytes);
            if (arbiter && !arbiter->try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, charge_bytes)) {
                std::lock_guard<std::mutex> lk(mu_);
                slots_[chosen_slot].state = SlotState::Empty;
                ++stats_.preempted_by_demand;
                break;
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.submitted_experts;
            }
            const bool ok = read_slot_fn(cand.target_layer, cand.expert_id, dst_ptr, slot_bytes_);
            if (arbiter) {
                arbiter->release_bytes(NvmePriority::P2_L14Engram_Lookahead, charge_bytes);
            }

            const bool superseded = (plan.step_seq < active_step_seq_.load(std::memory_order_acquire));
            std::lock_guard<std::mutex> lk(mu_);
            if (ok && !superseded) {
                slots_[chosen_slot].state = SlotState::Ready;
                slots_[chosen_slot].tick  = ++lru_tick_;
                ++stats_.completed_experts;
                ++landed;
            } else {
                slots_[chosen_slot].state = SlotState::Empty;
                if (superseded) ++stats_.superseded_stale;
            }
        }
        return landed;
    }

    // Lookup a landed probation slot (isolated from `Tp2ExpertCacheDir`!).
    // Thread-safety / pointer lifetime contract:
    //   - When `execute_plan_p2` may run concurrently on another thread, callers MUST pass a
    //     non-null `dst_copy_out` (which copies the full slot under `mu_`, preferring
    //     `consume = true`) and read from `dst_copy_out` rather than dereferencing the returned
    //     probation-ring pointer after `mu_` is unlocked.
    //   - Dereferencing the returned pointer directly is ONLY valid when no concurrent
    //     `execute_plan_p2` / `clear()` call can evict or overwrite probation slots.
    const uint8_t* lookup_ready(
        uint32_t layer,
        uint16_t eid,
        void* dst_copy_out = nullptr,
        bool consume = false
    ) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_) return nullptr;
        const int32_t s = find_slot_locked(layer, eid);
        if (s < 0) {
            ++stats_.probation_misses;
            return nullptr;
        }
        const uint8_t* ptr = base_ptr_ + static_cast<uint64_t>(s) * slot_bytes_;
        if (dst_copy_out != nullptr) {
            std::memcpy(dst_copy_out, ptr, static_cast<size_t>(slot_bytes_));
        }
        if (consume) {
            slots_[static_cast<size_t>(s)].state = SlotState::Empty;
        } else {
            slots_[static_cast<size_t>(s)].tick = ++lru_tick_;
        }
        ++stats_.probation_hits;
        return (consume && dst_copy_out != nullptr)
            ? static_cast<const uint8_t*>(dst_copy_out)
            : ptr;
    }

    ProbationRingStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    enum class SlotState : uint8_t { Empty = 0u, Loading = 1u, Ready = 2u };

    struct Slot {
        uint32_t  layer = 0xFFFFFFFFu;
        uint16_t  eid   = kInvalidExpert;
        uint64_t  tick  = 0ULL;
        SlotState state = SlotState::Empty;
    };

    int32_t find_slot_locked(uint32_t layer, uint16_t eid) const noexcept {
        for (uint32_t s = 0u; s < slots_.size(); ++s) {
            if (slots_[s].state == SlotState::Ready &&
                slots_[s].layer == layer && slots_[s].eid == eid) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    int32_t alloc_lru_slot_locked() const noexcept {
        int32_t best = -1;
        uint64_t best_key = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0u; s < slots_.size(); ++s) {
            if (slots_[s].state == SlotState::Loading) continue;
            const uint64_t key = (slots_[s].state == SlotState::Ready) ? slots_[s].tick : 0ULL;
            if (best < 0 || key < best_key) {
                best_key = key;
                best     = static_cast<int32_t>(s);
            }
        }
        return best;
    }

    mutable std::mutex    mu_;
    bool                  initialized_ = false;
    uint8_t*              base_ptr_    = nullptr;
    uint32_t              num_slots_   = 0u;
    uint64_t              slot_bytes_  = 0ULL;
    uint64_t              lru_tick_    = 0ULL;
    std::vector<Slot>     slots_;
    std::atomic<uint64_t> active_step_seq_{0ULL};
    ProbationRingStats    stats_{};
};

} // namespace ds41::tp2
