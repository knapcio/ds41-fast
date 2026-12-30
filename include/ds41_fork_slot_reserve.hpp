#pragma once
// ============================================================================
// include/ds41_fork_slot_reserve.hpp
//
// Two zero-risk, 0-ULP helpers:
//   1. Deferred speculative fork slot reservation (`ForkSlotBudget`):
//      Counts truly free physical slots and reclaimable parked prefix donors
//      before drafting/tree planning WITHOUT evicting any parked donor up front.
//      Parked donors are evicted ONLY after the tree plan commits to
//      `needed_forks > num_truly_free`, and ONLY for the exact shortfall
//      (`needed_forks - num_truly_free`). Linear steps (0 forks) and steps
//      covered by truly free slots leave every parked prefix donor intact.
//      Works for any `max_slots` (including `DS41_MAX_SLOTS=128`).
//   2. Batched prefill tail-row gather map (`TailRowMap`):
//      Packs up to 64 arbitrary source row indices into a 256-byte by-value
//      kernel argument so batched prefill tail RMSNorm launches 1 multi-row
//      kernel per <= 64 prompts instead of up to 64 individual 1-row kernels
//      with 0-ULP bit-identical per-row arithmetic and zero extra H2D/VRAM.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ds41::fork_tail {

struct ForkSlotBudget {
    static constexpr int32_t kMaxBranches = 4;

    int32_t truly_free[kMaxBranches] = {-1, -1, -1, -1};
    int32_t num_truly_free           = 0;
    int32_t num_evictable            = 0;

    constexpr int32_t total_available() const noexcept {
        return num_truly_free + num_evictable;
    }
};

// Inspects truly free physical slots (descending from `max_slots - 1`, preserving
// existing allocation preference) and bounds how many parked prefix donors could
// be reclaimed if needed, WITHOUT evicting any parked donor.
template <typename SlotInUseVec>
inline ForkSlotBudget plan_fork_slot_budget(
    const SlotInUseVec& slot_in_use,
    int32_t src_slot,
    int32_t scratch_limit,
    bool allow_parked_evict,
    int32_t evictable_parked_count
) noexcept {
    ForkSlotBudget b{};
    const int32_t limit = std::clamp<int32_t>(scratch_limit, 0, ForkSlotBudget::kMaxBranches);
    if (limit <= 0) return b;
    for (int32_t i = static_cast<int32_t>(slot_in_use.size()) - 1;
         i >= 0 && b.num_truly_free < limit; --i) {
        if (!slot_in_use[static_cast<size_t>(i)] && i != src_slot) {
            b.truly_free[b.num_truly_free++] = i;
        }
    }
    if (allow_parked_evict && b.num_truly_free < limit && evictable_parked_count > 0) {
        b.num_evictable = std::min<int32_t>(limit - b.num_truly_free, evictable_parked_count);
    }
    return b;
}

// Materializes up to `requested_forks` physical slots into `out_slots[0..got-1]`.
// Uses truly free slots first; invokes `select_victim` / `evict_victim` ONLY for
// the exact shortfall `max(0, need - budget.num_truly_free)`.
// `select_victim()` returns the next victim slot_id or < 0 if none remain.
// `evict_victim(int32_t victim, bool more_follow)` returns false on fatal error.
template <typename SelectVictim, typename EvictVictim>
inline int32_t materialize_fork_slots(
    const ForkSlotBudget& budget,
    int32_t requested_forks,
    int32_t* out_slots,
    SelectVictim&& select_victim,
    EvictVictim&& evict_victim,
    bool* fatal_out = nullptr
) {
    if (fatal_out) *fatal_out = false;
    if (!out_slots || requested_forks <= 0) return 0;
    const int32_t need = std::min<int32_t>(
        std::min<int32_t>(requested_forks, ForkSlotBudget::kMaxBranches),
        budget.total_available());
    if (need <= 0) return 0;

    int32_t got = 0;
    const int32_t use_free = std::min<int32_t>(need, budget.num_truly_free);
    for (int32_t i = 0; i < use_free; ++i) {
        out_slots[got++] = budget.truly_free[i];
    }
    while (got < need) {
        const int32_t victim = select_victim();
        if (victim < 0) {
            // Fail closed: budget promised an evictable donor; breaking with partial success could
            // omit the closing more_follow=false VMM vote after an earlier more_follow=true eviction.
            if (fatal_out) *fatal_out = true;
            return got;
        }
        const bool more_follow = (got + 1) < need;
        if (!evict_victim(victim, more_follow)) {
            if (fatal_out) *fatal_out = true;
            return got;
        }
        out_slots[got++] = victim;
    }
    return got;
}

// By-value device update for `d_slot_swa_src_` (1..4 entries, 36 bytes).
// Eliminates unfenced pinned-host `cudaMemcpyAsync` races between `reset_slot`,
// immediate `prepare_fork_slots`, and `finish_fork_slots` with zero CPU sync overhead.
struct SwaSrcUpdate4 {
    static constexpr int kMaxEntries = ForkSlotBudget::kMaxBranches;
    int32_t slot[kMaxEntries]{};
    int32_t val[kMaxEntries]{};
    int32_t count = 0;
};
static_assert(std::is_trivially_copyable<SwaSrcUpdate4>::value && sizeof(SwaSrcUpdate4) == 36,
              "SwaSrcUpdate4 must be a 36-byte trivially copyable by-value kernel argument");

inline SwaSrcUpdate4 make_swa_src_reset_update(int32_t slot_id, int32_t max_slots) noexcept {
    SwaSrcUpdate4 u{};
    if (slot_id >= 0 && slot_id < max_slots) {
        u.slot[0] = slot_id;
        u.val[0]  = slot_id;
        u.count   = 1;
    }
    return u;
}

inline SwaSrcUpdate4 make_swa_src_fork_update(
    int32_t max_slots,
    int32_t src_slot,
    int32_t num_forks,
    const int32_t* fork_slots
) noexcept {
    SwaSrcUpdate4 u{};
    if (!fork_slots || src_slot < 0 || src_slot >= max_slots || num_forks <= 0) return u;
    const int32_t n = std::min<int32_t>(num_forks, SwaSrcUpdate4::kMaxEntries);
    for (int32_t f = 0; f < n; ++f) {
        const int32_t fs = fork_slots[f];
        if (fs >= 0 && fs < max_slots) {
            u.slot[u.count] = fs;
            u.val[u.count]  = src_slot;
            ++u.count;
        }
    }
    return u;
}

inline SwaSrcUpdate4 make_swa_src_clear_update(
    int32_t max_slots,
    int32_t num_forks,
    const int32_t* fork_slots
) noexcept {
    SwaSrcUpdate4 u{};
    if (!fork_slots || num_forks <= 0) return u;
    const int32_t n = std::min<int32_t>(num_forks, SwaSrcUpdate4::kMaxEntries);
    for (int32_t f = 0; f < n; ++f) {
        const int32_t fs = fork_slots[f];
        if (fs >= 0 && fs < max_slots) {
            u.slot[u.count] = fs;
            u.val[u.count]  = fs;
            ++u.count;
        }
    }
    return u;
}

// By-value row index map for batched prefill tail collapse + RMSNorm.
// 64 * 4 = 256 bytes: fits cleanly in CUDA kernel parameter space with zero
// extra H2D copy or device scratch allocation.
struct TailRowMap {
    static constexpr int kMaxRows = 64;
    int32_t src_row[kMaxRows]{};
};
static_assert(std::is_trivially_copyable<TailRowMap>::value && sizeof(TailRowMap) == 256,
              "TailRowMap must be a 256-byte trivially copyable by-value kernel argument");

// Collects the final row index of every contiguous slot run in `slot_ids[0..M-1]`.
inline void collect_slice_tail_rows(
    const int32_t* slot_ids,
    int M,
    std::vector<int32_t>& out
) {
    out.clear();
    if (!slot_ids || M <= 0) return;
    out.reserve(static_cast<size_t>(std::min(M, 128)));
    for (int m = 0; m < M; ++m) {
        if (m == M - 1 || slot_ids[m + 1] != slot_ids[m]) {
            out.push_back(m);
        }
    }
}

// Packs up to `TailRowMap::kMaxRows` tail row indices starting at `base`.
// Returns the chunk size in `[0..TailRowMap::kMaxRows]`.
inline int pack_tail_row_chunk(
    const int32_t* head_rows,
    int M_head,
    int base,
    TailRowMap& out
) noexcept {
    if (!head_rows || base < 0 || base >= M_head) return 0;
    const int chunk = std::min<int>(TailRowMap::kMaxRows, M_head - base);
    for (int i = 0; i < chunk; ++i) {
        out.src_row[i] = head_rows[base + i];
    }
    for (int i = chunk; i < TailRowMap::kMaxRows; ++i) {
        out.src_row[i] = 0;
    }
    return chunk;
}

} // namespace ds41::fork_tail
