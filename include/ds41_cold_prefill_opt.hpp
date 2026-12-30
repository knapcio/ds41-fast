#pragma once

// ============================================================================
// ds41_cold_prefill_opt.hpp — Pure C++17 helpers for zero-overhead cold prefill
//
// 1. commit_slot_seq_runs(): contiguous slot-run sync + KV seq_len update
//    (replaces O(M) per-row calls with one call per contiguous slot run).
// 2. InvRopeTableCache: per-chunk compact [M_sp, 32] float2 inv-RoPE table
//    cache keyed by (positions device ptr, M_sp, freqs32 device ptr, epoch),
//    eliminating redundant per-layer inv-RoPE table writes across encoder layers.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ds41::cold_prefill {

inline constexpr int kInvRopePairsPerRow = 32;
inline constexpr int kInvRopeMaxSlots    = 8;

// Replaces a per-row loop:
//   for (int m = 0; m < M; ++m) {
//       sync_fn(slot_ids[m]);
//       if (positions[m] + 1 > get_len_fn(slot_ids[m]))
//           set_len_fn(slot_ids[m], positions[m] + 1);
//   }
// with one sync_fn + at most one set_len_fn per contiguous run of equal slot IDs.
// Equivalent for arbitrary (monotone or non-monotone) position orders as long as
// sync_fn only depends on whether slot state was reset or last_pos >= seq_len
// and set_len_fn only increases seq_len.
template <class SyncFn, class GetLenFn, class SetLenFn>
inline int commit_slot_seq_runs(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    SyncFn&& sync_fn,
    GetLenFn&& get_len_fn,
    SetLenFn&& set_len_fn
) {
    if (slot_ids == nullptr || positions == nullptr || M <= 0) return 0;
    int runs = 0;
    for (int i = 0; i < M;) {
        const int32_t slot = slot_ids[i];
        int32_t max_next = positions[i] + 1;
        int j = i + 1;
        while (j < M && slot_ids[j] == slot) {
            const int32_t cand = positions[j] + 1;
            if (cand > max_next) max_next = cand;
            ++j;
        }
        sync_fn(slot);
        if (max_next > get_len_fn(slot)) {
            set_len_fn(slot, max_next);
        }
        ++runs;
        i = j;
    }
    return runs;
}

inline constexpr int inv_rope_cache_slot_count(int world_size) noexcept {
    return (world_size >= 4) ? 8 : ((world_size >= 2) ? 4 : 2);
}

inline constexpr int inv_rope_cache_slot_cap(int max_m, int world_size) noexcept {
    if (max_m <= 0) return 0;
    const int w = (world_size >= 2) ? world_size : 1;
    return (max_m + w - 1) / w;
}

inline constexpr size_t inv_rope_cache_total_float2s(int max_m, int world_size) noexcept {
    return static_cast<size_t>(inv_rope_cache_slot_count(world_size)) *
           static_cast<size_t>(inv_rope_cache_slot_cap(max_m, world_size)) *
           static_cast<size_t>(kInvRopePairsPerRow);
}

// Host-side stream-order cache tracker for compact [M_sp, 32] float2 inv-RoPE tables.
// Supports up to 8 independent (positions_ptr, M_sp, freqs32_ptr) slices simultaneously
// (covering single-batch, 2-half ping-pong, and 4-microbatch paired-32K across both
// RoPE frequency banks without eviction).
class InvRopeTableCache {
public:
    struct Lookup {
        int  slot = -1;
        bool hit  = false;
    };

    void configure(int num_slots, int slot_cap_rows) noexcept {
        num_slots_     = std::clamp(num_slots, 0, kInvRopeMaxSlots);
        slot_cap_rows_ = std::max(slot_cap_rows, 0);
        invalidate_all();
    }

    void invalidate_all() noexcept {
        slots_.fill(Slot{});
        tick_ = 0;
    }

    void bump_epoch() noexcept {
        ++epoch_;
        if (epoch_ == 0) {
            invalidate_all();
            epoch_ = 1;
        }
    }

    Lookup lookup_or_allocate(uintptr_t pos_addr, int m_sp, uintptr_t freqs_addr) noexcept {
        if (num_slots_ <= 0 || m_sp <= 0 || m_sp > slot_cap_rows_ || pos_addr == 0 || freqs_addr == 0) {
            return Lookup{-1, false};
        }
        int victim = -1;
        uint64_t oldest_tick = UINT64_MAX;
        for (int i = 0; i < num_slots_; ++i) {
            Slot& s = slots_[static_cast<size_t>(i)];
            if (s.valid && s.epoch == epoch_ && s.pos_addr == pos_addr &&
                s.freqs_addr == freqs_addr && s.m_sp == m_sp) {
                s.lru_tick = ++tick_;
                return Lookup{i, true};
            }
            if (!s.valid || s.epoch != epoch_) {
                if (victim < 0 || (slots_[static_cast<size_t>(victim)].valid &&
                                   slots_[static_cast<size_t>(victim)].epoch == epoch_)) {
                    victim = i;
                }
            } else if (victim < 0 || (slots_[static_cast<size_t>(victim)].valid &&
                                      slots_[static_cast<size_t>(victim)].epoch == epoch_ &&
                                      s.lru_tick < oldest_tick)) {
                oldest_tick = s.lru_tick;
                victim = i;
            }
        }
        if (victim < 0) victim = 0;
        slots_[static_cast<size_t>(victim)] = Slot{true, epoch_, pos_addr, freqs_addr, m_sp, ++tick_};
        return Lookup{victim, false};
    }

    int num_slots() const noexcept { return num_slots_; }
    int slot_cap_rows() const noexcept { return slot_cap_rows_; }
    uint64_t epoch() const noexcept { return epoch_; }

private:
    struct Slot {
        bool      valid      = false;
        uint64_t  epoch      = 0;
        uintptr_t pos_addr   = 0;
        uintptr_t freqs_addr = 0;
        int       m_sp       = 0;
        uint64_t  lru_tick   = 0;
    };

    int num_slots_     = 0;
    int slot_cap_rows_ = 0;
    uint64_t epoch_    = 1;
    uint64_t tick_     = 0;
    std::array<Slot, kInvRopeMaxSlots> slots_{};
};

} // namespace ds41::cold_prefill
