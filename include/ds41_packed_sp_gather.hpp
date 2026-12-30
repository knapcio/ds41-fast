#pragma once

// ============================================================================
// include/ds41_packed_sp_gather.hpp — Live-Rows-Only Packed Multi-Slot SP
//   AllGather Planners (Fix 4A) & Multi-Slot Auto-Seed Suppression (Fix 4B)
//
// Zero new environment flags, 0-ULP bit-exact, zero CUDA-only dependencies so
// host + ASan/UBSan tests exercise the exact production logic directly.
//
// 1. Live-Rows-Only Packed Multi-Slot SP AllGather (Fix 4A):
//    - Final H4 + pre_mix AllGather (`40,976 B/row`): on packed multi-slot SP
//      prefill (`slice_tails_head`, no diagnostic full-row captures), gathers
//      ONLY the live prompt-tail & per-slot last-hidden rows instead of all M
//      rows (e.g. 64×32: 2048 -> 64 rows, 32x less traffic; 4×512: 2048 -> 4,
//      512x less traffic; 64×64: 4096 -> 64, 64x less traffic).
//    - Tap AllGather (`10,240 B/row` × 3 layers): gathers ONLY the exact live
//      tap rows needed by `d_slot_taps_`, `d_dspark_seed_taps_`, and
//      `d_batch_taps_` (trailing <= 128 rows per slot within `dspark_max_tap_rows`
//      when DSpark SWA window KV is active; per-slot tail only when inactive).
//      Zero ungathered reads, 0-ULP bit-exact on every live row, rank-symmetric
//      across W = 2, 3, 4, and leaves single-slot / prompt_logprobs untouched.
//
// 2. Multi-Slot Auto-Seed Suppression & Single-Pass Schedule (Fix 4B):
//    - On multi-slot packed prefill (`!contiguous_single_slot`) with `M > 128`
//      (notably M in [129, 192] where `prompt_total_len == 1u`), trailing-128
//      auto-seeding cuts across slot boundaries, causing both redundant double
//      projections AND discontinuity resets that truncate continuation slots'
//      128-row DSpark SWA windows.
//    - Suppresses cross-slot auto-seed whenever `!contiguous_single_slot &&
//      M > kSwaWindow` identically in `forward_tokens()` and the engine's
//      `compute_forward_auto_seeded_start_row()`, delegating the full batch to
//      a single ordered per-slot schedule (`plan_batched_dspark_seed_schedule`).
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ds41::packed_sp {

// Unconditional wire-protocol tag folded into StartupAgreement::binary_digest_u64 so
// ranks running compact packed-SP AllGather never pair with older v0.21.0 binaries.
inline constexpr uint64_t kStartupCompactSpTag = 0x505350434D503031ULL; // "PSPCMP01"

inline uint64_t fold_startup_agreement(uint64_t digest) noexcept {
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = static_cast<uint8_t>((kStartupCompactSpTag >> (i * 8)) & 0xFFULL);
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

// Tracks per-row capture validity for `d_batch_taps_` and `d_batch_last_hidden_` after a
// forward pass. Dense passes track valid half-open ranges `[begin, end)` (so CED `final_off > 0`
// accurately invalidates trimmed rows); compact SP passes track exact captured masks so callers
// requesting stale/ungathered interior rows fail closed.
struct BatchRowValidity {
    int  pass_rows     = 0;
    int  taps_begin    = 0;
    int  taps_end      = 0;
    int  hidden_begin  = 0;
    int  hidden_end    = 0;
    bool taps_sparse   = false;
    bool hidden_sparse = false;
    std::vector<uint8_t> taps_mask;
    std::vector<uint8_t> hidden_mask;

    void reset_invalid() noexcept {
        pass_rows     = 0;
        taps_begin    = 0;
        taps_end      = 0;
        hidden_begin  = 0;
        hidden_end    = 0;
        taps_sparse   = false;
        hidden_sparse = false;
        taps_mask.clear();
        hidden_mask.clear();
    }

    void reset_dense(int rows) {
        const int n   = std::max(0, rows);
        pass_rows     = n;
        taps_begin    = 0;
        taps_end      = n;
        hidden_begin  = 0;
        hidden_end    = n;
        taps_sparse   = false;
        hidden_sparse = false;
        taps_mask.clear();
        hidden_mask.clear();
    }

    void set_taps_range(int begin_row, int end_row) noexcept {
        taps_sparse = false;
        taps_mask.clear();
        taps_begin = std::max(0, begin_row);
        taps_end   = std::max(taps_begin, std::min(pass_rows, end_row));
    }

    void set_hidden_range(int begin_row, int end_row) noexcept {
        hidden_sparse = false;
        hidden_mask.clear();
        hidden_begin = std::max(0, begin_row);
        hidden_end   = std::max(hidden_begin, std::min(pass_rows, end_row));
    }

    void set_sparse_taps(int rows, const std::vector<int32_t>& live_rows) {
        const int n = std::max(0, rows);
        pass_rows   = std::max(pass_rows, n);
        taps_sparse = true;
        taps_begin  = 0;
        taps_end    = n;
        taps_mask.assign(static_cast<size_t>(n), 0u);
        for (int32_t m : live_rows) {
            if (m >= 0 && m < n) taps_mask[static_cast<size_t>(m)] = 1u;
        }
    }

    void set_sparse_hidden(int rows, const std::vector<int32_t>& live_rows, int row_offset = 0) {
        const int off   = std::max(0, row_offset);
        const int n     = std::max(0, rows);
        const int total = off + n;
        pass_rows       = std::max(pass_rows, total);
        hidden_sparse   = true;
        hidden_begin    = off;
        hidden_end      = total;
        hidden_mask.assign(static_cast<size_t>(total), 0u);
        for (int32_t m : live_rows) {
            const int g = off + m;
            if (m >= 0 && m < n && g >= 0 && g < total) {
                hidden_mask[static_cast<size_t>(g)] = 1u;
            }
        }
    }

    bool tap_valid(int batch_row, int cap_rows) const noexcept {
        if (batch_row < 0 || batch_row >= std::min(pass_rows, cap_rows)) return false;
        if (!taps_sparse) return batch_row >= taps_begin && batch_row < taps_end;
        return static_cast<size_t>(batch_row) < taps_mask.size() &&
               taps_mask[static_cast<size_t>(batch_row)] != 0u;
    }

    bool hidden_valid(int batch_row, int cap_rows) const noexcept {
        if (batch_row < 0 || batch_row >= std::min(pass_rows, cap_rows)) return false;
        if (!hidden_sparse) return batch_row >= hidden_begin && batch_row < hidden_end;
        return static_cast<size_t>(batch_row) < hidden_mask.size() &&
               hidden_mask[static_cast<size_t>(batch_row)] != 0u;
    }
};

// Shared eager row validator used by both `defer_dspark_window_from_batch` and
// `commit_dspark_window_from_batch_impl` so invalid/uncaptured interior rows are
// rejected before mutating any pending deferred queue.
inline bool validate_batch_window_rows(
    const BatchRowValidity& validity,
    int last_batch_m,
    int max_tap_rows,
    int max_slots,
    const int32_t* slot_ids,
    const int32_t* batch_rows,
    const int32_t* positions,
    int count
) noexcept {
    if (count <= 0) return true;
    if (!slot_ids || !batch_rows || !positions) return false;
    const int max_valid_row = std::min(last_batch_m, max_tap_rows);
    for (int i = 0; i < count; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= max_slots ||
            batch_rows[i] < 0 || batch_rows[i] >= max_valid_row ||
            positions[i] < 0 ||
            !validity.tap_valid(batch_rows[i], max_tap_rows)) {
            return false;
        }
    }
    return true;
}

struct LiveGatherPlan {
    int world_size  = 0;     // W in {2, 3, 4}
    int m_total     = 0;     // M
    int m_sp_stride = 0;     // ds41::tp::sp_stride(M, W) (even-padded on W=2,3)
    int max_live    = 0;     // max_{r in [0, W)} rank_cnt[r]
    int total_live  = 0;     // sum_{r in [0, W)} rank_cnt[r]
    bool compact    = false; // true iff max_live > 0 && max_live < m_sp_stride && fits scratch
    std::array<int, 4> rank_cnt{};
    std::array<int, 4> rank_off{};
    std::vector<int32_t> live_rows; // sorted global row indices grouped by block-SP owner rank
};

inline LiveGatherPlan build_plan_from_mask(
    const std::vector<uint8_t>& live_mask,
    int M,
    int world_size,
    size_t scratch_cap_bytes,
    size_t row_bytes
) {
    LiveGatherPlan plan{};
    if (world_size < 2 || world_size > 4 || M <= 0 || static_cast<int>(live_mask.size()) < M || row_bytes == 0u) {
        return plan;
    }
    // Use the exact runtime block-SP stride (even-padded on TP2/TP3 so 2:1 KV pairs never straddle ranks).
    const int stride = static_cast<int>(ds41::tp::sp_stride(M, world_size));
    if (stride <= 0) return plan;
    plan.world_size  = world_size;
    plan.m_total     = M;
    plan.m_sp_stride = stride;

    int total = 0;
    for (int m = 0; m < M; ++m) {
        if (live_mask[static_cast<size_t>(m)] != 0u) {
            const int owner = m / stride;
            if (owner >= 0 && owner < world_size) {
                ++plan.rank_cnt[static_cast<size_t>(owner)];
                ++total;
            }
        }
    }
    plan.total_live = total;
    int max_c = 0;
    int acc   = 0;
    for (int r = 0; r < world_size; ++r) {
        plan.rank_off[static_cast<size_t>(r)] = acc;
        acc += plan.rank_cnt[static_cast<size_t>(r)];
        if (plan.rank_cnt[static_cast<size_t>(r)] > max_c) {
            max_c = plan.rank_cnt[static_cast<size_t>(r)];
        }
    }
    plan.max_live = max_c;

    if (max_c <= 0 || max_c >= stride) {
        return plan;
    }
    const size_t total_packed_bytes =
        static_cast<size_t>(world_size) * static_cast<size_t>(max_c) * row_bytes;
    if (total_packed_bytes > scratch_cap_bytes) {
        return plan;
    }

    plan.live_rows.resize(static_cast<size_t>(total));
    std::array<int, 4> cur = plan.rank_off;
    for (int m = 0; m < M; ++m) {
        if (live_mask[static_cast<size_t>(m)] != 0u) {
            const int owner = m / stride;
            plan.live_rows[static_cast<size_t>(cur[static_cast<size_t>(owner)]++)] = m;
        }
    }
    plan.compact = true;
    return plan;
}

inline void mark_slot_max_pos_rows(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int max_slots,
    std::vector<uint8_t>& live_mask
) {
    const int slots = std::max(0, std::min(max_slots, ds41::kMaxSlots));
    std::array<int32_t, ds41::kMaxSlots> max_pos{};
    std::array<int32_t, ds41::kMaxSlots> max_row{};
    max_pos.fill(-1);
    max_row.fill(-1);
    for (int m = 0; m < M; ++m) {
        const int32_t s = slot_ids[m];
        if (s >= 0 && s < slots) {
            if (positions[m] >= max_pos[static_cast<size_t>(s)]) {
                max_pos[static_cast<size_t>(s)] = positions[m];
                max_row[static_cast<size_t>(s)] = m;
            }
        }
    }
    for (int s = 0; s < slots; ++s) {
        const int32_t r = max_row[static_cast<size_t>(s)];
        if (r >= 0 && r < M) {
            live_mask[static_cast<size_t>(r)] = 1u;
        }
    }
}

// Plans a live-rows-only final H4 + pre_mix AllGather for packed multi-slot SP prefill.
// Requires explicit rank-agreed `allow_compact_sp_gather` (set identically across all ranks
// from the engine's broadcast flag, never from rank-local diagnostic pointers) so direct
// runtime callers requesting rank-local captures can never diverge in collective sequence.
inline LiveGatherPlan plan_final_h4_gather(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int world_size,
    int max_slots,
    bool allow_compact_sp_gather,
    bool slice_tails_head,
    bool last_only_head,
    bool skip_head,
    bool sp_cyclic4,
    int ced_cur_off,
    size_t scratch_cap_bytes,
    size_t row_pack_bytes
) {
    if (!slot_ids || !positions || M <= 0 || world_size < 2 || world_size > 4 ||
        !allow_compact_sp_gather || !slice_tails_head || last_only_head || skip_head ||
        sp_cyclic4 || ced_cur_off != 0) {
        return LiveGatherPlan{};
    }

    std::vector<uint8_t> live(static_cast<size_t>(M), 0u);
    // 1. Every contiguous slice tail row (read by slice-tail LM head & masked redraw).
    for (int m = 0; m < M; ++m) {
        if (m == M - 1 || slot_ids[m + 1] != slot_ids[m]) {
            live[static_cast<size_t>(m)] = 1u;
        }
    }
    // 2. Union with every slot's max-position row (read by d_slot_last_hidden_).
    mark_slot_max_pos_rows(slot_ids, positions, M, max_slots, live);

    return build_plan_from_mask(live, M, world_size, scratch_cap_bytes, row_pack_bytes);
}

// Plans a live-rows-only tap AllGather (L37/L38/L39) for packed multi-slot SP prefill.
// Derives every collective decision strictly from rank-agreed inputs (NEVER from a
// rank-local `d_dspark_seed_taps_` pointer!), preserving 100% of rows read by:
//   1. d_slot_taps_ (max-position row per slot),
//   2. d_dspark_seed_taps_ (trailing `min(M, dspark_tail_target)` whenever rank-agreed
//      `has_dspark || capture_seed_rows` is true),
//   3. d_batch_taps_ (each slot's trailing <= kSwaWindow rows within dspark_max_tap_rows
//      when DSpark SWA window KV is active, consumed by commit_batched_prefill_dspark_window_locked).
inline LiveGatherPlan plan_tap_gather(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int world_size,
    int max_slots,
    bool allow_compact_sp_gather,
    bool slice_tails_head,
    bool last_only_head,
    bool skip_head,
    bool sp_cyclic4,
    int ced_cur_off,
    bool has_dspark,
    bool dspark_win_kv,
    bool capture_seed_rows,
    int dspark_tail_target,
    int dspark_max_tap_rows,
    size_t scratch_cap_bytes,
    size_t row_tap_bytes
) {
    if (!slot_ids || !positions || M <= 0 || world_size < 2 || world_size > 4 ||
        !allow_compact_sp_gather || !slice_tails_head || last_only_head || skip_head ||
        sp_cyclic4 || ced_cur_off != 0) {
        return LiveGatherPlan{};
    }

    std::vector<uint8_t> live(static_cast<size_t>(M), 0u);
    // 1. Per-slot max-position row (d_slot_taps_ for DSpark/EAGLE-3/checkpoints).
    mark_slot_max_pos_rows(slot_ids, positions, M, max_slots, live);

    // 2. Trailing seed-tap rows written into d_dspark_seed_taps_, derived strictly from
    //    rank-agreed `has_dspark || capture_seed_rows` (never from rank-local pointers).
    const int agreed_seed_tail = (has_dspark || capture_seed_rows)
        ? std::min(M, std::max(0, dspark_tail_target))
        : 0;
    if (agreed_seed_tail > 0) {
        for (int m = M - agreed_seed_tail; m < M; ++m) {
            live[static_cast<size_t>(m)] = 1u;
        }
    }

    // 3. Per-slot trailing <= kSwaWindow rows in [0..tap_cap) read from d_batch_taps_
    //    by commit_batched_prefill_dspark_window_locked.
    if (has_dspark && dspark_win_kv && dspark_max_tap_rows > 0) {
        const int tap_cap = std::min(M, dspark_max_tap_rows);
        const int slots = std::max(0, std::min(max_slots, ds41::kMaxSlots));
        std::array<int, ds41::kMaxSlots> seen_from_back{};
        seen_from_back.fill(0);
        for (int m = tap_cap - 1; m >= 0; --m) {
            const int32_t s = slot_ids[m];
            const int32_t p = positions[m];
            if (s < 0 || s >= slots || p < 0) continue;
            if (seen_from_back[static_cast<size_t>(s)] < ds41::kSwaWindow) {
                live[static_cast<size_t>(m)] = 1u;
                ++seen_from_back[static_cast<size_t>(s)];
            }
        }
    }

    return build_plan_from_mask(live, M, world_size, scratch_cap_bytes, row_tap_bytes);
}

// Shared source of truth for forward_tokens() auto-seeding vs batched-prefill manual commit.
// Returns the first row index `[auto_seed_start .. M)` that forward_tokens() auto-seeds into
// DSpark's SWA-128 window, or `M` when auto-seeding is suppressed.
//
// Fix 4B: When `engine_owns_packed_dspark_seed` is true (rank-agreed via wire flag on
// engine-driven packed multi-slot prefill), suppresses cross-slot trailing-128 auto-seed
// whenever `!contiguous_single_slot && M > kSwaWindow` (notably M in [129, 192]), preventing
// both redundant double projections and continuation SWA-128 discontinuity resets while
// keeping standalone `forward_tokens()` callers on legacy auto-seed behavior!
inline int compute_auto_seed_start_row(
    bool has_dspark,
    bool lm_head_last_row_only,
    bool skip_lm_head,
    uint32_t prompt_total_len,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    bool win_kv_on,
    bool has_spec_snapshot = false,
    int max_spec_k = 8,
    bool engine_owns_packed_dspark_seed = false
) noexcept {
    if (!has_dspark || !win_kv_on || has_spec_snapshot || M <= 0 || !slot_ids || !positions) {
        return M;
    }

    bool contiguous_single_slot = (M > 1);
    for (int m = 1; m < M; ++m) {
        if (slot_ids[m] != slot_ids[0] || positions[m] != positions[m - 1] + 1) {
            contiguous_single_slot = false;
            break;
        }
    }

    // Only suppress cross-slot trailing-128 auto-seed when the caller explicitly owns
    // the full packed per-slot DSpark seed schedule (`engine_owns_packed_dspark_seed`).
    if (engine_owns_packed_dspark_seed && !contiguous_single_slot && M > ds41::kSwaWindow) {
        return M;
    }

    bool all_slots_unique = !contiguous_single_slot;
    if (M > 1 && all_slots_unique) {
        uint64_t seen_lo[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        std::unordered_set<int32_t> seen_hi;
        for (int m = 0; m < M; ++m) {
            const int32_t s = slot_ids[m];
            if (s >= 0 && s < 256) {
                const uint64_t bit = 1ULL << (static_cast<unsigned>(s) & 63u);
                uint64_t& word = seen_lo[static_cast<unsigned>(s) >> 6u];
                if ((word & bit) != 0ULL) {
                    all_slots_unique = false;
                    break;
                }
                word |= bit;
            } else if (!seen_hi.insert(s).second) {
                all_slots_unique = false;
                break;
            }
        }
    }

    const bool do_head = !skip_lm_head;
    const bool is_prefill_chunk =
        (M > 1) && (lm_head_last_row_only || !do_head || (prompt_total_len > 0u) ||
                    (contiguous_single_slot && (positions[0] == 0 || M > max_spec_k + 1)));
    if (!(is_prefill_chunk || all_slots_unique)) {
        return M;
    }
    return M - std::min(M, ds41::kSwaWindow);
}

struct BatchedDsparkSeedSchedule {
    std::vector<int32_t> slots;
    std::vector<int32_t> rows;
    std::vector<int32_t> positions;
};

// Builds a single ordered per-slot DSpark SWA-128 seed schedule over `[0..min(M, tap_cap))`,
// emitting each slot's trailing <= kSwaWindow rows oldest-to-newest and skipping any slot
// whose entire trailing window was already auto-seeded (`first_tail_row >= auto_seeded_start_row`).
inline BatchedDsparkSeedSchedule plan_batched_dspark_seed_schedule(
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int tap_cap,
    int auto_seeded_start_row
) {
    BatchedDsparkSeedSchedule out{};
    if (M <= 0 || tap_cap <= 0 || !slot_ids || !positions || auto_seeded_start_row <= 0) {
        return out;
    }
    const int eff_cap = std::min(M, tap_cap);

    struct SlotRows {
        int32_t slot_id = -1;
        std::vector<int32_t> rows;
    };
    std::vector<SlotRows> per_slot;
    per_slot.reserve(16u);
    std::array<int32_t, ds41::kMaxSlots> fast_idx{};
    fast_idx.fill(-1);
    std::unordered_map<int32_t, size_t> slow_idx;

    for (int row = 0; row < eff_cap; ++row) {
        const int32_t s = slot_ids[row];
        const int32_t p = positions[row];
        if (s < 0 || p < 0) continue;
        size_t idx = 0u;
        if (s < ds41::kMaxSlots) {
            int32_t& entry = fast_idx[static_cast<size_t>(s)];
            if (entry < 0) {
                entry = static_cast<int32_t>(per_slot.size());
                per_slot.push_back({s, {}});
            }
            idx = static_cast<size_t>(entry);
        } else {
            auto it = slow_idx.find(s);
            if (it == slow_idx.end()) {
                idx = per_slot.size();
                slow_idx.emplace(s, idx);
                per_slot.push_back({s, {}});
            } else {
                idx = it->second;
            }
        }
        per_slot[idx].rows.push_back(row);
    }

    out.slots.reserve(static_cast<size_t>(eff_cap));
    out.rows.reserve(static_cast<size_t>(eff_cap));
    out.positions.reserve(static_cast<size_t>(eff_cap));

    for (const auto& sr : per_slot) {
        const size_t n = sr.rows.size();
        if (n == 0u) continue;
        const size_t start = (n > static_cast<size_t>(ds41::kSwaWindow))
            ? (n - static_cast<size_t>(ds41::kSwaWindow))
            : 0u;
        if (sr.rows[start] >= auto_seeded_start_row) {
            continue;
        }
        for (size_t i = start; i < n; ++i) {
            const int32_t row = sr.rows[i];
            out.slots.push_back(sr.slot_id);
            out.rows.push_back(row);
            out.positions.push_back(positions[row]);
        }
    }
    return out;
}

} // namespace ds41::packed_sp
