#pragma once
#include "ds41_config.h"
#include "ds41_kv_layout.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ds41 {

// Compressed lengths round down per source, then up to physical pages.
// Credit only pages already owned by this slot. Parked and cancelled slots
// remain in used_pages() until the runtime actually releases them.
template<class Pool>
inline int kv_growth_pages(const Pool& pool, int slot, int end) noexcept {
    int growth = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const int held = slot < 0 ? 0 : pool.slot_comp_len(slot, src);
        growth += std::max(0, kv_layout::kv_pages_for_entries(end / kKvCompressRatios[src])
                            - kv_layout::kv_pages_for_entries(held));
    }
    return growth;
}

template<class Pool>
inline bool kv_pages_available(const Pool& pool, int growth) noexcept {
    return growth >= 0 && growth <= pool.total_pages() - pool.used_pages();
}

// Inputs are validated against kMaxCtx and kMaxSlots before admission.
struct KvAdmissionBudget {
    uint64_t tokens = 0;
    int pages = 0;

    template<class Pool>
    void reserve(const Pool* pool, int slot, uint64_t prompt, uint64_t generation) noexcept {
        const uint64_t end = prompt + generation;
        tokens += end;
        if (pool) pages += kv_growth_pages(*pool, slot, static_cast<int>(end));
    }

    template<class Pool>
    bool fits(const Pool* pool, uint64_t capacity, uint64_t parked) const noexcept {
        return tokens <= capacity && parked <= capacity - tokens &&
               (!pool || kv_pages_available(*pool, pages));
    }
};

template<class Pool>
inline int kv_private_fork_pages(const Pool& pool, int slot, int base, int end) noexcept {
    int pages = 0;
    for (int src = 0; src < kNumKvSources; ++src) {
        const auto plan = kv_layout::kv_fork_pages(base, end, kKvCompressRatios[src],
            kv_layout::kv_pages_for_entries(pool.slot_comp_len(slot, src)));
        pages += plan.needed - plan.shared;
    }
    return pages;
}

// Purge deferred seeds/commits after the KV epoch advances, before reuse.
template<class Runtime>
inline bool reset_runtime_slot(Runtime& runtime, int slot) {
    if (!runtime.kv_pool().reset_slot(slot)) return false;
    runtime.clear_slot_state_fault(slot);
    runtime.reset_dspark_window_slot(slot);
    return runtime.reset_hfd_slot(slot);
}

// ============================================================================
// Rank-Invariant Lockstep TP4 Scheduler
//
// Audit fixes applied:
//  1. Never exceeds `total_row_budget` even when active streams > budget
//     (admits first `total_row_budget` streams in canonical request_id order).
//  2. Real marginal row-cost stop threshold: stops adding speculative rows
//     once marginal expected token gain p^k <= marginal_row_cost_ratio
//     (derived from 3.73 ms/row vs base step cost), instead of 1e-6!
//  3. Traffic-invariant long-prompt chunking: long prompts ALWAYS advance in
//     fixed even multiples (independent of co-scheduled short prompts) so
//     prefill chunk boundaries never drift with concurrent traffic (0-ULP safe!).
// ============================================================================

struct ActiveStreamBid {
    uint64_t request_id    = 0;
    int32_t  slot_id       = 0;
    float    step_conf     = 0.5f;
    int32_t  max_rows      = 6;
    int32_t  rem_budget    = 128;
};

struct RowAllocation {
    uint64_t request_id = 0;
    int32_t  slot_id    = 0;
    int32_t  rows       = 1;
};

// ============================================================================
// Dinkelbach Marginal-Cost Dynamic-K Row Controller
//
// Physics on 4x GB10 (235 GB/s sustained):
//  - 1 unique routed expert across 40 layers = 40 * 4.48 MB / 235 GB/s = 0.763 ms
//  - Marginal cost of adding row j at C1: c_j = 0.763 * delta_U_j + 0.30 ms (~2.8-3.6 ms)
//  - Running throughput lambda ~ 0.082-0.10 tok/ms -> optimal cutoff P(n >= j | conf) > c_j * lambda (~0.27-0.35!)
//  - Exactness proof: DSpark is masked bidirectional ([root, MASKx5]), so conf_1..conf_5
//    is independent of sampled draft tokens -> choosing K(conf) BEFORE target verify is
//    100% mathematically exact at ALL temperatures T >= 0 with ZERO replay!
// ============================================================================
struct DinkelbachDecision {
    int32_t verify_rows = 1;       // includes root row (1..max_rows)
    bool    skip_dspark = false;   // true if root entropy too high (K=0) OR SAM hot run!
};

inline DinkelbachDecision dinkelbach_select_c1_rows(
    const float* step_survival_probs, // calibrated P(n >= j | conf) for j = 1..max_draft
    int32_t max_draft,
    double running_tok_per_ms = 0.090, // lambda ~ 90 tok/s = 0.090 tok/ms
    float root_entropy_nats   = 1.0f,  // target root H(p_0) before drafting
    bool sam_high_conf_run    = false, // true when Skeleton SAM matches >= 4 tokens with high hit EMA
    double delta_u_per_row    = 3.8    // marginal unique experts per C1 row
) {
    DinkelbachDecision dec;
    // K=0 fast skip: if root entropy is extreme (expected acceptance < 0.25) AND no SAM match,
    // skip DSpark completely to save 2.95 ms (100% exact at all T >= 0 since decided from root!)
    if (!sam_high_conf_run && root_entropy_nats > 4.5f) {
        dec.verify_rows = 1;
        dec.skip_dspark = true;
        return dec;
    }
    dec.skip_dspark = sam_high_conf_run;
    const double c_row_ms = 0.763 * delta_u_per_row + 0.30; // ~3.20 ms/row on GB10
    const double cutoff = c_row_ms * running_tok_per_ms;    // ~0.288 at 90 tok/s

    int32_t rows = 1; // root always verified
    for (int32_t j = 0; j < max_draft; ++j) {
        if (static_cast<double>(step_survival_probs[j]) > cutoff) {
            rows += 1;
        } else {
            break; // monotonic prefix survival
        }
    }
    dec.verify_rows = rows;
    return dec;
}

inline std::vector<RowAllocation> allocate_rows_confidence_auction(
    std::vector<ActiveStreamBid> streams,
    int32_t total_row_budget,
    double marginal_row_cost_ratio = 0.28 // Dinkelbach GB10 optimal cutoff (~3.2ms/row * 0.09 tok/ms)
) {
    if (total_row_budget <= 0 || streams.empty()) return {};

    std::sort(streams.begin(), streams.end(), [](const auto& a, const auto& b) {
        if (a.request_id != b.request_id) return a.request_id < b.request_id;
        return a.slot_id < b.slot_id;
    });

    // Hard budget guard: never allocate more streams than total_row_budget
    if (static_cast<int32_t>(streams.size()) > total_row_budget) {
        streams.resize(static_cast<size_t>(total_row_budget));
    }

    std::vector<RowAllocation> out;
    out.reserve(streams.size());
    for (const auto& s : streams) {
        out.push_back({s.request_id, s.slot_id, 1});
    }
    int32_t used = static_cast<int32_t>(streams.size());

    while (used < total_row_budget) {
        int best_idx = -1;
        double best_gain = -1.0;
        for (size_t i = 0; i < streams.size(); ++i) {
            int32_t cap = std::min(streams[i].max_rows, std::max(1, streams[i].rem_budget));
            if (out[i].rows >= cap) continue;
            double p = std::clamp(static_cast<double>(streams[i].step_conf), 0.0, 1.0);
            double gain = std::pow(p, static_cast<double>(out[i].rows));
            if (gain > best_gain) {
                best_gain = gain;
                best_idx = static_cast<int>(i);
            }
        }
        // Real marginal-cost stopping rule (never waste DRAM bandwidth on low-prob rows!)
        if (best_idx < 0 || best_gain <= marginal_row_cost_ratio) break;
        out[best_idx].rows += 1;
        ++used;
    }
    return out;
}

struct PrefillQueueItem {
    uint64_t request_id         = 0;
    int32_t  remaining_tokens   = 0;
    int32_t  total_tokens       = 0;
    uint32_t wait_turns         = 0;
    bool     allow_tail_balance = true; // Persistent per-request flag (false for vision prompts)
};

struct PrefillFairness {
    static constexpr int kMaxShortTurns = 3;
    int consecutive_short = 0;
};

struct PrefillSlicePlan {
    uint64_t request_id   = 0;
    int32_t  chunk_tokens = 0;
    bool     is_short     = false;
};

// Balanced prefill tail chunking (DS41_PREFILL_TAIL_BALANCE, opt-in default 0).
// Design inspired by NVIDIA Flare (Apache-2.0): when a prompt's final two chunks would otherwise
// split as [C, tail] with tail < kPrefillTailBalanceMinRows (4096 = kKernelClassMinRows), split
// those final two chunks evenly on a 128-row boundary (matching kGranule / kScaleTileAlignRows)
// so both chunks stay >= 4096 (full prefill kernel class, avoiding the small-tail cliff).
inline constexpr int32_t kPrefillTailBalanceMinRows   = 4096;
inline constexpr int32_t kPrefillTailBalanceAlignRows = 128;

inline bool parse_prefill_tail_balance_env(const char* v) noexcept {
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}

inline bool prefill_tail_balance_from_env() noexcept {
    return parse_prefill_tail_balance_env(std::getenv("DS41_PREFILL_TAIL_BALANCE"));
}

inline constexpr int32_t balanced_long_prefill_chunk(
    int32_t remaining_tokens,
    int32_t fixed_long_chunk,
    bool tail_balance = false,
    int32_t min_tail_rows = kPrefillTailBalanceMinRows
) noexcept {
    const int32_t c = (fixed_long_chunk / 2) * 2;
    if (remaining_tokens <= 0 || c <= 0) return 0;
    if (!tail_balance || remaining_tokens <= c || min_tail_rows <= 0 || c < 2 * min_tail_rows) {
        return std::min(c, remaining_tokens);
    }
    if (remaining_tokens - c >= min_tail_rows) {
        return c;
    }
    const int32_t half = (remaining_tokens + 1) / 2;
    const int32_t aligned_down = (half / kPrefillTailBalanceAlignRows) * kPrefillTailBalanceAlignRows;
    const int32_t aligned_up   = ((half + kPrefillTailBalanceAlignRows - 1) / kPrefillTailBalanceAlignRows) *
                                 kPrefillTailBalanceAlignRows;
    if (aligned_down >= min_tail_rows && aligned_down <= c &&
        (remaining_tokens - aligned_down) >= min_tail_rows && (remaining_tokens - aligned_down) <= c) {
        return aligned_down;
    }
    if (aligned_up >= min_tail_rows && aligned_up <= c &&
        (remaining_tokens - aligned_up) >= min_tail_rows && (remaining_tokens - aligned_up) <= c) {
        return aligned_up;
    }
    int32_t even_half = (half / 2) * 2;
    if (even_half < min_tail_rows) even_half = ((min_tail_rows + 1) / 2) * 2;
    if (even_half > c) even_half = c;
    return even_half;
}

// Traffic-invariant interleaved prefill scheduler:
//  - If short prompts wait, they run in their own micro-prefill turn (up to max_short_per_step)
//    without altering the fixed chunk size (`fixed_long_chunk`, even multiple of 256) of any long prompt!
//  - Guarantees long-prompt prefill boundaries are 100% invariant to concurrent traffic (0-ULP safe!).
inline std::vector<PrefillSlicePlan> plan_interleaved_prefill(
    const std::vector<PrefillQueueItem>& queue,
    int32_t fixed_long_chunk = 2048,
    int32_t short_thresh = 256,
    int32_t max_short_per_step = 4,
    PrefillFairness* fairness = nullptr,
    bool tail_balance = false
) {
    std::vector<PrefillQueueItem> shorts, longs;
    for (const auto& q : queue) {
        if (q.remaining_tokens <= 0) continue;
        if (q.total_tokens <= short_thresh) shorts.push_back(q);
        else longs.push_back(q);
    }
    auto by_id = [](const PrefillQueueItem& a, const PrefillQueueItem& b) {
        return a.request_id < b.request_id;
    };
    std::sort(shorts.begin(), shorts.end(), by_id);
    std::sort(longs.begin(), longs.end(), [&](const auto& a, const auto& b) {
        if (a.wait_turns != b.wait_turns) return a.wait_turns > b.wait_turns;
        return by_id(a, b);
    });

    std::vector<PrefillSlicePlan> plan;
    // At least one fixed-size long slice every four contested turns.
    // Oldest waiting slice wins even when newer requests have smaller IDs.
    if (fairness && longs.empty()) fairness->consecutive_short = 0;
    if (!shorts.empty() && max_short_per_step > 0 &&
        (!fairness || fairness->consecutive_short < PrefillFairness::kMaxShortTurns)) {
        if (fairness && !longs.empty()) ++fairness->consecutive_short;
        // Dedicated short-prompt micro-turn: never slices or perturbs a long prompt's chunk boundary!
        int32_t admitted = 0;
        for (const auto& s : shorts) {
            if (admitted >= max_short_per_step) break;
            plan.push_back({s.request_id, s.remaining_tokens, true});
            ++admitted;
        }
        return plan;
    }

    if (!longs.empty()) {
        if (fairness) fairness->consecutive_short = 0;
        // Strict fixed even chunk size (or balanced final pair when tail_balance is enabled for this request)
        const bool req_tb = tail_balance && longs[0].allow_tail_balance;
        int32_t take = balanced_long_prefill_chunk(longs[0].remaining_tokens, fixed_long_chunk, req_tb);
        plan.push_back({longs[0].request_id, take, false});
    }
    return plan;
}

struct RamVoteResult {
    bool     can_boot                 = false;
    bool     admit_prefill_shared_rep = false;
    uint64_t worst_free_base_mib      = 0;
    uint64_t worst_free_repl_mib      = 0;
};

inline RamVoteResult vote_cluster_ram_floor(
    const uint64_t mem_avail_mib[kWorldSize],
    uint64_t base_need_mib,
    uint64_t prefill_shared_rep_mib,
    uint64_t hard_floor_mib = kHardMinFreeRamMiB
) {
    uint64_t min_avail = mem_avail_mib[0];
    for (int r = 1; r < kWorldSize; ++r) {
        if (mem_avail_mib[r] < min_avail) min_avail = mem_avail_mib[r];
    }
    RamVoteResult res;
    res.worst_free_base_mib = (min_avail > base_need_mib) ? (min_avail - base_need_mib) : 0;
    res.can_boot = (min_avail >= base_need_mib + hard_floor_mib);
    uint64_t repl_need = base_need_mib + prefill_shared_rep_mib;
    res.worst_free_repl_mib = (min_avail > repl_need) ? (min_avail - repl_need) : 0;
    res.admit_prefill_shared_rep = res.can_boot && (min_avail >= repl_need + hard_floor_mib);
    return res;
}

} // namespace ds41
