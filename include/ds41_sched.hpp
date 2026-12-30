#pragma once
#include "ds41_config.h"
#include "ds41_kv_layout.hpp"
#include "ds41_ultralong_isolation.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
    const bool kv_ok = runtime.kv_pool().reset_slot(slot);
    runtime.clear_slot_state_fault(slot);
    runtime.reset_dspark_window_slot(slot);
    const bool hfd_ok = runtime.reset_hfd_slot(slot);
    return kv_ok && hfd_ok;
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
    bool sam_high_conf_run    = false, // true when prompt lookup matches >= 4 tokens with high hit EMA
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

// How the chunks of a long prompt differ from full ones and a rest, see next_long_chunk(). 0 = not at all.
struct ChunkRule {
    int32_t even_rows = 0; // DS41_PREFILL_EVEN_ROWS
    int32_t long_rows = 0; // DS41_PREFILL_LONG_ROWS
};

struct PrefillQueueItem {
    uint64_t request_id       = 0;
    int32_t  remaining_tokens = 0;
    int32_t  total_tokens     = 0;
    uint32_t wait_turns       = 0;
    // DS41_PREFIX_INFLIGHT_SHARE: rows this prompt still has to prefill until the nearest request
    // held for its prefix can resume, 0 = nobody waits for it. Held requests are never in the queue.
    int32_t  unblock_tokens   = 0;
    uint64_t arrival          = 0; // admission order (ActiveReq::admit_serial), smaller = earlier
    ChunkRule chunks{};            // for next_long_chunk()
    int32_t  place_tokens     = 0; // DS41_PREFIX_SPLIT: sorted as if this many rows were left, 0 = remaining_tokens
    int32_t  order_tokens() const noexcept { return place_tokens > 0 ? place_tokens : remaining_tokens; }
};

struct PrefillFairness {
    static constexpr int kMaxShortTurns = 3;
    int consecutive_short = 0;
};

// Order of the long prompts (rank 0 only; chunk sizes and boundaries never depend on it).
//   srtf = false: longest wait first, i.e. round-robin over waiting prompts within the same tier.
//   srtf = true:  shortest remaining prompt first. A prompt that others wait for (unblock_tokens)
//                 goes ahead of the ones nobody waits for, nearest release first: its chunks count
//                 for all of them. A prompt passed over for max_wait_turns planning turns (or
//                 max(32, max_wait_turns) for >256K prompts isolated in tier 1/2 behind <=64K chats
//                 or an active >256K prompt) promotes to tier 0 and goes ahead for one chunk,
//                 longest wait first, so with Q long prompts waiting each one gets a chunk within
//                 B + 4 * Q turns (4: short prompts may take three turns out of four).
// Ties: longer wait, then smaller request id.
//   tie_rows > 0 (srtf only): prompts within tie_rows rows of the shortest one count as equally long
//                 and run in arrival order. An exact comparison lets a prompt that is one token
//                 shorter pass one that came a second earlier: in the staggered C4 benchmark the
//                 third prompt (15,460 tokens) then waits for the whole prefill of the fourth
//                 (15,459). The cost: when two prompts swap places, the sum of their waits grows by
//                 their difference in length, at most tie_rows.
struct PrefillOrder {
    // Below about 16 turns, eight 100K prompts fall back towards round-robin; without any bound
    // their mean time to first token is only about 5% better (test_prefill_srtf_host's model).
    static constexpr uint32_t kMaxWaitTurns = 24;
    // Far below the 16K chunks that can run in pairs, see prefill_must_yield_after_chunk.
    static constexpr int32_t kMaxTieRows = 4096;
    bool     srtf           = false;
    uint32_t max_wait_turns = kMaxWaitTurns;
    int32_t  tie_rows       = 0;
    // One and two ranks with the experts on the drive: a step may run only the first group of its plan, because the prompt in
    // it is suspended between two layers or because of DS41_DECODE_SHARE, and some steps run none.
    bool     one_group      = false;
    // This step runs no prompt, so its queue is empty on purpose: it only decodes (hold_for_decode) or encodes images.
    bool     no_turn        = false;

    bool aged(const PrefillQueueItem& q) const noexcept { return srtf && q.wait_turns >= max_wait_turns; }

    // DS41_PREFILL_SRTF: unset, empty or "1" -> on, anything else -> round-robin.
    // DS41_PREFILL_SRTF_TIE_ROWS: rows, default 0 (exact comparison), at most kMaxTieRows.
    static PrefillOrder from_env() noexcept {
        const char* e = std::getenv("DS41_PREFILL_SRTF");
        PrefillOrder o;
        o.srtf = !e || !*e || std::strcmp(e, "1") == 0;
        if (const char* t = std::getenv("DS41_PREFILL_SRTF_TIE_ROWS"); t && *t) {
            char* end = nullptr;
            const long v = std::strtol(t, &end, 10);
            if (end != t && *end == '\0') o.tie_rows = static_cast<int32_t>(std::clamp<long>(v, 0, kMaxTieRows));
        }
        return o;
    }
};

// Once per step that encodes no images. `held` counts the decode-only steps in a row, which come before the turn of a long
// prompt when the answers have little in reserve. `suspended`: a chunk that stopped between two layers goes on, so nobody else
// starts. In both cases the queue is empty on purpose and the turns of the short prompts stay counted: otherwise three of
// them go first again, the count starts again, and with short prompts always waiting the long one never runs.
inline void note_prefill_hold(bool hold, bool suspended, int& held, PrefillOrder& order) noexcept {
    held = hold ? held + 1 : 0;
    if (hold || suspended) order.no_turn = true;
}

// Index of the prompt that runs next in `longs`, which is sorted by PrefillOrder's exact rules.
// Aged prompts and prompts that others wait for keep their place in front.
inline size_t first_long_prompt(const std::vector<PrefillQueueItem>& longs, const PrefillOrder& order) noexcept {
    size_t best = 0;
    if (!order.srtf || order.tie_rows <= 0 || longs.empty() || order.aged(longs[0]) || longs[0].unblock_tokens > 0) return best;
    const bool ul0 = ultralong::is_ultralong(longs[0].total_tokens);
    const bool inprog0 = ultralong::is_in_progress_ultralong(longs[0].total_tokens, longs[0].remaining_tokens);
    for (size_t i = 1; i < longs.size(); ++i) {
        if (longs[i].order_tokens() - longs[0].order_tokens() > order.tie_rows) break; // sorted by it
        // Never swap across ultra-long isolation tiers (e.g. an unstarted >256K peer behind an in-progress >256K).
        if (ul0 != ultralong::is_ultralong(longs[i].total_tokens)) break;
        if (inprog0 && longs[i].remaining_tokens >= longs[i].total_tokens) break;
        if (longs[i].arrival < longs[best].arrival) best = i;
    }
    return best;
}

struct PrefillSlicePlan {
    uint64_t request_id   = 0;
    int32_t  chunk_tokens = 0;
    bool     is_short     = false;
};

// Deterministic multi-request prefill slice grouper.
// Packs consecutive short prefill slices (each <= max_slice_tokens, combined <= max_batch_tokens)
// into a single batched `forward_tokens` call so C16 bursts execute 1x 40-layer pass instead of 16x!
// Single-slot slices and >max_slice_tokens chunks remain on the exact single-slot CED path.
struct PrefillBatchGroup {
    size_t start_idx    = 0;
    size_t count        = 0;
    int    total_tokens = 0;
    bool   is_batched   = false;
};

inline std::vector<PrefillBatchGroup> group_prefill_slices(
    const std::vector<ds41::PrefillSlicePlan>& pf_plan,
    int max_prefill_chunk,
    bool batch_prefill_enabled,
    int max_batch_tokens = kPrefillBatchMaxRows,
    int max_slice_tokens = 512,
    const std::vector<uint8_t>* solo = nullptr, // solo[i] != 0: slice i is never batched
    bool batch_invariant = true,
    const std::vector<uint8_t>* batch_class = nullptr // optional per-slice compatibility class (only equal classes pack)
) {
    const auto is_solo = [&](size_t k) { return solo != nullptr && k < solo->size() && (*solo)[k] != 0u; };
    const auto same_class = [&](size_t a, size_t b) {
        if (!batch_class) return true;
        const uint8_t ca = a < batch_class->size() ? (*batch_class)[a] : 0u;
        const uint8_t cb = b < batch_class->size() ? (*batch_class)[b] : 0u;
        return ca == cb;
    };
    std::vector<PrefillBatchGroup> groups;
    const size_t n = pf_plan.size();
    if (n == 0u || max_prefill_chunk <= 0) return groups;

    // A mixed group must use the same BINV kernel class as each solo slice: the runtime runs that
    // class on up to kPrefillBatchMaxRows rows, without SP below kSpMinRows rows and with SP above.
    if (batch_invariant) max_batch_tokens = std::min(max_batch_tokens, kPrefillBatchMaxRows);
    const int eff_batch_cap = std::min(max_prefill_chunk, std::max(1, max_batch_tokens));
    const int eff_slice_cap = std::min(eff_batch_cap, std::max(1, max_slice_tokens));

    size_t i = 0u;
    while (i < n) {
        const int c0 = std::min(pf_plan[i].chunk_tokens, max_prefill_chunk);
        if (c0 <= 0) {
            ++i;
            continue;
        }
        if (!batch_prefill_enabled || c0 > eff_slice_cap || is_solo(i)) {
            groups.push_back({i, 1u, c0, false});
            ++i;
            continue;
        }
        size_t j = i + 1u;
        int sum = c0;
        while (j < n) {
            const int cj = std::min(pf_plan[j].chunk_tokens, max_prefill_chunk);
            if (cj <= 0) break;
            if (cj > eff_slice_cap || cj > eff_batch_cap - sum || is_solo(j) || !same_class(i, j)) break;
            sum += cj;
            ++j;
        }
        const size_t cnt = j - i;
        groups.push_back({i, cnt, sum, cnt > 1u});
        i = j;
    }
    return groups;
}

// May the next group of a step's plan start? Not behind a chunk that stopped between two layers (DS41_PREFILL_SLICE): the
// engine keeps the state of one suspended chunk, so a second forward would overwrite it. The prompts of the groups that are
// left out stay in the queue. Only short prompts have several groups in a plan, and with NVMe offload a short one has up to
// 2,048 tokens, enough to be cut.
inline constexpr bool prefill_group_may_start(bool chunk_suspended) noexcept { return !chunk_suspended; }

inline constexpr bool worker_is_prefill(uint32_t prompt_total_len, bool prefill_head) noexcept {
    return prompt_total_len != 0u || prefill_head;
}

// Shared short-prompt classification and effective chunk geometry used across
// interleaved prefill scheduling, Engram lookahead, and prompt-logprob scoring.
inline int32_t prefill_short_prompt_threshold(bool batch_prefill_enabled) noexcept {
    return batch_prefill_enabled ? 512 : 256;
}

inline bool is_short_prefill_prompt(int32_t total_tokens, bool batch_prefill_enabled) noexcept {
    return total_tokens <= prefill_short_prompt_threshold(batch_prefill_enabled);
}

inline int32_t effective_prefill_chunk_cap(int32_t max_chunk, bool is_short) noexcept {
    if (max_chunk <= 1) return 1;
    return is_short ? max_chunk : ((max_chunk / 2) * 2);
}

// Two nodes read about the same experts from the SSD for a short chunk as for a full one. Below about 10,000 rows the GPU
// is done first and waits for the drive.
inline constexpr int32_t kPrefillEvenRowsTp2 = 10240;

// DS41_PREFILL_EVEN_ROWS=<rows>, 0 = off: see next_long_chunk(). Two nodes only, unset or 1 takes the measured value.
// `full_only`: DS41_PREFIX_RESUME=1 keeps what full chunks have written and has to end its first chunk where one ends.
inline int32_t prefill_even_rows(const char* v, int world_size, bool full_only = false) noexcept {
    if (world_size != 2 || full_only) return 0;
    const int rows = v && v[0] != '\0' ? std::atoi(v) : 1;
    return rows == 1 ? kPrefillEvenRowsTp2 : std::clamp(rows, 0, 16384);
}

// MiB that a start still takes after it has picked chunks of `rows`: buffers for each row, and with three and four nodes also
// all that comes later whatever the free memory is (one and two nodes check that part themselves): first pages of the
// context memory, drafter, packed copies, images. The Engram cache is not in it, it takes what is left. The rest adds up
// the known buffers. A start can need more, but one that fits must not get smaller chunks, they read long prompts slower.
inline constexpr size_t chunk_start_mib(int world_size, int32_t rows) noexcept {
    const double per_row = world_size == 1 ? 0.28 : 0.215; // one node has all 64 heads: larger Q, O and mHC buffers
    const size_t rest    = world_size == 3 ? 2150u : world_size == 4 ? 1800u : 0u;
    return static_cast<size_t>(static_cast<double>(rows) * per_row + 64.0) + rest;
}

// DS41_PREFILL_LONG_ROWS=<rows>, 0 = off, unset or 1 = the longest: see next_long_chunk(). Two nodes only, and only with full
// chunks of the usual size.
inline int32_t prefill_long_rows(const char* v, int world_size, int32_t chunk) noexcept {
    if (world_size != 2 || chunk != 16384) return 0;
    const int rows = v && v[0] != '\0' ? std::atoi(v) : 1;
    const int32_t most = (rows == 1 ? kLongChunkRows : std::clamp(rows, 0, kLongChunkRows)) / 128 * 128;
    return most > chunk ? most : 0;
}

// Longer chunks run only with the shipped value of every setting that they rest on, unset or written out. The first three
// lines let a row get the same bits in chunks of all lengths, the fourth keeps the buffers as small as they were measured,
// the fifth needs full chunks. The last is set by the launcher: with a fixed number of experts, which is also what unset
// means, nothing makes room for the larger buffers, and a start that just fitted would fail. Known before the ranks agree on the size, so nobody makes room for chunks that never come.
struct LongChunkSetting {
    const char* name;
    const char* shipped; // with two nodes
    bool        unset_ok = true;
};
inline constexpr LongChunkSetting kLongChunkSettings[] = {
    {"DS41_BATCH_INVARIANT_EXACT", "1"}, {"DS41_SP_PREFILL", "1"}, {"DS41_SP_MIN_M", "640"},
    {"DS41_PREFIX_CLASS_MIN_M", "1025"},
    {"DS41_CED_PREFILL", "1"}, {"DS41_CED_EXACT_TRIM", "1"},
    {"DS41_PF_SCRATCH", "1"}, {"DS41_SCRATCH_FIT", "1"}, {"DS41_PREFILL_SHARED", "0"},
    {"DS41_PREFIX_RESUME", "2"}, {"DS41_TP2_PREFILL_LAYER_MAJOR", "0"}, {"DS41_TP2_LAYER_MAJOR", "0"},
    {"DS41_TP2_AVG_CAP", "auto", false},
};
// The first setting with another value, null if there is none.
inline const char* long_chunk_blocker() noexcept {
    for (const auto& s : kLongChunkSettings) {
        const char* v = std::getenv(s.name);
        if (v == nullptr || v[0] == '\0' ? !s.unset_ok : std::strcmp(v, s.shipped) != 0) return s.name;
    }
    return nullptr;
}

// So many chunks at the end of a prompt may be longer than a full one. On two nodes with 128K to 256K tokens a chunk that
// starts between two multiples of a full one took about 20 to 50 ms more, so those before stay full.
inline constexpr int32_t kLongChunksAtEnd = 3;

// Rows of the next chunk of a long prompt that has `remaining` rows left. Every chunk reads the experts again, so if the
// last one, two or three chunks can take in the rest behind the full ones with up to `long_rows` rows each, they do, as few
// as possible and even. Otherwise, if the rest is shorter than `even_rows`, all rows go into the same number of even
// chunks, unless those would be shorter than that as well.
// That leaves the bits alone: from DS41_PREFIX_CLASS_MIN_M rows on the kernels give a row the same bits in every chunk,
// which prefix resume rests on as well (ds41_prefix_resume.hpp). A shorter rest stays as it is.
// The result depends on the prompt and the rule alone.
inline int32_t next_long_chunk(int32_t remaining, int32_t chunk, const ChunkRule& rule) noexcept {
    constexpr int32_t kGranule = 128, kMinRest = 1025;
    if (remaining <= chunk) return remaining;
    const int32_t n = (remaining + chunk - 1) / chunk;
    const int32_t rest = remaining - (n - 1) * chunk;
    if (rule.long_rows > chunk) {
        const int32_t more = rule.long_rows - chunk, last = (rest + more - 1) / more; // longer chunks that take in the rest
        if (last <= std::min(n - 1, kLongChunksAtEnd)) {
            if (last < n - 1) return chunk;
            return last == 1 ? remaining : std::min(rule.long_rows, ((remaining + last - 1) / last + kGranule - 1) / kGranule * kGranule);
        }
    }
    const int32_t even = std::min(chunk, (remaining / n + kGranule - 1) / kGranule * kGranule);
    return rest >= rule.even_rows || rest < kMinRest || even < rule.even_rows ? chunk : even;
}
// Is that a full chunk or the last one? Only such a chunk goes into a pass with those of other prompts, which takes no others
// (DS41_PREFILL_SHARED). So a prompt has the same chunks in a pass as alone. `cap`: the most rows beside an answer.
inline bool next_chunk_is_usual(int32_t remaining, int32_t chunk, const ChunkRule& rule, int32_t cap = INT32_MAX) noexcept {
    const int32_t alone = next_long_chunk(remaining, effective_prefill_chunk_cap(chunk, /*is_short=*/false), rule);
    return std::min(alone, cap) == std::min(remaining, chunk);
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
    PrefillOrder order = {}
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
    // When some have to wait, newer prompts with smaller IDs must not keep passing them.
    const bool by_arrival = order.one_group || (max_short_per_step > 0 && shorts.size() > static_cast<size_t>(max_short_per_step));
    std::sort(shorts.begin(), shorts.end(), [&](const auto& a, const auto& b) {
        return by_arrival && a.arrival != b.arrival ? a.arrival < b.arrival : by_id(a, b);
    });
    bool has_active_ul = false;
    bool has_interactive_long = false;
    for (const auto& q : longs) {
        if (ultralong::is_in_progress_ultralong(q.total_tokens, q.remaining_tokens)) has_active_ul = true;
        if (ultralong::is_interactive(q.total_tokens)) has_interactive_long = true;
    }
    auto tier_of = [&](const PrefillQueueItem& q) noexcept -> int {
        return ultralong::priority_tier(
            q.total_tokens, q.remaining_tokens, q.wait_turns, q.unblock_tokens,
            has_active_ul, has_interactive_long, order.max_wait_turns);
    };
    std::sort(longs.begin(), longs.end(), [&](const auto& a, const auto& b) {
        const int ta = tier_of(a), tb = tier_of(b);
        if (ta != tb) return ta < tb;
        if (order.srtf) {
            const bool aged_a = order.aged(a), aged_b = order.aged(b);
            if (aged_a != aged_b) return aged_a;
            if (!aged_a) {
                const bool lead_a = a.unblock_tokens > 0, lead_b = b.unblock_tokens > 0;
                if (lead_a != lead_b) return lead_a;
                if (a.unblock_tokens != b.unblock_tokens) return a.unblock_tokens < b.unblock_tokens;
                if (a.order_tokens() != b.order_tokens()) return a.order_tokens() < b.order_tokens();
            }
        }
        if (a.wait_turns != b.wait_turns) return a.wait_turns > b.wait_turns;
        return by_id(a, b);
    });

    std::vector<PrefillSlicePlan> plan;
    // At least one fixed-size long slice every four contested turns.
    // Which long prompt gets it is PrefillOrder's decision; newer requests may have smaller IDs.
    // With one_group an empty queue is no turn: a step that only decodes, or goes on with a suspended chunk, leaves it empty.
    if (fairness && longs.empty() && !((order.one_group || order.no_turn) && shorts.empty())) fairness->consecutive_short = 0;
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
        // Strict fixed even chunk size (without a rule only the final tail can be < fixed_long_chunk)
        int32_t aligned_chunk = effective_prefill_chunk_cap(fixed_long_chunk, /*is_short=*/false);
        const PrefillQueueItem& next = longs[first_long_prompt(longs, order)];
        int32_t take = next_long_chunk(next.remaining_tokens, aligned_chunk, next.chunks);
        plan.push_back({next.request_id, take, false});
    }
    return plan;
}

// Must the chosen long prompt `id` leave the next chunk boundary to other prompts? A paired 32K
// prefill runs two chunks as one unit. Round-robin always switches. Shortest-first would pick the
// same prompt again, except when a short prompt waits, `id` runs on its age alone, or another
// prompt's wait bound expires at that boundary. In both orders a request held for `id` that can
// resume after this chunk of `chunk_tokens` rows gets the boundary.
// PrefillOrder::tie_rows changes nothing here: an earlier prompt that ties with `id` after the chunk
// is shorter than `id` was before it (tie_rows < a paired chunk), so it tied then too and would have
// run.
inline bool prefill_must_yield_after_chunk(const std::vector<PrefillQueueItem>& queue, uint64_t id,
                                           int32_t short_thresh, const PrefillOrder& order,
                                           int32_t chunk_tokens) noexcept {
    bool id_is_ultralong = false;
    for (const auto& q : queue) {
        if (q.request_id == id && q.remaining_tokens > 0) {
            id_is_ultralong = ultralong::is_ultralong(q.total_tokens);
            break;
        }
    }
    for (const auto& q : queue) {
        if (q.remaining_tokens <= 0) continue;
        if (q.request_id == id) {
            if (order.aged(q) && queue.size() > 1u) return true;
            if (q.unblock_tokens > 0 && q.unblock_tokens <= chunk_tokens) return true;
            continue;
        }
        if (id_is_ultralong && ultralong::is_interactive(q.total_tokens)) return true;
        if (!order.srtf || q.total_tokens <= short_thresh ||
            ultralong::saturating_add_u32(q.wait_turns, 1u) >= order.max_wait_turns) return true;
    }
    return false;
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
