#pragma once
// DS41_FOLLOWUP_SHARED: the next turns of several cached chats run in one prefill pass (up to kMaxActiveRequests = 64 chats
// and kPrefillBatchMaxRows = 2,048 rows). Without it each continuation has a pass of its own, so concurrent follow-ups
// serialize behind each other.
//
// A shared pass runs the same prefill kernels as a continuation alone (force_prefill_class / per-slot SP indexer in
// forward_tokens), so outputs are bit-identical. make test-followup-shared-gpu verifies exactness through 2,048 rows.
// Rank 0 alone decides who shares; the other ranks run what the forward command says.
//
// Pure C++17 (no CUDA). Test: tests/test_followup_pass_host.cpp

#include "ds41_config.h"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::followup_pass {

// Rows of one pass, all chats together. Up to kPrefillBatchMaxRows (2,048); verified bit-exact by test-followup-shared-gpu.
inline constexpr int kMaxRows = ds41::kPrefillBatchMaxRows;
static_assert(kMaxRows <= ds41::kPrefillBatchMaxRows);
inline constexpr int kMaxChats = ds41::kMaxActiveRequests;
// A batch of new prompts with at most so many rows leaves the record that lets their first follow-ups continue.
inline constexpr int kRecordRows = kMaxRows;

// Pause-bounded row limits when at least one other chat is actively mid-decode:
//   - W <= 1 (1-node NVMe offload): 512 rows (matches decode_share::kWholeRows)
//   - W == 2 (2-node NVMe offload): 639 rows (strictly below the 640-row SP / workspace-loan reclaim cliff)
//   - W >= 3 (all experts resident): 1,024 rows (256 rows/rank at W=4)
// When no chat is actively mid-decode (burst TTFT across 4..64 chats), the full configured cap
// (up to kMaxRows = 2,048 rows) runs in one pass.
inline constexpr int kBesideAnswerMaxRowsTp1      = 512;
inline constexpr int kBesideAnswerMaxRowsTp2      = 639;
inline constexpr int kBesideAnswerMaxRowsResident = 1024;

inline constexpr int beside_answer_max_rows(int world_size) noexcept {
    if (world_size <= 1) return kBesideAnswerMaxRowsTp1;
    if (world_size == 2) return kBesideAnswerMaxRowsTp2;
    return kBesideAnswerMaxRowsResident;
}

inline constexpr int effective_max_rows(
    int configured_max_rows,
    int world_size,
    bool has_active_decoders
) noexcept {
    int cap = std::min(configured_max_rows, kMaxRows);
    if (cap < 1) cap = 1;
    if (has_active_decoders) {
        cap = std::min(cap, beside_answer_max_rows(world_size));
    }
    return cap;
}

// Group-boundary yield decision in the prefill group loop (`12_step_tp4.cuh`):
//   - Never yields before the first group of a step or when no live decoder currently exists
//     (so an idle burst whose first group hits EOS/terminal still runs its second idle group).
//   - When `share_on` (`DS41_DECODE_SHARE`) is on and live decoders exist, yields after group 0.
//   - When `followup_shared` (`DS41_FOLLOWUP_SHARED`) is on and live decoders exist:
//       * Yields after any executed follow-up group (`ran_followup_group`) before trailing
//         follow-up or ordinary groups so live decoders get a decode opportunity before more prefill.
//       * Yields before any subsequent follow-up group (`next_is_followup`) so it is replanned
//         under the active-decoder cap on the next step.
//       * If the step started idle (`!planned_for_active_decoders`) and the next group exceeds
//         `beside_cap` now that live decoders exist, yields so the untouched suffix is replanned.
inline constexpr bool should_yield_before_group(
    bool share_on,
    bool followup_shared,
    bool is_first_group,
    bool planned_for_active_decoders,
    bool has_live_decoders_now,
    bool ran_followup_group,
    bool next_is_followup,
    int  next_group_rows,
    int  beside_cap
) noexcept {
    if (is_first_group || !has_live_decoders_now) return false;
    if (share_on) return true;
    if (!followup_shared) return false;
    if (ran_followup_group) return true;
    if (next_is_followup) return true;
    if (!planned_for_active_decoders && next_group_rows > beside_cap) return true;
    return false;
}

// DS41_FOLLOWUP_SHARED (default 0): only "1" turns it on.
inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_FOLLOWUP_SHARED");
    return e && std::strcmp(e, "1") == 0;
}
// DS41_FOLLOWUP_SHARED_ROWS: a smaller limit than kMaxRows, for tests. Only rank 0 plans, so only rank 0 reads it. A pass that
// takes back the lent expert places (DS41_TP2_WS_LOAN) has more than 640 rows on one node and 640 or more, split, on two.
inline int max_rows_from_env() noexcept {
    const char* e = std::getenv("DS41_FOLLOWUP_SHARED_ROWS");
    const long v = e ? std::strtol(e, nullptr, 10) : 0;
    return v >= 4 && v < kMaxRows ? static_cast<int>(v) : kMaxRows;
}
// The ranks compare it at startup: in split passes it also selects the search over the cached keys.
inline constexpr uint64_t startup_tag(bool on) noexcept { return on ? 0x464F4C4C4F573031ULL : 0ULL; }

// Rows that a waiting request may put into a shared pass, 0 = it runs alone. `left`: rows to the end of its prompt.
// `first_chunk`: the rows of its first chunk. One that stops earlier crosses a cold chunk boundary and needs two chunks.
// A single row is not worth the special cases of a batch in which every chat has one.
inline constexpr int rows_to_share(bool micro_cont, bool text_only, bool internal, int left, int first_chunk) noexcept {
    return micro_cont && text_only && !internal && left >= 2 && first_chunk >= left ? left : 0;
}

// The chats that go with `leader`, the long prompt that the scheduler has chosen, are those that it would choose next. The
// first one that does not fit ends the list, so nobody is overtaken. rows_of(request_id) as rows_to_share().
template <class RowsOf>
void add_chats(std::vector<PrefillSlicePlan>& plan, std::vector<PrefillQueueItem> queue, int chunk_rows, int short_rows,
               PrefillFairness fairness, const PrefillOrder& order, int max_rows, RowsOf&& rows_of) {
    if (plan.size() != 1u || plan[0].is_short) return;
    int sum = rows_of(plan[0].request_id);
    if (sum <= 0 || sum != plan[0].chunk_tokens) return;
    max_rows = std::min(max_rows, kMaxRows);
    queue.erase(std::remove_if(queue.begin(), queue.end(), [&](const PrefillQueueItem& q) {
        return q.total_tokens <= short_rows || q.request_id == plan[0].request_id;
    }), queue.end());
    while (static_cast<int>(plan.size()) < kMaxChats && !queue.empty()) {
        const auto next = plan_interleaved_prefill(queue, chunk_rows, short_rows, /*max_short=*/0, &fairness, order);
        if (next.empty()) return;
        const int rows = rows_of(next[0].request_id);
        if (rows <= 0 || rows != next[0].chunk_tokens || sum + rows > max_rows) return;
        sum += rows;
        plan.push_back(next[0]);
        queue.erase(std::remove_if(queue.begin(), queue.end(), [&](const PrefillQueueItem& q) {
            return q.request_id == next[0].request_id;
        }), queue.end());
    }
}

// Joins neighbouring groups of one follow-up each. same(a, b): may these two requests run with one set of GLP vectors?
template <class RowsOf, class Same>
void join_groups(std::vector<PrefillBatchGroup>& groups, const std::vector<PrefillSlicePlan>& plan, int max_rows,
                 RowsOf&& rows_of, Same&& same) {
    max_rows = std::min(max_rows, kMaxRows);
    std::vector<PrefillBatchGroup> out;
    bool open = false; // out.back() consists of follow-ups
    for (const PrefillBatchGroup& g : groups) {
        const PrefillSlicePlan& p = plan[g.start_idx];
        const bool follow_up = g.count == 1u && rows_of(p.request_id) == p.chunk_tokens;
        if (open && follow_up && static_cast<int>(out.back().count) < kMaxChats && out.back().start_idx + out.back().count == g.start_idx &&
            out.back().total_tokens + g.total_tokens <= max_rows && same(plan[out.back().start_idx].request_id, p.request_id)) {
            ++out.back().count;
            out.back().total_tokens += g.total_tokens;
            out.back().is_batched = true;
        } else {
            out.push_back(g);
        }
        open = follow_up;
    }
    groups = std::move(out);
}

} // namespace ds41::followup_pass
