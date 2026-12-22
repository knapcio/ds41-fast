#pragma once

// ============================================================================
// include/ds41_dspark_adapt_blk.hpp — draft depth from recent acceptance
//
// Two independent switches, both on by default since v0.13.0 (off under DS41_CONC_UNIFY=0):
//   DS41_DSPARK_C8_ADAPT_BLK=1  C=8..16: one DSpark block of 3, 5 or 7 per step for the whole batch,
//                               instead of the fixed DS41_DSPARK_C16_BLK. From C=8 up, history copies
//                               may also use up to 8 tokens, whatever the block is.
//   DS41_DSPARK_C2_ADAPT_K7=1   C=2..7: a request that keeps accepting whole blocks drafts 7 tokens.
//
// Lossless: shared-Gumbel and greedy verification emit the target's own draw at every position,
// whatever was drafted. Exact Block/Token verification under BINV=1 never uses these policies,
// because its random stream depends on the depth. Rank 0 decides; the depth travels in the draft
// command and every rank derives the same block from it.
//
// The verify planner (ds41_profiled_budget.hpp) runs after the draft. It decides which drafted rows
// are verified, but it cannot give back the time a deeper draft has already cost.
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <cmath>

namespace ds41::adapt_blk {

inline constexpr int kShortBlk = 3;
inline constexpr int kMidBlk   = 5; // the block DSpark was trained on
inline constexpr int kLongBlk  = 7;
inline constexpr int kMaxCopy  = 8;

inline constexpr int kNarrowMinBatch = 2;
inline constexpr int kWideMinBatch   = 8;
// Above 16 requests the verify-row budget already holds the depth at 1 to 4.
inline constexpr int kWideMaxBatch = 16;
// The short QKV, output-projection and mHC paths of the draft body end at 128 rows.
inline constexpr int kMaxBodyRows = 128;

static_assert(kWideMaxBatch * kLongBlk <= kMaxBodyRows);
static_assert(kWideMaxBatch * (kLongBlk + 1) <= ds41::kMaxVerifyRows);
static_assert(kMaxBodyRows <= ds41::kDsparkRouterRows);

// Score = expected accepted run length, counted up to kMidBlk tokens.
inline constexpr float kStartScore = 1.5f;
inline constexpr float kWeight     = 0.2f;
inline constexpr float kMidScore   = 1.8f; // above: block 5
inline constexpr float kLongScore  = 3.0f; // above: block 7

inline float unit(float p) noexcept {
    return std::isfinite(p) ? std::max(0.0f, std::min(p, 1.0f)) : 0.0f;
}

// Accepted run of one step, corrected for what the step could not show. `survival[d]` is the planner's
// probability that drafts 0..d are all accepted, for all `drafted` tokens. A rejected row ends the run,
// so the count is exact. When every verified row was accepted the run is cut off by the budget or the
// block: the missing depths count with their probability given the accepted prefix. Without this a
// batch at block 3 never sees a run above 3 and stays there.
inline float expected_run(const float* survival, int drafted, int verified, int accepted) noexcept {
    if (!survival || drafted <= 0) return 0.0f;
    const int k = std::min(drafted, kMaxCopy);
    const int n = std::max(0, std::min(verified, k));
    const int a = std::max(0, std::min(accepted, n));
    if (a < n || n >= kMidBlk) return static_cast<float>(std::min(a, kMidBlk));
    const float base = n > 0 ? unit(survival[n - 1]) : 1.0f;
    if (base <= 1e-6f) return static_cast<float>(n);
    const float per_token = std::pow(unit(survival[k - 1]), 1.0f / static_cast<float>(k));
    float run = static_cast<float>(n);
    float s = base;
    for (int d = n; d < kMidBlk; ++d) {
        s = d < k ? std::min(s, unit(survival[d])) : s * per_token;
        run += s / base;
    }
    return run;
}

// Per-request state. Only this request's own verified steps enter it.
struct RunScore {
    float value = kStartScore;

    void observe(const float* survival, int drafted, int verified, int accepted) noexcept {
        if (!survival || drafted <= 0) return;
        value += kWeight * (expected_run(survival, drafted, verified, accepted) - value);
    }
};

// Every request at `depth` must fit with its root row, so no request loses its drafts to another one.
inline constexpr bool fits(int batch, int depth, int verify_limit, int draft_row_limit) noexcept {
    return batch > 0 && depth > 0 && batch * (depth + 1) <= verify_limit &&
           batch * depth <= draft_row_limit && batch * depth <= kMaxBodyRows;
}

// Block for a C=8..16 step. The draft cost follows the deepest request, so all requests share one block,
// chosen from their mean score. `configured_blk` (DS41_DSPARK_C16_BLK: 2, 3, or 0 for the standard 5)
// is the floor and the fallback; `max_blk` is the engine's draft limit.
inline constexpr int wide_block(float mean_score, int configured_blk, int max_blk, int batch,
                                int verify_limit, int draft_row_limit) noexcept {
    const int low = (configured_blk == 2 || configured_blk == kShortBlk) ? configured_blk : kMidBlk;
    if (batch < kWideMinBatch || batch > kWideMaxBatch) return low;
    if (mean_score > kLongScore && max_blk >= kLongBlk && fits(batch, kLongBlk, verify_limit, draft_row_limit)) {
        return kLongBlk;
    }
    if (mean_score > kMidScore && max_blk >= kMidBlk && fits(batch, kMidBlk, verify_limit, draft_row_limit)) {
        return kMidBlk;
    }
    return low;
}

// Depth of one request at C=2..7: 7 while its score stays high, else the current cap.
inline constexpr int narrow_depth(float score, int current_cap, int max_blk, int batch,
                                  int verify_limit, int draft_row_limit) noexcept {
    const bool promote = batch >= kNarrowMinBatch && batch < kWideMinBatch && current_cap >= kMidBlk &&
                         score > kLongScore && max_blk >= kLongBlk &&
                         fits(batch, kLongBlk, verify_limit, draft_row_limit);
    return promote ? std::max(current_cap, kLongBlk) : current_cap;
}

struct StepLimits {
    int batch           = 0;
    int depth_cap       = 0; // min(DS41_SPEC_K, B18 cap); below 5 it is an explicit limit and stays
    int max_depth       = 0; // DS41_DRAFT_MAX
    int configured_blk  = 0; // DS41_DSPARK_C16_BLK
    int verify_limit    = 0; // verify rows of one step
    int draft_row_limit = 0; // rows of one draft body
};

// Updates the depth cap of every request for this step and returns the short-block cap that still
// applies (0 = lifted). `score(i)` is request i's RunScore value.
template <typename ScoreAt>
inline int plan_depths(const StepLimits& in, ScoreAt&& score, int* caps) noexcept {
    if (in.batch < kNarrowMinBatch || in.batch > kWideMaxBatch || in.depth_cap < kMidBlk) return in.configured_blk;
    if (in.batch < kWideMinBatch) {
        for (int i = 0; i < in.batch; ++i) {
            caps[i] = narrow_depth(score(i), caps[i], in.max_depth, in.batch, in.verify_limit, in.draft_row_limit);
        }
        return in.configured_blk;
    }
    float sum = 0.0f;
    for (int i = 0; i < in.batch; ++i) sum += score(i);
    const int blk = wide_block(sum / static_cast<float>(in.batch), in.configured_blk, in.max_depth, in.batch,
                               in.verify_limit, in.draft_row_limit);
    if (blk < kMidBlk) return in.configured_blk;
    std::fill_n(caps, in.batch, blk);
    return 0;
}

// Longest history copy for one request. It costs no draft time, so the block does not limit it, only
// the verify rows left after `rows_used` and `rows_reserved` (roots and caps of the requests after it).
inline constexpr int copy_cap(int neural_cap, int verify_limit, int rows_used, int rows_reserved) noexcept {
    if (neural_cap <= 0) return 0;
    const int spare = verify_limit - rows_used - rows_reserved - 1; // 1 = this request's root
    return std::max(neural_cap, std::min(kMaxCopy, spare));
}

// Prior acceptance per copied token by matched suffix length, from a C=8 decode trace (7,080 matches
// in the requests' own output). The request's own copy history replaces it after a few copies.
inline constexpr float  kCopyPriorShort = 0.62f; // matched 4..7 tokens
inline constexpr float  kCopyPriorLong  = 0.72f; // matched 8 tokens or more
inline constexpr double kCopyPriorCount = 2.0;

// Probability that `depth` copied tokens are all accepted. `km` is the request's Kaplan-Meier survival
// at that depth over its last `history` copies.
inline float copy_survival(int depth, int match_len, double km, int history) noexcept {
    if (depth <= 0) return 1.0f;
    const double prior = std::pow(static_cast<double>(match_len >= 8 ? kCopyPriorLong : kCopyPriorShort), depth);
    const double n = std::max(0, history);
    return unit(static_cast<float>((kCopyPriorCount * prior + n * km) / (kCopyPriorCount + n)));
}

// Draft-cost factor of the verify planner, whose per-request cost was measured at block 5.
inline constexpr float draft_cost_scale(int body_blk, bool adaptive) noexcept {
    if (body_blk <= 0 || body_blk == kMidBlk || (body_blk > kMidBlk && !adaptive)) return 1.0f;
    return static_cast<float>(body_blk) / static_cast<float>(kMidBlk);
}

} // namespace ds41::adapt_blk
