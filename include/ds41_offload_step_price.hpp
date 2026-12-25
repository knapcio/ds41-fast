#pragma once

// What a decode step costs while a part of the routed experts is on NVMe (one or two ranks).
//
// One table for all planners of drafts: the governor (ds41_tp2_dynamic_k.hpp), the knapsack of several requests
// (ds41_tp2_knapsack_k.hpp) and, where `kBudgetPrices` is set, the row budget (ds41_profiled_budget.hpp). They share one
// formula, KnapsackKAllocator::ver_ms_at(). A price decides which drafts a step verifies, so it changes the speed and
// never a token. Nothing here reads a clock.

#include "ds41_nvme_offload_spec.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ds41::offload_price {

// Milliseconds. The time of the experts themselves comes on top: it follows from their number and the bandwidths.
struct StepPrice {
    double layer_ms       = 0.62;  // per layer: attention, mHC, router, shared expert and a share of the LM head
    double row_ms         = 0.008; // per layer and verified row
    double draft_pass_ms  = 0.0;   // one pass of the drafter, whatever its depth
    double draft_depth_ms = 0.52;  // per depth of the pass
    double draft_token_ms = 0.16;  // per drafted token
    double read_share     = 1.0;   // part of the uncovered read time that a layer really waits
    double read_skew      = 0.08;  // growth of that wait per cold expert above kSkewFreeColds, at 4 or more requests
    double score_skew     = 0.0;   // the same as a cut of the score, for the governor

    double draft_ms(uint32_t requests, uint32_t depth) const noexcept {
        if (requests == 0u || depth == 0u) return 0.0;
        return draft_pass_ms + static_cast<double>(depth) * (draft_depth_ms + draft_token_ms * static_cast<double>(requests));
    }
};

// Cold experts per layer that the reads of one layer hide behind its resident experts.
inline constexpr double kSkewFreeColds = 2.5;

// Two ranks: calibrated on GB10 TP=2 (M=6 about 62 ms from RAM, M=24 118 ms, M=48 168 ms). The skew stands for the wait
// for the slower drive.
inline constexpr StepPrice kTwoRankUniform{0.72, 0.008, 0.0, 0.52, 0.16, 1.0, 0.0, 0.06};
inline constexpr StepPrice kTwoRankEach{0.62, 0.008, 0.0, 0.52, 0.16, 1.0, 0.08, 0.0};

struct PlannerPrices {
    StepPrice lone    = kTwoRankUniform; // governor, one request
    StepPrice uniform = kTwoRankUniform; // governor, several requests
    StepPrice each    = kTwoRankEach;    // knapsack and row budget, several requests
};

// One rank, several requests. No second drive to wait for, and a pass of the drafter costs about the same at any depth.
// First estimate from stage profiles; used only with bit 1 of DS41_OFFLOAD_ROW_PLAN.
inline constexpr StepPrice kOneRankGroup{1.05, 0.02, 6.0, 0.25, 0.05, 0.6, 0.0, 0.0};

// DS41_OFFLOAD_ROW_PLAN, how a step of several requests plans its drafts. Sum of
//   1 = the prices of kOneRankGroup for the governor and the knapsack (one rank only)
//   2 = the row budget uses the prices of the knapsack instead of the table of four ranks
//   4 = when the plan drafts at all, every request drafts to its full depth and the row budget picks the rows
//   8 = above kWideRequests requests, no more rows than kNarrowRows or the requests themselves (one rank only)
inline constexpr unsigned kGroupPrices  = 1u;
inline constexpr unsigned kBudgetPrices = 2u;
inline constexpr unsigned kDraftDeep    = 4u;
inline constexpr unsigned kNarrowMany   = 8u;

inline constexpr uint32_t kWideRequests = 6u;
inline constexpr uint32_t kNarrowRows   = 8u;

// Rows of the split decode path that the planners may fill in a step of `requests`. `split_rows`: what the path holds, 0 =
// no split path. Only the planners see the smaller number, so a step may still use the whole path.
inline uint32_t planned_row_limit(int world_size, unsigned row_plan, uint32_t requests, uint32_t split_rows) noexcept {
    if (world_size != 1 || (row_plan & kNarrowMany) == 0u || requests <= kWideRequests || requests > split_rows) return split_rows;
    return std::min(split_rows, std::max(kNarrowRows, requests));
}

inline unsigned row_plan_from_env(int world_size) noexcept {
    const unsigned def = 0u;
    const char* v = std::getenv("DS41_OFFLOAD_ROW_PLAN");
    if (!ds41::tp::uses_nvme_offload(world_size)) return 0u;
    if (!v || !*v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return (end == v || *end != '\0' || x < 0 || x > 15) ? def : static_cast<unsigned>(x);
}

inline PlannerPrices for_world(int world_size, unsigned row_plan) noexcept {
    PlannerPrices p{};
    if (world_size != 1) return p;
    p.lone.layer_ms *= ds41::tp3_cost::offload_scale(1).ram.first_row / ds41::tp3_cost::offload_scale(2).ram.first_row;
    p.uniform = p.lone;
    if ((row_plan & kGroupPrices) != 0u) {
        p.uniform = p.each = kOneRankGroup;
    }
    return p;
}

} // namespace ds41::offload_price
