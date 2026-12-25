#pragma once

// Planner prices at three ranks (DS41_TP3_COST_SCALE=1, default off).
//
// The built-in step times of the draft planners were measured on four ranks. On three, a rank holds
// 4/3 of the experts and the vocabulary and up to 3/2 of the attention heads, so a row costs more in
// proportion than the fixed part of a step. The factors below come from scaling the four-rank stage
// medians by those widths. They are an estimate: no three-rank step has been timed yet.
//
// Once it has, the measured values belong in DS41_C1_TREE_COST_V2_MS, DS41_C1_TREE_V2_SIBLING_MS,
// DS41_C1_TREE_V2_CONT_MS, DS41_C1_TREE_FLOOR_MS and its neighbours, and DS41_PROFILED_BUDGET_TABLE.
// Those replace a scaled price just as they replace a built-in one. Prices only choose which drafts to
// verify, so they change the speed and never a token.

#include "ds41_nvme_offload_spec.hpp"

#include <cstdlib>
#include <cstring>

namespace ds41::tp3_cost {

struct Scale {
    double first_row = 1.0; // a step that verifies one row
    double more_rows = 1.0; // what each further row adds
    double expert    = 1.0; // an extra routed expert, and so a sibling or continuation row
    double context   = 1.0; // what a longer KV cache adds

    constexpr bool on() const noexcept { return first_row != 1.0; }
    constexpr double step(double ms, double one_row_ms) const noexcept {
        return on() ? one_row_ms * first_row + (ms - one_row_ms) * more_rows : ms;
    }
};

inline constexpr Scale kThreeRanks{1.2, 1.4, 4.0 / 3.0, 1.5};

// Planner prices for the worlds that keep a part of the routed experts on NVMe (one or two ranks).
//
// The price of a row has a part for RAM work and a part that grows with the lockstep miss rate `p_cold`.
// Nothing here reads a clock, so all ranks get the same numbers.
//
//   Two ranks: calibrated for the cudaMalloc hot tier (~234.5 GB/s).
//     p_cold = 0.00: M=1 ~32.6 ms, further row ~3.2 ms, sibling ~2.67 ms
//     p_cold = 0.02: M=1 ~34.7 ms, further row ~4.1 ms, sibling ~3.31 ms
//     p_cold = 0.10: M=1 ~43.1 ms, further row ~7.5 ms, sibling ~5.87 ms
//
//   One rank: an estimate from the two-rank numbers, not timed yet.
//     RAM part: a rank's share of the dense and expert bytes is 1/W, so a step time is a + b/W. The four-
//     and two-rank prices fix a and b, and W=1 lies three times as far from W=4 as W=2 does.
//     NVMe part: a miss reads 18 MiB instead of 9 MiB from the same drive (1.66 ms instead of 0.83 ms at
//     11.4 GB/s), so each slope doubles.
struct OffloadScale {
    Scale  ram;                       // p_cold = 0
    double first_row_per_miss = 0.0;  // added to the factors of `ram` per unit of p_cold
    double more_rows_per_miss = 0.0;
    double expert_per_miss    = 0.0;
    double init_p_cold        = 0.0;  // assumed miss rate until the first step has been counted
};

inline constexpr double one_rank_factor(double two_ranks) noexcept { return 1.0 + 3.0 * (two_ranks - 1.0); }

inline constexpr OffloadScale kTwoRankOffload{{1.55, 1.50, 1.50, 1.50}, 5.0, 20.0, 18.0, 0.02};
// 130 of 384 resident experts miss about three times as often as 267 (Zipf exponent 1.3, which gives
// the 2% of two ranks).
inline constexpr OffloadScale kOneRankOffload{
    {one_rank_factor(1.55), one_rank_factor(1.50), one_rank_factor(1.50), one_rank_factor(1.50)},
    10.0, 40.0, 36.0, 0.06};

inline constexpr const OffloadScale& offload_scale(int world_size) noexcept {
    return world_size == 1 ? kOneRankOffload : kTwoRankOffload;
}

// The same for a step with ONE stream, from the step times of single streams on one and two Sparks. Only the RAM part
// differs: a further row costs more against the first one than the estimates above say. The closed loop of the tree
// planner divides by its own prices, so it cancels a wrong level but not a wrong ratio, and rows looked too cheap.
//   Two ranks, p_cold = 0.005: M=1 ~35.8 ms, further row ~5.1 ms, sibling ~3.9 ms
//   One rank,  p_cold = 0.06:  M=1 ~75.6 ms, further row ~18.6 ms, sibling ~12.2 ms
// The planners of several requests keep the table above, they have not been timed again. DS41_STREAM_PRICES=0 gives it
// back to one stream too, together with the dead-row limit (DS41_TP2_DEAD_ROWS_TAU).
inline constexpr OffloadScale kTwoRankStream{{1.68, 2.45, 2.10, 1.50}, 5.0, 20.0, 18.0, 0.02};
inline constexpr OffloadScale kOneRankStream{{3.00, 7.00, 4.70, 2.50}, 10.0, 40.0, 36.0, 0.06};

inline constexpr const OffloadScale& stream_scale(int world_size) noexcept {
    return world_size == 1 ? kOneRankStream : kTwoRankStream;
}

inline Scale scale_at(const OffloadScale& o, double p_cold) noexcept {
    const double pc = (p_cold > 0.0) ? (p_cold < 0.50 ? p_cold : 0.50) : 0.0;
    return Scale{
        o.ram.first_row + o.first_row_per_miss * pc,
        o.ram.more_rows + o.more_rows_per_miss * pc,
        o.ram.expert + o.expert_per_miss * pc,
        o.ram.context,
    };
}

inline Scale offload_scale_for_p_cold(int world_size, double p_cold) noexcept {
    return scale_at(offload_scale(world_size), p_cold);
}

// On by default for one and two ranks with NVMe offload. DS41_TP2_COST_SCALE=0 turns it off.
inline bool offload_scale_enabled(int world_size) noexcept {
    const char* v = std::getenv("DS41_TP2_COST_SCALE");
    return ds41::tp::uses_nvme_offload(world_size) && !(v && *v && std::strcmp(v, "0") == 0);
}

inline Scale offload_scale_from_env(int world_size, bool offload, double p_cold) noexcept {
    return offload && offload_scale_enabled(world_size) ? offload_scale_for_p_cold(world_size, p_cold) : Scale{};
}

// Highest temperature at which the confidence rules of the draft tree (DualConf, C2T) apply unless their own
// *_MAX_TEMP says otherwise. The cap keeps T=1 prose out, where a draft row costs four ranks next to nothing.
// On one rank every row can bring NVMe reads, so T=1 is in. Speed only, never tokens.
inline double draft_conf_max_temp(int world_size, double max_temp) noexcept {
    return world_size == 1 && offload_scale_enabled(world_size) && max_temp < 1.0 ? 1.0 : max_temp;
}

inline Scale offload_scale_from_env(int world_size) noexcept {
    return offload_scale_from_env(world_size, true, offload_scale(world_size).init_p_cold);
}

// The former names.
inline Scale tp2_scale_for_p_cold(double p_cold) noexcept { return offload_scale_for_p_cold(2, p_cold); }
inline Scale tp2_scale_from_env(int world_size, bool offload = true, double p_cold = 0.02) noexcept {
    return offload_scale_from_env(world_size, offload, p_cold);
}

inline Scale from_env(int world) noexcept {
    const char* v = std::getenv("DS41_TP3_COST_SCALE");
    return world == 3 && v && std::strcmp(v, "1") == 0 ? kThreeRanks : Scale{};
}

// DS41_C1_K8_UNLOCK_TP3 (default on, two or three ranks): lets a single stream verify eight drafts.
//
// K=8 has to beat K=7 by 5% until one K=8 step has run, and only a K=8 step counts as that trial. The
// built-in M=9 price is a cautious guess that caps the gain near 1-2%, so the trial never comes. At two
// or three ranks M=9 costs 3.5% more than M=8, so K=8 competes with K=7 on equal terms. Four ranks keep
// the guess and the 5%. A price in DS41_C1_TREE_COST_V2_MS wins.
inline constexpr double kM9OverM8 = 36.10 / 34.87;

inline bool k8_unlock_from_env(int world) noexcept {
    const char* v = std::getenv("DS41_C1_K8_UNLOCK_TP3");
    return (world == 2 || world == 3) && (!v || !*v || std::strcmp(v, "1") == 0);
}

} // namespace ds41::tp3_cost
