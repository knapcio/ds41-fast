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

// Post-Wave-A TP=2 GB10 NVMe-aware deterministic cost scale (world == 2 with NVMe offload).
// Recalibrated for Mode A cudaMalloc hot tier (~234.5 GB/s instead of slow Mode B host mapping).
// Derived strictly from deterministic lockstep `p_cold` (ZERO wall-clock timings, BINV=1 safe!):
//   p_cold = 0.00 (all-RAM TP=2): M=1 ~32.6 ms, marginal row ~3.2 ms, sibling ~2.67 ms
//   p_cold = 0.02 (warm):         M=1 ~34.7 ms, marginal row ~4.1 ms, sibling ~3.31 ms
//   p_cold = 0.05 (prose):        M=1 ~37.8 ms, marginal row ~5.4 ms, sibling ~4.27 ms
//   p_cold = 0.10 (cold spike):   M=1 ~43.1 ms, marginal row ~7.5 ms, sibling ~5.87 ms
inline constexpr Scale kTwoRanksBase{1.55, 1.50, 1.50, 1.50};

inline Scale tp2_scale_for_p_cold(double p_cold) noexcept {
    const double pc = (p_cold > 0.0) ? (p_cold < 0.50 ? p_cold : 0.50) : 0.0;
    return Scale{
        1.55 + 5.0 * pc,
        1.50 + 20.0 * pc,
        1.50 + 18.0 * pc,
        1.50,
    };
}

// Opt-out via DS41_TP2_COST_SCALE=0 (default ON when world == 2 && tp2_offload).
inline Scale tp2_scale_from_env(int world, bool tp2_offload = true, double p_cold = 0.02) noexcept {
    if (world != 2 || !tp2_offload) return Scale{};
    if (const char* v = std::getenv("DS41_TP2_COST_SCALE"); v && *v && std::strcmp(v, "0") == 0) {
        return Scale{};
    }
    return tp2_scale_for_p_cold(p_cold);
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
