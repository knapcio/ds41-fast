#pragma once
// ============================================================================
// include/ds41_c1_dinkelbach.hpp — Pass 15L Strictly Causal C1 Joint
//   Dinkelbach Dynamic-K + Selective 1-Row Fork Planner (100% Lossless / TVD=0)
//
// Namespace: ds41::c1_dink
//
// This is the optional ConfHead controller, NOT the default C1 renewal
// tree. Both can use the Pass 36C prose prices below. Keep the Pass 20C
// factory for existing callers. BINV planning never consumes wall time.
//
// Lossless & Causality Guarantees:
//   1. 100% Strictly Causal: consumes ONLY pre-target-forward inputs:
//        - `draft_confs[0..K_max-1]` from Pass 15F ConfHead
//        - optional `(p1, p2, sib_tok)` from DSpark top-2 draft distribution
//        - `C1StepTimeModel` calibrated from past completed steps only
//      NEVER inspects target logits, target samples, or verification uniforms.
//   2. 100% Lossless (`TVD = 0`): pruning a suffix of draft rows `k* <= K_max`
//      and/or selecting a causal 1-row fork depth `j* < k*` preserves the exact
//      target distribution under greedy (`T == 0`), TokenVerify, BlockVerify,
//      and Selective 1-Row Fork-Verify.
//   3. Zero Regression on High-Confidence Code: contiguous prefixes with
//      `p_j >= high_conf_keep_threshold` (default `0.80`) are never pruned.
//   4. DS41_C1_EXPERT_AWARE_TREE=1 activates this controller independently
//      of DS41_C1_DINKELBACH. DS41_SPEC_K_MAX limits the supplied draft
//      prefix. The engine's DS41_SPEC_K / DS41_DRAFT_DYN govern generation.
// ============================================================================

#include "ds41_c1_decode.hpp"
#include "ds41_top16_bayes_weights.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace ds41 {
namespace c1_dink {

static constexpr int32_t kMaxSpecK = 8;
static constexpr int32_t kMaxStepM = 10; // t_ms[1..10]

namespace detail {

inline double clamp_d(double x, double lo, double hi) noexcept {
    if (!std::isfinite(x)) return lo;
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char buf[16]{};
    size_t n = 0;
    while (v[n] != '\0' && n + 1 < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
        std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
        std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
        return false;
    }
    return default_val;
}

inline double parse_env_double(
    const char* name,
    double default_val,
    double lo,
    double hi
) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || !std::isfinite(d) || d < lo || d > hi) return default_val;
    return d;
}

inline int32_t parse_env_int(
    const char* name,
    int32_t default_val,
    int32_t lo,
    int32_t hi
) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || x < static_cast<long>(lo) || x > static_cast<long>(hi)) {
        return default_val;
    }
    return static_cast<int32_t>(x);
}

} // namespace detail

// ============================================================================
// Real 4-Spark GB10 C1 Step-Time Model (`M = 1..10`) with Online EMA Calibration
// ============================================================================

// Pass 36C short-context TP4 prior. Treat the two no-fork K limits
// as nominal M=4,5 and solve the mixed M=6.1 point for a sibling.
// These are aggregate anchors, not isolated per-kernel measurements.
struct ProseCost {
    static constexpr double floor_ms = 23.50;
    static constexpr double primary_ms = 2.01;
    static constexpr double fork_ms = 0.84;
    static constexpr top16_bayes::RenewalCostUs prices(int64_t continuation_us) noexcept {
        return {int64_t(floor_ms * 1000 + .5), int64_t(primary_ms * 1000 + .5),
                int64_t(fork_ms * 1000 + .5), continuation_us};
    }
};

// Fixed-price BINV specialization. The two sibling ranks are local to a
// depth, so four forks do not require a wider DSpark output record.
struct MultiTreePlan {
    int K = 0, F = 0, total_m = 1;
    int fork_depth[c1::TreeBudget::max_forks] = {-1, -1, -1, -1};
    int fork_rank[c1::TreeBudget::max_forks]{};
    int fork_len[c1::TreeBudget::max_forks]{};
    float expected_emit = 1.f;
    top16_bayes::RenewalRate rate{};
};

// With a shared renewal price, maximize E - lambda*T, equivalently
// delta_emit > lambda * delta_time. This prices a row on a hard step at
// the same opportunity cost as one on an easy step. Zero keeps local E/T.
inline bool better_tree(top16_bayes::RenewalRate a, top16_bayes::RenewalRate b,
                        top16_bayes::RenewalRate hurdle) noexcept {
    if (!hurdle.cost_us) return a.beats(b);
    return !b.cost_us ||
        static_cast<__int128>(a.emit_q24 - b.emit_q24) * hurdle.cost_us >
        static_cast<__int128>(a.cost_us - b.cost_us) * hurdle.emit_q24;
}

struct Rollout {
    int depth = -1;
    int count = 0;
    float conditional[2]{};
    int64_t setup_us = 0; // incurred even if all generated rows are discarded
};

// For fixed K and continuation length, sibling hits are disjoint events
// (first mismatch at d, winner rank r). Each costs the same, so the best
// subset of size F is a prefix sorted by reach * conditional mass. Reserve
// the Y root first, then take that prefix excluding the root. No heap, EMA,
// target observations or random draws. Equal rates keep the earlier plan.
inline MultiTreePlan select_multibranch(
    int available, const float* primary, const float* second, const float* third,
    c1::TreeBudget budget, top16_bayes::RenewalCostUs price, Rollout y = {},
    top16_bayes::RenewalRate hurdle = {}
) noexcept {
    using Rate = top16_bayes::RenewalRate;
    budget = budget.bounded(available);
    const int limit = std::clamp(available, 0, budget.rows - 1);
    const int n = y.depth >= 0 && y.depth < limit
        ? std::clamp(y.count, 0, std::min(2, available - 1 - y.depth)) : 0;
    if (y.count > 0) price.floor_us += std::max<int64_t>(0, y.setup_us);
    auto prob = [](float x) { return std::isfinite(x) ? std::clamp(x, 0.f, 1.f) : 0.f; };
    top16_bayes::RankedForks top{};
    float reach = 1.f, chain = 1.f, root = 0.f;
    MultiTreePlan best{};
    for (int k = 0; k <= limit; ++k) {
        if (k) {
            const int d = k - 1;
            const float p = primary ? prob(primary[d]) : 0.f;
            const float q = second ? prob(second[d]) : 0.f;
            const float r = third ? prob(third[d]) : 0.f;
            // Keep OTHER implicit and preserve relative odds on overfull inputs.
            const float scale = q + r > 1.f - p ? (1.f - p) / (q + r) : 1.f;
            if (d == y.depth) root = reach * (q * scale);
            top.insert(reach * (q * scale), d, 1, budget.forks);
            top.insert(reach * (r * scale), d, 2, budget.forks);
            reach *= p;
            chain += reach;
        }
        if (k < budget.min_k) continue;
        const int room = budget.rows - 1 - k;
        for (int c = 0; c <= n; ++c) {
            if (c && (root <= 0.f || c >= room || !budget.forks)) break;
            MultiTreePlan plan{};
            plan.K = k;
            float gain = 0.f;
            int next = 0;
            if (c) {
                plan.F = 1;
                plan.fork_depth[0] = y.depth;
                plan.fork_rank[0] = 1;
                plan.fork_len[0] = 1 + c;
                gain = root * (1.f + prob(y.conditional[0]) *
                               (1.f + (c == 2 ? prob(y.conditional[1]) : 0.f)));
            }
            const int cap = std::min(budget.forks, room - c);
            for (;;) {
                plan.total_m = 1 + k + plan.F + c;
                plan.expected_emit = chain + gain;
                plan.rate = Rate::from(plan.expected_emit, price.step_us(k, plan.F, c));
                if (better_tree(plan.rate, best.rate, hurdle)) best = plan;
                if (plan.F == cap) break;
                if (c && top.rows[next].depth == y.depth && top.rows[next].rank == 1) ++next;
                const auto& b = top.rows[next++];
                if (!(b.gain > 0.f)) break;
                gain += b.gain;
                plan.fork_depth[plan.F] = b.depth;
                plan.fork_rank[plan.F] = b.rank;
                plan.fork_len[plan.F++] = 1;
            }
        }
    }
    return best;
}

struct C1StepTimeModel {
    // Indexed by M in [1..kMaxStepM] (t_ms[0] is unused floor sentinel).
    // Pass 20C: Recalibrated from stale Pass 15M (29.1 + 1.9*M) to the real live
    // 4-Spark GB10 TP4 curve: T(M) = 19.5 + 2.6*M ms (32.5 ms @ M=5, 35.1 ms @ M=6,
    // matching live 33.2 ms & true ~2.6 ms/row marginal expert cost):
    //   M=1: 22.1, M=2: 24.7, M=3: 27.3, M=4: 29.9, M=5: 32.5,
    //   M=6: 35.1, M=7: 37.7, M=8: 40.3, M=9: 42.9, M=10: 45.5 ms.
    static constexpr double kDefaultFloorMs = 19.5;
    static constexpr double kDefaultSlopeMs = 2.6;
    double   t_ms[kMaxStepM + 1]      = {
        19.5, 22.1, 24.7, 27.3, 29.9, 32.5, 35.1, 37.7, 40.3, 42.9, 45.5
    };
    uint64_t obs_count[kMaxStepM + 1] = {};

    // Sibling collision discount: sibling shares ~72% of primary routed experts
    // at depth j*, so dt_sib = (1 - rho_sib) * dt_primary + sib_overhead_ms (~1.078 ms).
    double   rho_sib            = 0.72;
    double   sib_overhead_ms    = 0.35;

    // Online EMA adaptation & outlier-safety bounds.
    double   ema_alpha          = 0.12;
    double   min_valid_ms       = 5.0;
    double   max_valid_ms       = 250.0;
    double   max_rel_step_down  = 0.50; // single observation clamped >= 0.50 * cur
    double   max_rel_step_up    = 2.00; // single observation clamped <= 2.00 * cur
    double   min_unobs_slope_ms = 0.25; // minimum spacing enforced on unobserved buckets

    // Pass 20C reference curve.
    static C1StepTimeModel gb10_4spark_live() noexcept {
        return C1StepTimeModel{};
    }

    static C1StepTimeModel gb10_default() noexcept {
        return gb10_4spark_live();
    }

    // Parse optional env overrides:
    //   DS41_C1_STEP_FLOOR_MS="19.5" & DS41_C1_STEP_SLOPE_MS="2.6" (linear curve override)
    //   DS41_C1_STEP_MS_TABLE="1:22.1,2:24.7,...,8:40.3" (partial or full knot override)
    //   DS41_C1_RHO_SIB="0.72"
    //   DS41_C1_SIB_OVERHEAD_MS="0.35"
    //   DS41_C1_EMA_ALPHA="0.12"
    static C1StepTimeModel from_env(bool prose = false) noexcept {
        C1StepTimeModel m = gb10_4spark_live();
        const bool has_floor = (std::getenv("DS41_C1_STEP_FLOOR_MS") != nullptr);
        const bool has_slope = (std::getenv("DS41_C1_STEP_SLOPE_MS") != nullptr);
        if (prose || has_floor || has_slope) {
            const double fl = detail::parse_env_double(
                "DS41_C1_STEP_FLOOR_MS", prose ? ProseCost::floor_ms : kDefaultFloorMs, 1.0, 200.0);
            const double sl = detail::parse_env_double(
                "DS41_C1_STEP_SLOPE_MS", prose ? ProseCost::primary_ms : kDefaultSlopeMs, 0.25, 40.0);
            m.t_ms[0] = fl;
            for (int i = 1; i <= kMaxStepM; ++i) {
                m.t_ms[i] = detail::clamp_d(fl + sl * static_cast<double>(i), m.min_valid_ms, m.max_valid_ms);
            }
        }
        if (prose) {
            // Encode the measured price ratio in the existing discount model.
            m.sib_overhead_ms = 0.;
            m.rho_sib = 1. - ProseCost::fork_ms / ProseCost::primary_ms;
        }
        m.rho_sib = detail::parse_env_double("DS41_C1_RHO_SIB", m.rho_sib, 0.0, 0.99);
        m.sib_overhead_ms = detail::parse_env_double(
            "DS41_C1_SIB_OVERHEAD_MS", m.sib_overhead_ms, 0.0, 20.0);
        m.ema_alpha = detail::parse_env_double("DS41_C1_EMA_ALPHA", m.ema_alpha, 0.005, 0.80);

        const char* spec = std::getenv("DS41_C1_STEP_MS_TABLE");
        if (spec && *spec) {
            m.apply_spec_string(spec);
        }
        return m;
    }

    // Apply "M1:MS1,M2:MS2,..." overrides (ignoring malformed input safely).
    bool apply_spec_string(const char* spec) noexcept {
        if (!spec || !*spec) return false;
        double parsed[kMaxStepM + 1];
        bool   has_val[kMaxStepM + 1]{};
        for (int i = 0; i <= kMaxStepM; ++i) parsed[i] = t_ms[i];

        int count = 0;
        const char* p = spec;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end_m = nullptr;
            const long mv = std::strtol(p, &end_m, 10);
            if (!end_m || end_m == p || *end_m != ':' || mv < 1 || mv > kMaxStepM) {
                return false;
            }
            char* end_ms = nullptr;
            const double msv = std::strtod(end_m + 1, &end_ms);
            if (!end_ms || end_ms == end_m + 1 || !std::isfinite(msv) ||
                msv < min_valid_ms || msv > max_valid_ms) {
                return false;
            }
            parsed[mv] = msv;
            has_val[mv] = true;
            ++count;
            p = end_ms;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '\0' && *p != ',') return false;
        }
        if (count <= 0) return false;

        // Validate monotonicity across explicitly provided knots.
        int prev_m = -1;
        for (int i = 1; i <= kMaxStepM; ++i) {
            if (!has_val[i]) continue;
            if (prev_m >= 1 && parsed[i] < parsed[prev_m]) return false;
            prev_m = i;
        }
        // Piecewise-linear fill for any missing buckets between specified knots.
        int first_m = -1;
        int last_m = -1;
        for (int i = 1; i <= kMaxStepM; ++i) {
            if (has_val[i]) {
                if (first_m < 0) first_m = i;
                last_m = i;
            }
        }
        if (first_m >= 1 && last_m > first_m) {
            int left = first_m;
            for (int right = first_m + 1; right <= last_m; ++right) {
                if (!has_val[right]) continue;
                const double slope = (parsed[right] - parsed[left]) / static_cast<double>(right - left);
                for (int mid = left + 1; mid < right; ++mid) {
                    parsed[mid] = parsed[left] + slope * static_cast<double>(mid - left);
                    has_val[mid] = true;
                }
                left = right;
            }
            // Extrapolate tails cleanly if needed.
            if (first_m > 1) {
                const double slope = std::max(0.25, parsed[first_m + 1] - parsed[first_m]);
                for (int i = first_m - 1; i >= 1; --i) {
                    parsed[i] = std::max(min_valid_ms, parsed[i + 1] - slope);
                }
            }
            if (last_m < kMaxStepM) {
                const double slope = std::max(0.25, parsed[last_m] - parsed[last_m - 1]);
                for (int i = last_m + 1; i <= kMaxStepM; ++i) {
                    parsed[i] = std::min(max_valid_ms, parsed[i - 1] + slope);
                }
            }
        }
        for (int i = 1; i <= kMaxStepM; ++i) {
            t_ms[i] = parsed[i];
        }
        return true;
    }

    // Predicted target+ring step latency (ms) for M active decode rows.
    double step_ms(int32_t M) const noexcept {
        if (M <= 1) return t_ms[1];
        if (M <= kMaxStepM) return t_ms[M];
        const double tail_slope = std::max(0.5, t_ms[kMaxStepM] - t_ms[kMaxStepM - 1]);
        return t_ms[kMaxStepM] + tail_slope * static_cast<double>(M - kMaxStepM);
    }

    // Marginal latency (ms) of adding one primary speculative row on top of M_primary rows.
    double primary_marginal_ms(int32_t M_primary) const noexcept {
        const int32_t m = (M_primary < 1) ? 1 : M_primary;
        if (m < kMaxStepM) {
            return std::max(0.5, t_ms[m + 1] - t_ms[m]);
        }
        return std::max(0.5, t_ms[kMaxStepM] - t_ms[kMaxStepM - 1]);
    }

    // Marginal latency (ms) of adding a 1-row sibling fork on top of M_primary rows:
    //   dt_sib = (1 - rho_sib) * dt_primary + sib_overhead_ms  (~1.33 - 1.61 ms, ~1.45 ms avg).
    double sibling_delta_ms(int32_t M_primary) const noexcept {
        const double rho = detail::clamp_d(rho_sib, 0.0, 0.99);
        const double ovh = (std::isfinite(sib_overhead_ms) && sib_overhead_ms >= 0.0)
            ? sib_overhead_ms : 0.35;
        return (1.0 - rho) * primary_marginal_ms(M_primary) + ovh;
    }

    // Online self-calibrating EMA update from a live completed C1 step.
    // Strictly outlier-clamped so GC/network pauses or glitches never corrupt the curve.
    bool observe_step(int32_t M_eff, double step_ms_obs) noexcept {
        if (M_eff < 1 || M_eff > kMaxStepM) return false;
        if (!std::isfinite(step_ms_obs) || step_ms_obs <= 0.0) return false;

        const double cur = t_ms[M_eff];
        const double abs_clamped = detail::clamp_d(step_ms_obs, min_valid_ms, max_valid_ms);
        const double lo_rel = std::max(min_valid_ms, cur * detail::clamp_d(max_rel_step_down, 0.10, 0.99));
        const double hi_rel = std::min(max_valid_ms, cur * detail::clamp_d(max_rel_step_up, 1.01, 5.0));
        const double safe_obs = detail::clamp_d(abs_clamped, lo_rel, hi_rel);

        const double alpha = detail::clamp_d(ema_alpha, 0.005, 0.80);
        const double updated = (1.0 - alpha) * cur + alpha * safe_obs;
        const double delta = updated - cur;

        t_ms[M_eff] = updated;
        ++obs_count[M_eff];

        // Propagate a damped global shift ONLY to never-observed buckets so the curve
        // tracks hardware-wide speedups (e.g. Pass 15I/15J) while keeping directly
        // observed buckets 100% independent and faithful to their own measurements.
        if (delta != 0.0) {
            const double shift = 0.5 * delta;
            for (int32_t m = 1; m <= kMaxStepM; ++m) {
                if (m != M_eff && obs_count[m] == 0u) {
                    t_ms[m] = detail::clamp_d(t_ms[m] + shift, min_valid_ms, max_valid_ms);
                }
            }
            // Preserve monotonicity on unobserved neighbors around M_eff.
            for (int32_t m = M_eff + 1; m <= kMaxStepM; ++m) {
                if (obs_count[m] == 0u && t_ms[m] < t_ms[m - 1] + min_unobs_slope_ms) {
                    t_ms[m] = std::min(max_valid_ms, t_ms[m - 1] + min_unobs_slope_ms);
                }
            }
            for (int32_t m = M_eff - 1; m >= 1; --m) {
                if (obs_count[m] == 0u && t_ms[m] > t_ms[m + 1] - min_unobs_slope_ms) {
                    t_ms[m] = std::max(min_valid_ms, t_ms[m + 1] - min_unobs_slope_ms);
                }
            }
        }
        return true;
    }

    void reset_observations() noexcept {
        *this = gb10_default();
    }

    // Stage B W3: Deterministic TP=2 NVMe-aware step-time curve (`M = 1..10`) feeding live
    // coupon-collector cold-miss slope directly into C1 Dinkelbach planning (ZERO wall clocks -> BINV=1).
    // Credits: Werner Dinkelbach (1967), Robert Hattala (`spark-1000gbs-moe`), Christopher Owen (`spark-ds41f`).
    static C1StepTimeModel tp2_nvme_aware(
        double ewma_p_cold,
        uint32_t avg_resident_cap = 280u,
        double nvme_bw_gbs = 9.5,
        double dram_bw_gbs = 238.0,
        double expert_slot_mb = 9.437184,
        double overlap_eff = 0.90
    ) noexcept {
        C1StepTimeModel m = gb10_4spark_live();
        m.apply_tp2_nvme_cold_slope(
            ewma_p_cold, avg_resident_cap, nvme_bw_gbs, dram_bw_gbs, expert_slot_mb, overlap_eff);
        return m;
    }

    void apply_tp2_nvme_cold_slope(
        double ewma_p_cold,
        uint32_t avg_resident_cap = 280u,
        double nvme_bw_gbs = 9.5,
        double dram_bw_gbs = 238.0,
        double expert_slot_mb = 9.437184,
        double overlap_eff = 0.90
    ) noexcept {
        const double pc = detail::clamp_d(ewma_p_cold, 0.0, 1.0);
        const double ph = 1.0 - pc;
        const uint32_t cap = std::clamp<uint32_t>(avg_resident_cap, 1u, 384u);
        const uint32_t n_cold = (384u > cap) ? (384u - cap) : 0u;
        const double n_hot_eff = std::min<double>(static_cast<double>(cap), 96.0);
        const double dbw = std::max(10.0, dram_bw_gbs);
        const double nbw = std::max(0.5, nvme_bw_gbs);
        const double ov  = detail::clamp_d(overlap_eff, 0.0, 1.0);
        if (max_valid_ms < 1000.0) max_valid_ms = 1000.0;

        t_ms[0] = 24.8;
        for (int32_t rows = 1; rows <= kMaxStepM; ++rows) {
            double cold_l = 0.0;
            if (n_cold > 0u && pc > 0.0) {
                const double q = (6.0 * pc) / static_cast<double>(n_cold);
                cold_l = (q >= 1.0)
                    ? static_cast<double>(n_cold)
                    : static_cast<double>(n_cold) * (1.0 - std::pow(1.0 - q, static_cast<double>(rows)));
            }
            const double eff_picks = ph * (6.0 + 3.2 * static_cast<double>(rows - 1));
            const double hot_l = std::clamp(
                n_hot_eff * (1.0 - std::exp(-eff_picks / std::max(1.0, n_hot_eff))),
                0.0, static_cast<double>(cap));
            const double dense_l = 0.62 + 0.008 * static_cast<double>(rows);
            const double hot_ms  = (hot_l * expert_slot_mb) / dbw;
            const double cold_ms = (cold_l * expert_slot_mb) / dbw;
            const double nvme_ms = (cold_l > 1e-9) ? (0.10 + (cold_l * expert_slot_mb) / nbw) : 0.0;
            const double exp_nvme = std::max(0.0, nvme_ms - ov * (0.07 + hot_ms));
            const double dspark_ms = (rows > 1) ? (static_cast<double>(rows - 1) * 0.68) : 0.0;
            const double total_ms = 40.0 * (dense_l + hot_ms + cold_ms + exp_nvme) + dspark_ms;
            t_ms[rows] = detail::clamp_d(total_ms, min_valid_ms, max_valid_ms);
            if (rows > 1 && t_ms[rows] < t_ms[rows - 1] + min_unobs_slope_ms) {
                t_ms[rows] = std::min(max_valid_ms, t_ms[rows - 1] + min_unobs_slope_ms);
            }
        }
    }
};

// ============================================================================
// C1 Joint Dinkelbach Configuration & Output Plan
// ============================================================================

struct C1DinkelbachConfig {
    bool    enabled                  = false; // DS41_C1_DINKELBACH=1
    int32_t min_k                    = 0;     // lower bound on k* in [0, K_max]
    double  p_clamp_lo               = 0.01;  // causal survival clamp lower bound
    double  p_clamp_hi               = 0.995; // causal survival clamp upper bound
    double  high_conf_keep_threshold = 0.80;  // contiguous prefix >= 0.80 never pruned (zero code regression!)
    bool    enable_fork              = true;  // allow joint 1-row fork selection
    double  max_p1                   = 0.78;  // fork candidate gate: p1[j*] < max_p1
    double  min_p2                   = 0.10;  // fork candidate gate: p2[j*] >= min_p2
    double  sib_calib_factor         = 0.85;  // conservative conditional sibling hit calibration
    double  sib_hit_cap              = 0.95;  // upper clamp on p_sib_hit
    double  min_fork_rate_gain       = 1e-6;  // strictly > gain required to pay fork overhead
    double  global_lambda_tok_per_ms = 0.0;   // optional >0: exact Dinkelbach E - lambda*T; 0: rate E/T

    bool expert_aware = false;
    int32_t expert_k_max = c1::ExpertTreeCost::max_k;

    static C1DinkelbachConfig from_env() noexcept {
        C1DinkelbachConfig c{};
        c.expert_aware = c1::opt_in(std::getenv("DS41_C1_EXPERT_AWARE_TREE"));
        c.enabled = c.expert_aware || detail::parse_env_bool("DS41_C1_DINKELBACH", false);
        if (c.expert_aware) {
            c.expert_k_max = detail::parse_env_int("DS41_SPEC_K_MAX", c.expert_k_max, 1, c.expert_k_max);
            c.min_k = 2; // Preserve the short primary prefix unless explicitly overridden.
        }
        c.min_k = detail::parse_env_int("DS41_C1_DINKELBACH_MIN_K", c.min_k, 0, kMaxSpecK);
        c.high_conf_keep_threshold = detail::parse_env_double(
            "DS41_C1_DINKELBACH_HIGH_CONF", c.high_conf_keep_threshold, 0.50, 1.01);
        c.enable_fork = detail::parse_env_bool("DS41_C1_DINKELBACH_FORK", c.enable_fork);
        c.max_p1 = detail::parse_env_double("DS41_C1_DINKELBACH_P1_MAX", c.max_p1, 0.05, 1.0);
        c.min_p2 = detail::parse_env_double("DS41_C1_DINKELBACH_P2_MIN", c.min_p2, 0.01, 0.99);
        c.sib_calib_factor = detail::parse_env_double(
            "DS41_C1_DINKELBACH_SIB_CALIB", c.sib_calib_factor, 0.05, 1.0);
        return c;
    }
};

struct C1DinkelbachPlan {
    int32_t k_star                   = 0;     // chosen primary chain depth in [0, K_max]
    bool    use_fork                 = false; // true iff 1-row sibling fork at fork_depth strictly wins
    int32_t fork_depth               = -1;    // j* in [0, k_star - 1], or -1 when !use_fork
    int32_t fork_alt_tok             = -1;    // sib_tok[j*] when provided & use_fork
    int32_t m_eff                    = 1;     // effective target rows: k_star + 1 + (use_fork ? 1 : 0)
    int32_t k_max_used               = 0;     // clamped K_max in [0, kMaxSpecK]
    bool    used_fallback            = false; // true if draft_confs missing/sentinel -> full K_max
    double  expected_emit            = 1.0;   // causal E[emit] for chosen plan
    double  expected_step_ms         = 31.0;  // predicted T(m_eff) for chosen plan
    double  expected_rate_tok_per_ms = 0.0;   // expected_emit / expected_step_ms
    double  expected_tps             = 0.0;   // expected_rate_tok_per_ms * 1000.0
    double  full_k_rate_tok_per_ms   = 0.0;   // pure chain rate at k = K_max (baseline comparison)
    double  expected_extra_emit_fork = 0.0;   // causal extra tokens from chosen fork (0 if !use_fork)
    double  fork_dt_ms               = 0.0;   // dt_sib for chosen fork (0 if !use_fork)
    double  expected_experts_per_layer = 0.0; // predicted union, expert-aware mode only
    double  survival[kMaxSpecK]      = {};    // S_j = probability of accepting through draft j
};

// ============================================================================
// Strictly Causal C1 Joint Dinkelbach Dynamic-K + Selective 1-Row Fork Planner
// ============================================================================

namespace detail {

template <typename ConfT>
inline C1DinkelbachPlan plan_c1_dinkelbach_joint_impl(
    int32_t K_max,
    const ConfT* draft_confs,
    const C1StepTimeModel& step_model,
    const double* p1,
    const double* p2,
    const int32_t* sib_tok,
    const C1DinkelbachConfig& cfg
) noexcept {
    C1DinkelbachPlan plan{};
    using Cost = c1::ExpertTreeCost;
    const auto chain_ms = [&](int k) {
        return cfg.expert_aware ? Cost::chain_ms(k, step_model.step_ms(6)) : step_model.step_ms(k + 1);
    };
    if (cfg.expert_aware) {
        K_max = std::min(K_max, std::clamp(cfg.expert_k_max, 1, Cost::max_k));
    }
    if (K_max <= 0) {
        plan.k_star = 0;
        plan.m_eff = 1;
        plan.expected_emit = 1.0;
        plan.expected_step_ms = chain_ms(0);
        if (cfg.expert_aware) plan.expected_experts_per_layer = Cost::union_size(0);
        plan.expected_rate_tok_per_ms = plan.expected_emit / std::max(1e-6, plan.expected_step_ms);
        plan.expected_tps = plan.expected_rate_tok_per_ms * 1000.0;
        plan.full_k_rate_tok_per_ms = plan.expected_rate_tok_per_ms;
        return plan;
    }

    const int32_t kc = (K_max > kMaxSpecK) ? kMaxSpecK : K_max;
    plan.k_max_used = kc;

    // Fail-safe: if ConfHead outputs are unavailable (null or negative sentinel like -1.0f),
    // preserve full K_max with zero pruning so throughput never degrades silently.
    bool confs_valid = (draft_confs != nullptr);
    if (confs_valid) {
        for (int32_t j = 0; j < kc; ++j) {
            const double v = static_cast<double>(draft_confs[j]);
            if (!std::isfinite(v) || v < 0.0 || (cfg.expert_aware && v > 1.0)) {
                confs_valid = false;
                break;
            }
        }
    }
    if (!confs_valid) {
        plan.k_star = kc;
        plan.m_eff = kc + 1;
        plan.used_fallback = true;
        plan.expected_emit = 1.0;
        plan.expected_step_ms = chain_ms(kc);
        if (cfg.expert_aware) plan.expected_experts_per_layer = Cost::union_size(kc);
        plan.expected_rate_tok_per_ms = plan.expected_emit / std::max(1e-6, plan.expected_step_ms);
        plan.expected_tps = plan.expected_rate_tok_per_ms * 1000.0;
        plan.full_k_rate_tok_per_ms = plan.expected_rate_tok_per_ms;
        return plan;
    }

    const double p_lo = clamp_d(cfg.p_clamp_lo, 1e-4, 0.50);
    const double p_hi = clamp_d(cfg.p_clamp_hi, p_lo, 0.9999);
    const double sib_calib = clamp_d(cfg.sib_calib_factor, 0.0, 1.0);
    const double sib_cap = clamp_d(cfg.sib_hit_cap, 0.0, 0.99);
    const bool   use_lambda_obj = (std::isfinite(cfg.global_lambda_tok_per_ms) &&
                                   cfg.global_lambda_tok_per_ms > 0.0);
    const double lambda = use_lambda_obj ? cfg.global_lambda_tok_per_ms : 0.0;

    // 1. TRC2 later-depth confidence tracks prefix survival more closely
    // than conditional hits. Enforce monotonic survival for expert pricing,
    // deriving the conditional for sibling rejection from successive ratios.
    // The original controller keeps its product of conditional probabilities.
    double p_clamped[kMaxSpecK]{};
    double e_chain[kMaxSpecK + 1]{};
    e_chain[0] = 1.0;
    double surv = 1.0;
    for (int32_t j = 0; j < kc; ++j) {
        const double pj = clamp_d(static_cast<double>(draft_confs[j]), p_lo, p_hi);
        if (cfg.expert_aware) {
            const double next = std::min(surv, pj);
            p_clamped[j] = next / surv; // surv >= p_lo > 0
            surv = next;
        } else {
            p_clamped[j] = pj;
            surv *= pj;
        }
        plan.survival[j] = surv;
        e_chain[j + 1] = e_chain[j] + surv;
    }

    const double t_full = std::max(1e-6, chain_ms(kc));
    plan.full_k_rate_tok_per_ms = e_chain[kc] / t_full;

    // 2. High-confidence safety floor: contiguous prefix with p_j >= high_conf_keep_threshold
    //    (default 0.80) is NEVER pruned -> guarantees full K_max on high-confidence code steps!
    int32_t k_high_conf_floor = 0;
    if (std::isfinite(cfg.high_conf_keep_threshold) && cfg.high_conf_keep_threshold <= 1.0) {
        while (k_high_conf_floor < kc &&
               static_cast<double>(draft_confs[k_high_conf_floor]) >= cfg.high_conf_keep_threshold) {
            ++k_high_conf_floor;
        }
    }
    const int32_t k_min_cfg = (cfg.min_k < 0) ? 0 : ((cfg.min_k > kc) ? kc : cfg.min_k);
    const int32_t k_start = std::min(kc, std::max(k_min_cfg, k_high_conf_floor));

    auto eval_objective = [use_lambda_obj, lambda](double e_tok, double t_ms) noexcept -> double {
        const double t_safe = std::max(1e-6, t_ms);
        return use_lambda_obj ? (e_tok - lambda * t_safe) : (e_tok / t_safe);
    };

    // A weak fourth or later draft gates the entire suffix. Do not let a
    // confident but rarely reached continuation subsidize a losing tail row.
    int32_t k_end = kc;
    if (cfg.expert_aware) {
        for (int j = std::max(3, k_start); j < kc; ++j) {
            const double price = Cost::ms_per_expert * (Cost::union_size(j + 1) - Cost::union_size(j));
            const double rate = use_lambda_obj ? lambda : e_chain[j] / std::max(1e-6, chain_ms(j));
            if (draft_confs[j] < 0.20 && plan.survival[j] <= rate * price) {
                k_end = j;
                break;
            }
        }
    }

    // 3. Evaluate pure chains first.
    bool   have_best = false;
    double best_obj  = -std::numeric_limits<double>::infinity();

    for (int32_t k = k_start; k <= k_end; ++k) {
        const double tk = std::max(1e-6, chain_ms(k));
        const double ek = e_chain[k];
        const double obj = eval_objective(ek, tk);
        if (!have_best || obj > best_obj + 1e-12) {
            have_best = true;
            best_obj = obj;
            plan.k_star = k;
            plan.use_fork = false;
            plan.fork_depth = -1;
            plan.fork_alt_tok = -1;
            plan.m_eff = k + 1;
            plan.expected_emit = ek;
            plan.expected_step_ms = tk;
            plan.expected_rate_tok_per_ms = ek / tk;
            plan.expected_tps = plan.expected_rate_tok_per_ms * 1000.0;
            plan.expected_extra_emit_fork = 0.0;
            plan.fork_dt_ms = 0.0;
        }
    }

    // 4. Jointly evaluate chain k in [max(1, k_start) .. k_end] + 1-row fork at j* in [0 .. k-1].
    const bool fork_inputs_ok = cfg.enable_fork && (p1 != nullptr) && (p2 != nullptr);
    if (fork_inputs_ok) {
        const double fork_gain_eps = (std::isfinite(cfg.min_fork_rate_gain) &&
                                      cfg.min_fork_rate_gain >= 0.0)
            ? cfg.min_fork_rate_gain : 1e-6;
        const int32_t k_fork_start = std::max<int32_t>(1, k_start);

        // Remember best pure-chain objective so a fork must strictly beat pure chains by fork_gain_eps.
        const double best_pure_obj = best_obj;

        for (int32_t k = k_fork_start; k <= k_end; ++k) {
            const double t_base = std::max(1e-6, chain_ms(k));
            if (cfg.expert_aware && k + 2 > 8) continue;
            const double dt_sib = cfg.expert_aware ? Cost::sibling * Cost::ms_per_expert
                                                   : step_model.sibling_delta_ms(k + 1);
            const double t_fork = t_base + dt_sib;

            for (int32_t j = 0; j < k; ++j) {
                const double p1_j = p1[j];
                const double p2_j = p2[j];
                if (!std::isfinite(p1_j) || !std::isfinite(p2_j)) continue;
                if (!(p1_j < cfg.max_p1) || !(p2_j >= cfg.min_p2)) continue;
                if (sib_tok != nullptr && sib_tok[j] < 0) continue;

                const double p1_c = clamp_d(p1_j, 0.0, 1.0);
                const double p2_c = clamp_d(p2_j, 0.0, 1.0);
                const double denom = std::max(1e-4, 1.0 - p1_c);
                const double cond_p2 = clamp_d(p2_c / denom, 0.0, 1.0);
                const double p_sib_hit = clamp_d(sib_calib * cond_p2, 0.0, sib_cap);

                const double reach_j = (j == 0) ? 1.0 : plan.survival[j - 1];
                const double rej_j = 1.0 - p_clamped[j];
                const double extra_emit = reach_j * rej_j * p_sib_hit;
                if (!(extra_emit > 0.0)) continue;

                const double e_fork = e_chain[k] + extra_emit;
                const double obj = eval_objective(e_fork, t_fork);

                const double required = plan.use_fork
                    ? (best_obj + 1e-12)
                    : (best_pure_obj + fork_gain_eps);
                if (obj > required) {
                    best_obj = obj;
                    plan.k_star = k;
                    plan.use_fork = true;
                    plan.fork_depth = j;
                    plan.fork_alt_tok = (sib_tok != nullptr) ? sib_tok[j] : -1;
                    plan.m_eff = k + 2;
                    plan.expected_emit = e_fork;
                    plan.expected_step_ms = t_fork;
                    plan.expected_rate_tok_per_ms = e_fork / t_fork;
                    plan.expected_tps = plan.expected_rate_tok_per_ms * 1000.0;
                    plan.expected_extra_emit_fork = extra_emit;
                    plan.fork_dt_ms = dt_sib;
                }
            }
        }
    }

    if (cfg.expert_aware) {
        plan.expected_experts_per_layer = Cost::union_size(plan.k_star) + (plan.use_fork ? Cost::sibling : 0.);
    }
    return plan;
}

} // namespace detail

inline C1DinkelbachPlan plan_c1_dinkelbach_joint(
    int32_t K_max,
    const float* draft_confs,
    const C1StepTimeModel& step_model,
    const double* p1 = nullptr,
    const double* p2 = nullptr,
    const int32_t* sib_tok = nullptr,
    const C1DinkelbachConfig& cfg = C1DinkelbachConfig{}
) noexcept {
    return detail::plan_c1_dinkelbach_joint_impl<float>(
        K_max, draft_confs, step_model, p1, p2, sib_tok, cfg);
}

inline C1DinkelbachPlan plan_c1_dinkelbach_joint_f64(
    int32_t K_max,
    const double* draft_confs,
    const C1StepTimeModel& step_model,
    const double* p1 = nullptr,
    const double* p2 = nullptr,
    const int32_t* sib_tok = nullptr,
    const C1DinkelbachConfig& cfg = C1DinkelbachConfig{}
) noexcept {
    return detail::plan_c1_dinkelbach_joint_impl<double>(
        K_max, draft_confs, step_model, p1, p2, sib_tok, cfg);
}

// ============================================================================
// Stateful Engine Controller Wrapper (Online Step-Time Calibration + Telemetry)
// ============================================================================

struct C1DinkelbachController {
    C1DinkelbachConfig cfg{};
    C1StepTimeModel    step_model{};

    uint64_t steps_planned   = 0;
    uint64_t steps_pruned    = 0;
    uint64_t steps_forked    = 0;
    uint64_t sum_k_max       = 0;
    uint64_t sum_k_star      = 0;
    uint64_t sum_m_eff       = 0;
    double   ema_tok_per_ms  = 0.0;

    static C1DinkelbachController from_env(bool prose = false) noexcept {
        C1DinkelbachController ctrl{};
        ctrl.cfg = C1DinkelbachConfig::from_env();
        ctrl.step_model = C1StepTimeModel::from_env(prose);
        return ctrl;
    }

    C1DinkelbachPlan plan(
        int32_t K_max,
        const float* draft_confs,
        const double* p1 = nullptr,
        const double* p2 = nullptr,
        const int32_t* sib_tok = nullptr
    ) noexcept {
        const C1DinkelbachPlan p = plan_c1_dinkelbach_joint(
            K_max, draft_confs, step_model, p1, p2, sib_tok, cfg);
        ++steps_planned;
        if (!p.used_fallback && p.k_star < p.k_max_used) ++steps_pruned;
        if (p.use_fork) ++steps_forked;
        sum_k_max  += static_cast<uint64_t>(std::max<int32_t>(0, p.k_max_used));
        sum_k_star += static_cast<uint64_t>(std::max<int32_t>(0, p.k_star));
        sum_m_eff  += static_cast<uint64_t>(std::max<int32_t>(1, p.m_eff));
        return p;
    }

    bool observe_step(
        int32_t m_eff,
        double step_ms_obs,
        int32_t emitted_tokens = 0
    ) noexcept {
        const bool ok = step_model.observe_step(m_eff, step_ms_obs);
        if (ok && emitted_tokens > 0 && std::isfinite(step_ms_obs) && step_ms_obs > 0.0) {
            const double inst_rate = static_cast<double>(emitted_tokens) / step_ms_obs;
            if (std::isfinite(inst_rate) && inst_rate > 0.0) {
                if (ema_tok_per_ms <= 0.0) {
                    ema_tok_per_ms = inst_rate;
                } else {
                    ema_tok_per_ms = 0.90 * ema_tok_per_ms + 0.10 * inst_rate;
                }
            }
        }
        return ok;
    }

    double avg_k_star() const noexcept {
        return (steps_planned > 0u)
            ? (static_cast<double>(sum_k_star) / static_cast<double>(steps_planned))
            : 0.0;
    }

    double avg_m_eff() const noexcept {
        return (steps_planned > 0u)
            ? (static_cast<double>(sum_m_eff) / static_cast<double>(steps_planned))
            : 1.0;
    }
};

} // namespace c1_dink
} // namespace ds41
