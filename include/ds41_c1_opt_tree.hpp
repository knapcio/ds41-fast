#pragma once
// ============================================================================
// include/ds41_c1_opt_tree.hpp — Joint depth + sibling planner for greedy C=1
//   DS41_C1_OPT_TREE (default 1 since v0.13.0; 0 = the v0.12.0 planner, unchanged)
//
// T > 0 already plans depth and siblings together (routing::Planner). T = 0 does
// not: it picks the primary depth K as if no sibling existed, then a fixed gate
// (p1 < 0.60 && p2 > 0.22) may add one sibling. This planner makes both choices
// at once for T = 0 and prices every row with the measured TreeCostV2 curve.
//
//   maximise  E(tree) - lambda * T(tree)
//     E = 1 + sum_{d<K} prod_{i<=d} q_i + sum_{forks at d<K} prod_{i<d} q_i * s_d
//     T = step_ms[1 + K] + F * sibling_ms + kv_ms
//     q_d = P(primary token d is the target's | prefix accepted)
//     s_d = P(the draft's runner-up is the target's, primary is not | prefix accepted)
//   lambda is the request's own renewal rate (TreeRenewalState), in tokens per ms.
//
// For a fixed K the value of a sibling does not depend on the other siblings, so
// taking the best ones above the row price is exact, and scanning K covers every
// admissible (K, forks) pair. tests/test_c1_opt_tree_host.cpp checks this against
// enumeration.
//
// Below, "shipped" is the v0.12.0 planner, which this one falls back to.
//
// Confident long chains keep the shipped plan: the shipped depth rule verifies
// kKeepShippedFromK or more drafted tokens and the confidence head expects all of
// them to be accepted with probability >= kKeepShippedReach. On recorded greedy
// steps this planner added a sibling to 9-20 % of those chains and gained nothing
// from it (-0.5..+0.1 % on them, by cohort); below that probability it still gains.
// Leaving them alone also keeps what follows the depth choice unchanged on repetitive
// output such as JSON: the copied rows appended after a full draft, and the
// K = 5 -> 7 width ladder, which needs five accepted tokens.
//
// q and s come from two small frozen logistic models of the confidence head and
// the draft's top-2 probabilities. The raw probabilities are not good enough: in
// offline replay the same planner loses its whole gain without them.
//
// Lossless: at T = 0 every emitted token is the target argmax on an accepted
// prefix, so the tree only decides how many tokens a step yields. The plan is a
// pure function of request-local inputs and frozen tables (no clock, no
// cross-request state), as BINV=1 requires.
// ============================================================================

#include "ds41_c1_decode.hpp"
#include "ds41_c1_tree_cost_v2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::c1 {

struct OptTreeWeights {
    // logit q = primary[0] + primary[1] * logit(conf) + primary[2] * logit(p1)
    //           + (depth >= kDeepFrom ? deep : 0)
    double primary[3];
    double deep;
    // logit P(runner-up hits | primary missed)
    //   = sibling[0] + sibling[1] * logit(p2 / (1 - p1)) + sibling[2] * logit(conf)
    double sibling[3];
};

// primary/sibling: fitted on 79,712 TRC3 steps (C=8, K <= 5, code/thinking/prose).
// deep: fitted on greedy C=1 capture x2, where positions 6 and 7 are accepted less
// often than the model says; confirmed on capture x1s.
inline constexpr OptTreeWeights kOptTreeWeights{
    {-0.4152, 0.6650, 0.4123}, -1.055, {-0.6747, 0.5876, 0.4436}};

// The shipped plan is kept as is from this shipped depth and full-acceptance probability.
inline constexpr int    kKeepShippedFromK = 5;
inline constexpr double kKeepShippedReach = 0.4;

struct OptTreeConfig {
    bool enabled = true; // DS41_C1_OPT_TREE (unset, empty or "1" = on, anything else = off)

    static OptTreeConfig from_env() noexcept {
        OptTreeConfig cfg{};
        cfg.enabled = default_on(std::getenv("DS41_C1_OPT_TREE"));
        return cfg;
    }

    // Startup agreement tag over the weights and the limits; 0 when off, so the v0.12.0 digest is unchanged.
    uint64_t digest_u64() const noexcept {
        if (!enabled) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        const auto mix = [&h](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        const auto mix_w = [&mix](double w) noexcept {
            mix(static_cast<uint64_t>(std::llround(w * 10000.0)));
        };
        mix(0x4F50545452454532ULL); // "OPTTREE2"
        for (const double w : kOptTreeWeights.primary) mix_w(w);
        mix_w(kOptTreeWeights.deep);
        for (const double w : kOptTreeWeights.sibling) mix_w(w);
        mix(static_cast<uint64_t>(kKeepShippedFromK));
        mix_w(kKeepShippedReach);
        return h;
    }
};

struct OptTreePlan {
    static constexpr int kMaxK     = 8; // draft positions scored
    static constexpr int kMaxTreeK = 7; // M = 1 + K + F <= 8 (specialised C1 MoE rows)
    static constexpr int kMaxM     = 8;
    static constexpr int kMaxForks = 4;

    bool   valid = false;          // false: confident long chain or unusable inputs, keep the shipped planner
    int    k = 0;
    int    num_forks = 0;
    int    fork_depth[kMaxForks] = {-1, -1, -1, -1}; // best first, always < k
    double expected_emit = 1.0;
    double expected_ms = 0.0;
    double q[kMaxK]{};             // P(primary d accepted | prefix accepted)
    double s[kMaxK]{};             // P(sibling d accepted | prefix accepted), 0 = not allowed
};

namespace opt_tree_detail {
inline double logit(double p) noexcept {
    const double c = std::clamp(p, 1e-5, 1.0 - 1e-5);
    return std::log(c / (1.0 - c));
}
inline double sigmoid(double z) noexcept { return 1.0 / (1.0 + std::exp(-z)); }
inline bool is_prob(double p) noexcept { return std::isfinite(p) && p >= 0.0 && p <= 1.0 + 1e-6; }
} // namespace opt_tree_detail

// conf, p1, p2: k_avail entries. sibling_ok[d] = the runner-up at d is a usable token.
// hurdle_tps: TreeRenewalState::current_hurdle_tps().
// shipped_k: depth the shipped rule picks for this draft (0 = no limit, for tests).
inline OptTreePlan plan_opt_tree(
    int k_avail, const float* conf, const double* p1, const double* p2, const bool* sibling_ok,
    int max_forks, int max_rows, double hurdle_tps, const TreeCostV2Config& cost,
    double kv_ms = 0.0, const double* plant_t_ms = nullptr,
    const OptTreeWeights& w = kOptTreeWeights, int shipped_k = 0) noexcept {
    using namespace opt_tree_detail;
    constexpr int kDeepFrom = 5; // zero-based: sixth draft position onwards
    OptTreePlan plan{};
    if (k_avail < 1 || !conf || !p1 || !p2 || max_rows < 1 ||
        !std::isfinite(hurdle_tps) || hurdle_tps <= 0.0) {
        return plan;
    }
    const int n = std::min(k_avail, OptTreePlan::kMaxK);
    for (int d = 0; d < n; ++d) {
        if (!is_prob(conf[d]) || !is_prob(p1[d]) || !is_prob(p2[d])) return plan;
        const double lc = logit(conf[d]);
        plan.q[d] = sigmoid(w.primary[0] + w.primary[1] * lc + w.primary[2] * logit(p1[d]) +
                            (d >= kDeepFrom ? w.deep : 0.0));
        if (sibling_ok && sibling_ok[d] && p2[d] > 0.0) {
            const double share = p2[d] / std::max(1e-5, 1.0 - p1[d]);
            plan.s[d] = (1.0 - plan.q[d]) *
                sigmoid(w.sibling[0] + w.sibling[1] * logit(share) + w.sibling[2] * lc);
        }
    }

    if (shipped_k >= kKeepShippedFromK && shipped_k <= n) {
        double all = 1.0; // P(the whole shipped chain is accepted), by the confidence head
        for (int d = 0; d < shipped_k; ++d) all *= conf[d];
        if (all >= kKeepShippedReach) return plan;
    }

    const double lambda = hurdle_tps * 0.001;
    const double kv = (std::isfinite(kv_ms) && kv_ms > 0.0) ? kv_ms : 0.0;
    const double row_price = lambda * cost.sibling_ms;
    const int row_cap = std::min(max_rows, OptTreePlan::kMaxM);
    const int fork_cap = std::clamp(max_forks, 0, OptTreePlan::kMaxForks);
    const int k_cap = std::min({n, OptTreePlan::kMaxTreeK, row_cap - 1});

    double top_gain[OptTreePlan::kMaxForks]{}; // best siblings so far, descending
    int    top_depth[OptTreePlan::kMaxForks]{};
    int    top_n = 0;
    double reach = 1.0, emit = 1.0, best = 0.0;
    for (int k = 0; k <= k_cap; ++k) {
        if (k > 0) {
            const int d = k - 1;
            const double gain = reach * plan.s[d];
            if (gain > row_price) {
                int at = top_n;
                while (at > 0 && gain > top_gain[at - 1]) --at;
                if (at < fork_cap) {
                    top_n = std::min(top_n + 1, fork_cap);
                    for (int i = top_n - 1; i > at; --i) {
                        top_gain[i] = top_gain[i - 1];
                        top_depth[i] = top_depth[i - 1];
                    }
                    top_gain[at] = gain;
                    top_depth[at] = d;
                }
            }
            reach *= plan.q[d];
            emit += reach;
        }
        const int f = std::min(top_n, row_cap - 1 - k);
        double e = emit;
        for (int i = 0; i < f; ++i) e += top_gain[i];
        const double ms = cost.primary_ms(k, plant_t_ms) + kv + f * cost.sibling_ms;
        const double value = e - lambda * ms;
        if (k == 0 || value > best) { // ties keep the smaller tree
            best = value;
            plan.k = k;
            plan.num_forks = f;
            plan.expected_emit = e;
            plan.expected_ms = ms;
            for (int i = 0; i < OptTreePlan::kMaxForks; ++i) {
                plan.fork_depth[i] = i < f ? top_depth[i] : -1;
            }
        }
    }
    plan.valid = true;
    return plan;
}

} // namespace ds41::c1
