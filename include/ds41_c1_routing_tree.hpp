#pragma once

#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_moe_tetris.hpp"

namespace ds41::routing {

using Rate = top16_bayes::RenewalRate;
using Plan = ytree_p28a::YTreePlan;
using Cost = c1::ExpertTreeCost;
constexpr int max_rows = ytree_p28a::kMaxVerifyM;
constexpr int taps = moe_tetris::kNumTapLayers;
constexpr int64_t expert_bytes = 4499712; // OP120-11 minimum hybrid payload including offsets
constexpr int64_t bytes_per_second = 239000000000LL;
constexpr double expert_us = expert_bytes * double(kNumLayers) * 1e6 / bytes_per_second;
static_assert(kTopK == moe_tetris::kTopK && kNumRoutedExperts == moe_tetris::kNumExperts);
static_assert(max_rows == Cost::max_k + 1);

#ifdef __CUDACC__
#define DS41_CUT_HD __host__ __device__ inline
#else
#define DS41_CUT_HD inline
#endif

DS41_CUT_HD bool eligible(bool enabled, bool binv, bverify::SpecVerifyMode mode) noexcept {
    return enabled && binv && mode == bverify::SpecVerifyMode::Gumbel;
}

inline bool routing_sam_chain_enabled() noexcept {
    const char* v = std::getenv("DS41_C1_ROUTING_SAM_CHAIN");
    return v && std::strcmp(v, "1") == 0;
}

// Default OFF (DS41_C1_ROUTING_SAM_CHAIN=0) to avoid appending unpriced SAM rows
// onto low-reach prose chains. When opted-in (=1), allow free Copy/SAM/TAGE-RAS
// extensions only when no neural pruning occurred (planned_k == neural_k) AND the
// tail reach probability meets the break-even threshold (default 0.22).
inline constexpr int sam_chain_k_limit(
    int planned_k, int neural_k, int m_max, int total_fork_rows,
    bool allow_unpruned_sam = false, double tail_reach = 1.0, double min_reach = 0.22
) noexcept {
    if (!allow_unpruned_sam || planned_k != neural_k || tail_reach < min_reach) {
        return planned_k;
    }
    const int rem = m_max - 1 - total_fork_rows;
    return planned_k > rem ? planned_k : rem;
}

inline bool greedy_adapt_k_enabled() noexcept {
    const char* v = std::getenv("DS41_C1_GREEDY_ADAPT_K");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Wave-4 opt-in (`DS41_C1_DUAL_CONF_CUTOFF`, default 0):
// Dual-confidence speculative prefix cutoff (100% TVD=0 under Shared-Gumbel BINV=1).
// Computes C_j = prod_{i=0..j} clamp(conf_i, 0, 1) along the primary draft chain and
// stops extending the speculative tree at the first j >= 1 where BOTH:
//   C_j < c_thresh (DS41_C1_DUAL_CONF_C, default 0.20) AND
//   p1[j] < p_thresh (DS41_C1_DUAL_CONF_P, default 0.75).
// Depth 0 (the first draft token) is always preserved. Optional request-local
// temperature gate (`DS41_C1_DUAL_CONF_MAX_TEMP`, default 0.70; 0.0 = unrestricted):
// when > 0.0, activates only for `0 < temp <= max_temp` (preserving greedy T=0
// unchanged and bypassing high-temperature regimes such as T=1.0).
struct DualConfCutoffConfig {
    static constexpr double kDefaultCThresh  = 0.20;
    static constexpr double kDefaultPThresh  = 0.75;
    static constexpr double kDefaultMaxTemp  = 0.70; // 0.0 = unrestricted (no upper temp gate)
    static constexpr double kMaxValidTemp    = 10.0;

    bool   enabled  = false;
    double c_thresh = kDefaultCThresh;
    double p_thresh = kDefaultPThresh;
    double max_temp = kDefaultMaxTemp;

    static bool parse_bool(const char* v) noexcept {
        if (!v || !*v) return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
    }

    static double parse_range(const char* v, double def, double lo, double hi) noexcept {
        if (!v || !*v) return def;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(d) || d < lo || d > hi) return def;
        return d;
    }

    static double parse_prob(const char* v, double def) noexcept {
        return parse_range(v, def, 0.0, 1.0);
    }

    static double parse_max_temp(const char* v) noexcept {
        return parse_range(v, kDefaultMaxTemp, 0.0, kMaxValidTemp);
    }

    void canonicalize() noexcept {
        c_thresh = static_cast<double>(std::llround(std::clamp(c_thresh, 0.0, 1.0) * 10000.0)) / 10000.0;
        p_thresh = static_cast<double>(std::llround(std::clamp(p_thresh, 0.0, 1.0) * 10000.0)) / 10000.0;
        max_temp = static_cast<double>(std::llround(std::clamp(max_temp, 0.0, kMaxValidTemp) * 10000.0)) / 10000.0;
    }

    static DualConfCutoffConfig from_env() noexcept {
        DualConfCutoffConfig cfg{};
        cfg.enabled  = parse_bool(std::getenv("DS41_C1_DUAL_CONF_CUTOFF"));
        cfg.c_thresh = parse_prob(std::getenv("DS41_C1_DUAL_CONF_C"), kDefaultCThresh);
        cfg.p_thresh = parse_prob(std::getenv("DS41_C1_DUAL_CONF_P"), kDefaultPThresh);
        cfg.max_temp = parse_max_temp(std::getenv("DS41_C1_DUAL_CONF_MAX_TEMP"));
        cfg.canonicalize();
        return cfg;
    }

    bool temp_eligible(float temp) const noexcept {
        if (!enabled) return false;
        if (max_temp <= 0.0) return true;
        // Tolerance 1e-6 ensures binary32 literals like 0.6f (~0.6000000238) match max_temp=0.60.
        return std::isfinite(temp) && temp > 0.0f && static_cast<double>(temp) <= max_temp + 1e-6;
    }

    uint64_t digest_u64() const noexcept {
        const uint64_t qc = static_cast<uint64_t>(std::llround(std::clamp(c_thresh, 0.0, 1.0) * 10000.0));
        const uint64_t qp = static_cast<uint64_t>(std::llround(std::clamp(p_thresh, 0.0, 1.0) * 10000.0));
        return 0x4443433100000000ULL | (static_cast<uint64_t>(enabled ? 1u : 0u) << 31) |
               ((qc & 0x7FFFu) << 16) | (qp & 0xFFFFu);
    }

    uint64_t max_temp_digest_u64() const noexcept {
        const uint64_t qt = static_cast<uint64_t>(std::llround(std::clamp(max_temp, 0.0, kMaxValidTemp) * 10000.0));
        return 0x44434D5400000000ULL | (qt & 0xFFFFFFFFULL);
    }
};

// Diagnostic-only opt-in (`DS41_W4_PRUNE_STATS`, default 0):
// Enables rank-0 Wave-4 provenance counters and periodic/shutdown summary logging.
// Keep 0 in production/timing runs for zero hot-path overhead.
inline bool env_w4_prune_stats_enabled() noexcept {
    return DualConfCutoffConfig::parse_bool(std::getenv("DS41_W4_PRUNE_STATS"));
}

// Returns surviving primary draft depth in [1..k_neural] (or k_neural unchanged when
// disabled, k_neural <= 1, or any conf[j]/p1[j] in [0, k_neural) is unavailable,
// negative, or non-finite). Sets *invalid_out = true iff enabled && k_neural > 1 and
// an input pointer/element failed prevalidation.
inline int dual_conf_prefix_limit(
    int k_neural,
    const float* draft_confs,
    const double* p1,
    const DualConfCutoffConfig& cfg,
    bool* invalid_out = nullptr
) noexcept {
    if (invalid_out) *invalid_out = false;
    if (!cfg.enabled || k_neural <= 1) return k_neural;
    if (!draft_confs || !p1) {
        if (invalid_out) *invalid_out = true;
        return k_neural;
    }
    // Prevalidate the full neural vector so any negative/NaN sentinel at any depth
    // triggers a clean no-cut fallback rather than silently converting to 0.0.
    for (int j = 0; j < k_neural; ++j) {
        if (!std::isfinite(draft_confs[j]) || draft_confs[j] < 0.0f ||
            !std::isfinite(p1[j]) || p1[j] < 0.0) {
            if (invalid_out) *invalid_out = true;
            return k_neural;
        }
    }
    double c_prod = std::clamp(static_cast<double>(draft_confs[0]), 0.0, 1.0);
    for (int j = 1; j < k_neural; ++j) {
        c_prod *= std::clamp(static_cast<double>(draft_confs[j]), 0.0, 1.0);
        const double pj = std::clamp(p1[j], 0.0, 1.0);
        if (c_prod < cfg.c_thresh && pj < cfg.p_thresh) {
            return j;
        }
    }
    return k_neural;
}

// T=0.0 greedy C1 adaptive-K survival ratio pruner (0-ULP greedy exact,
// stateless & BINV=1 deterministic):
//   k* = arg max_{k in 0..k_neural} (1 + sum_{j=0}^{k-1} prod_{i<=j} p_i) / (19.0 + 3.0 * k)
inline int plan_greedy_adapt_k(int k_neural, const float* conf) noexcept {
    if (k_neural <= 0 || !conf) return 0;
    double best_rate = 1.0 / 19.0;
    int best_k = 0;
    double reach = 1.0;
    double emit = 1.0;
    for (int k = 1; k <= k_neural; ++k) {
        const float raw = conf[k - 1];
        const double p = std::isfinite(raw) ? std::clamp(static_cast<double>(raw), 0.0, 1.0) : 0.0;
        reach *= p;
        emit += reach;
        const double rate = emit / (19.0 + 3.0 * static_cast<double>(k));
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

// Opt-in v2 T=0.0 greedy adaptive-K pruner using measured v0.8.0 T(M=1..8) + KV floor delta
// (0-ULP greedy exact, strictly lossless, BINV=1 deterministic when plant_t_ms is null).
inline int plan_greedy_adapt_k_v2(
    int k_neural, const float* conf, const c1::TreeCostV2Config& cfg,
    double kv_delta_ms = 0.0, const double* plant_t_ms = nullptr
) noexcept {
    if (!cfg.enabled) return plan_greedy_adapt_k(k_neural, conf);
    if (k_neural <= 0 || !conf) return 0;
    const double kv_ms = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    const double t0 = std::max(1.0, cfg.primary_ms(0, plant_t_ms) + kv_ms);
    double best_rate = 1.0 / t0;
    int best_k = 0;
    double reach = 1.0;
    double emit = 1.0;
    for (int k = 1; k <= k_neural; ++k) {
        const float raw = conf[k - 1];
        const double p = std::isfinite(raw) ? std::clamp(static_cast<double>(raw), 0.0, 1.0) : 0.0;
        reach *= p;
        emit += reach;
        const double tk = std::max(1.0, cfg.primary_ms(k, plant_t_ms) + kv_ms);
        const double rate = emit / tk;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

// Same-request chain prior, with a separate same-prefix sibling marginal.
// A continuation advances the prefix again. Never add MoE to an all-in price.
inline constexpr double prior(int k, int forks, int cont = 0,
                              double sibling_experts = Cost::sibling) noexcept {
    return Cost::union_size(k + cont) + forks * sibling_experts;
}

inline int64_t step_us(top16_bayes::RenewalCostUs prices, double experts) noexcept {
    return std::max<int64_t>(0, prices.step_us(5, 0) - std::llround(expert_us * prior(5, 0)))
           + std::llround(expert_us * experts);
}

struct Routes {
    uint16_t ids[taps][kTopK]{};
};

// Direct-mapped, request-local. Only the INPUT token of a committed target
// row may train the predictor. A collision, partial tap or miss needs no I/O.
struct History {
    struct Entry { int token = -1; Routes routes; };
    Entry entries[64]{};

    const Routes* find(int token) const noexcept {
        if (token < 0) return nullptr;
        const auto& e = entries[token % 64];
        return e.token == token ? &e.routes : nullptr;
    }

    void commit(int token, const uint16_t ids[taps][kTopK], uint8_t mask) noexcept {
        if (token < 0 || !ids || mask != (1u << taps) - 1) return;
        for (int l = 0; l < taps; ++l) {
            moe_tetris::ExpertMask384 m;
            m.or_with_eids(ids[l]);
            if (m.popcount() != kTopK) return;
        }
        auto& e = entries[token % 64];
        e.token = token;
        std::memcpy(e.routes.ids, ids, sizeof e.routes.ids);
    }
};

// Correct only the known subset's prior. Shrink the four-tap estimate
// toward the cold model since even repeated tokens can change routes.
struct Union {
    moe_tetris::ExpertMask384 seen[taps]{};
    int known = 0, siblings = 0;

    void add(const Routes* r, bool sibling = false) noexcept {
        if (!r) return;
        for (int l = 0; l < taps; ++l) seen[l].or_with_eids(r->ids[l]);
        ++known;
        siblings += sibling;
    }

    void merge(const Union& other) noexcept {
        for (int l = 0; l < taps; ++l) seen[l].or_with(other.seen[l]);
        known += other.known;
        siblings += other.siblings;
    }

    double correction(double sibling_experts = Cost::sibling) const noexcept {
        if (known < 2) return 0.;
        int count = 0;
        for (const auto& m : seen) count += m.popcount();
        const int f = std::min(siblings, known - 1);
        return .25 * (double(count) / taps - prior(known - 1 - f, f, 0, sibling_experts));
    }
};

// A routing-specific price takes precedence. Preserve the existing global
// override when unset. Nonpositive selects local E/T unless a global rate exists.
inline Rate env_hurdle(Rate global) noexcept {
    const char* value = std::getenv("DS41_C1_ROUTING_HURDLE_TPS");
    if (value && *value) {
        if (std::strcmp(value, "auto") == 0) return global;
        char* end = nullptr;
        const double tps = std::strtod(value, &end);
        if (end != value && !*end && std::isfinite(tps) && tps <= 1000.) {
            return tps > 0. ? Rate::from(float(tps), 1000000) : global;
        }
    }
    return global.cost_us ? global : Rate::from(90.f, 1000000);
}

inline Rate routing_hurdle() noexcept {
    static const Rate rate = env_hurdle(ytree_p28a::global_rate());
    return rate;
}

struct Planner {
    int available = 0;
    c1::TreeBudget budget{};
    top16_bayes::RenewalCostUs prices = c1_dink::ProseCost::prices(1200);
    Rate hurdle = routing_hurdle();
    c1::TreeCostV2Config cost_v2{};
    int64_t kv_delta_us = 0;
    const double* plant_t_ms = nullptr;
    float primary[Cost::max_k]{}, second[Cost::max_k]{}, third[Cost::max_k]{};
    const Routes* chain[max_rows]{};
    const Routes* alt[2*Cost::max_k]{};
    const Routes* continuation[2]{};

    // Input arrays have already passed B2, WPR, OCO and corpus augmentation.
    void prepare(int k, const double* p, const double* q, const double* r,
                 const joint_survival::Model& joint) noexcept {
        available = std::clamp(k, 0, max_rows - 1);
        auto prob = [](double x) { return std::isfinite(x) ? float(std::clamp(x, 0., 1.)) : 0.f; };
        for (int j = 0; j < available; ++j) {
            primary[j] = p ? prob(p[j]) : 0.f;
            second[j] = q ? prob(q[j]) : 0.f;
            third[j] = r ? prob(r[j]) : 0.f;
        }
        joint.apply(available, primary, second, third);
        for (int j = 0; j < available; ++j) {
            const float sum = second[j] + third[j];
            if (sum > 1.f - primary[j]) {
                const float scale = (1.f - primary[j]) / sum;
                second[j] *= scale;
                third[j] *= scale;
            }
        }
    }

    // Enumerate distinct sibling subsets, including both ranks at the same
    // depth. With a rollout its root must be first, even if its gain is lower.
    Plan plan(c1_dink::Rollout y = {}, Rate* result = nullptr, bool used_graph_y = false) const noexcept {
        const auto cap = budget.bounded(available);
        const int limit = std::clamp(available, 0, cap.rows - 1);
        const int forks = std::min(cap.forks, ytree_p28a::kMaxTreeBranches);
        const int n = y.depth >= 0 && y.depth < limit
            ? std::clamp(y.count, 0, std::min(2, available - 1 - y.depth)) : 0;
        const int64_t setup = y.count > 0 && !used_graph_y ? std::max<int64_t>(0, y.setup_us) : 0;
        Plan best{};
        Rate best_rate{};
        float reach = 1.f, emit = 1.f, gain[2*Cost::max_k]{};
        // Decode each known alternative once across all prefix lengths and subsets.
        Union prefix{}, siblings[2*Cost::max_k]{};
        for (int k = 0; k <= limit; ++k) {
            prefix.add(chain[k]);
            if (k) {
                gain[2*k-2] = reach * second[k-1];
                gain[2*k-1] = reach * third[k-1];
                if (forks && k < cap.rows-1) {
                    siblings[2*k-2].add(alt[2*k-2], true);
                    siblings[2*k-1].add(alt[2*k-1], true);
                }
                reach *= primary[k-1];
                emit += reach;
            }
            if (k < cap.min_k) continue;
            const int room = cap.rows - 1 - k;
            // Eight rows bound the exact search. Four siblings can only fit
            // at K <= 3 (six candidates). Keep route-dependent lower ranks.
            float remaining[2*Cost::max_k+1]{}, largest[2*Cost::max_k+1]{};
            for (int i = 2*k-1; i >= 0; --i) {
                remaining[i] = remaining[i+1] + gain[i];
                largest[i] = std::max(largest[i+1], gain[i]);
            }
            int chosen[c1::TreeBudget::max_forks]{};
            const double sib_exp_eff = cost_v2.enabled
                ? (cost_v2.sibling_ms * 1000.0 / expert_us)
                : Cost::sibling;
            const int64_t min_us = cost_v2.enabled
                ? std::max<int64_t>(0, static_cast<int64_t>(0.75 * static_cast<double>(cost_v2.sibling_us())) - 1)
                : static_cast<int64_t>(.75 * Cost::sibling * expert_us);
            auto search = [&](auto&& self, int first, int f, int c, float extra, const Union& u) -> void {
                const int64_t total_us = cost_v2.enabled
                    ? (cost_v2.step_us(k, f, c, kv_delta_us,
                                       std::llround(expert_us * u.correction(sib_exp_eff)),
                                       plant_t_ms) + setup)
                    : (step_us(prices, prior(k, f, c) + u.correction()) + setup);
                const auto rate = Rate::from(emit + extra, total_us);
                if (c1_dink::better_tree(rate, best_rate, hurdle)) {
                    best_rate = rate;
                    best = {};
                    best.K = k;
                    best.F = f;
                    best.total_fork_rows = f + c;
                    best.total_m = 1 + k + f + c;
                    best.expected_emit = emit + extra;
                    best.expected_ms = float(rate.cost_us)/1000.f;
                    for (int i = 0; i < c1::TreeBudget::max_forks && i < f; ++i) {
                        best.fork_depth[i] = chosen[i]/2;
                        best.fork_rank[i] = chosen[i]%2 + 1;
                        best.fork_len[i] = i ? 1 : 1 + c;
                    }
                }
                if (f >= forks || f + c >= room) return;
                // Bound every remaining subset by its entire suffix mass
                // and the best gain times free slots. Charge just one row
                // at maximum overlap (25% discount), rounding time down
                // and padding the FP32 sum. Y is evaluated separately.
                for (int i = first; i < 2*k; ++i) {
                    if (!(gain[i] > 0.f) || (c && i == 2*y.depth)) continue;
                    const float upper = std::min(remaining[i], largest[i] * (std::min(forks, room-c) - f));
                    const auto bound = Rate::from(emit + extra + upper + 1e-5f, rate.cost_us + min_us);
                    if (!c1_dink::better_tree(bound, best_rate, hurdle)) break;
                    chosen[f] = i;
                    if (alt[i]) {
                        auto branch = u;
                        branch.merge(siblings[i]);
                        self(self, i+1, f+1, c, extra + gain[i], branch);
                    } else {
                        self(self, i+1, f+1, c, extra + gain[i], u);
                    }
                }
            };
            search(search, 0, 0, 0, 0.f, prefix);
            if (!n || !forks || room < 2 || y.depth >= k) continue;
            const int root = 2*y.depth;
            float hit = gain[root], extra = hit;
            if (!(hit > 0.f)) continue;
            chosen[0] = root;
            auto branch = prefix;
            branch.merge(siblings[root]);
            for (int c = 1; c <= n && c < room; ++c) {
                branch.add(continuation[c-1]);
                hit *= ytree_p28a::yt_clamp01(y.conditional[c-1]);
                extra += hit;
                search(search, 0, 1, c, extra, branch);
            }
        }
        if (result) *result = best_rate;
        return best;
    }

    // Only one Markov rollout is available. Compare perfect continuations
    // at each eligible root against the unpaid tree, using cold future IDs.
    ytree_p28a::YTreeContTrigger preflight(int neural, const uint8_t* pure, const int* ids,
                                           const ytree_p28a::YTreeForkContConfig& cfg,
                                           int cached_depth_zero = 0) const noexcept {
        if (!cfg.enabled || !pure || !ids || budget.forks <= 0) return {};
        Rate best{};
        plan({}, &best);
        ytree_p28a::YTreeContTrigger trigger{};
        float reach = 1.f;
        const int k = std::min(available, neural);
        for (int d = 0; d+1 < k; ++d) {
            const float hit = reach * second[d];
            reach *= primary[d];
            if (!pure[d] || ids[d] < 0 || hit <= cfg.min_trigger_ev) continue;
            int n = 0;
            while (n < 2 && n+1 < cfg.max_fork_len && d+1+n < k && pure[d+1+n]) ++n;
            if (!n) continue;
            // The graph may cover only the first of two available rows.
            const int cached = d == 0 ? std::clamp(cached_depth_zero, 0, n) : 0;
            auto try_rollout = [&](int count, bool in_graph) {
                Rate rate{};
                const auto upper = plan({d, count, {1.f, 1.f}, ytree_p28a::MarkovCost::from(cfg).setup_us},
                                        &rate, in_graph);
                if (upper.fork_len[0] > 1 && c1_dink::better_tree(rate, best, hurdle)) {
                    trigger = {true, d, ids[d], upper.fork_len[0]-1, hit};
                    best = rate;
                }
            };
            if (cached) try_rollout(cached, true);
            if (n > cached) try_rollout(n, false);
        }
        return trigger;
    }
};

// L4 split-forward reference contract. One authoritative mask, broadcast
// before any TP rank resumes. Compact carry, taps, slots, KV lineage and
// DSpark window rows by original[], preserving absolute RNG positions.
// L2 scratch KV of excluded rows is discarded on rollback.
namespace l4 {

struct Row {
    int parent;       // original index, root = -1, parents precede children
    int token;        // target input, also the edge label from parent
    int position;     // absolute target sample position
    int slot;         // original primary or COW slot
    int reach_q24;    // unconditional probability of consuming this row
};

struct Cut {
    int count = 0;
    unsigned mask = 0;
    int original[max_rows]{};
    int parent[max_rows]{}; // compact indices
};

// Drop descendants of a missing parent. Always retain the root. Reject
// malformed trees, including ambiguous edges, before reading any samples.
DS41_CUT_HD Cut compact(const Row* rows, int n, unsigned wanted) noexcept {
    Cut out{};
    if (!rows || n < 1 || n > max_rows || rows[0].parent != -1) return {};
    int remap[max_rows]{};
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.position < 0 || r.slot < 0 || r.token < 0 || r.token >= kVocabSize) return {};
        if (i) {
            if (r.parent < 0 || r.parent >= i || r.position - 1 != rows[r.parent].position) return {};
            for (int j = 1; j < i; ++j)
                if (rows[j].parent == r.parent && rows[j].token == r.token) return {};
            if (!(wanted & (1u << i)) || !(out.mask & (1u << r.parent))) continue;
        }
        remap[i] = out.count;
        out.original[out.count] = i;
        out.parent[out.count++] = i ? remap[r.parent] : -1;
        out.mask |= 1u << i;
    }
    return out;
}

// Enumerate at most 128 subsets. Project the average L0..3 union onto
// L4..39. Per-layer IDs are separate. Missing or corrupt taps keep all.
// Integer scoring allows exact agreement, with ties favoring the full tree.
DS41_CUT_HD Cut decide(const Row* rows, int n, const Routes* early, bool binv,
                       bverify::SpecVerifyMode mode, int target_tps) noexcept {
    const auto full = compact(rows, n, ~0u);
    if (!full.count || !early || !eligible(true, binv, mode) || target_tps <= 0 || target_tps > 1000)
        return full;
    static_assert(taps == 4 && kNumLayers == 40);
    for (int i = 0; i < n; ++i) {
        if (rows[i].reach_q24 < 0 || rows[i].reach_q24 > (1<<24)) return full;
        for (int l = 0; l < taps; ++l) {
            for (int j = 0; j < kTopK; ++j) {
                const auto e = early[i].ids[l][j];
                if (e >= kNumRoutedExperts) return full;
                for (int a = 0; a < j; ++a) if (early[i].ids[l][a] == e) return full;
            }
        }
    }
    // Q24 tokens per distinct observed (layer, expert). 9 = (40-4)/4.
    const int64_t price = (int64_t(target_tps)*9*expert_bytes*(1LL<<24) + bytes_per_second/2)
                          / bytes_per_second;
    int64_t best = 0;
    unsigned keep = full.mask;
    for (int subset = int(full.mask); subset > 0; subset -= 2) {
        const unsigned mask = unsigned(subset);
        uint64_t seen[taps][kNumRoutedExperts/64]{};
        int64_t score = 0;
        bool closed = true;
        for (int i = 0; i < n; ++i) {
            if (!(mask & (1u << i))) continue;
            if (i && !(mask & (1u << rows[i].parent))) { closed = false; break; }
            score += rows[i].reach_q24;
            for (int l = 0; l < taps; ++l) {
                for (int j = 0; j < kTopK; ++j) {
                    const auto e = early[i].ids[l][j];
                    auto& word = seen[l][e/64];
                    const auto bit = 1ULL << (e%64);
                    if (!(word & bit)) score -= price;
                    word |= bit;
                }
            }
        }
        if (closed && (mask == full.mask || score > best)) {
            best = score;
            keep = mask;
        }
    }
    return compact(rows, n, keep);
}

struct Commit {
    int count = 0;
    int tokens[max_rows]{};
    int original[max_rows]{}; // the only eligible KV, tap and affinity writes
};

// Samples are dense in compact order and must come from full target rows
// with all six experts and the original seed and position. Missing child:
// emit the exact parent draw and stop. No path reads a pruned sample.
DS41_CUT_HD Commit verify(const Row* rows, int n, unsigned mask, const int* sampled,
                         unsigned complete, int remaining, int eos) noexcept {
    const auto cut = compact(rows, n, mask);
    if (!cut.count || mask != cut.mask || !sampled || remaining < 1 ||
        complete != (1u << cut.count) - 1u) return {};
    Commit out{};
    int i = 0;
    for (;;) {
        const int token = sampled[i];
        if (token < 0 || token >= kVocabSize) return {};
        out.original[out.count] = cut.original[i];
        out.tokens[out.count++] = token;
        if (token == eos || out.count == remaining) break;
        int child = i+1;
        while (child < cut.count && (cut.parent[child] != i || rows[cut.original[child]].token != token))
            ++child;
        if (child == cut.count) break;
        i = child;
    }
    return out;
}

} // namespace l4
#undef DS41_CUT_HD
} // namespace ds41::routing
