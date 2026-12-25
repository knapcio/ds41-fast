#include "ds41_c1_routing_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using ds41::c1::TreeCostV2Config;
using ds41::c1::TreePlantIdTable;
using ds41::c1::TreeRenewalState;
using ds41::routing::History;
using ds41::routing::Planner;
using ds41::routing::Rate;
using ds41::routing::Routes;
using ds41::routing::Union;

struct Lcg {
    uint64_t s;
    uint32_t next() noexcept {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(s >> 32);
    }
    double u01() noexcept { return static_cast<double>(next()) / 4294967296.0; }
};

Routes make_routes(Lcg& rng) noexcept {
    Routes r{};
    for (int l = 0; l < ds41::routing::taps; ++l) {
        int picked = 0;
        while (picked < ds41::kTopK) {
            const uint16_t e = static_cast<uint16_t>(rng.next() % 48u); // concentrated to force overlaps
            bool dup = false;
            for (int j = 0; j < picked; ++j) {
                if (r.ids[l][j] == e) { dup = true; break; }
            }
            if (!dup) r.ids[l][picked++] = e;
        }
    }
    return r;
}

// Exhaustive brute-force reference oracle for Planner::plan() with cost_v2 enabled.
ds41::ytree_p28a::YTreePlan brute_force_plan_v2(
    const Planner& pl,
    ds41::c1_dink::Rollout y,
    bool used_graph_y
) noexcept {
    using Cost = ds41::c1::ExpertTreeCost;
    const auto cap = pl.budget.bounded(pl.available);
    const int limit = std::clamp(pl.available, 0, cap.rows - 1);
    const int forks = std::min(cap.forks, ds41::ytree_p28a::kMaxTreeBranches);
    const int n = (y.depth >= 0 && y.depth < limit)
        ? std::clamp(y.count, 0, std::min(2, pl.available - 1 - y.depth)) : 0;
    const int64_t setup = (y.count > 0 && !used_graph_y) ? std::max<int64_t>(0, y.setup_us) : 0;
    const double sib_exp = pl.cost_v2.sibling_ms * 1000.0 / pl.us_per_expert;

    ds41::ytree_p28a::YTreePlan best{};
    Rate best_rate{};
    float reach = 1.f, emit = 1.f, gain[2 * Cost::max_k]{};
    Union prefix{}, siblings[2 * Cost::max_k]{};

    for (int k = 0; k <= limit; ++k) {
        prefix.add(pl.chain[k]);
        if (k) {
            gain[2 * k - 2] = reach * pl.second[k - 1];
            gain[2 * k - 1] = reach * pl.third[k - 1];
            if (forks && k < cap.rows - 1) {
                siblings[2 * k - 2].add(pl.alt[2 * k - 2], true);
                siblings[2 * k - 1].add(pl.alt[2 * k - 1], true);
            }
            reach *= pl.primary[k - 1];
            emit += reach;
        }
        if (k < cap.min_k) continue;
        const int room = cap.rows - 1 - k;

        int chosen[ds41::c1::TreeBudget::max_forks]{};
        auto eval_all = [&](auto&& self, int first, int f, int c, float extra, const Union& u) -> void {
            const int64_t total_us = pl.cost_v2.step_us(
                k, f, c, pl.kv_delta_us,
                std::llround(pl.us_per_expert * u.correction(sib_exp)),
                pl.plant_t_ms) + setup;
            const auto rate = Rate::from(emit + extra, total_us);
            if (ds41::c1_dink::better_tree(rate, best_rate, pl.hurdle)) {
                best_rate = rate;
                best = {};
                best.K = k;
                best.F = f;
                best.total_fork_rows = f + c;
                best.total_m = 1 + k + f + c;
                best.expected_emit = emit + extra;
                best.expected_ms = float(rate.cost_us) / 1000.f;
                for (int i = 0; i < ds41::c1::TreeBudget::max_forks && i < f; ++i) {
                    best.fork_depth[i] = chosen[i] / 2;
                    best.fork_rank[i] = chosen[i] % 2 + 1;
                    best.fork_len[i] = i ? 1 : 1 + c;
                }
            }
            if (f >= forks || f + c >= room) return;
            for (int i = first; i < 2 * k; ++i) {
                if (!(gain[i] > 0.f) || (c && i == 2 * y.depth)) continue;
                chosen[f] = i;
                if (pl.alt[i]) {
                    auto branch = u;
                    branch.merge(siblings[i]);
                    self(self, i + 1, f + 1, c, extra + gain[i], branch);
                } else {
                    self(self, i + 1, f + 1, c, extra + gain[i], u);
                }
            }
        };
        eval_all(eval_all, 0, 0, 0, 0.f, prefix);

        if (!n || !forks || room < 2 || y.depth >= k) continue;
        const int root = 2 * y.depth;
        float hit = gain[root], extra = hit;
        if (!(hit > 0.f)) continue;
        chosen[0] = root;
        auto branch = prefix;
        branch.merge(siblings[root]);
        for (int c = 1; c <= n && c < room; ++c) {
            branch.add(pl.continuation[c - 1]);
            hit *= ds41::ytree_p28a::yt_clamp01(y.conditional[c - 1]);
            extra += hit;
            eval_all(eval_all, 0, 1, c, extra, branch);
        }
    }
    return best;
}

void clear_v2_env() noexcept {
    const char* keys[] = {
        "DS41_C1_TREE_COST_V2",
        "DS41_C1_TREE_V2_SIBLING_MS",
        "DS41_C1_TREE_V2_CONT_MS",
        "DS41_C1_TREE_V2_CLOSED_LOOP",
        "DS41_C1_TREE_V2_RENEWAL_ALPHA",
        "DS41_C1_TREE_V2_BIAS_CORRECT",
        "DS41_C1_TREE_V2_BIAS_LO",
        "DS41_C1_TREE_V2_BIAS_HI",
        "DS41_C1_TREE_V2_BIAS_PRIOR_SPEC",
        "DS41_C1_TREE_V2_EMA_DECAY",
        "DS41_C1_TREE_V2_PRIOR_WEIGHT",
        "DS41_C1_TREE_V2_INIT_TPS",
        "DS41_C1_TREE_V2_MIN_TPS",
        "DS41_C1_TREE_V2_MAX_TPS",
        "DS41_C1_TREE_V2_PLANT_ID",
        "DS41_C1_TREE_V2_PLANT_ALPHA",
        "DS41_C1_TREE_V2_STEP_MS",
        "DS41_C1_TREE_COST_V2_MS",
    };
    for (const char* k : keys) unsetenv(k);
}

void test_default_off_parity() {
    clear_v2_env();
    // Promoted v0.11.0 default: enabled when unset/empty, plant_id stays opt-in.
    {
        const auto def_on = TreeCostV2Config::from_env();
        assert(def_on.enabled);
        assert(!def_on.plant_id);
        assert(def_on.digest_u64() != 0ULL);
        setenv("DS41_C1_TREE_COST_V2", "", 1);
        assert(TreeCostV2Config::from_env().enabled);
        // Malformed values fall back conservatively to disabled.
        setenv("DS41_C1_TREE_COST_V2", "2", 1);
        assert(!TreeCostV2Config::from_env().enabled);
    }

    // Explicit DS41_C1_TREE_COST_V2=0 restores bit-exact legacy v0.8.0 parity.
    setenv("DS41_C1_TREE_COST_V2", "0", 1);
    const auto cfg = TreeCostV2Config::from_env();
    assert(!cfg.enabled);
    assert(cfg.digest_u64() == 0ULL);

    ds41::RequestSpecState rs_stock{};
    rs_stock.reset();
    const uint64_t h0 = rs_stock.state_hash_u64();
    assert(!rs_stock.tree_v2_state.active);
    rs_stock.tree_v2_state.observe_step(cfg, 3, 2.5, 29.0, true);
    assert(!rs_stock.tree_v2_state.active);
    assert(rs_stock.state_hash_u64() == h0);

    // Planner bit-exact parity when cost_v2.enabled == false.
    const double p1[5] = {0.72, 0.65, 0.58, 0.50, 0.42};
    const double p2[5] = {0.16, 0.14, 0.12, 0.10, 0.08};
    const double p3[5] = {0.06, 0.05, 0.04, 0.03, 0.02};
    ds41::joint_survival::Model jm{};
    Planner pl_stock{};
    pl_stock.prepare(5, p1, p2, p3, jm);
    pl_stock.budget = {8, 4, 1};
    pl_stock.hurdle = Rate::from(90.f, 1000000);
    const auto out_stock = pl_stock.plan();

    Planner pl_v2off = pl_stock;
    pl_v2off.cost_v2 = cfg;
    pl_v2off.hurdle = rs_stock.tree_v2_state.effective_hurdle(cfg, pl_stock.hurdle);
    const auto out_v2off = pl_v2off.plan();
    assert(out_stock.K == out_v2off.K);
    assert(out_stock.F == out_v2off.F);
    assert(out_stock.total_m == out_v2off.total_m);
    assert(out_stock.expected_ms == out_v2off.expected_ms);

    // Greedy T=0 bit-exact parity when disabled.
    const float confs[7] = {0.92f, 0.88f, 0.82f, 0.78f, 0.70f, 0.62f, 0.55f};
    assert(ds41::routing::plan_greedy_adapt_k(7, confs) ==
           ds41::routing::plan_greedy_adapt_k_v2(7, confs, cfg));
}

void test_zero_moe_double_counting() {
    // Union::correction(sib_exp) is a zero-mean residual around prior(n_prim-1, n_sib).
    // Verify:
    //  1) single known root -> correction == 0
    //  2) identical sibling route (100% overlap) -> negative discount (-0.25 * sib_exp)
    //  3) disjoint sibling route (6 new experts > sib_exp) -> positive surcharge
    Routes r_same{};
    Routes r_disjoint{};
    for (int l = 0; l < ds41::routing::taps; ++l) {
        for (int j = 0; j < ds41::kTopK; ++j) {
            r_same.ids[l][j] = static_cast<uint16_t>(j);
            r_disjoint.ids[l][j] = static_cast<uint16_t>(j + ds41::kTopK);
        }
    }
    const double sib_exp = 1.78 * 1000.0 / ds41::routing::expert_us;
    Union u0{};
    u0.add(&r_same, false);
    assert(std::fabs(u0.correction(sib_exp)) < 1e-12);

    Union u_overlap = u0;
    u_overlap.add(&r_same, true);
    const double c_ov = u_overlap.correction(sib_exp);
    assert(std::fabs(c_ov - (-0.25 * sib_exp)) < 1e-9);

    Union u_disj = u0;
    u_disj.add(&r_disjoint, true);
    const double c_dj = u_disj.correction(sib_exp);
    assert(std::fabs(c_dj - 0.25 * (6.0 - sib_exp)) < 1e-9);
    assert(c_dj > 0.0 && c_ov < 0.0);

    // Base step_us with route_corr_us=0 equals exact measured v0.8.0 T(M) + f*sib + c*cont.
    TreeCostV2Config cfg{};
    cfg.enabled = true;
    assert(cfg.step_us(0, 0, 0) == 21000);
    assert(cfg.step_us(1, 0, 0) == 23420);
    assert(cfg.step_us(5, 0, 0) == 31770);
    assert(cfg.step_us(7, 0, 0) == 34870);
    assert(cfg.step_us(8, 0, 0) == 38500);
    assert(std::fabs(cfg.primary_ms(8) - 38.50) < 1e-9);
    assert(cfg.step_us(3, 1, 0) == 27780 + 1780);
    assert(cfg.step_us(3, 1, 2) == 27780 + 1780 + 2 * 1890);
}

void test_branch_and_bound_exact_oracle(const ds41::tp3_cost::Scale& scale = {}) {
    Lcg rng{0x123456789ABCDEF0ULL};
    ds41::joint_survival::Model jm{};
    TreeCostV2Config cfg{};
    cfg.enabled = true;
    cfg.scale_defaults(scale);

    for (int tc = 0; tc < 400; ++tc) {
        cfg.sibling_ms = (1.40 + 0.70 * rng.u01()) * scale.expert;
        cfg.cont_ms    = (1.50 + 0.60 * rng.u01()) * scale.expert;
        const int avail = 2 + static_cast<int>(rng.next() % 6u); // 2..7
        double p1[7]{}, p2[7]{}, p3[7]{};
        for (int j = 0; j < avail; ++j) {
            p1[j] = 0.25 + 0.70 * rng.u01();
            const double rem = 1.0 - p1[j];
            p2[j] = rem * (0.10 + 0.60 * rng.u01());
            p3[j] = rem * (0.05 + 0.30 * rng.u01());
        }
        Planner pl{};
        pl.prepare(avail, p1, p2, p3, jm);
        pl.budget = {8, 1 + static_cast<int>(rng.next() % 4u), 1};
        pl.cost_v2 = cfg;
        pl.us_per_expert *= scale.expert;
        pl.kv_delta_us = (tc % 5 == 0) ? 25000 : 0;
        const float h_tps = (tc % 7 == 0) ? 0.f : static_cast<float>(65.0 + 95.0 * rng.u01());
        pl.hurdle = h_tps > 0.f ? Rate::from(h_tps, 1000000) : Rate{};

        Routes r_chain[8]{}, r_alt[14]{}, r_cont[2]{};
        for (int i = 0; i <= avail; ++i) {
            if (rng.u01() < 0.65) {
                r_chain[i] = make_routes(rng);
                pl.chain[i] = &r_chain[i];
            }
        }
        for (int i = 0; i < 2 * avail; ++i) {
            if (rng.u01() < 0.65) {
                r_alt[i] = make_routes(rng);
                pl.alt[i] = &r_alt[i];
            }
        }
        for (int c = 0; c < 2; ++c) {
            if (rng.u01() < 0.5) {
                r_cont[c] = make_routes(rng);
                pl.continuation[c] = &r_cont[c];
            }
        }

        ds41::c1_dink::Rollout y{};
        if (tc % 2 == 0 && avail >= 3) {
            y.depth = static_cast<int>(rng.next() % static_cast<uint32_t>(avail - 1));
            y.count = 1 + static_cast<int>(rng.next() % 2u);
            y.conditional[0] = static_cast<float>(0.3 + 0.6 * rng.u01());
            y.conditional[1] = static_cast<float>(0.2 + 0.6 * rng.u01());
            y.setup_us = 80;
        }
        const bool used_graph_y = (tc % 3 == 0);

        const auto fast = pl.plan(y, nullptr, used_graph_y);
        const auto ref  = brute_force_plan_v2(pl, y, used_graph_y);
        assert(fast.K == ref.K);
        assert(fast.F == ref.F);
        assert(fast.total_m == ref.total_m);
        assert(fast.total_fork_rows == ref.total_fork_rows);
        assert(std::fabs(fast.expected_emit - ref.expected_emit) < 1e-6f);
        assert(std::fabs(fast.expected_ms - ref.expected_ms) < 1e-5f);
        for (int fi = 0; fi < fast.F; ++fi) {
            assert(fast.fork_depth[fi] == ref.fork_depth[fi]);
            assert(fast.fork_rank[fi] == ref.fork_rank[fi]);
            assert(fast.fork_len[fi] == ref.fork_len[fi]);
        }
    }
}

void test_closed_loop_bias_corrected_regimes() {
    TreeCostV2Config cfg{};
    cfg.enabled = true;
    cfg.closed_loop = true;
    cfg.bias_correct = true;
    cfg.renewal_alpha = 1.00;

    // 1. Overconfident prose/Korean regime: pred_emit=3.10, actual_emit=2.25, step_ms=28.5 ->
    //    raw_tps ~ 79, bias ~ (0.50+1.25)/(0.50+2.10) ~ 0.673 -> effective hurdle ~ 117 tok/s (> 90)!
    TreeRenewalState st_prose{};
    st_prose.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_prose.observe_step(cfg, (t % 4 == 0) ? 3 : 2, 3.10, 28.5, true);
    }
    const double h_prose = st_prose.current_hurdle_tps(cfg);
    assert(h_prose > 110.0 && h_prose < 145.0);

    // Compare with naive (uncorrected) closed-loop: drops BELOW 90 (the overconfidence death spiral!).
    TreeCostV2Config cfg_naive = cfg;
    cfg_naive.bias_correct = false;
    assert(st_prose.current_hurdle_tps(cfg_naive) < 85.0);

    // 2. Well-calibrated thinking/proof regime: pred_emit=3.05, actual_emit=3.10, step_ms=31.0 ->
    //    raw_tps ~ 100, bias ~ 1.02 -> effective hurdle ~ 98 tok/s (preserves good forks!).
    TreeRenewalState st_think{};
    st_think.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_think.observe_step(cfg, (t % 10 == 0) ? 4 : 3, 3.05, 31.0, true);
    }
    const double h_think = st_think.current_hurdle_tps(cfg);
    assert(h_think > 88.0 && h_think < 108.0);

    // 3. High-acceptance code regime: pred_emit=4.90, actual_emit=4.80, step_ms=33.0 ->
    //    raw_tps ~ 145, bias ~ 0.97 -> effective hurdle ~ 149 tok/s (prunes junk secondary forks!).
    TreeRenewalState st_code{};
    st_code.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_code.observe_step(cfg, (t % 5 == 0) ? 4 : 5, 4.90, 33.0, true);
    }
    const double h_code = st_code.current_hurdle_tps(cfg);
    assert(h_code > 135.0 && h_code < 165.0);

    // 4. Short tool-call regime (8 steps): prior_weight=6 keeps hurdle smoothly bounded.
    TreeRenewalState st_tool{};
    st_tool.reset(cfg);
    for (int t = 0; t < 8; ++t) {
        st_tool.observe_step(cfg, (t % 2 == 0) ? 4 : 5, 4.5, 32.5, true);
    }
    const double h_tool = st_tool.current_hurdle_tps(cfg);
    assert(h_tool >= 100.0 && h_tool <= 145.0);

    // 5. Long-context (64K, step_ms ~ 80 ms): renewal rate drops naturally -> deeper speculation!
    TreeRenewalState st_long{};
    st_long.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_long.observe_step(cfg, 3, 3.0, 82.0, true);
    }
    const double h_long = st_long.current_hurdle_tps(cfg);
    assert(h_long >= cfg.min_tps && h_long < 45.0);
}

void test_k0_low_exposure_recovery() {
    // Planner-in-the-loop test with MIN_K=0:
    // Repeated K=0 steps (E_hat = emitted = 1, 21 ms) must NOT decay bias_ratio
    // to 0.55 or trap the planner in K=0!
    TreeCostV2Config cfg{};
    cfg.enabled = true;
    cfg.closed_loop = true;
    cfg.bias_correct = true;
    cfg.renewal_alpha = 1.00;
    cfg.canonicalize();

    ds41::joint_survival::Model jm{};
    TreeRenewalState st{};
    st.reset(cfg);

    const double dead_p1[5] = {0.01, 0.01, 0.01, 0.01, 0.01};
    const double zero_p[5]  = {0.0, 0.0, 0.0, 0.0, 0.0};

    for (int t = 0; t < 45; ++t) {
        Planner pl{};
        pl.prepare(5, dead_p1, zero_p, zero_p, jm);
        pl.budget = {8, 4, /*min_k=*/0};
        pl.cost_v2 = cfg;
        pl.hurdle = st.effective_hurdle(cfg, Rate::from(90.f, 1000000));
        const auto plan = pl.plan();
        assert(plan.K == 0 && plan.F == 0);
        st.observe_step(cfg, /*emitted=*/1, plan.expected_emit, plan.expected_ms, true);
    }
    // Bias stays strictly neutral (1.0), and hurdle converges to ~1/0.021 = 47.62 tok/s!
    assert(st.bias_steps == 0u);
    assert(std::fabs(st.current_bias_ratio(cfg) - 1.0) < 1e-12);
    const double h_after_k0 = st.current_hurdle_tps(cfg);
    assert(h_after_k0 > 45.0 && h_after_k0 < 52.0);

    // Calibrated p1=0.15 earns 0.15 / 2.42 ms = 61.98 tok/s > ~48 tok/s -> MUST recover to K >= 1!
    const double rec_p1[5] = {0.15, 0.05, 0.05, 0.05, 0.05};
    Planner pl_rec{};
    pl_rec.prepare(5, rec_p1, zero_p, zero_p, jm);
    pl_rec.budget = {8, 4, /*min_k=*/0};
    pl_rec.cost_v2 = cfg;
    pl_rec.hurdle = st.effective_hurdle(cfg, Rate::from(90.f, 1000000));
    const auto rec_plan = pl_rec.plan();
    assert(rec_plan.K >= 1);

    // Tiny non-zero exposure (E_hat = 1.05, actual = 1) shrinks smoothly toward neutral.
    TreeRenewalState st_tiny{};
    st_tiny.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_tiny.observe_step(cfg, 1, 1.05, 23.42, true);
    }
    assert(st_tiny.current_bias_ratio(cfg) > 0.85);

    // Genuine high-exposure misses (E_hat = 3.5, actual = 1) MUST still reduce bias_ratio to bias_lo.
    TreeRenewalState st_miss{};
    st_miss.reset(cfg);
    for (int t = 0; t < 40; ++t) {
        st_miss.observe_step(cfg, 1, 3.50, 29.85, true);
    }
    assert(std::fabs(st_miss.current_bias_ratio(cfg) - cfg.bias_lo) < 1e-9);
}

void test_greedy_t0_v2() {
    TreeCostV2Config cfg{};
    cfg.enabled = true;

    // High-confidence tail where 19 + 3*k overprices M=7..8 vs measured v0.8.0 (+1.82/+1.28 ms):
    // reach[0..6] = 0.85, 0.7225, 0.614, 0.522, 0.444, 0.377, 0.321.
    // Under 19+3k: k=5 rate = 4.152/34 = 0.1221, k=6 rate = 4.530/37 = 0.1224, k=7 rate = 4.850/40 = 0.1213 (drops k=7!)
    // Under v0.8.0 T(M): k=6 rate = 4.530/33.59 = 0.1349, k=7 rate = 4.850/34.87 = 0.1391 (keeps k=7!)
    const float high_tail[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    const int k_old = ds41::routing::plan_greedy_adapt_k(7, high_tail);
    const int k_new = ds41::routing::plan_greedy_adapt_k_v2(7, high_tail, cfg);
    assert(k_old == 6);
    assert(k_new == 7);

    // Low-confidence step still prunes aggressively to k=0..1.
    const float dead[5] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    assert(ds41::routing::plan_greedy_adapt_k_v2(5, dead, cfg) == 0);

    // Long context (+50 ms KV delta) keeps deeper chains because fixed step cost is higher.
    const float mid[5] = {0.55f, 0.50f, 0.45f, 0.40f, 0.35f};
    const int k_short = ds41::routing::plan_greedy_adapt_k_v2(5, mid, cfg, 0.0);
    const int k_long  = ds41::routing::plan_greedy_adapt_k_v2(5, mid, cfg, 50.0);
    assert(k_long >= k_short);
}

void test_plant_id_and_binv_determinism() {
    TreeCostV2Config cfg{};
    cfg.enabled = true;
    TreePlantIdTable pt{};
    pt.seed(cfg);

    // Extreme glitch observation (1000 ms) is clamped to <= 2.0 * cur.
    const double before_m4 = pt.t_ms[4];
    assert(pt.observe_primary_step(4, 1000.0, 0.12));
    assert(pt.t_ms[4] <= before_m4 * (1.0 + 0.12) + 1e-6);
    // Monotonicity across ALL buckets (including two already-observed knots!) preserved.
    for (int i = 0; i < 15; ++i) {
        assert(pt.observe_primary_step(4, 48.0, 0.25));
        assert(pt.observe_primary_step(5, 22.0, 0.25));
        for (int m = 2; m <= TreeCostV2Config::kMaxM; ++m) {
            assert(pt.t_ms[m] >= pt.t_ms[m - 1]);
        }
    }
    // M=9 plant-ID observation is valid now (kMaxM=9); out-of-range M=10 rejected cleanly.
    assert(pt.observe_primary_step(9, 40.0, 0.12));
    assert(pt.obs_count[9] == 1u);
    assert(pt.t_ms[9] >= pt.t_ms[8]);
    // One node: prices up to 600 ms, and one fast step must not cut the others to the 250 ms of the other node counts.
    TreeCostV2Config one{};
    one.offload_world = 1;
    for (int m = 1; m <= TreeCostV2Config::kMaxM; ++m) one.step_ms[m] = 549.0 + m;
    TreePlantIdTable slow{};
    slow.seed(one);
    assert(slow.observe_primary_step(1, 400.0, 0.12));
    assert(slow.t_ms[1] > 500.0 && slow.t_ms[1] < 550.0 && slow.t_ms[9] > 500.0);
    // Invalid inputs rejected cleanly.
    assert(!pt.observe_primary_step(0, 25.0, 0.12));
    assert(!pt.observe_primary_step(10, 25.0, 0.12));
    assert(!pt.observe_primary_step(3, -5.0, 0.12));
    assert(!pt.observe_primary_step(3, std::nan(""), 0.12));

    // Strict BINV=1 determinism across two independent RequestSpecState instances.
    ds41::RequestSpecState a{}, b{};
    a.reset({}, false, {}, {}, {}, {}, cfg);
    b.reset({}, false, {}, {}, {}, {}, cfg);
    assert(a.state_hash_u64() == b.state_hash_u64());
    for (int step = 0; step < 25; ++step) {
        const int emit = 1 + (step % 4);
        const double pred = 2.6 + 0.1 * (step % 3);
        const double mod_ms = static_cast<double>(cfg.step_us(3, 1, 0)) * 0.001;
        a.tree_v2_state.observe_step(cfg, emit, pred, mod_ms, true);
        b.tree_v2_state.observe_step(cfg, emit, pred, mod_ms, true);
        assert(a.tree_v2_state.digest_u64() == b.tree_v2_state.digest_u64());
        assert(a.state_hash_u64() == b.state_hash_u64());
    }
}

void test_env_and_startup_digest_sensitivity() {
    clear_v2_env();
    setenv("DS41_C1_TREE_COST_V2", "1", 1);
    const auto base = TreeCostV2Config::from_env();
    assert(base.enabled);
    const uint64_t d0 = base.digest_u64();
    assert(d0 != 0ULL);

    // Every tunable knob must alter the TP4 startup agreement digest!
    auto check_changes = [&](const char* key, const char* val) {
        clear_v2_env();
        setenv("DS41_C1_TREE_COST_V2", "1", 1);
        setenv(key, val, 1);
        const auto c = TreeCostV2Config::from_env();
        assert(c.digest_u64() != d0);
    };
    check_changes("DS41_C1_TREE_V2_SIBLING_MS", "1.60");
    check_changes("DS41_C1_TREE_V2_CONT_MS", "1.75");
    check_changes("DS41_C1_TREE_V2_CLOSED_LOOP", "0");
    check_changes("DS41_C1_TREE_V2_RENEWAL_ALPHA", "0.95");
    check_changes("DS41_C1_TREE_V2_BIAS_CORRECT", "0");
    check_changes("DS41_C1_TREE_V2_BIAS_PRIOR_SPEC", "0.75");
    check_changes("DS41_C1_TREE_V2_PLANT_ID", "1");
    check_changes("DS41_C1_TREE_V2_STEP_MS", "1:20.0,4:28.0,8:36.0");
    check_changes("DS41_C1_TREE_V2_STEP_MS", "9:41.25");
    check_changes("DS41_C1_TREE_COST_V2_MS", "21.0,23.5,26.0,28.0,30.0,32.0,33.8,35.0");
    check_changes("DS41_C1_TREE_COST_V2_MS", "21.0,23.5,26.0,28.0,30.0,32.0,33.8,35.0,36.8");

    // Verify 8-entry backward-compat and 9-entry positional parsing via DS41_C1_TREE_COST_V2_MS.
    {
        clear_v2_env();
        setenv("DS41_C1_TREE_COST_V2", "1", 1);
        setenv("DS41_C1_TREE_COST_V2_MS", "21.0,23.5,26.0,28.0,30.0,32.0,33.8,35.0", 1);
        const auto c8 = TreeCostV2Config::from_env();
        assert(std::fabs(c8.primary_ms(7) - 35.0) < 1e-9);
        assert(c8.primary_ms(8) >= c8.primary_ms(7));

        setenv("DS41_C1_TREE_COST_V2_MS", "21.0,23.5,26.0,28.0,30.0,32.0,33.8,35.0,36.8", 1);
        const auto c9 = TreeCostV2Config::from_env();
        assert(std::fabs(c9.primary_ms(8) - 36.8) < 1e-9);
        assert(c9.digest_u64() != c8.digest_u64());

        // Non-monotone or wrong-count positional CSV rejected cleanly.
        TreeCostV2Config bad = base;
        assert(!bad.apply_step_ms_spec("21.0,23.0,25.0"));
        assert(!bad.apply_step_ms_spec("21.0,23.0,22.0,28.0,30.0,32.0,33.8,35.0"));
        assert(!bad.apply_step_ms_spec("21.0,23.5,26.0,28.0,30.0,32.0,33.8,35.0,34.0"));
        assert(std::fabs(bad.primary_ms(8) - 38.50) < 1e-9);
    }

    // Canonical microsecond quantization: 1.78049 -> 1780 us, 1.78051 -> 1781 us MUST differ!
    clear_v2_env();
    setenv("DS41_C1_TREE_COST_V2", "1", 1);
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "1.78049", 1);
    const auto c_lo = TreeCostV2Config::from_env();
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "1.78051", 1);
    const auto c_hi = TreeCostV2Config::from_env();
    assert(c_lo.sibling_us() == 1780);
    assert(c_hi.sibling_us() == 1781);
    assert(c_lo.sibling_ms == 1.780);
    assert(c_hi.sibling_ms == 1.781);
    assert(c_lo.digest_u64() != c_hi.digest_u64());

    // Two inputs quantizing to the same effective microsecond produce identical config & digest.
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "1.78040", 1);
    const auto c_lo2 = TreeCostV2Config::from_env();
    assert(c_lo2.sibling_us() == c_lo.sibling_us());
    assert(c_lo2.sibling_ms == c_lo.sibling_ms);
    assert(c_lo2.digest_u64() == c_lo.digest_u64());

    // Singleton step-table overrides must preserve full-table monotonicity!
    TreeCostV2Config mono = base;
    assert(!mono.apply_step_ms_spec("4:10.0")); // < step_ms[3] = 25.89 -> rejected!
    assert(!mono.apply_step_ms_spec("2:99.0")); // > step_ms[3] = 25.89 -> rejected!
    assert(mono.step_ms[4] == base.step_ms[4]);
    assert(mono.step_ms[2] == base.step_ms[2]);
    assert(mono.apply_step_ms_spec("4:28.00")); // between 25.89 and 29.85 -> accepted!
    assert(mono.step_ms[4] == 28.00);
    for (int m = 2; m <= TreeCostV2Config::kMaxM; ++m) {
        assert(mono.step_ms[m] >= mono.step_ms[m - 1]);
    }

    // Bias clamp bounds must always contain neutral 1.0 (reject BIAS_HI < 1.0 and BIAS_LO > 1.0).
    clear_v2_env();
    setenv("DS41_C1_TREE_COST_V2", "1", 1);
    setenv("DS41_C1_TREE_V2_BIAS_HI", "0.70", 1);
    setenv("DS41_C1_TREE_V2_BIAS_LO", "1.20", 1);
    const auto neutral_guarded = TreeCostV2Config::from_env();
    assert(neutral_guarded.bias_lo == TreeCostV2Config::kDefaultBiasLo);
    assert(neutral_guarded.bias_hi == TreeCostV2Config::kDefaultBiasHi);
    assert(neutral_guarded.bias_lo <= 1.0 && neutral_guarded.bias_hi >= 1.0);
    TreeCostV2Config manual_bad = neutral_guarded;
    manual_bad.bias_lo = 1.25;
    manual_bad.bias_hi = 0.70;
    manual_bad.canonicalize();
    assert(manual_bad.bias_lo == 1.0 && manual_bad.bias_hi == 1.0);

    // Malformed / out-of-range values fall back safely to defaults.
    clear_v2_env();
    setenv("DS41_C1_TREE_COST_V2", "1", 1);
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "nan", 1);
    setenv("DS41_C1_TREE_V2_RENEWAL_ALPHA", "99.0", 1);
    setenv("DS41_C1_TREE_V2_STEP_MS", "bad:spec", 1);
    const auto safe = TreeCostV2Config::from_env();
    assert(safe.digest_u64() == d0);

    clear_v2_env();
}

// DS41_TP3_COST_SCALE: three ranks only, opt-in, and an explicit price always wins.
void test_three_rank_prices() {
    using ds41::StaticSpecCostTable;
    namespace tp3 = ds41::tp3_cost;
    static_assert(ds41::tp::tp_feature_policy(2).sampled_tree && ds41::tp::tp_feature_policy(3).sampled_tree &&
                  ds41::tp::tp_feature_policy(4).sampled_tree);
    static_assert(ds41::tp::tp_feature_policy(1).sampled_tree && !ds41::tp::tp_feature_policy(5).sampled_tree);
    static_assert(!ds41::tp::tp_feature_policy(3).c1_t1 && ds41::tp::tp_feature_policy(4).c1_t1);
    clear_v2_env();
    unsetenv("DS41_TP3_COST_SCALE");
    const uint64_t four = TreeCostV2Config::from_env().digest_u64();
    const uint64_t four_static = StaticSpecCostTable::from_env().tree_cost_digest(true, 1.2);
    assert(!tp3::from_env(3).on());
    setenv("DS41_TP3_COST_SCALE", "yes", 1);
    assert(!tp3::from_env(3).on());
    setenv("DS41_TP3_COST_SCALE", "1", 1);
    for (int world : {1, 2, 4}) {
        const auto s = tp3::from_env(world);
        assert(!s.on() && s.expert == 1.0);
        assert(TreeCostV2Config::from_env(s).digest_u64() == four);
        assert(StaticSpecCostTable::from_env(s).tree_cost_digest(true, 1.2) == four_static);
    }

    const auto s = tp3::from_env(3);
    assert(s.on());
    const auto c = TreeCostV2Config::from_env(s);
    assert(c.digest_u64() != four);
    // Four-rank stage medians scaled by shard width (4/3 experts and vocabulary, 3/2 heads), M = 1..9.
    const double by_stage[] = {25.2, 28.5, 31.9, 34.6, 37.5, 40.3, 42.6, 44.7, 49.4};
    for (int m = 1; m <= TreeCostV2Config::kMaxM; ++m) assert(std::fabs(c.step_ms[m] - by_stage[m - 1]) < 0.35);
    assert(std::fabs(c.sibling_ms - 2.37) < 0.01 && std::fabs(c.cont_ms - 2.52) < 0.01);
    assert(std::fabs(c.init_tps * c.step_ms[6] - 90.0 * 31.77) < 1.0);
    // A sibling is worth the same number of experts, so the correction for shared routes stays unbiased.
    assert(std::fabs(c.sibling_ms / s.expert - TreeCostV2Config::kDefaultSiblingMs) < 1e-3);

    setenv("DS41_C1_TREE_COST_V2_MS", "24,27,30,33,36,39,42,45,48", 1);
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "2.1", 1);
    const auto measured = TreeCostV2Config::from_env(s);
    assert(measured.step_ms[1] == 24.0 && measured.step_ms[9] == 48.0 && measured.sibling_ms == 2.1);
    assert(measured.cont_ms == c.cont_ms);
    clear_v2_env();

    const StaticSpecCostTable old = StaticSpecCostTable::from_env();
    StaticSpecCostTable t = StaticSpecCostTable::from_env(s);
    assert(std::fabs(t.step_ms(1) - old.step_ms(1) * s.first_row) < 1e-9);
    assert(std::fabs((t.step_ms(6) - t.step_ms(1)) - (old.step_ms(6) - old.step_ms(1)) * s.more_rows) < 1e-9);
    for (int32_t pos : StaticSpecCostTable::kPositions) {
        const double was = static_cast<double>(old.floor_us(pos) - old.floor_us(0));
        assert(std::fabs(static_cast<double>(t.floor_us(pos) - t.floor_us(0)) - was * s.context) < 2.0);
    }
    setenv("DS41_C1_TREE_FLOOR_MS", "31", 1);
    t = StaticSpecCostTable::from_env(s);
    assert(t.base_step_ms == 31.0 && t.per_row_ms == old.per_row_ms * s.more_rows);
    unsetenv("DS41_C1_TREE_FLOOR_MS");
    unsetenv("DS41_TP3_COST_SCALE");

    test_branch_and_bound_exact_oracle(tp3::kThreeRanks);
}

// DS41_C1_K8_UNLOCK_TP3: at two or three ranks M=9 gets another price, and four ranks see nothing of it.
void test_three_rank_k8_unlock() {
    clear_v2_env();
    unsetenv("DS41_C1_K8_UNLOCK_TP3");
    const TreeCostV2Config four = TreeCostV2Config::from_env();
    assert(!four.k8_unlocked && four.step_ms[9] == 38.50);
    assert(four.digest_u64() == 0xa7e8257f75ec951fULL); // of the release before the switch
    for (const char* v : {"", "0", "1", "junk"}) {
        setenv("DS41_C1_K8_UNLOCK_TP3", v, 1);
        for (int world : {1, 4}) {
            const auto c = TreeCostV2Config::from_env({}, world);
            assert(!c.k8_unlocked && c.step_ms[9] == 38.50 && c.digest_u64() == four.digest_u64());
        }
        // Anything but unset, empty and "1" switches it off, and then two/three ranks plan like four.
        for (int world : {2, 3}) {
            const auto c_un = TreeCostV2Config::from_env({}, world);
            assert(c_un.k8_unlocked == (v[0] == '\0' || v[0] == '1'));
            assert((c_un.digest_u64() == four.digest_u64()) == !c_un.k8_unlocked);
        }
    }
    unsetenv("DS41_C1_K8_UNLOCK_TP3");

    const auto three = TreeCostV2Config::from_env({}, 3);
    assert(three.k8_unlocked && three.step_ms[9] == 36.10);
    for (int m = 1; m <= 8; ++m) assert(three.step_ms[m] == four.step_ms[m]);
    assert(three.sibling_ms == four.sibling_ms && three.cont_ms == four.cont_ms && three.init_tps == four.init_tps);

    // With the scaled three-rank prices the ninth row keeps its ratio, and a measured price wins.
    const auto scaled = TreeCostV2Config::from_env(ds41::tp3_cost::kThreeRanks, 3);
    assert(std::fabs(scaled.step_ms[9] / scaled.step_ms[8] - ds41::tp3_cost::kM9OverM8) < 1e-4);
    setenv("DS41_C1_TREE_COST_V2_MS", "9:39.25", 1);
    assert(TreeCostV2Config::from_env({}, 3).step_ms[9] == 39.25);
    // The same prices with and without the switch still plan differently, so ranks must agree on it.
    const uint64_t on = TreeCostV2Config::from_env({}, 3).digest_u64();
    setenv("DS41_C1_K8_UNLOCK_TP3", "0", 1);
    assert(TreeCostV2Config::from_env({}, 3).step_ms[9] == 39.25 && TreeCostV2Config::from_env({}, 3).digest_u64() != on);
    unsetenv("DS41_C1_K8_UNLOCK_TP3");
    clear_v2_env();
}

} // namespace

int main() {
    test_default_off_parity();
    test_zero_moe_double_counting();
    test_branch_and_bound_exact_oracle();
    test_closed_loop_bias_corrected_regimes();
    test_k0_low_exposure_recovery();
    test_greedy_t0_v2();
    test_plant_id_and_binv_determinism();
    test_env_and_startup_digest_sensitivity();
    test_three_rank_prices();
    test_three_rank_k8_unlock();
    std::puts("test_c1_tree_cost_v2_host: ALL PASSED");
    return 0;
}
