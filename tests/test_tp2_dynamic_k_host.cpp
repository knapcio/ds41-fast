// ============================================================================
// tests/test_tp2_dynamic_k_host.cpp — TP=2 Dynamic-K, Geometric-MLE,
//                                     TreeCostV2 & Knapsack Wiring Suite
//
// Verifies:
//   1. Calibrated GB10 TP=2 physics defaults (`nvme_bw_gbs = 11.4`,
//      0.72 ms per layer without the experts) and full 6-step `kLadder = {5,4,3,2,1,0}`
//      (able to choose K=4 and K=2 smoothly on Prose!).
//   2. Geometric-MLE acceptance inversion in `DynamicKGovernor::observe_step()`
//      (fixes the severe raw `acc/K` underestimation bug across both C=1 and
//      multi-stream C>1, including right-censored `acc == K` steps!).
//   3. Live `update_resident_caps(avg_cap, min_cap)` propagation into both
//      `DynamicKGovernor` and `knapsack_physics()`.
//   4. Real TP=2 NVMe-aware `TreeCostV2Config` pricing (`tp2_scale_from_env`
//      and `with_tp2_p_cold`) with deterministic monotonicity in `p_cold`,
//      env override preservation, and bit-exact TP=4 digest invariance.
//   5. Engine wiring contracts in `src/engine/12_step_tp4.cuh` and
//      `src/engine/14_c_api.cuh` (Knapsack not clobbered by uniform K,
//      `update_resident_caps` wired).
// ============================================================================

#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_spec.hpp"
#include "ds41_tp2_dynamic_k.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace ds41::tp2;

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double u01() noexcept {
        return static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
    }
};

std::string read_text_file(const char* rel_path) {
    std::ifstream ifs(rel_path);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_defaults_and_full_k_ladder() {
    std::printf("[Test 1] Calibrated TP=2 defaults & full 6-step kLadder {5,4,3,2,1,0}...\n");

    DynamicKConfig cfg{};
    CHECK(std::fabs(cfg.nvme_bw_gbs - 11.4) < 1e-9);
    CHECK(std::fabs(cfg.prices.lone.layer_ms - 0.72) < 1e-9);
    CHECK(DynamicKConfig::kLadder.size() == 6u);
    CHECK(DynamicKConfig::kLadder[0] == 5u);
    CHECK(DynamicKConfig::kLadder[1] == 4u);
    CHECK(DynamicKConfig::kLadder[2] == 3u);
    CHECK(DynamicKConfig::kLadder[3] == 2u);
    CHECK(DynamicKConfig::kLadder[4] == 1u);
    CHECK(DynamicKConfig::kLadder[5] == 0u);

    // Verify intermediate ladder values K=4 and K=2 are reachable (not skipped!)
    bool saw_k2 = false;
    bool saw_k4 = false;
    for (double p_acc : {0.35, 0.45, 0.55, 0.65, 0.75, 0.85}) {
        for (double p_cold : {0.01, 0.03, 0.05, 0.08, 0.12, 0.16}) {
            for (uint32_t c : {1u, 2u, 4u}) {
                DynamicKConfig tcfg{};
                tcfg.avg_resident_cap = 252u;
                tcfg.min_layer_cap    = 192u;
                tcfg.enforce_single_pass_cap = true;
                DynamicKGovernor gov(tcfg);
                gov.set_observed_accept_prob(p_acc);
                gov.set_observed_p_cold(p_cold);
                const auto d = gov.choose_k(c);
                if (d.chosen_k == 2u) saw_k2 = true;
                if (d.chosen_k == 4u) saw_k4 = true;
            }
        }
    }
    CHECK(saw_k2);
    CHECK(saw_k4);

    // Verify update_resident_caps(252, 192) propagates cleanly to governor & knapsack physics
    DynamicKGovernor gov{};
    gov.update_resident_caps(252u, 192u);
    CHECK(gov.avg_resident_cap() == 252u);
    CHECK(gov.min_layer_cap() == 192u);
    const auto phys = gov.knapsack_physics();
    CHECK(phys.avg_resident_cap == 252u);
    CHECK(phys.min_layer_cap == 192u);
    CHECK(std::fabs(phys.nvme_bw_gbs - 11.4) < 1e-9);
}

void test_geometric_mle_observe_step() {
    std::printf("[Test 2] Geometric-MLE acceptance inversion (C=1 and C=4, censored & truncated)...\n");

    // 2a. Single-stream Monte Carlo truncated geometric draws at K=5 for true p in {0.40, 0.60, 0.80}
    // Under old broken `acc / K`, true p=0.60 at K=5 produced 0.276!
    // Under exact truncated-geometric MLE, E[acc]/(E[acc]+E[rej]) converges right to true p!
    for (double true_p : {0.40, 0.60, 0.80}) {
        DynamicKConfig cfg{};
        cfg.accept_ewma_alpha = 0.02; // Smooth averaging to verify unbiased convergence
        DynamicKGovernor gov(cfg);
        SplitMix64 rng(0x123456789ULL ^ static_cast<uint64_t>(true_p * 1000.0));
        double sum_est = 0.0;
        constexpr int kWarmup = 400;
        constexpr int kEval   = 2000;
        for (int step = 0; step < kWarmup + kEval; ++step) {
            uint32_t acc = 0u;
            while (acc < 5u && rng.u01() < true_p) ++acc;
            gov.observe_step(0ULL, 0ULL, acc, 5u, 1u);
            if (step >= kWarmup) sum_est += gov.accept_prob_ewma();
        }
        const double mean_est = sum_est / static_cast<double>(kEval);
        std::printf("  C=1 K=5 true_p=%.2f -> estimated_p=%.4f\n", true_p, mean_est);
        CHECK(std::fabs(mean_est - true_p) < 0.03);
    }

    // 2b. Multi-stream C=4 with exact per-stream reject counts (matches 12_step_tp4.cuh!)
    {
        constexpr double true_p = 0.60;
        DynamicKConfig cfg{};
        cfg.accept_ewma_alpha = 0.03;
        DynamicKGovernor gov_exact(cfg), gov_fallback(cfg);
        SplitMix64 rng(0xCAFEBABEULL);
        double sum_exact = 0.0;
        double sum_fb    = 0.0;
        constexpr int kWarmup = 300;
        constexpr int kEval   = 1500;
        for (int step = 0; step < kWarmup + kEval; ++step) {
            uint32_t tot_acc = 0u;
            uint32_t tot_rej = 0u;
            for (int r = 0; r < 4; ++r) {
                uint32_t acc = 0u;
                while (acc < 5u && rng.u01() < true_p) ++acc;
                tot_acc += acc;
                if (acc < 5u) ++tot_rej;
            }
            gov_exact.observe_step(0ULL, 0ULL, tot_acc, 20u, 4u, tot_rej);
            gov_fallback.observe_step(0ULL, 0ULL, tot_acc, 20u, 4u);
            if (step >= kWarmup) {
                sum_exact += gov_exact.accept_prob_ewma();
                sum_fb    += gov_fallback.accept_prob_ewma();
            }
        }
        const double mean_exact = sum_exact / static_cast<double>(kEval);
        const double mean_fb    = sum_fb / static_cast<double>(kEval);
        std::printf("  C=4 K=5 true_p=%.2f -> exact_mle=%.4f fallback_mle=%.4f\n",
                    true_p, mean_exact, mean_fb);
        CHECK(std::fabs(mean_exact - true_p) < 0.025);
        CHECK(std::fabs(mean_fb - true_p) < 0.045);
    }

    // 2c. Censored all-accepted steps (acc=5, prop=5) raise estimate smoothly above 0.88!
    {
        DynamicKGovernor gov{};
        gov.set_observed_accept_prob(0.60);
        for (int i = 0; i < 15; ++i) {
            gov.observe_step(0ULL, 0ULL, 5u, 5u, 1u, 0u);
        }
        CHECK(gov.accept_prob_ewma() > 0.90);
        CHECK(gov.accept_prob_ewma() <= 0.98);
    }

    // 2d. Deterministic fixed-input lockstep digest check
    {
        DynamicKGovernor g0{}, g1{};
        for (uint32_t i = 0u; i < 50u; ++i) {
            const uint32_t acc = i % 6u;
            const uint32_t rej = (acc < 5u) ? 1u : 0u;
            g0.observe_step(240ULL, 6ULL, acc, 5u, 1u, rej);
            g1.observe_step(240ULL, 6ULL, acc, 5u, 1u, rej);
            CHECK(g0.digest_u64() == g1.digest_u64());
        }
    }
}

void test_tp2_nvme_aware_tree_cost_v2() {
    std::printf("[Test 3] TP=2 NVMe-aware TreeCostV2 pricing & TP=4 digest invariance...\n");

    unsetenv("DS41_TP2_COST_SCALE");
    unsetenv("DS41_TP3_COST_SCALE");
    unsetenv("DS41_C1_TREE_COST_V2");
    unsetenv("DS41_C1_TREE_COST_V2_MS");
    unsetenv("DS41_C1_TREE_V2_STEP_MS");
    unsetenv("DS41_C1_TREE_V2_SIBLING_MS");
    unsetenv("DS41_C1_TREE_V2_CONT_MS");

    // 3a. TP=4 default digest remains bit-exact (0xa7e8257f75ec951fULL)!
    const auto tp4 = ds41::c1::TreeCostV2Config::from_env({}, 4);
    CHECK(tp4.digest_u64() == 0xa7e8257f75ec951fULL);

    // 3b. TP=2 scale produces realistic Mode A cudaMalloc GB10 prices (floor 32..44 ms, marginal 3.2..7.6 ms)
    const auto s_warm  = ds41::tp3_cost::tp2_scale_from_env(2, true, 0.02);
    const auto s_prose = ds41::tp3_cost::tp2_scale_from_env(2, true, 0.05);
    const auto s_cold  = ds41::tp3_cost::tp2_scale_from_env(2, true, 0.10);
    CHECK(s_warm.on() && s_prose.on() && s_cold.on());
    CHECK(!ds41::tp3_cost::tp2_scale_from_env(4, true, 0.02).on());
    CHECK(!ds41::tp3_cost::tp2_scale_from_env(2, false, 0.02).on());

    const auto c_warm  = ds41::c1::TreeCostV2Config::from_env(s_warm, 2);
    const auto c_prose = c_warm.with_tp2_p_cold(0.05);
    const auto c_cold  = c_warm.with_tp2_p_cold(0.10);

    // Floor M=1 in [32, 38] ms at warm p_cold=2% (Mode A cudaMalloc), growing monotonically with p_cold
    CHECK(c_warm.step_ms[1] >= 32.0 && c_warm.step_ms[1] <= 38.0);
    CHECK(c_prose.step_ms[1] > c_warm.step_ms[1]);
    CHECK(c_cold.step_ms[1] > c_prose.step_ms[1]);

    // A further row of a single stream: measured 5.0-5.2 ms in prose at p_cold=0.5%, a sibling 3.8-4.4 ms.
    const double warm_slope = (c_warm.step_ms[6] - c_warm.step_ms[1]) / 5.0;
    const double cold_slope = (c_cold.step_ms[6] - c_cold.step_ms[1]) / 5.0;
    std::printf("  TP2 TreeCostV2 warm(2%%): M1=%.2fms M6=%.2fms slope=%.2fms/row sib=%.2fms init_tps=%.1f\n",
                c_warm.step_ms[1], c_warm.step_ms[6], warm_slope, c_warm.sibling_ms, c_warm.init_tps);
    std::printf("  TP2 TreeCostV2 cold(10%%): M1=%.2fms M6=%.2fms slope=%.2fms/row sib=%.2fms\n",
                c_cold.step_ms[1], c_cold.step_ms[6], cold_slope, c_cold.sibling_ms);
    CHECK(warm_slope >= 5.0 && warm_slope <= 6.0);
    CHECK(cold_slope > warm_slope + 2.5);
    CHECK(c_warm.sibling_ms >= 3.8 && c_warm.sibling_ms <= 4.8);
    CHECK(c_cold.sibling_ms > 5.0 && c_cold.sibling_ms <= 7.5);
    CHECK(c_warm.init_tps >= 40.0 && c_warm.init_tps <= 60.0);

    // TreeRenewalState::reset initializes ema_ms to real TP=2 step_ms[6] (not stale 30 ms!)
    ds41::c1::TreeRenewalState rs{};
    rs.reset(c_warm);
    CHECK(std::fabs(rs.ema_ms - c_warm.step_ms[6]) < 1e-6);
    CHECK(std::fabs(rs.current_hurdle_tps(c_warm) - c_warm.init_tps) < 0.5);

    // Explicit env overrides MUST win over with_tp2_p_cold!
    setenv("DS41_C1_TREE_V2_SIBLING_MS", "6.25", 1);
    const auto c_ovr = ds41::c1::TreeCostV2Config::from_env(s_warm, 2);
    CHECK(std::fabs(c_ovr.sibling_ms - 6.25) < 1e-6);
    const auto c_ovr_cold = c_ovr.with_tp2_p_cold(0.10);
    CHECK(std::fabs(c_ovr_cold.sibling_ms - 6.25) < 1e-6);
    // Three and four nodes keep their limit of 5 ms, so there this value stays without effect.
    CHECK(ds41::c1::TreeCostV2Config::from_env({}, 4).sibling_ms == tp4.sibling_ms);
    unsetenv("DS41_C1_TREE_V2_SIBLING_MS");

    // Opt-out DS41_TP2_COST_SCALE=0 disables TP=2 scale cleanly
    setenv("DS41_TP2_COST_SCALE", "0", 1);
    CHECK(!ds41::tp3_cost::tp2_scale_from_env(2, true, 0.05).on());
    unsetenv("DS41_TP2_COST_SCALE");
}

// The proxy counts one lookup per distinct expert of a layer, so p_cold * (distinct experts) is the number of misses.
void test_cold_experts_follow_distinct_draws() {
    std::printf("[Test 3b] Cold experts follow distinct draws, not six picks per row...\n");
    using namespace ds41::tp2;
    CHECK(expert_draws(1u, 0u) == 6.0 && std::fabs(expert_draws(2u, 5u) - 24.25) < 1e-12);
    CHECK(expected_cold_experts(6.0, 0.0, 280u) == 0.0 && expected_cold_experts(0.0, 0.5, 280u) == 0.0);
    CHECK(expected_cold_experts(6.0, 1.0, 384u) == 0.0);                          // everything is resident
    CHECK(expected_cold_experts(1e9, 1.0, 280u) <= 104.0);                        // no more than there are
    for (double pc : {0.01, 0.03, 0.05, 0.10}) {
        // Passes without drafts keep their price. A draft row costs 2.45/6 of the misses of a stream's first row.
        const double root = expected_cold_experts(expert_draws(1u, 0u), pc, 280u);
        const double five = expected_cold_experts(expert_draws(1u, 5u), pc, 280u);
        CHECK(std::fabs(root - 6.0 * pc) < 0.02 * 6.0 * pc);
        CHECK(std::fabs((five - root) / 5.0 - kDraftRowExperts * pc) < 0.03 * kDraftRowExperts * pc);

        // Both planners use the same count.
        DynamicKConfig cfg{};
        cfg.avg_resident_cap = 280u;
        DynamicKGovernor gov(cfg);
        double knapsack_cold = -1.0;
        (void)KnapsackKAllocator::ver_ms_at(6u, 1u, pc, gov.knapsack_physics(), &knapsack_cold);
        CHECK(std::fabs(knapsack_cold - five) < 1e-12);
        CHECK(gov.expected_nvme_bytes_per_step(1u, 5u, pc) ==
              static_cast<uint64_t>(std::llround(kNumLayers * five * static_cast<double>(cfg.expert_slot_bytes))));
    }

    // Prose at T=1: with 5% misses and 0.6 acceptance a depth of 5 stays open to the tree planner. At 20% it does not.
    auto depth = [](double accept, double pc) {
        DynamicKConfig cfg{};
        cfg.avg_resident_cap = 280u;
        DynamicKGovernor gov(cfg);
        gov.set_observed_accept_prob(accept);
        gov.set_observed_p_cold(pc);
        return gov.choose_k(1u).chosen_k;
    };
    CHECK(depth(0.6, 0.05) == 5u);
    CHECK(depth(0.6, 0.20) <= 2u);
    for (double a : {0.5, 0.6, 0.7, 0.8})
        for (double lo : {0.0, 0.02, 0.05, 0.10}) CHECK(depth(a, lo) >= depth(a, lo + 0.05));
}

// Past the runtime's split decode limit a batch takes the prefill bank path. Both planners price that.
void test_split_row_limit() {
    std::printf("[Test 3c] Split decode row limit: unchanged prices inside, the bank path past it...\n");
    constexpr uint32_t kLimit = 13u; // Mode A with 64 + 16 staging slots
    auto governor = [](uint32_t limit, double accept, double pc) {
        DynamicKConfig cfg{};
        cfg.avg_resident_cap = 280u;
        cfg.min_layer_cap    = 234u;
        cfg.split_row_limit  = limit;
        DynamicKGovernor gov(cfg);
        gov.set_observed_accept_prob(accept);
        gov.set_observed_p_cold(pc);
        return gov;
    };
    auto knapsack_rows = [](const DynamicKGovernor& gov, uint32_t c, double accept) {
        std::vector<KnapsackStreamInput> in(c);
        for (uint32_t i = 0u; i < c; ++i) {
            in[i].request_id       = i;
            in[i].ewma_accept_prob = accept;
        }
        return gov.choose_knapsack_k(in.data(), in.size(), 192u).total_verify_rows_m;
    };
    uint32_t avoided = 0u, crossed = 0u;
    for (double pc : {0.0, 0.005, 0.02, 0.05, 0.10, 0.20}) {
        const auto free_gov = governor(0u, 0.8, pc), gov = governor(kLimit, 0.8, pc);
        for (uint32_t m = 1u; m <= 39u; ++m) {
            const double unpriced = free_gov.ver_ms_at(m, 1u), priced = gov.ver_ms_at(m, 1u);
            CHECK(m <= kLimit ? priced == unpriced : priced > unpriced);
            CHECK(m == 1u || priced > gov.ver_ms_at(m - 1u, 1u));
        }
        for (double accept : {0.5, 0.7, 0.85}) {
            for (uint32_t c = 1u; c <= kLimit; ++c) {
                auto a = governor(0u, accept, pc), b = governor(kLimit, accept, pc);
                const DynamicKDecision da = a.choose_k(c), db = b.choose_k(c);
                CHECK(db.max_reqs_per_pass == 39u); // the hard cap has not moved
                if (da.verify_rows_m <= kLimit) CHECK(db.chosen_k == da.chosen_k);
                if (da.verify_rows_m > kLimit && db.verify_rows_m <= kLimit) ++avoided;
                if (db.verify_rows_m > kLimit) {
                    ++crossed;
                    // Crossing has to pay: no depth inside the limit promises more tokens per second.
                    for (uint32_t k = 0u; c * (k + 1u) <= kLimit && k <= 5u; ++k) {
                        double cold = 0.0, ms = 0.0, tps = 0.0;
                        uint64_t bytes = 0u;
                        b.evaluate_candidate(c, k, pc, cold, bytes, ms, tps);
                        CHECK(db.predicted_tok_per_s >= tps);
                    }
                }
                const uint32_t ka = knapsack_rows(a, c, accept), kb = knapsack_rows(b, c, accept);
                if (ka <= kLimit) CHECK(kb == ka);
            }
        }
    }
    CHECK(avoided > 0u && crossed > 0u);
    // Four coding streams with 5% misses stay on the split path; without the limit both planners leave it.
    CHECK(knapsack_rows(governor(0u, 0.85, 0.05), 4u, 0.85) > kLimit);
    CHECK(knapsack_rows(governor(kLimit, 0.85, 0.05), 4u, 0.85) == kLimit);

    // Both ranks need the same limit.
    CHECK(governor(0u, 0.8, 0.02).digest_u64() != governor(kLimit, 0.8, 0.02).digest_u64());

    // Drafts added after the plan (copy chains, the C=1 tree) stay inside, unless the plan has crossed already.
    CHECK(keep_inside_split_limit(192, 6u, kLimit) == 13 && keep_inside_split_limit(192, 13u, kLimit) == 13);
    CHECK(keep_inside_split_limit(192, 14u, kLimit) == 192 && keep_inside_split_limit(192, 6u, 0u) == 192);
    CHECK(keep_inside_split_limit(8, 6u, kLimit) == 8);
}

// The K with the best expected tokens per ms when each draft is accepted with probability `a`.
int best_depth(const ds41::c1::TreeCostV2Config& cfg, double a) {
    int    best_k = 0;
    double best   = 0.0;
    double emit   = 1.0;
    double p      = 1.0;
    for (int k = 0; k < ds41::c1::TreeCostV2Config::kMaxM; ++k) {
        if (k > 0) emit += (p *= a);
        if (const double rate = emit / cfg.step_ms[k + 1]; rate > best) {
            best   = rate;
            best_k = k;
        }
    }
    return best_k;
}

void test_offload_cost_scale_one_and_two_ranks() {
    std::printf("[Test 3e] Offload prices of one and two ranks...\n");
    namespace cost = ds41::tp3_cost;
    using Tree = ds41::c1::TreeCostV2Config;
    unsetenv("DS41_TP2_COST_SCALE");

    // Two ranks keep their prices, and the former names are the same functions.
    for (const double pc : {0.0, 0.02, 0.05, 0.10, 0.50, 0.90}) {
        const double c = std::min(pc, 0.50);
        const auto   s = cost::offload_scale_for_p_cold(2, pc);
        CHECK(s.first_row == 1.55 + 5.0 * c);
        CHECK(s.more_rows == 1.50 + 20.0 * c);
        CHECK(s.expert == 1.50 + 18.0 * c);
        CHECK(s.context == 1.50);
        CHECK(cost::tp2_scale_for_p_cold(pc).more_rows == s.more_rows);
        CHECK(cost::tp2_scale_from_env(2, true, pc).first_row == s.first_row);
    }

    // Three and four ranks hold every expert in RAM.
    for (const int w : {3, 4}) CHECK(!cost::offload_scale_from_env(w).on());
    CHECK(Tree::from_env({}, 3).digest_u64() == 0x8e1b992492841cc7ULL);
    CHECK(Tree::from_env({}, 4).digest_u64() == 0xa7e8257f75ec951fULL);

    // One rank: priced by default, off with the same switch. A miss costs twice as much as at two ranks.
    const auto one = cost::offload_scale_from_env(1);
    CHECK(one.on());
    CHECK(cost::offload_scale(1).first_row_per_miss == 2.0 * cost::offload_scale(2).first_row_per_miss);
    CHECK(cost::offload_scale(1).more_rows_per_miss == 2.0 * cost::offload_scale(2).more_rows_per_miss);
    CHECK(cost::offload_scale(1).expert_per_miss == 2.0 * cost::offload_scale(2).expert_per_miss);
    CHECK(!cost::offload_scale_from_env(1, false, 0.05).on());
    setenv("DS41_TP2_COST_SCALE", "0", 1);
    CHECK(!cost::offload_scale_from_env(1).on());
    CHECK(!cost::offload_scale_from_env(2).on());
    CHECK(cost::draft_conf_max_temp(1, 0.70) == 0.70);
    unsetenv("DS41_TP2_COST_SCALE");
    // The confidence rules of the draft tree reach T=1 on one rank only, and never lower a cap.
    CHECK(cost::draft_conf_max_temp(1, 0.70) == 1.0 && cost::draft_conf_max_temp(1, 2.0) == 2.0);
    for (const int w : {2, 3, 4}) CHECK(cost::draft_conf_max_temp(w, 0.70) == 0.70);

    const auto tree1 = Tree::from_env(one, 1);
    CHECK(tree1.offload_world == 1);
    CHECK(!tree1.k8_unlocked);
    ds41::c1::TreeRenewalState rs{};
    rs.reset(tree1);
    CHECK(std::fabs(rs.ema_ms - tree1.step_ms[6]) < 1e-6);
    CHECK(std::fabs(rs.current_hurdle_tps(tree1) - tree1.init_tps) < 0.01);

    for (const double pc : {0.0, 0.02, 0.06, 0.15, 0.25, 0.50}) {
        const auto t1 = tree1.with_tp2_p_cold(pc);
        const auto t2 = Tree::from_env(cost::offload_scale_from_env(2), 2).with_tp2_p_cold(pc);
        CHECK(t1.offload_world == 1 && t2.offload_world == 2);
        // No price runs into a limit, so every further row costs something.
        for (int m = 2; m <= Tree::kMaxM; ++m) CHECK(t1.step_ms[m] > t1.step_ms[m - 1] + 2.0);
        CHECK(std::fabs(t1.sibling_ms - std::min(t1.max_row_ms(), Tree::kDefaultSiblingMs * (4.7 + 36.0 * pc))) < 1e-3);
        for (int m = 1; m <= Tree::kMaxM; ++m) CHECK(t1.step_ms[m] > t2.step_ms[m]);
        CHECK(best_depth(t1, 0.6) <= best_depth(t2, 0.6));
    }
    // More misses, shorter drafts: with 60% acceptance three drafts at four ranks, two at 15% misses, one at 50%.
    CHECK(best_depth(Tree::from_env({}, 4), 0.6) == 3);
    CHECK(best_depth(tree1.with_tp2_p_cold(0.15), 0.6) == 2);
    CHECK(best_depth(tree1.with_tp2_p_cold(0.50), 0.6) == 1);

    // An explicit price wins at one rank too, also above the 250 ms limit of the other rank counts.
    setenv("DS41_C1_TREE_COST_V2_MS", "80,110,140,170,200,230,260,290,320", 1);
    const auto pinned = Tree::from_env(one, 1);
    CHECK(pinned.has_explicit_step_ms);
    CHECK(pinned.with_tp2_p_cold(0.30).step_ms[9] == 320.0);
    CHECK(!Tree::from_env(cost::offload_scale_from_env(2), 2).has_explicit_step_ms);
    unsetenv("DS41_C1_TREE_COST_V2_MS");

    // Governor defaults: two ranks as before, one rank with 18 MiB per miss.
    const auto g1 = DynamicKConfig::for_world(1);
    const auto g2 = DynamicKConfig::for_world(2);
    const DynamicKConfig def{};
    CHECK(g2.expert_slot_bytes == def.expert_slot_bytes && g2.min_layer_cap == def.min_layer_cap);
    CHECK(g2.prices.lone.layer_ms == def.prices.lone.layer_ms && g2.init_p_cold == def.init_p_cold);
    CHECK(g1.expert_slot_bytes == 2ULL * g2.expert_slot_bytes);
    CHECK(g1.min_layer_cap == 72u && g1.avg_resident_cap == 130u);
    CHECK(std::fabs(g1.prices.lone.layer_ms - 0.72 * 2.65 / 1.55) < 1e-9);
    CHECK(g1.init_p_cold == cost::offload_scale(1).init_p_cold);
}

// FNV hash of the greedy one-stream plans over a grid of draft probabilities and rates.
uint64_t plan_hash(const ds41::c1::TreeCostV2Config& cost) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; };
    for (int n = 1; n <= 8; ++n) {
        for (int a = 1; a <= 9; ++a) {
            for (int b = 0; b <= 4; ++b) {
                float  conf[8];
                double p1[8], p2[8];
                bool   ok[8];
                for (int j = 0; j < 8; ++j) {
                    conf[j] = static_cast<float>(a) * 0.1f * (1.0f - 0.04f * static_cast<float>(b * (j % 3)));
                    p1[j]   = conf[j];
                    p2[j]   = (1.0 - p1[j]) * 0.5;
                    ok[j]   = true;
                }
                for (const double tps : {15.0, 30.0, 60.0, 90.0, 130.0}) {
                    const int  line = ds41::c1::select_verify_k_linear(n, conf, cost, 0.0, nullptr, false, 8);
                    const auto tree = ds41::c1::plan_opt_tree(n, conf, p1, p2, ok, 4, 8, tps, cost, 0.0, nullptr,
                                                              ds41::c1::kOptTreeWeights, line);
                    mix(static_cast<uint64_t>(line));
                    mix(static_cast<uint64_t>(tree.k));
                    for (int i = 0; i < tree.num_forks; ++i) mix(100u + static_cast<uint64_t>(tree.fork_depth[i]));
                }
            }
        }
    }
    return h;
}

// One stream on one or two ranks has its own prices, from measured step times. Three and four ranks plan as before, and
// so do the planners of several requests.
void test_stream_prices() {
    std::printf("[Test 3e2] Prices of a single stream with NVMe offload...\n");
    namespace cost = ds41::tp3_cost;
    using Tree = ds41::c1::TreeCostV2Config;
    const auto near = [](double a, double b) { return std::fabs(a - b) < 0.02 * b; };

    // Measured for prose (ms): first row, further row, sibling.
    const auto two = Tree::from_env(cost::offload_scale_from_env(2), 2).with_tp2_p_cold(0.005);
    CHECK(near(two.step_ms[1], 35.8) && near(two.step_ms[2] - two.step_ms[1], 5.05) && near(two.sibling_ms, 3.9));
    const auto one = Tree::from_env(cost::offload_scale_from_env(1), 1).with_tp2_p_cold(0.06);
    CHECK(near(one.step_ms[1], 75.6) && near(one.step_ms[2] - one.step_ms[1], 18.6) && near(one.sibling_ms, 12.2));
    // Every further row costs the same, up to the ninth.
    for (const auto& t : {one, two}) {
        for (int m = 3; m <= Tree::kMaxM; ++m) {
            CHECK(std::fabs((t.step_ms[m] - t.step_ms[m - 1]) - (t.step_ms[2] - t.step_ms[1])) < 0.0021);
        }
    }
    // The prices follow the miss rate, and the startup value is the one of the assumed miss rate.
    for (const int w : {1, 2}) {
        const auto base = Tree::from_env(cost::offload_scale_from_env(w), w);
        CHECK(base.digest_u64() == base.with_tp2_p_cold(cost::stream_scale(w).init_p_cold).digest_u64());
        CHECK(cost::stream_scale(w).more_rows_per_miss == cost::offload_scale(w).more_rows_per_miss);
        CHECK(cost::stream_scale(w).ram.more_rows > cost::offload_scale(w).ram.more_rows);
    }
    // Three and four ranks: the same prices (digests in test 3e) and the same plans, hashed before this change.
    CHECK(plan_hash(Tree::from_env({}, 3)) == 0x84b311a5a5067ff1ULL);
    CHECK(plan_hash(Tree::from_env({}, 4)) == 0xd537a00bf1afe210ULL);

    // With many misses the ninth row still has a price: nothing is cut off at the limit.
    const auto many = Tree::from_env(cost::offload_scale_from_env(2), 2).with_tp2_p_cold(0.50);
    CHECK(std::fabs(many.step_ms[8] - 260.46) < 0.02 && std::fabs(many.step_ms[9] - 285.13) < 0.02);
    CHECK(many.max_step_ms() == 300.0);

    // One live request plans at its own prices. Several plan at the former ones, also when the scheduler hands out a
    // batch of one, and so do a sampled request and DS41_STREAM_PRICES=0. The dead-row limit follows the same decision.
    const auto same_prices = [](const Tree& a, const Tree& b) {
        for (int m = 1; m <= Tree::kMaxM; ++m) if (a.step_ms[m] != b.step_ms[m]) return false;
        return a.sibling_ms == b.sibling_ms && a.cont_ms == b.cont_ms && a.stream_prices == b.stream_prices &&
               a.max_step_ms() == b.max_step_ms() && plan_hash(a) == plan_hash(b);
    };
    // The depth that is left after the plan and the limit, as the engine runs them.
    const auto depth = [](const Tree& t, const DeadRowsTauConfig& limit, std::initializer_list<float> confs, double tps, double pc) {
        float  conf[8]{};
        double p1[8]{}, p2[8]{};
        bool   ok[8]{};
        int    n = 0;
        for (const float c : confs) { conf[n] = c; p1[n] = c; ++n; }
        const ds41::c1::OptTreeWeights as_given{{0.0, 1.0, 0.0}, 0.0, {0.0, 0.0, 0.0}}; // the drafter's own probabilities
        const auto plan = ds41::c1::plan_opt_tree(n, conf, p1, p2, ok, 0, 8, tps, t, 0.0, nullptr, as_given, 0);
        return live_draft_depth(static_cast<uint32_t>(plan.k), conf, limit, pc, t.stream_prices);
    };
    unsetenv("DS41_TP2_DEAD_ROWS_TAU");
    for (const int w : {1, 2}) {
        const double pc    = cost::stream_scale(w).init_p_cold;
        const auto   base  = Tree::from_env(cost::offload_scale_from_env(w), w);
        setenv("DS41_STREAM_PRICES", "0", 1);
        const auto former = Tree::from_env(cost::offload_scale_from_env(w), w);
        unsetenv("DS41_STREAM_PRICES");
        auto limit = DeadRowsTauConfig::from_env(w, true);
        limit.tau = 0.20; // as the engine sets it
        CHECK(limit.enabled && !limit.from_user);
        auto user = limit;
        user.from_user = true;

        for (const double p : {0.0, 0.05, 0.30, -1.0}) { // -1: no measured miss rate
            const double rate = p < 0.0 ? pc : p;
            CHECK(same_prices(base.for_step(p, 1, 1, true), base.with_tp2_p_cold(rate)));
            CHECK(!same_prices(base.for_step(p, 1, 1, true), former.with_tp2_p_cold(rate)));
            CHECK(plan_hash(base.for_step(p, 1, 1, true)) != plan_hash(former.with_tp2_p_cold(rate)));
            for (const auto& [live, before, greedy] : {std::tuple{2, 1, true}, std::tuple{2, 2, true}, std::tuple{1, 2, true},
                                                       std::tuple{8, 1, true}, std::tuple{1, 1, false}}) {
                CHECK(same_prices(base.for_step(p, live, before, greedy), former.for_step(p, live, before, greedy)));
                CHECK(same_prices(base.for_step(p, live, before, greedy), former.with_tp2_p_cold(rate)));
            }
            CHECK(same_prices(former.for_step(p, 1, 1, true), former.with_tp2_p_cold(rate)));
        }
        const auto one_live = base.for_step(pc, 1, 1, true), two_live = base.for_step(pc, 2, 1, true), back = former.for_step(pc, 1, 1, true);

        // A sampled request plans at the former prices from its first step on, with the same start values.
        const auto start = [](const Tree& t, bool greedy) {
            ds41::c1::TreeRenewalState state{};
            state.reset(t.for_step(-1.0, 1, 1, greedy));
            return state.digest_u64();
        };
        CHECK(start(base, false) == start(former, false) && start(former, false) == start(former, true));
        CHECK(start(base, true) != start(base, false));
        const auto sampled = base.for_step(pc, 1, 1, false);
        // The startup agreement sees that start value too: here one rank sets the default for greedy requests by hand,
        // which changes the start of sampled ones only.
        char same_init[32];
        std::snprintf(same_init, sizeof(same_init), "%.4f", base.init_tps);
        setenv("DS41_C1_TREE_V2_INIT_TPS", same_init, 1);
        const auto by_hand = Tree::from_env(cost::offload_scale_from_env(w), w);
        unsetenv("DS41_C1_TREE_V2_INIT_TPS");
        CHECK(start(by_hand, true) == start(base, true) && start(by_hand, false) != start(base, false));
        CHECK(by_hand.digest_u64() != base.digest_u64());

        // A third draft reached in 19 % of the steps pays when tokens are slow. Only the limit drops it.
        const std::initializer_list<float> late = {0.9f, 0.6f, 0.352f};
        const double slow = w == 1 ? 8.0 : 25.0;
        CHECK(depth(one_live, limit, late, slow, pc) == 3u);
        CHECK(depth(one_live, user, late, slow, pc) == 2u);
        CHECK(depth(two_live, limit, late, slow, pc) == 2u);
        CHECK(depth(sampled, limit, late, slow, pc) == 2u);
        CHECK(depth(back, limit, late, slow, pc) == 2u);
        // A draft between the two prices of a further row: the former one takes it, the measured one does not.
        const double fast = 1000.0 / (one_live.step_ms[2] - one_live.step_ms[1]);
        const float  mid  = static_cast<float>(0.5 * (1.0 + (two_live.step_ms[2] - two_live.step_ms[1]) * fast * 0.001));
        CHECK(mid > 0.20f && mid < 1.0f);
        CHECK(depth(one_live, limit, {mid}, fast, pc) == 0u);
        CHECK(depth(two_live, limit, {mid}, fast, pc) == 1u);
        CHECK(depth(back, limit, {mid}, fast, pc) == 1u);
    }

    // One setting brings the former prices back, bit for bit (digests from before this change).
    setenv("DS41_STREAM_PRICES", "0", 1);
    CHECK(Tree::from_env(cost::offload_scale_from_env(2), 2).digest_u64() == 0x741c7e5e3dadfbe9ULL);
    CHECK(Tree::from_env(cost::offload_scale_from_env(2), 2).with_tp2_p_cold(0.10).digest_u64() == 0xb9537f1fc8ca6ac1ULL);
    CHECK(Tree::from_env(cost::offload_scale_from_env(1), 1).digest_u64() == 0x47820f5fc4b27e5dULL);
    unsetenv("DS41_STREAM_PRICES");
    for (const int w : {3, 4}) CHECK(!Tree::from_env(cost::offload_scale_from_env(w), w).stream_prices);

    // The dead-row limit cuts the plan of one stream only if the user has set it.
    unsetenv("DS41_TP2_DEAD_ROWS_TAU");
    CHECK(!DeadRowsTauConfig::from_env(2, true).from_user);
    setenv("DS41_TP2_DEAD_ROWS_TAU", "0.3", 1);
    CHECK(DeadRowsTauConfig::from_env(2, true).from_user);
    unsetenv("DS41_TP2_DEAD_ROWS_TAU");
}

// Only drafts teach the governor how often drafts are accepted. At K=0 one step in 16 must draft a token, or K=0
// would hold for good after one stretch of rejected drafts.
void test_k0_probe() {
    std::printf("[Test 3f] K=0 drafts one token every 16 steps and recovers...\n");
    const auto rejecting = [](int world, uint32_t probe_steps) {
        auto cfg = DynamicKConfig::for_world(world);
        cfg.k0_probe_steps = probe_steps;
        DynamicKGovernor g(cfg);
        g.set_observed_p_cold(0.30);
        for (int i = 0; i < 60; ++i) g.observe_step(0ULL, 0ULL, 0u, 5u, 1u, 1u);
        return g;
    };
    // One step as the engine runs it. Returns K.
    const auto step = [](DynamicKGovernor& g, uint32_t clients, bool accept, uint32_t req_max_k = 5u) {
        const auto d = g.choose_k(clients, req_max_k);
        CHECK(d.verify_rows_m == clients * (d.chosen_k + 1u));
        CHECK(!d.k0_probe || d.chosen_k == 1u);
        const uint32_t drafts = clients * d.chosen_k;
        if (drafts > 0u) g.observe_step(0ULL, 0ULL, accept ? drafts : 0u, drafts, clients, accept ? 0u : clients);
        else             g.observe_step(0ULL, 0ULL, 0u, 0u);
        return d.chosen_k;
    };

    for (const int world : {1, 2}) {
        // Drafts stay bad: exactly every 16th step is a probe, and K=0 holds in between.
        auto g = rejecting(world, 16u);
        for (int i = 1; i <= 160; ++i) CHECK(step(g, 1u, false) == (i % 16 == 0 ? 1u : 0u));

        // Drafts become good again: the probes raise the acceptance and K follows.
        uint32_t k = 0u;
        int steps = 0;
        for (; steps < 400 && k < 2u; ++steps) k = step(g, 1u, true);
        CHECK(k >= 2u);
        CHECK(g.accept_prob_ewma() > 0.5);

        // Without the probe nothing ever changes.
        auto stuck = rejecting(world, 0u);
        const double before = stuck.accept_prob_ewma();
        for (int i = 0; i < 400; ++i) CHECK(step(stuck, 1u, true) == 0u);
        CHECK(stuck.accept_prob_ewma() == before);
    }

    // No probe where drafts are not allowed: the caller asks for K=0, or the batch fills the layer cap.
    auto g = rejecting(2, 16u);
    for (int i = 0; i < 40; ++i) CHECK(step(g, 1u, true, 0u) == 0u);
    g = rejecting(2, 16u);
    for (int i = 0; i < 40; ++i) CHECK(step(g, 32u, true) == 0u); // 32 rows * 6 = 192

    // A probe that ends without a proposal waits 16 steps too. Planning twice in one step changes nothing.
    g = rejecting(2, 16u);
    auto twin = g;
    for (int i = 1; i <= 64; ++i) {
        const auto d = g.choose_k(1u, 5u);
        CHECK(d.k0_probe == (i % 16 == 0));
        CHECK(g.choose_k(1u, 5u).chosen_k == d.chosen_k);
        g.observe_step(0ULL, 0ULL, 0u, 0u);
        (void)twin.choose_k(1u, 5u);
        twin.observe_step(0ULL, 0ULL, 0u, 0u);
        CHECK(g.digest_u64() == twin.digest_u64());
    }
}

// Concurrent requests as the engine plans them: governor, knapsack, probe, then the verified drafts go back into the
// acceptance of each request and of the governor. The knapsack prices rows by the acceptance of each request, which
// only drafts refresh, so the probe has to survive its plan.
struct ConcurrentRun {
    DynamicKGovernor                             gov;
    std::vector<ds41::CensoredAcceptanceTracker> requests;
    std::vector<uint32_t>                        room;                  // Context and token limit of each request
    std::vector<uint32_t>                        probed;                // Probes per request
    int                                          verify_limit    = 32;
    bool                                         drafter_works   = true;
    int                                          probe           = -1;  // Of the last step
    uint32_t                                     draft_rows      = 0u;

    ConcurrentRun(int world, uint32_t clients, double p_cold, uint32_t probe_steps = 16u)
        : requests(clients, ds41::CensoredAcceptanceTracker{0.90f, 4.0f, 1.0f}), room(clients, 5u), probed(clients) {
        auto cfg = DynamicKConfig::for_world(world);
        cfg.k0_probe_steps = probe_steps;
        gov.reset(cfg);
        gov.set_observed_p_cold(p_cold);
    }

    void reject_everything() {
        for (int i = 0; i < 60; ++i) {
            for (auto& r : requests) (void)r.observe(5, 0);
            const auto c = static_cast<uint32_t>(requests.size());
            gov.observe_step(0ULL, 0ULL, 0u, 5u * c, c, c);
        }
    }

    // `accepts(i)`: whether request i accepts its drafts on this step.
    template <typename Accepts>
    void step(Accepts&& accepts) {
        const auto n = static_cast<uint32_t>(requests.size());
        const auto d = gov.choose_k(n, 5u);
        std::vector<KnapsackStreamInput> in(n);
        for (uint32_t i = 0u; i < n; ++i) {
            in[i].request_id       = 100u + i;
            in[i].ewma_accept_prob = requests[i].p_token();
        }
        const auto plan = gov.choose_knapsack_k(in.data(), n, static_cast<uint32_t>(verify_limit));
        std::vector<int> k(plan.slot_k.begin(), plan.slot_k.end());
        CHECK(k.size() == n);
        const int limit = keep_inside_split_limit(
            std::min(verify_limit, static_cast<int>(d.max_reqs_per_pass)), plan.total_verify_rows_m, gov.split_row_limit());
        for (uint32_t i = 0u; i < n; ++i) in[i].max_k = std::min(in[i].max_k, room[i]);
        probe = gov.reserve_probe_row(in.data(), k.data(), n, limit);
        uint32_t rows = 0u, accepted = 0u, drafting = 0u, rejects = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK(k[i] >= 0);
            if (k[i] == 0 || !drafter_works) continue;
            const int acc = accepts(i) ? k[i] : 0;
            (void)requests[i].observe(k[i], acc);
            rows += static_cast<uint32_t>(k[i]);
            accepted += static_cast<uint32_t>(acc);
            ++drafting;
            rejects += acc < k[i] ? 1u : 0u;
        }
        if (probe >= 0) {
            // Exactly one row more than the roots, for a request that may still draft.
            CHECK(plan.total_verify_rows_m == n && (!drafter_works || rows == 1u));
            CHECK(k[static_cast<size_t>(probe)] == 1 && room[static_cast<size_t>(probe)] > 0u);
            CHECK(static_cast<int>(n) + 1 <= limit);
            ++probed[static_cast<size_t>(probe)];
        } else {
            CHECK(!drafter_works || rows == plan.total_verify_rows_m - n);
        }
        draft_rows = rows;
        gov.observe_step(0ULL, 0ULL, accepted, rows, std::max(1u, drafting), rejects);
    }
};

void test_k0_probe_survives_knapsack() {
    std::printf("[Test 3g] The K=0 probe survives the knapsack plan of concurrent requests...\n");
    const auto never = [](uint32_t) { return false; };
    const auto always = [](uint32_t) { return true; };
    for (const int world : {1, 2}) {
        for (const uint32_t clients : {2u, 4u, 8u}) {
            // Drafts stay bad: one row on every 16th step, and each request gets its turn.
            ConcurrentRun bad(world, clients, 0.30);
            bad.reject_everything();
            for (uint32_t i = 1u; i <= 16u * 8u * clients; ++i) {
                bad.step(never);
                CHECK((bad.probe >= 0) == (i % 16u == 0u));
                CHECK(bad.draft_rows == (i % 16u == 0u ? 1u : 0u));
            }
            for (const uint32_t p : bad.probed) CHECK(p == 8u);

            // One request accepts its drafts again: it leaves K=0. Two ranks with the same history decide alike.
            const uint32_t good = clients - 1u;
            ConcurrentRun a(world, clients, 0.30), b(world, clients, 0.30);
            a.reject_everything();
            b.reject_everything();
            const auto only_good = [good](uint32_t i) { return i == good; };
            uint32_t planned = 0u;
            for (int i = 0; i < 3000 && planned == 0u; ++i) {
                a.step(only_good);
                b.step(only_good);
                CHECK(a.probe == b.probe && a.draft_rows == b.draft_rows);
                CHECK(a.gov.digest_u64() == b.gov.digest_u64());
                if (a.probe < 0) planned = a.draft_rows;
            }
            CHECK(planned > 0u);
            for (uint32_t i = 0u; i < clients; ++i) CHECK(i == good ? a.probed[i] >= 1u : a.probed[i] == 1u);

            // Without the probe nothing ever changes.
            ConcurrentRun stuck(world, clients, 0.30, /*probe_steps=*/0u);
            stuck.reject_everything();
            for (int i = 0; i < 400; ++i) {
                stuck.step(always);
                CHECK(stuck.draft_rows == 0u);
            }
        }
    }

    // The uniform governor may prefer K > 0 while the knapsack drafts nothing. That is probed too.
    ConcurrentRun split(2, 4u, 0.10);
    split.reject_everything();
    for (int i = 1; i <= 64; ++i) {
        split.gov.set_observed_accept_prob(0.90);
        CHECK(split.gov.choose_k(4u, 5u).chosen_k > 0u);
        split.step(never);
        CHECK((split.probe >= 0) == (i % 16 == 0));
    }

    // A probe without a proposal waits 16 steps too.
    ConcurrentRun silent(2, 4u, 0.30);
    silent.reject_everything();
    silent.drafter_works = false;
    for (int i = 1; i <= 64; ++i) {
        silent.step(never);
        CHECK((silent.probe >= 0) == (i % 16 == 0));
    }

    // Limits: requests at the end of their context or token limit, the row limit and the split decode limit.
    ConcurrentRun ends(2, 4u, 0.30);
    ends.reject_everything();
    ends.room = {0u, 0u, 1u, 0u};
    for (int i = 1; i <= 64; ++i) ends.step(never);
    CHECK((ends.probed == std::vector<uint32_t>{0u, 0u, 4u, 0u}));
    ends.room = {0u, 0u, 0u, 0u};
    for (int i = 1; i <= 64; ++i) ends.step(never);
    CHECK(ends.probed[2] == 4u);
    for (const bool by_split : {false, true}) {
        ConcurrentRun full(2, 4u, 0.30);
        full.reject_everything();
        if (by_split) full.gov.update_split_row_limit(4u);
        else          full.verify_limit = 4;
        for (int i = 1; i <= 64; ++i) {
            full.step(never);
            CHECK(full.probe < 0 && full.draft_rows == 0u);
        }
        full.gov.update_split_row_limit(5u); // One free row is enough
        full.verify_limit = 5;
        for (int i = 1; i <= 16; ++i) full.step(never);
        CHECK(std::count(full.probed.begin(), full.probed.end(), 1u) == 1);
    }

    // The probe period and a pending probe are part of the state digest.
    auto cfg = DynamicKConfig::for_world(2);
    const DynamicKGovernor every16(cfg);
    cfg.k0_probe_steps = 8u;
    CHECK(every16.digest_u64() != DynamicKGovernor(cfg).digest_u64());
    ConcurrentRun p(2, 2u, 0.30);
    p.reject_everything();
    for (int i = 0; i < 15; ++i) p.step(never);
    (void)p.gov.choose_k(2u, 0u); // No draft allowed, so no probe is pending
    const uint64_t idle = p.gov.digest_u64();
    std::array<KnapsackStreamInput, 2> in{};
    std::array<int, 2> k{};
    CHECK(p.gov.reserve_probe_row(in.data(), k.data(), 2u, 32) == 0 && k[0] == 1 && k[1] == 0);
    CHECK(p.gov.digest_u64() != idle);

    // An unlikely token falls under the dead-row threshold. The floor of one live draft keeps it for the probe.
    ds41::tp2::DeadRowsTauConfig dead;
    dead.enabled = true;
    dead.tau = 0.20;
    dead.nvme_slope_boost = 1.50; // the engine defaults
    for (const float conf : {0.0f, 0.50f}) {
        dead.min_live_drafts = 0u;
        CHECK(ds41::tp2::compute_dead_rows_plan(1u, &conf, dead, 0.30).last_live_k == 0u);
        dead.min_live_drafts = 1u;
        CHECK(ds41::tp2::compute_dead_rows_plan(1u, &conf, dead, 0.30).last_live_k == 1u);
    }
}

// DS41_TP2_C1_PLANNER_DEPTH: the governor decides whether a lone request drafts, the C=1 planner how deep.
void test_lone_request_depth_cap() {
    for (const int world : {1, 2}) {
        setenv("DS41_TP2_C1_PLANNER_DEPTH", "1", 1);
        CHECK(c1_planner_depth_from_env(world));
        for (const char* off : {"0", "2", "on"}) {
            setenv("DS41_TP2_C1_PLANNER_DEPTH", off, 1);
            CHECK(!c1_planner_depth_from_env(world));
        }
        setenv("DS41_TP2_C1_PLANNER_DEPTH", "", 1);
        CHECK(c1_planner_depth_from_env(world) == (world == 2));
        unsetenv("DS41_TP2_C1_PLANNER_DEPTH");
        CHECK(c1_planner_depth_from_env(world) == (world == 2));
    }

    struct World { int size; uint32_t avg_cap, min_cap, split_rows; int max_k; };
    // Live values of v0.18: one rank stays inside the 8 rows of its split path, two ranks inside 13
    for (const World& w : {World{1, 129u, 104u, 8u, 7}, World{2, 274u, 238u, 13u, 12}}) {
        auto cfg = DynamicKConfig::for_world(w.size);
        cfg.avg_resident_cap = w.avg_cap;
        cfg.min_layer_cap    = w.min_cap;
        cfg.split_row_limit  = w.split_rows;
        DynamicKGovernor gov(cfg);

        // Warm and reliable: the plan is DS41_SPEC_K, the planner may go on to the end of the split path
        gov.set_observed_accept_prob(0.95);
        const auto warm = gov.choose_k(1u, 5u);
        CHECK(warm.chosen_k == 5u);
        CHECK(lone_request_depth_cap(warm, w.split_rows, false) == 5);
        CHECK(lone_request_depth_cap(warm, w.split_rows, true) == w.max_k);

        // The adaptive depth of three and four ranks now arrives in the step: 5 -> 7 after a full accept
        ds41::c1::C1AdaptConfig ac{};
        ac.adapt_max_k = 7;
        const auto prices = ds41::c1::TreeCostV2Config::from_env(
            ds41::tp3_cost::offload_scale_from_env(w.size), w.size);
        ds41::c1::C1AdaptiveDepthState st{};
        const auto step_k = [&](bool planner) {
            return std::min(st.select_neural_width(ac, prices, 5, 7),
                            lone_request_depth_cap(warm, w.split_rows, planner));
        };
        CHECK(step_k(true) == 5);
        st.observe_neural_step(5, 5, 6, 60.0, 5, ac);
        CHECK(step_k(true) == 7);
        CHECK(step_k(false) == 5);

        // A low mean acceptance shortens the plan only while no planner sees the single drafts
        DynamicKGovernor low(cfg);
        low.set_observed_accept_prob(0.45);
        low.set_observed_p_cold(w.size == 1 ? 0.10 : 0.06);
        const auto mid = low.choose_k(1u, 5u);
        CHECK(mid.chosen_k > 0u && mid.chosen_k < 5u);
        CHECK(lone_request_depth_cap(mid, w.split_rows, false) == static_cast<int>(mid.chosen_k));
        CHECK(lone_request_depth_cap(mid, w.split_rows, true) == w.max_k);
    }

    // K=0 and its one-row probe stay with the governor
    DynamicKDecision d{};
    d.max_reqs_per_pass = 17u;
    d.chosen_k = 0u; d.verify_rows_m = 1u;
    CHECK(lone_request_depth_cap(d, 8u, true) == 0);
    d.chosen_k = 1u; d.verify_rows_m = 2u; d.k0_probe = true;
    CHECK(lone_request_depth_cap(d, 8u, true) == 1);
    // One cache pass binds when it is the smaller limit or the only one
    d.k0_probe = false; d.chosen_k = 3u; d.verify_rows_m = 4u; d.max_reqs_per_pass = 6u;
    CHECK(lone_request_depth_cap(d, 8u, true) == 5);
    CHECK(lone_request_depth_cap(d, 0u, true) == 5);
    // A plan past the split path keeps its depth
    d.chosen_k = 5u; d.verify_rows_m = 6u; d.max_reqs_per_pass = 17u;
    CHECK(lone_request_depth_cap(d, 4u, true) == 5);
}

// DS41_OFFLOAD_ROW_PLAN: one price table for all planners, and the row budget on the knapsack's prices.
void test_row_plan() {
    std::printf("[Test 3i] One price table for the planners and the row budget...\n");
    namespace price = ds41::offload_price;
    const char* kEnv = "DS41_OFFLOAD_ROW_PLAN";
    unsetenv(kEnv);
    CHECK(price::row_plan_from_env(1) == 0u && price::row_plan_from_env(2) == 0u);
    for (const char* bad : {"", "x", "-1", "16", "3x"}) {
        setenv(kEnv, bad, 1);
        CHECK(price::row_plan_from_env(1) == 0u && price::row_plan_from_env(2) == 0u);
    }
    setenv(kEnv, "6", 1);
    CHECK(price::row_plan_from_env(1) == 6u && price::row_plan_from_env(2) == 6u);
    CHECK(price::row_plan_from_env(3) == 0u && price::row_plan_from_env(4) == 0u); // no experts on NVMe
    unsetenv(kEnv);

    // Bit 8: many requests do not plan past eight rows. Never less than the requests, and only on one rank.
    for (uint32_t c = 1u; c <= 16u; ++c) for (unsigned plan = 0u; plan <= 15u; ++plan) for (uint32_t split : {0u, 8u, 12u, 13u}) {
        const uint32_t got = price::planned_row_limit(1, plan, c, split);
        const bool narrow = (plan & 8u) != 0u && c > 6u && c <= split;
        CHECK(got == (narrow ? std::max(8u, c) : split));
        CHECK(got <= split && (c > split || got >= c));
        for (int w : {2, 3, 4}) CHECK(price::planned_row_limit(w, plan, c, split) == split);
    }

    // Two ranks keep their prices with any plan. One rank keeps the former ones without bit 1, and a lone request always.
    const auto same = [](const price::StepPrice& a, const price::StepPrice& b) {
        return a.layer_ms == b.layer_ms && a.row_ms == b.row_ms && a.draft_pass_ms == b.draft_pass_ms &&
               a.draft_depth_ms == b.draft_depth_ms && a.draft_token_ms == b.draft_token_ms &&
               a.read_share == b.read_share && a.read_skew == b.read_skew && a.score_skew == b.score_skew;
    };
    const price::PlannerPrices former{};
    CHECK(former.lone.layer_ms == 0.72 && former.uniform.score_skew == 0.06 && former.uniform.read_skew == 0.0);
    CHECK(former.each.layer_ms == 0.62 && former.each.read_skew == 0.08 && former.each.score_skew == 0.0);
    CHECK(former.each.row_ms == 0.008 && std::fabs(former.each.draft_ms(8u, 5u) - 9.0) < 1e-12);
    CHECK(former.each.draft_ms(0u, 5u) == 0.0 && former.each.draft_ms(8u, 0u) == 0.0);
    for (unsigned plan = 0u; plan <= 15u; ++plan) {
        const auto two = price::for_world(2, plan), one = price::for_world(1, plan);
        CHECK(same(two.lone, former.lone) && same(two.uniform, former.uniform) && same(two.each, former.each));
        CHECK(std::fabs(one.lone.layer_ms - 0.72 * 2.65 / 1.55) < 1e-9 && one.lone.score_skew == 0.06);
        const bool group = (plan & price::kGroupPrices) != 0u;
        CHECK(same(one.each, group ? price::kOneRankGroup : former.each));
        CHECK(same(one.uniform, group ? price::kOneRankGroup : one.lone));
    }

    // The row budget on these prices: never more rows than allowed, the best drafts first, no row that does not pay.
    for (const char* plan_env : {"0", "7"}) for (const int world : {1, 2}) for (const uint32_t c : {2u, 4u, 8u}) for (const double pc : {0.02, 0.2, 0.4}) {
        setenv(kEnv, plan_env, 1);
        auto cfg = DynamicKConfig::for_world(world);
        unsetenv(kEnv);
        CHECK(cfg.row_plan == static_cast<unsigned>(plan_env[0] - '0'));
        cfg.split_row_limit = 12u;
        cfg.min_layer_cap   = 102u;
        DynamicKGovernor gov(cfg);
        gov.set_observed_p_cold(pc);
        const auto cost = gov.row_cost(c, 5u);
        CHECK(std::fabs(cost.step_ms(static_cast<int>(c), static_cast<int>(c), 0, 0.0f) -
                        (gov.ver_ms_at(c, c) + cfg.prices.each.draft_ms(c, 5u))) < 1e-3);
        for (int limit = static_cast<int>(c); limit <= 12; ++limit) {
            const auto rows_for = [&](float p) {
                std::vector<std::vector<float>> surv(c);
                for (auto& s : surv) for (int d = 0; d < 5; ++d) s.push_back(std::pow(p, static_cast<float>(d + 1)));
                surv[c - 1u].assign(5u, 0.999f); // one request copies: its drafts come first
                const auto plan = ds41::profiled_budget::plan(surv, 5, limit, 0.0f, 3u, cost);
                int sum = static_cast<int>(c);
                for (const int k : plan.drafts) sum += k;
                CHECK(sum == plan.rows && plan.rows <= limit);
                CHECK(plan.drafts[c - 1u] == std::min(5, plan.rows - static_cast<int>(c)) || p >= 0.999f);
                return plan.rows;
            };
            const int weak = rows_for(0.05f), strong = rows_for(0.99f);
            CHECK(weak <= strong);
            // At the prices of one rank a draft that is all but certain always pays.
            if (world == 1 && cfg.row_plan == 7u) CHECK(strong == limit);
            CHECK(weak <= static_cast<int>(c) + 5);
        }
    }
}

void test_engine_wiring_contracts() {
    std::printf("[Test 4] Engine source wiring checks (12_step_tp4.cuh & 14_c_api.cuh)...\n");

    const std::string e12 = read_text_file("src/engine/12_step_tp4.cuh");
    const std::string e14 = read_text_file("src/engine/14_c_api.cuh");
    CHECK(!e12.empty());
    CHECK(!e14.empty());

    // Knapsack not clobbered by uniform tp2_k_dec.chosen_k
    CHECK(e12.find("bool knapsack_applied = false;") != std::string::npos);
    CHECK(e12.find("knapsack_applied = true;") != std::string::npos);
    CHECK(e12.find("if (!knapsack_applied)") != std::string::npos);
    CHECK(e12.find("if (adapt_depth_step && !knapsack_applied)") != std::string::npos);
    // The probe is reserved after the last change of the caps and of the row limit, and the pruner keeps its row
    const size_t probe_at = e12.find("tp2_probe_idx = engine->tp2_dynamic_k.reserve_probe_row(");
    CHECK(probe_at != std::string::npos);
    CHECK(e12.find("verify_limit = ds41::tp2::keep_inside_split_limit(") < probe_at);
    CHECK(e12.find("best_k = slot_k_caps[static_cast<size_t>(i)];") < probe_at);
    // `find() > probe_at` alone would also hold for a missing line (npos).
    const auto after_probe = [&](const char* line) {
        const size_t at = e12.find(line);
        return at != std::string::npos && at > probe_at;
    };
    CHECK(!after_probe("no such line"));
    CHECK(after_probe("target_ks = slot_k_caps;"));
    // Exactly one row: no wide copy, no pruning, no dead row and no suffix chain for the probe
    CHECK(after_probe("const int wide_query_cap = is_tp2_probe(sds) ? k_slot"));
    CHECK(after_probe("is_tp2_probe(sds) ? k_slot : std::max<int>(0, draft_room)")); // the indexed copy of one stream
    CHECK(after_probe("if (is_tp2_probe(dec_slots[i])) pruned_ks[i] = std::max(pruned_ks[i], 1);"));
    CHECK(after_probe("if (is_tp2_probe(sds)) dr_cfg.min_live_drafts = std::max(dr_cfg.min_live_drafts, 1u);"));
    CHECK(after_probe("if (is_tp2_probe(sds)) continue;"));
    // The probe of a lone request comes from choose_k() and gets the same treatment
    CHECK(after_probe("return tp2_k_dec.k0_probe && !knapsack_applied && elig_ids.size() == 1u;"));
    CHECK(after_probe("if (is_tp2_probe(dec_slots[0])) k_star = std::max(k_star, 1);"));
    CHECK(after_probe("sds.k_slot = sds.k_neural + added;"));
    CHECK(e12.find("if (is_tp2_probe(sds)) continue;") < e12.find("sds.k_slot = sds.k_neural + added;"));
    // Live deterministic p_cold fed to step_tree_cost_v2
    CHECK(e12.find("engine->c1_tree_cost_v2.for_step(\n"
                   "        (tp2_gov_step && engine->tp3_cost.on()) ? engine->tp2_dynamic_k.p_cold_ewma() : -1.0,") != std::string::npos);
    // Exact token or block verification: the text of a seed depends on the depth, so the governor stays out
    CHECK(e12.find("engine->tp2_dynamic_k_active && !any_exact_bv_elig;") != std::string::npos);
    // Exact per-stream rejects passed into observe_step
    CHECK(e12.find("tp2_step_reject_reqs") != std::string::npos);
    // Startup wiring in 14_c_api.cuh: live avg_resident_cap + TP=2 TreeCostV2 + adaptive dead_rows_tau
    CHECK(e14.find("tp2_resolved_avg_cap()") != std::string::npos);
    CHECK(e14.find("update_resident_caps(rt_avg_cap, rt_min_cap)") != std::string::npos);
    CHECK(e14.find("offload_scale_from_env(static_cast<int>(cfg->world_size))") != std::string::npos);
    CHECK(e14.find("DynamicKConfig::for_world(static_cast<int>(cfg->world_size))") != std::string::npos);
    CHECK(e12.find("offload_scale_for_p_cold(static_cast<int>(engine->cfg.world_size),") != std::string::npos);
    CHECK(e14.find("eng->tree_policy = ds41::p36c::TreePolicy::from_env(eng->tp3_cost); // the prices at T=1") != std::string::npos);
    CHECK(e14.find("nvme_slope_boost = 1.50;") != std::string::npos);
    CHECK(e12.find("tree_v2_step_planned && step_tree_cost_v2.stream_prices));") != std::string::npos);
    CHECK(e12.find("live_request_count, pre_partition_elig_count,\n"
                   "        elig_ids.size() == 1u && engine->reqs.at(elig_ids[0]).params.temperature <= 0.0f);") != std::string::npos);
    CHECK(e14.find("engine->c1_tree_cost_v2.for_step(-1.0, 1, 1, r.params.temperature <= 0.0f));") != std::string::npos);
    // The depth of a lone request: read at startup, only with confidence-pruned drafts, before the final clamp
    CHECK(e14.find("dk_cfg.c1_planner_depth = ds41::tp2::c1_planner_depth_from_env(static_cast<int>(cfg->world_size));") != std::string::npos);
    const size_t lone_at = e12.find("const int tp2_k_cap = ds41::tp2::lone_request_depth_cap(");
    const size_t gate_at = e12.find("tp2_gov_step && engine->tp2_dynamic_k.c1_planner_depth() && c1_adapt_depth_step && lone_sampled &&\n"
                                   "                engine->adaptive_k_enabled && engine->c1_bayes_dynamic_tree_enabled &&\n"
                                   "                engine->tp4_runtime.gumbel_top8_active());");
    const size_t clamp_at = e12.find("if (cap > tp2_k_cap) cap = tp2_k_cap;");
    // Only at T > 0: greedy requests lost accepted tokens with deeper drafts
    CHECK(e12.find("const bool lone_sampled = elig_ids.size() == 1u && "
                   "engine->reqs.at(elig_ids[0]).params.temperature > 0.0f;") != std::string::npos);
    CHECK(lone_at != std::string::npos && gate_at != std::string::npos && lone_at < gate_at);
    CHECK(clamp_at != std::string::npos && gate_at < clamp_at);
    CHECK(e12.find("tp2_k_cap = static_cast<int>(tp2_k_dec.chosen_k)") == std::string::npos);
    // The split decode limit reaches both planners at startup and on every step, and the row limit of the step
    CHECK(e14.find("dk_cfg.split_row_limit = eng->tp4_runtime.tp2_split_decode_row_limit();") != std::string::npos);
    CHECK(e12.find("static_cast<uint32_t>(active_decode), engine->tp4_runtime.tp2_split_decode_row_limit());") != std::string::npos);
    CHECK(e12.find("verify_limit = ds41::tp2::keep_inside_split_limit(") != std::string::npos);
    // Deep drafts: only behind the knapsack's plan, never in a probe step, and only when the row budget prunes them
    CHECK(after_probe("knapsack_applied && tp2_probe_idx < 0 && max_spec_k_cap > 0 &&"));
    CHECK(after_probe("profiled_budget_step && conf_gate_on_step && engine->adaptive_k_enabled;"));
    CHECK(e12.find("int draft_row_limit = verify_limit;") < e12.find("target_ks = slot_k_caps;"));
    CHECK(after_probe("const int draft_room = draft_row_limit - total_verify_rows - root_rows;"));
    CHECK(after_probe("cg_surv_probs, max_spec_k_cap, std::min(max_rows_cap, pcfg.max_rows), mean_ctx,"));
}

} // namespace

int main() {
    unsetenv("DS41_STREAM_PRICES"); // the defaults are under test
    test_defaults_and_full_k_ladder();
    test_geometric_mle_observe_step();
    test_tp2_nvme_aware_tree_cost_v2();
    test_cold_experts_follow_distinct_draws();
    test_split_row_limit();
    test_offload_cost_scale_one_and_two_ranks();
    test_stream_prices();
    test_k0_probe();
    test_k0_probe_survives_knapsack();
    test_lone_request_depth_cap();
    test_row_plan();
    test_engine_wiring_contracts();

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] test_tp2_dynamic_k_host: %d failures out of %d checks\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("[ALL PASS] test_tp2_dynamic_k_host (%d checks passed!)\n", g_checks);
    return 0;
}
