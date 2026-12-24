// ============================================================================
// tests/test_tp2_dynamic_k_host.cpp — TP=2 Dynamic-K, Geometric-MLE,
//                                     TreeCostV2 & Knapsack Wiring Suite
//
// Verifies:
//   1. Calibrated GB10 TP=2 physics defaults (`nvme_bw_gbs = 11.4`,
//      `dense_attn_base_ms = 0.72`) and full 6-step `kLadder = {5,4,3,2,1,0}`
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
//      CopyFirst probed before Knapsack, `update_resident_caps` wired).
// ============================================================================

#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_tp2_dynamic_k.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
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
    CHECK(std::fabs(cfg.dense_attn_base_ms - 0.72) < 1e-9);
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

    // Marginal row cost (M=6 - M=1)/5 in [3.5, 4.8] ms at warm p_cold=2%, NOT TP=4's 1.8 ms!
    const double warm_slope = (c_warm.step_ms[6] - c_warm.step_ms[1]) / 5.0;
    const double cold_slope = (c_cold.step_ms[6] - c_cold.step_ms[1]) / 5.0;
    std::printf("  TP2 TreeCostV2 warm(2%%): M1=%.2fms M6=%.2fms slope=%.2fms/row sib=%.2fms init_tps=%.1f\n",
                c_warm.step_ms[1], c_warm.step_ms[6], warm_slope, c_warm.sibling_ms, c_warm.init_tps);
    std::printf("  TP2 TreeCostV2 cold(10%%): M1=%.2fms M6=%.2fms slope=%.2fms/row sib=%.2fms\n",
                c_cold.step_ms[1], c_cold.step_ms[6], cold_slope, c_cold.sibling_ms);
    CHECK(warm_slope >= 3.5 && warm_slope <= 4.8);
    CHECK(cold_slope > warm_slope + 2.5);
    CHECK(c_warm.sibling_ms >= 2.8 && c_warm.sibling_ms <= 4.0);
    CHECK(c_cold.sibling_ms > 5.0 && c_cold.sibling_ms <= 7.0);
    CHECK(c_warm.init_tps >= 45.0 && c_warm.init_tps <= 65.0);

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
    // CopyFirst probed BEFORE KnapsackKAllocator
    CHECK(e12.find("ks_in[idx].has_copy_draft   = has_copy_cand;") != std::string::npos);
    // Live deterministic p_cold fed to step_tree_cost_v2
    CHECK(e12.find("with_tp2_p_cold(engine->tp2_dynamic_k.p_cold_ewma())") != std::string::npos);
    // Exact per-stream rejects passed into observe_step
    CHECK(e12.find("tp2_step_reject_reqs") != std::string::npos);
    // Startup wiring in 14_c_api.cuh: live avg_resident_cap + TP=2 TreeCostV2 + adaptive dead_rows_tau
    CHECK(e14.find("tp2_resolved_avg_cap()") != std::string::npos);
    CHECK(e14.find("update_resident_caps(rt_avg_cap, rt_min_cap)") != std::string::npos);
    CHECK(e14.find("tp2_scale_from_env(") != std::string::npos);
    CHECK(e14.find("eng->tree_policy = ds41::p36c::TreePolicy::from_env(eng->tp3_cost); // the prices at T=1") != std::string::npos);
    CHECK(e14.find("nvme_slope_boost = 1.50;") != std::string::npos);
    // The split decode limit reaches both planners at startup and on every step, and the row limit of the step
    CHECK(e14.find("dk_cfg.split_row_limit = eng->tp4_runtime.tp2_split_decode_row_limit();") != std::string::npos);
    CHECK(e12.find("tp2_split_rows = engine->tp4_runtime.tp2_split_decode_row_limit();") != std::string::npos);
    CHECK(e12.find("verify_limit = ds41::tp2::keep_inside_split_limit(") != std::string::npos);
}

} // namespace

int main() {
    test_defaults_and_full_k_ladder();
    test_geometric_mle_observe_step();
    test_tp2_nvme_aware_tree_cost_v2();
    test_cold_experts_follow_distinct_draws();
    test_split_row_limit();
    test_engine_wiring_contracts();

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] test_tp2_dynamic_k_host: %d failures out of %d checks\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("[ALL PASS] test_tp2_dynamic_k_host (%d checks passed!)\n", g_checks);
    return 0;
}
