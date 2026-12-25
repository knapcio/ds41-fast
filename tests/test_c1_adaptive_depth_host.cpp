#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_startup_agree.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using ds41::bverify::SpecVerifyPolicy;
using ds41::c1::C1AdaptConfig;
using ds41::c1::C1AdaptiveDepthState;
using ds41::c1::C1EligibilityInput;
using ds41::c1::C1SpecStats;
using ds41::c1::CensoredSurvivalWindow;
using ds41::c1::DraftSource;
using ds41::c1::PldDecisionKind;
using ds41::c1::TreeCostV2Config;
using ds41::pld::PldResult;

void clear_adapt_env() noexcept {
    const char* keys[] = {
        "DS41_C1_ADAPT_DEPTH",
        "DS41_C1_ADAPT_MAX_K",
        "DS41_C1_PLD",
        "DS41_C1_PLD_STOCHASTIC",
        "DS41_C1_PLD_MIN_MATCH",
        "DS41_C1_PLD_MIN_TOKENS",
        "DS41_C1_SPEC_STATS",
    };
    for (const char* k : keys) ::unsetenv(k);
}

void test_defaults_and_startup_digest() {
    clear_adapt_env();
    // v0.11.1 shipped defaults: ADAPT_DEPTH=1, ADAPT_MAX_K=8 (M=9 gated), PLD=1, PLD_STOCHASTIC=1, SPEC_STATS=0.
    const C1AdaptConfig def = C1AdaptConfig::from_env();
    assert(def.adapt_depth);
    assert(def.adapt_max_k == 8);
    assert(def.pld_enabled);
    assert(def.pld_stochastic);
    assert(def.pld_min_match == 6);
    assert(def.pld_min_tokens == 3);
    assert(!def.spec_stats);
    const uint64_t d_def = def.digest_u64();
    assert(d_def != 0ULL);

    const uint64_t base_dig = 0x123456789ABCDEF0ULL;
    assert(ds41::fold_c1_adapt_startup_agreement(base_dig, d_def) != base_dig);

    // Strict default-ON parsing: unset, empty, and "1" -> true; "0" and malformed -> false.
    assert(C1AdaptConfig::parse_default_on_val(nullptr));
    assert(C1AdaptConfig::parse_default_on_val(""));
    assert(C1AdaptConfig::parse_default_on_val("1"));
    assert(!C1AdaptConfig::parse_default_on_val("0"));
    assert(!C1AdaptConfig::parse_default_on_val("2"));
    assert(!C1AdaptConfig::parse_default_on_val("true"));
    assert(!C1AdaptConfig::parse_default_on_val("on"));
    assert(!C1AdaptConfig::parse_default_on_val("off"));
    assert(!C1AdaptConfig::parse_default_on_val("1junk"));

    setenv("DS41_C1_ADAPT_DEPTH", "", 1);
    setenv("DS41_C1_PLD", "", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "", 1);
    const C1AdaptConfig empty_cfg = C1AdaptConfig::from_env();
    assert(empty_cfg.adapt_depth && empty_cfg.pld_enabled && empty_cfg.pld_stochastic);
    assert(empty_cfg.digest_u64() == d_def);

    // Explicit =0 legacy parity: disabling both adapt_depth and pld produces 0ULL digest
    // and leaves startup agreement digest completely untouched.
    clear_adapt_env();
    setenv("DS41_C1_ADAPT_DEPTH", "0", 1);
    setenv("DS41_C1_PLD", "0", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "0", 1);
    const C1AdaptConfig off = C1AdaptConfig::from_env();
    assert(!off.adapt_depth);
    assert(!off.pld_enabled);
    assert(!off.pld_stochastic);
    assert(off.digest_u64() == 0ULL);
    assert(ds41::fold_c1_adapt_startup_agreement(base_dig, off.digest_u64()) == base_dig);

    // Enabling only adapt_depth produces a non-zero digest distinct from both-ON.
    setenv("DS41_C1_ADAPT_DEPTH", "1", 1);
    const C1AdaptConfig c_ad = C1AdaptConfig::from_env();
    assert(c_ad.adapt_depth && !c_ad.pld_enabled);
    const uint64_t d_ad = c_ad.digest_u64();
    assert(d_ad != 0ULL && d_ad != d_def);
    assert(ds41::fold_c1_adapt_startup_agreement(base_dig, d_ad) != base_dig);

    // Changing any policy knob changes the digest.
    setenv("DS41_C1_ADAPT_MAX_K", "7", 1);
    assert(C1AdaptConfig::from_env().digest_u64() != d_ad);

    clear_adapt_env();
    setenv("DS41_C1_ADAPT_DEPTH", "0", 1);
    setenv("DS41_C1_PLD", "1", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "0", 1);
    const uint64_t d_pld = C1AdaptConfig::from_env().digest_u64();
    assert(d_pld != 0ULL && d_pld != d_ad && d_pld != d_def);

    setenv("DS41_C1_PLD_STOCHASTIC", "1", 1);
    assert(C1AdaptConfig::from_env().digest_u64() != d_pld);

    clear_adapt_env();
    setenv("DS41_C1_ADAPT_DEPTH", "0", 1);
    setenv("DS41_C1_PLD", "1", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "0", 1);
    setenv("DS41_C1_PLD_MIN_MATCH", "8", 1);
    assert(C1AdaptConfig::from_env().digest_u64() != d_pld);

    clear_adapt_env();
    setenv("DS41_C1_ADAPT_DEPTH", "0", 1);
    setenv("DS41_C1_PLD", "1", 1);
    setenv("DS41_C1_PLD_STOCHASTIC", "0", 1);
    setenv("DS41_C1_PLD_MIN_TOKENS", "4", 1);
    assert(C1AdaptConfig::from_env().digest_u64() != d_pld);

    // Clamping out-of-range env values.
    clear_adapt_env();
    setenv("DS41_C1_ADAPT_MAX_K", "99", 1);
    setenv("DS41_C1_PLD_MIN_MATCH", "1", 1);
    setenv("DS41_C1_PLD_MIN_TOKENS", "0", 1);
    const C1AdaptConfig cl = C1AdaptConfig::from_env();
    assert(cl.adapt_max_k == 8);
    assert(cl.pld_min_match == 4);
    assert(cl.pld_min_tokens == 1);

    setenv("DS41_C1_ADAPT_MAX_K", "2", 1);
    setenv("DS41_C1_PLD_MIN_MATCH", "999", 1);
    setenv("DS41_C1_PLD_MIN_TOKENS", "99", 1);
    const C1AdaptConfig cl2 = C1AdaptConfig::from_env();
    assert(cl2.adapt_max_k == 5);
    assert(cl2.pld_min_match == 64);
    assert(cl2.pld_min_tokens == 8);

    clear_adapt_env();
}

void test_eligibility_and_concurrency_bypass() {
    C1EligibilityInput ok{};
    ok.c1_enabled              = true;
    ok.batch_invariant_exact   = true;
    ok.live_request_count      = 1;
    ok.eligible_decode_count   = 1;
    ok.use_spec_dspark         = true;
    ok.use_spec_eagle3         = false;
    ok.spec_verify_policy      = SpecVerifyPolicy::Gumbel;
    ok.c1_gpu_pipeline_enabled = false;
    assert(ds41::c1::is_c1_controller_eligible(ok));

    // Singleton produced by draining a concurrent batch MUST bypass!
    auto drain = ok;
    drain.live_request_count = 2;
    assert(!ds41::c1::is_c1_controller_eligible(drain));

    auto c2 = ok;
    c2.live_request_count = 2;
    c2.eligible_decode_count = 2;
    assert(!ds41::c1::is_c1_controller_eligible(c2));

    auto no_binv = ok; no_binv.batch_invariant_exact = false;
    assert(!ds41::c1::is_c1_controller_eligible(no_binv));

    auto eagle = ok; eagle.use_spec_eagle3 = true;
    assert(!ds41::c1::is_c1_controller_eligible(eagle));

    auto no_ds = ok; no_ds.use_spec_dspark = false;
    assert(!ds41::c1::is_c1_controller_eligible(no_ds));

    auto pipe = ok; pipe.c1_gpu_pipeline_enabled = true;
    assert(!ds41::c1::is_c1_controller_eligible(pipe));

    auto tok_v = ok; tok_v.spec_verify_policy = SpecVerifyPolicy::Token;
    assert(!ds41::c1::is_c1_controller_eligible(tok_v));

    auto blk_v = ok; blk_v.spec_verify_policy = SpecVerifyPolicy::Block;
    assert(!ds41::c1::is_c1_controller_eligible(blk_v));

    auto c1b_v = ok; c1b_v.spec_verify_policy = SpecVerifyPolicy::C1Block;
    assert(!ds41::c1::is_c1_controller_eligible(c1b_v));
}

void test_pld_sampler_gate() {
    // T=0 always allowed in Gumbel + BINV=1 even when pld_stochastic=false.
    assert(ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.0f, 1.0f, 0));
    assert(ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.0f, 0.9f, 40));

    // T>0 requires pld_stochastic=true AND top_p==1.0f AND top_k==0.
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, false, 0.7f, 1.0f, 0));
    assert(ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 0.95f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, 0.7f, 1.0f, 20));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, -0.5f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Gumbel, true, std::nanf(""), 1.0f, 0));

    // Strictly disabled for token / block / c1_block and non-BINV.
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Token, true, 0.0f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::Block, true, 0.7f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(true, SpecVerifyPolicy::C1Block, true, 0.7f, 1.0f, 0));
    assert(!ds41::c1::is_pld_sampler_eligible(false, SpecVerifyPolicy::Gumbel, true, 0.0f, 1.0f, 0));
}

void test_censored_survival() {
    CensoredSurvivalWindow w{};
    // Observe 4 right-censored full accepts of length 5.
    for (int i = 0; i < 4; ++i) w.observe(5, 5);
    assert(w.last_was_full_accept());
    for (int d = 1; d <= 8; ++d) {
        // Right-censored runs never penalize deeper positions!
        assert(std::fabs(w.km_survival(d) - 1.0) < 1e-12);
    }

    // Observe an uncensored failure at depth 3 (accepted 2 of 5):
    // Risk set at depth 3 = 5, failures = 1 -> S(3) = 4/5 = 0.80.
    w.observe(5, 2);
    assert(!w.last_was_full_accept());
    assert(std::fabs(w.km_survival(1) - 1.0) < 1e-12);
    assert(std::fabs(w.km_survival(2) - 1.0) < 1e-12);
    assert(std::fabs(w.km_survival(3) - 0.80) < 1e-12);
    assert(std::fabs(w.km_survival(5) - 0.80) < 1e-12);
}

void test_stage_a_escalation_fallback_cooldown_and_m9() {
    C1AdaptConfig cfg{};
    cfg.adapt_depth = true;
    cfg.adapt_max_k = 7;

    TreeCostV2Config cost_default{}; // M=8 = 34.87, M=9 = 38.50 (conservative prior)
    C1AdaptiveDepthState st{};
    st.reset(5);

    // Cold start -> 5
    assert(st.select_neural_width(cfg, cost_default, 5, 8) == 5);

    // Ordinary acceptance (3/5) -> stays 5
    st.observe_neural_step(5, 3, 4, 31.77, 5, cfg);
    assert(st.select_neural_width(cfg, cost_default, 5, 8) == 5);

    // Previous 5 drafts accepted -> promotes 5 -> 7 immediately (matching DS41_DRAFT_DYN responsiveness)
    st.observe_neural_step(5, 5, 6, 31.77, 5, cfg);
    assert(st.select_neural_width(cfg, cost_default, 5, 8) == 7);

    // Three consecutive K7 full accepts with adapt_max_k=7 -> capped at 7
    st.observe_neural_step(7, 7, 8, 34.87, 5, cfg);
    st.observe_neural_step(7, 7, 8, 34.87, 5, cfg);
    st.observe_neural_step(7, 7, 8, 34.87, 5, cfg);
    assert(st.select_neural_width(cfg, cost_default, 5, 8) == 7);

    // Enable adapt_max_k=8:
    cfg.adapt_max_k = 8;
    st.observe_neural_step(7, 7, 8, 34.87, 5, cfg);
    // Conservative M=9=38.50 ms at short context (+10.4% cost vs ~10% extra emit) MUST reject K=8!
    assert(st.select_neural_width(cfg, cost_default, 5, 8, /*kv_delta_ms=*/0.0) == 7);
    // Long context (+50 ms KV delta) amortizes M=9 cleanly -> promotes to K=8!
    assert(st.select_neural_width(cfg, cost_default, 5, 8, /*kv_delta_ms=*/50.0) == 8);
    // Calibrated fast M=9 (36.00 ms) at short context -> passes 5% promotion gate -> K=8!
    TreeCostV2Config cost_fast_m9 = cost_default;
    assert(cost_fast_m9.apply_step_ms_spec("9:36.00"));
    assert(st.select_neural_width(cfg, cost_fast_m9, 5, 8, 0.0) == 8);

    // Hard cap strictly respected (e.g. remaining generation budget = 4).
    assert(st.select_neural_width(cfg, cost_fast_m9, 5, 4, 0.0) == 4);

    // Fast fallback: single accept <= 2 after escalation drops immediately to 5!
    st.observe_neural_step(8, 2, 3, 36.00, 5, cfg);
    assert(st.select_neural_width(cfg, cost_fast_m9, 5, 8) == 5);
    assert(st.escalation_cooldown == 0);

    // Second consecutive accept <= 2 triggers kCooldownSteps escalation cooldown!
    st.observe_neural_step(5, 1, 2, 31.77, 5, cfg);
    assert(st.escalation_cooldown == C1AdaptiveDepthState::kCooldownSteps);
    for (int i = 0; i < C1AdaptiveDepthState::kCooldownSteps; ++i) {
        assert(st.select_neural_width(cfg, cost_fast_m9, 5, 8) == 5);
        st.observe_neural_step(5, 5, 6, 31.77, 5, cfg);
    }
    // Cooldown expired: next 5/5 promotes immediately to 7!
    assert(st.escalation_cooldown == 0);
    st.observe_neural_step(5, 5, 6, 31.77, 5, cfg);
    assert(st.select_neural_width(cfg, cost_fast_m9, 5, 8) == 7);
}

void test_stage_b_verify_k_and_linear_k8() {
    TreeCostV2Config cost_default{}; // M=8 = 34.87, M=9 = 38.50
    TreeCostV2Config cost_fast_m9 = cost_default;
    assert(cost_fast_m9.apply_step_ms_spec("9:36.00"));

    // All-1.0 confidence chain of length 8:
    // E(7)=8 / 34.87 = 0.22942; E(8)=9 / 38.50 = 0.23377 (+1.9% < 5% untested gate -> keeps 7!)
    // Under calibrated 36.00 ms: E(8)=9 / 36.00 = 0.25000 (+9.0% > 5% gate -> chooses 8!)
    const float perfect8[8] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    assert(ds41::c1::select_verify_k_linear(8, perfect8, cost_default, 0.0, nullptr, /*m9_tested=*/false) == 7);
    assert(ds41::c1::select_verify_k_linear(8, perfect8, cost_default, 0.0, nullptr, /*m9_tested=*/true) == 8);
    assert(ds41::c1::select_verify_k_linear(8, perfect8, cost_fast_m9, 0.0, nullptr, /*m9_tested=*/false) == 8);

    // Invalid (NaN / negative) confidences are safely clamped to 0.0 (never pick garbage tail).
    const float bad_conf[8] = {0.95f, 0.95f, std::nanf(""), -1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    assert(ds41::c1::select_verify_k_linear(8, bad_conf, cost_fast_m9, 0.0, nullptr, true) == 2);

    // Ties retain incumbent! Construct exact tie between K=0 (1/21.00) and K=1 (1+p)/(23.42) -> p = 2.42/21.00.
    const float tie_conf[1] = {static_cast<float>(2.42 / 21.00)};
    // Either exact tie or float rounding below -> incumbent K=0 retained unless strictly greater.
    const float exact_lo[1] = {static_cast<float>(2.419 / 21.00)};
    assert(ds41::c1::select_verify_k_linear(1, exact_lo, cost_default) == 0);
    (void)tie_conf;

    // T>0 linear K=8 vs M<=8 routing tree comparison:
    const double high_p1[8] = {0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99};
    // Incumbent M=8 tree has emit=7.75, ms=34.87 (rate = 0.22225).
    // Linear K=8 has emit ~ 8.65:
    //   at M=9=38.50: rate = 0.2247 (+1.1% < 5% untested gate -> false; tested -> true!)
    //   at M=9=36.00: rate = 0.2403 (+8.1% > 5% untested gate -> true!)
    assert(!ds41::c1::should_choose_linear_k8(high_p1, 8, 7.75, 34.87, cost_default, 0.0, nullptr, false));
    assert(ds41::c1::should_choose_linear_k8(high_p1, 8, 7.75, 34.87, cost_default, 0.0, nullptr, true));
    assert(ds41::c1::should_choose_linear_k8(high_p1, 8, 7.75, 34.87, cost_fast_m9, 0.0, nullptr, false));
    // Exact tie retains incumbent (returns false).
    double e8 = 0.0, t8 = 0.0;
    assert(ds41::c1::should_choose_linear_k8(high_p1, 8, 7.0, 34.87, cost_fast_m9, 0.0, nullptr, true, &e8, &t8));
    assert(!ds41::c1::should_choose_linear_k8(high_p1, 8, e8, t8, cost_fast_m9, 0.0, nullptr, true));
}

TreeCostV2Config prices(int world, const char* unlock = nullptr) {
    ::unsetenv("DS41_C1_K8_UNLOCK_TP3");
    if (unlock) ::setenv("DS41_C1_K8_UNLOCK_TP3", unlock, 1);
    const TreeCostV2Config c = TreeCostV2Config::from_env({}, world);
    ::unsetenv("DS41_C1_K8_UNLOCK_TP3");
    return c;
}

// Verify depth of a greedy draft of n tokens: the calls of 12_step_tp4.cuh for T = 0, in their order.
int greedy_verify_k(int n, double conf, const TreeCostV2Config& cost, bool m9_tested) {
    float  c[8];
    double p1[8], p2[8];
    bool   sibling_ok[8];
    for (int j = 0; j < 8; ++j) {
        c[j] = static_cast<float>(conf);
        p1[j] = conf;
        p2[j] = (1.0 - conf) * 0.6;
        sibling_ok[j] = true;
    }
    ds41::c1::TreeRenewalState renewal;
    renewal.reset(cost);
    const int shipped = ds41::c1::select_verify_k_linear(n, c, cost, 0.0, nullptr, m9_tested, 8);
    const auto tree = ds41::c1::plan_opt_tree(n, c, p1, p2, sibling_ok, 1, 64, renewal.current_hurdle_tps(cost), cost,
                                              0.0, nullptr, ds41::c1::kOptTreeWeights, shipped);
    if (!tree.valid) return shipped;
    return ds41::c1::should_choose_linear_k8(tree.q, n, tree.expected_emit, tree.expected_ms, cost, 0.0, nullptr,
                                             m9_tested) ? 8 : tree.k;
}

struct LadderRun {
    int k8 = 0, first_k8 = -1;
    std::vector<int> verified;
};

// 400 steps of one stream through the real width ladder and verify depth. `conf` is both the confidence of
// every draft and the rate at which it is accepted.
LadderRun run_ladder(double conf, const TreeCostV2Config& cost) {
    const C1AdaptConfig cfg{};
    C1AdaptiveDepthState st{};
    st.reset(5);
    std::mt19937_64 rng(8);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    LadderRun run;
    for (int i = 0; i < 400; ++i) {
        const int width = st.select_neural_width(cfg, cost, 5, 8, 0.0, 0.35);
        const int k = greedy_verify_k(width, conf, cost, st.m9_tested);
        run.verified.push_back(k);
        if (k == 8 && ++run.k8 == 1) run.first_k8 = i;
        int hits = 0;
        while (hits < k && u(rng) < conf) ++hits;
        st.observe_neural_step(k, hits, hits + 1, cost.primary_ms(k), 5, cfg);
    }
    return run;
}

// The trial that K=8 waited for never came: it needed a 5% lead that the built-in M=9 price rules out.
void test_k8_reachable_at_three_ranks_only() {
    const TreeCostV2Config four = prices(4), three = prices(3), three_off = prices(3, "0");
    assert(!four.k8_unlocked && three.k8_unlocked && !three_off.k8_unlocked);
    assert(!prices(4, "1").k8_unlocked); // the switch cannot reach four ranks

    // Every draft accepted: today the stream stays at K=7 for good.
    const LadderRun old = run_ladder(1.0, TreeCostV2Config{});
    assert(old.k8 == 0 && old.verified.back() == 7);
    assert(run_ladder(1.0, four).verified == old.verified);
    assert(run_ladder(1.0, prices(4, "1")).verified == old.verified);
    assert(run_ladder(1.0, three_off).verified == old.verified);
    const LadderRun now = run_ladder(1.0, three);
    std::printf("  perfect stream, 400 steps: K=8 on %d of them at four ranks, on %d at three (first at step %d)\n",
                old.k8, now.k8, now.first_k8);
    assert(now.k8 > 380 && now.first_k8 < 10);

    // Confident drafts get there too. Ordinary ones stay where they were, step for step.
    assert(run_ladder(0.98, three).k8 > 100);
    for (double conf : {0.50, 0.60, 0.70, 0.80}) {
        assert(run_ladder(conf, three).verified == run_ladder(conf, four).verified);
    }
    for (double conf : {0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99}) {
        assert(run_ladder(conf, four).k8 == 0 && run_ladder(conf, three_off).k8 == 0);
    }
}

// Each of the three gates by itself, before any K=8 step has run.
void test_k8_gates_at_three_ranks() {
    const TreeCostV2Config four = prices(4), three = prices(3);
    const float  sure[8] = {.99f, .99f, .99f, .99f, .99f, .99f, .99f, .99f};
    const double p1[8]   = {.99, .99, .99, .99, .99, .99, .99, .99};
    const float  tail[8] = {.99f, .99f, .99f, .99f, .99f, .99f, .99f, .10f};
    assert(ds41::c1::select_verify_k_linear(8, sure, four) == 7);
    assert(ds41::c1::select_verify_k_linear(8, sure, three) == 8);
    assert(ds41::c1::select_verify_k_linear(8, tail, three) == 7); // the eighth token has to be good itself
    assert(!ds41::c1::should_choose_linear_k8(p1, 8, 7.75, 34.87, four));
    assert(ds41::c1::should_choose_linear_k8(p1, 8, 7.75, 34.87, three));
    assert(!ds41::c1::should_choose_linear_k8(p1, 7, 7.75, 34.87, three));

    C1AdaptiveDepthState st{};
    st.reset(5);
    const C1AdaptConfig cfg{};
    for (int i = 0; i < 16; ++i) st.observe_neural_step(7, 7, 8, 34.87, 5, cfg);
    assert(!st.m9_tested && st.current_k == 8);
    assert(!st.m9_passes_profitability_gate(four) && st.m9_passes_profitability_gate(three));
    // The limits hold as before: DS41_C1_ADAPT_MAX_K=7, and three tokens left to generate.
    C1AdaptConfig seven{};
    seven.adapt_max_k = 7;
    assert(st.select_neural_width(cfg, three, 5, 8) == 8);
    assert(st.select_neural_width(seven, three, 5, 8) == 7);
    assert(st.select_neural_width(cfg, three, 5, 3) == 3);
    // An expensive measured ninth row keeps K=8 away, also without the 5%.
    TreeCostV2Config dear = three;
    assert(dear.apply_step_ms_spec("9:41.00"));
    assert(!st.m9_passes_profitability_gate(dear) && ds41::c1::select_verify_k_linear(8, sure, dear) == 7);
}

// The 5% itself. With the same M=9 price a predicted gain of about 4% is refused until K=8 has run once, by
// all three gates, unless K=8 is unlocked.
void test_k8_unlock_drops_the_margin() {
    const TreeCostV2Config open = prices(3);
    TreeCostV2Config shut = open;
    shut.k8_unlocked = false;

    C1AdaptiveDepthState st{};
    st.reset(5);
    for (int i = 0; i < 16; ++i) st.neural_surv.observe(7, i < 11 ? 7 : 6);
    assert(!st.m9_passes_profitability_gate(shut) && st.m9_passes_profitability_gate(open));
    st.m9_tested = true;
    assert(st.m9_passes_profitability_gate(shut) && st.m9_passes_profitability_gate(open));

    const float  conf[8] = {.9f, .9f, .9f, .9f, .9f, .9f, .9f, .9f};
    const double p1[8]   = {.9, .9, .9, .9, .9, .9, .9, .9};
    double e7 = 1.0, reach = 1.0;
    for (int j = 0; j < 7; ++j) e7 += reach *= p1[j];
    for (const bool tested : {false, true}) {
        assert(ds41::c1::select_verify_k_linear(8, conf, shut, 0.0, nullptr, tested) == (tested ? 8 : 7));
        assert(ds41::c1::select_verify_k_linear(8, conf, open, 0.0, nullptr, tested) == 8);
        assert(ds41::c1::should_choose_linear_k8(p1, 8, e7, 34.87, shut, 0.0, nullptr, tested) == tested);
        assert(ds41::c1::should_choose_linear_k8(p1, 8, e7, 34.87, open, 0.0, nullptr, tested));
    }
}

void test_pld_selection_economics_and_cooldown() {
    C1AdaptConfig cfg{};
    cfg.pld_enabled    = true;
    cfg.pld_min_match  = 6;
    cfg.pld_min_tokens = 3;
    TreeCostV2Config cost{};

    C1AdaptiveDepthState st{};
    st.reset(5);
    // Warm up neural rate at moderate ~0.12 tok/ms (e.g. 3.8 emitted / 31.77 ms).
    for (int i = 0; i < 6; ++i) {
        st.observe_neural_step(5, 3, 4, 31.77, 5, cfg);
    }

    // 1. Miss (match_len < min_match or count == 0)
    PldResult miss{};
    miss.count = 5; miss.match_len = 5;
    const auto d_miss = st.select_pld_draft(miss, 5, cfg, cost, 0.0, 3.35);
    assert(!d_miss.use_pld && d_miss.kind == PldDecisionKind::Miss);

    // 2. Weak hit (count < min_tokens)
    PldResult weak{};
    weak.count = 2; weak.match_len = 10;
    const auto d_weak = st.select_pld_draft(weak, 5, cfg, cost, 0.0, 3.35);
    assert(!d_weak.use_pld && d_weak.kind == PldDecisionKind::WeakHit);

    // 3. Full hit (m == K, match >= 6) -> skips DSpark!
    PldResult full{};
    full.count = 5; full.match_len = 6;
    const auto d_full = st.select_pld_draft(full, 5, cfg, cost, 0.0, 3.35);
    assert(d_full.use_pld && d_full.kind == PldDecisionKind::FullHit && d_full.chosen_k == 5);

    // 4. Partial hit (3 <= m < K):
    //    - match_len = 7 (< max(6+2, 8) = 8) -> rejected as Miss!
    PldResult part_short_match{};
    part_short_match.count = 4; part_short_match.match_len = 7;
    const auto d_psm = st.select_pld_draft(part_short_match, 5, cfg, cost, 0.0, 3.35);
    assert(!d_psm.use_pld && d_psm.kind == PldDecisionKind::Miss);

    //    - match_len = 10, m = 4 vs moderate neural (0.126 tok/ms): PLD(4) saves 3.35ms -> wins by >5%!
    PldResult part_good{};
    part_good.count = 4; part_good.match_len = 10;
    const auto d_pg = st.select_pld_draft(part_good, 5, cfg, cost, 0.0, 3.35);
    assert(d_pg.use_pld && d_pg.kind == PldDecisionKind::PartialHit && d_pg.chosen_k == 4);

    //    - Against very strong neural (0.21 tok/ms, e.g. 6.7/31.77), partial m=3 loses -> PartialRejected!
    C1AdaptiveDepthState st_fast{};
    st_fast.reset(5);
    for (int i = 0; i < 6; ++i) {
        st_fast.observe_neural_step(5, 5, 6, 28.0, 5, cfg);
    }
    PldResult part3{};
    part3.count = 3; part3.match_len = 10;
    const auto d_pr = st_fast.select_pld_draft(part3, 5, cfg, cost, 0.0, 3.35);
    assert(!d_pr.use_pld && d_pr.kind == PldDecisionKind::PartialRejected);

    // 5. PLD cooldown: two consecutive <2 accepts suppress PLD for 8 steps,
    //    EXCEPT strong matches >= 16 tokens bypass cooldown!
    st.observe_pld_step(5, 1);
    assert(st.pld_cooldown == 0);
    st.observe_pld_step(5, 0);
    assert(st.pld_cooldown == C1AdaptiveDepthState::kCooldownSteps);

    PldResult mid_full{};
    mid_full.count = 5; mid_full.match_len = 12;
    const auto d_cool = st.select_pld_draft(mid_full, 5, cfg, cost, 0.0, 3.35);
    assert(!d_cool.use_pld && d_cool.kind == PldDecisionKind::CooldownSuppressed);

    // Strong match >= 16 bypasses cooldown!
    PldResult strong{};
    strong.count = 5; strong.match_len = 16;
    const auto d_bypass = st.select_pld_draft(strong, 5, cfg, cost, 0.0, 3.35);
    assert(d_bypass.kind != PldDecisionKind::CooldownSuppressed);

    // 8 neural steps expire cooldown.
    for (int i = 0; i < 8; ++i) {
        st.observe_neural_step(5, 3, 4, 31.77, 5, cfg);
    }
    assert(st.pld_cooldown == 0);
}

// DS41_C1_PLD_MAX_K: a long repeat may be copied deeper than the drafter drafts, as long as the copies hold.
void test_long_copy_target() {
    ::unsetenv("DS41_C1_PLD_MAX_K");
    ds41::c1::C1AdaptConfig cfg = ds41::c1::C1AdaptConfig::from_env();
    assert(cfg.pld_max_k == 0);
    const uint64_t digest = cfg.digest_u64();
    // On with two ranks only.
    for (int world = 1; world <= 4; ++world) {
        const ds41::c1::C1AdaptConfig w = ds41::c1::C1AdaptConfig::from_env(world);
        assert(w.pld_max_k == (world == 2 ? 8 : 0));
        assert((w.digest_u64() == digest) == (world != 2));
    }
    ::setenv("DS41_C1_PLD_MAX_K", "0", 1);
    assert(ds41::c1::C1AdaptConfig::from_env(2).pld_max_k == 0);
    for (const auto& [text, k] : {std::pair<const char*, int>{"8", 8}, {"3", 5}, {"9", 8}, {"0", 0}, {"-1", 0}, {"x", 0}}) {
        ::setenv("DS41_C1_PLD_MAX_K", text, 1);
        cfg = ds41::c1::C1AdaptConfig::from_env();
        assert(cfg.pld_max_k == k);
        assert((cfg.digest_u64() == digest) == (k == 0)); // the ranks have to agree on it
    }
    ::unsetenv("DS41_C1_PLD_MAX_K");

    ds41::pld::PldResult hit{};
    hit.count = 8u;
    hit.match_len = 16u;
    ds41::c1::C1AdaptiveDepthState st{};
    st.reset(5);
    cfg.pld_max_k = 8;
    assert(st.long_copy_target(hit, 5, cfg) == 5); // no copy has held yet
    st.observe_pld_step(5, 5);
    assert(st.long_copy_target(hit, 5, cfg) == 8);
    assert(st.long_copy_target(hit, 8, cfg) == 8);
    hit.count = 6u;
    assert(st.long_copy_target(hit, 5, cfg) == 6); // the source ends after six tokens
    hit.count = 3u;
    assert(st.long_copy_target(hit, 5, cfg) == 5); // a short rest is judged as before
    hit.count = 8u;
    hit.match_len = 15u;
    assert(st.long_copy_target(hit, 5, cfg) == 5);
    hit.match_len = 64u;
    st.observe_pld_step(8, 7);
    assert(st.long_copy_target(hit, 5, cfg) == 5); // the last copy failed
    st.observe_pld_step(5, 5);
    cfg.pld_max_k = 0;
    assert(st.long_copy_target(hit, 5, cfg) == 5);
    st.reset(5);
    assert(!st.last_pld_full);
}

void test_spec_stats_accounting() {
    C1SpecStats stats{};
    ds41::c1::PldSelection s_full{}; s_full.kind = PldDecisionKind::FullHit; s_full.use_pld = true;
    ds41::c1::PldSelection s_miss{}; s_miss.kind = PldDecisionKind::Miss;
    stats.record_pld_lookup(s_full, 0.8);
    stats.record_pld_lookup(s_miss, 1.2);
    stats.record_step(DraftSource::PLD, 6, 5, 7, false);
    stats.record_step(DraftSource::Neural, 8, 7, 9, true);

    assert(stats.steps_total == 2u);
    assert(stats.pld_steps == 1u);
    assert(stats.neural_steps == 1u);
    assert(stats.verify_m_hist[7] == 1u);
    assert(stats.verify_m_hist[9] == 1u);
    assert(stats.pld_k_hist[6] == 1u);
    assert(stats.neural_k_hist[8] == 1u);
    assert(stats.pld_drafted == 6u && stats.pld_accepted == 5u);
    assert(stats.neural_drafted == 8u && stats.neural_accepted == 7u);
    assert(stats.pld_full_hits == 1u && stats.pld_misses == 1u && stats.pld_dspark_bypassed == 1u);
    assert(stats.k8_linear_selected == 1u);
    assert(stats.pld_lookup_calls == 2u && std::fabs(stats.pld_lookup_us_max - 1.2) < 1e-9);
}

} // namespace

int main() {
    test_defaults_and_startup_digest();
    test_eligibility_and_concurrency_bypass();
    test_pld_sampler_gate();
    test_censored_survival();
    test_stage_a_escalation_fallback_cooldown_and_m9();
    test_stage_b_verify_k_and_linear_k8();
    test_k8_reachable_at_three_ranks_only();
    test_k8_gates_at_three_ranks();
    test_k8_unlock_drops_the_margin();
    test_pld_selection_economics_and_cooldown();
    test_long_copy_target();
    test_spec_stats_accounting();
    std::puts("test_c1_adaptive_depth_host: ALL PASSED");
    return 0;
}
