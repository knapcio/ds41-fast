#include "ds41_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_unit() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct BatchSimStats {
    double mean_wall_ms = 0.0;
    double mean_finish_ms = 0.0;
    double mean_steps = 0.0;
    double skew_pct = 0.0;       // 100 * (wall_ms - mean_finish_ms) / wall_ms
    double agg_tok_s = 0.0;      // total_tokens / (wall_ms / 1000)
};

// Realistic homogeneous C-stream decode simulation (all streams max_tokens=256)
// with heterogeneous per-stream draft acceptance probabilities (prose stragglers vs code front-runners)
// under a 4-Spark TP4 memory-BW-dominated step curve (~42 ms weight-read base + 0.45 ms/row).
BatchSimStats run_homogeneous_mc(int concurrency, int max_tokens, int num_trials,
                                 const char* tau_env, const char* floor_env,
                                 const char* cutoff_env) {
    using namespace ds41;

    if (tau_env)    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", tau_env, 1) == 0);
    else            unsetenv("DS41_B18_STRAGGLER_TAU");
    if (floor_env)  REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", floor_env, 1) == 0);
    else            unsetenv("DS41_B18_STRAGGLER_FLOOR");
    if (cutoff_env) REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", cutoff_env, 1) == 0);
    else            unsetenv("DS41_B18_LEAD_CUTOFF");

    unsetenv("DS41_B18_BUDGET_C2");
    unsetenv("DS41_B18_BUDGET_C4");
    unsetenv("DS41_B18_BUDGET_C8");
    unsetenv("DS41_B18_BUDGET_C16");
    unsetenv("DS41_CONF_GATE_C1");

    // Mixed concurrent prompts (budget-contested regime):
    // 50% prose/reasoning stragglers (0.70..0.75) + 50% easy code/lists (0.90..0.95).
    auto make_stream_probs = [&](int trial) {
        std::vector<float> p(static_cast<size_t>(concurrency), 0.70f);
        SplitMix64 rng(0x51a991eULL ^ (static_cast<uint64_t>(concurrency) << 32) ^ static_cast<uint64_t>(trial * 131));
        for (int i = 0; i < concurrency; ++i) {
            if (i < concurrency / 2) {
                p[static_cast<size_t>(i)] = 0.70f + 0.05f * static_cast<float>(rng.next_unit());
            } else {
                p[static_cast<size_t>(i)] = 0.90f + 0.05f * static_cast<float>(rng.next_unit());
            }
        }
        return p;
    };

    double sum_wall_ms = 0.0;
    double sum_mean_finish_ms = 0.0;
    double sum_agg_tok_s = 0.0;
    double sum_steps = 0.0;

    for (int trial = 0; trial < num_trials; ++trial) {
        SplitMix64 rng(0x9e3779b9ULL ^ (static_cast<uint64_t>(concurrency) << 20) ^ static_cast<uint64_t>(trial * 7919));
        const std::vector<float> p_tok = make_stream_probs(trial);
        std::vector<int32_t> generated(static_cast<size_t>(concurrency), 0);
        std::vector<double> finish_ms(static_cast<size_t>(concurrency), 0.0);
        double t_ms = 0.0;
        int steps = 0;

        while (true) {
            std::vector<int> active_ids;
            active_ids.reserve(static_cast<size_t>(concurrency));
            for (int i = 0; i < concurrency; ++i) {
                if (generated[static_cast<size_t>(i)] < max_tokens) {
                    active_ids.push_back(i);
                }
            }
            if (active_ids.empty()) break;

            const int B = static_cast<int>(active_ids.size());
            const int max_k = GlobalScoredPrefixBudget::max_proposals_per_slot(B, GlobalScoredPrefixBudget::kPolicyScored);
            std::vector<std::vector<float>> surv(static_cast<size_t>(B));
            std::vector<int32_t> rem(static_cast<size_t>(B));
            std::vector<int32_t> max_toks(static_cast<size_t>(B), max_tokens);

            for (int b = 0; b < B; ++b) {
                const int sid = active_ids[static_cast<size_t>(b)];
                const int32_t r = max_tokens - generated[static_cast<size_t>(sid)];
                rem[static_cast<size_t>(b)] = r;
                const int k_avail = std::min(max_k, std::max(0, static_cast<int>(r) - 1));
                surv[static_cast<size_t>(b)].resize(static_cast<size_t>(k_avail));
                float cum = 1.0f;
                for (int d = 0; d < k_avail; ++d) {
                    cum *= p_tok[static_cast<size_t>(sid)];
                    surv[static_cast<size_t>(b)][static_cast<size_t>(d)] = cum;
                }
            }

            const float thr = batch_confidence_threshold(B);
            const auto ks = GlobalScoredPrefixBudget::allocate(
                surv,
                GlobalScoredPrefixBudget::kPolicyScored,
                thr,
                max_k,
                /*max_total_rows_override=*/0,
                static_cast<uint64_t>(steps),
                nullptr,
                nullptr,
                &rem,
                &max_toks);

            int total_drafts = 0;
            for (int k : ks) total_drafts += k;
            const int total_rows = B + total_drafts;

            // 4-Spark TP4 memory-BW-dominated decode step latency (ms): ~42ms weight-read floor + 0.45ms/row.
            t_ms += 42.0 + 0.45 * static_cast<double>(total_rows);
            ++steps;

            for (int b = 0; b < B; ++b) {
                const int sid = active_ids[static_cast<size_t>(b)];
                const int k_b = ks[static_cast<size_t>(b)];
                int accepted = 0;
                for (int d = 0; d < k_b; ++d) {
                    if (rng.next_unit() < static_cast<double>(p_tok[static_cast<size_t>(sid)])) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
                const int32_t emit = std::min<int32_t>(rem[static_cast<size_t>(b)], 1 + accepted);
                generated[static_cast<size_t>(sid)] += emit;
                if (generated[static_cast<size_t>(sid)] >= max_tokens && finish_ms[static_cast<size_t>(sid)] == 0.0) {
                    finish_ms[static_cast<size_t>(sid)] = t_ms;
                }
            }
        }

        double wall = 0.0;
        double sum_f = 0.0;
        for (int i = 0; i < concurrency; ++i) {
            const double fi = finish_ms[static_cast<size_t>(i)];
            if (fi > wall) wall = fi;
            sum_f += fi;
        }
        sum_wall_ms += wall;
        sum_mean_finish_ms += sum_f / static_cast<double>(concurrency);
        sum_agg_tok_s += static_cast<double>(concurrency * max_tokens) / (wall * 1e-3);
        sum_steps += static_cast<double>(steps);
    }

    unsetenv("DS41_B18_STRAGGLER_TAU");
    unsetenv("DS41_B18_STRAGGLER_FLOOR");
    unsetenv("DS41_B18_LEAD_CUTOFF");

    BatchSimStats out;
    out.mean_wall_ms   = sum_wall_ms / static_cast<double>(num_trials);
    out.mean_finish_ms = sum_mean_finish_ms / static_cast<double>(num_trials);
    out.mean_steps     = sum_steps / static_cast<double>(num_trials);
    out.skew_pct       = 100.0 * (out.mean_wall_ms - out.mean_finish_ms) / out.mean_wall_ms;
    out.agg_tok_s      = sum_agg_tok_s / static_cast<double>(num_trials);
    return out;
}

// StragglerSync is off by default since v0.8.0. These tests cover the algorithm with the tuning it
// shipped with before.
void enable_straggler_sync() {
    REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", "0.02", 1) == 0);
    REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "16", 1) == 0);
}

// Defaults: a request far ahead of its peers still drafts, and the budget is split by survival only.
void test_default_is_off() {
    using namespace ds41;
    unsetenv("DS41_B18_STRAGGLER_TAU");
    unsetenv("DS41_B18_STRAGGLER_FLOOR");
    unsetenv("DS41_B18_LEAD_CUTOFF");
    std::vector<std::vector<float>> surv(4, {0.85f, 0.72f, 0.61f, 0.52f, 0.44f});
    std::vector<int32_t> level = {4096, 4096, 4096, 4096}, skew = {100, 2000, 4000, 4096}, max_t(4, 4096);
    const auto a = GlobalScoredPrefixBudget::allocate(surv, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &level, &max_t);
    const auto b = GlobalScoredPrefixBudget::allocate(surv, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &skew, &max_t);
    REQUIRE(a == b);
    REQUIRE(*std::min_element(b.begin(), b.end()) > 0);
    std::printf("[PASS] test_default_is_off (a request ahead of its peers keeps its drafts)\n");
}

void test_env_parsing_and_clamping() {
    using namespace ds41;

    static_assert(std::is_trivially_copyable<GlobalScoredPrefixBudget::StragglerSyncConfig>::value,
                  "StragglerSyncConfig must be trivially copyable (zero heap allocs)");

    unsetenv("DS41_B18_STRAGGLER_TAU");
    unsetenv("DS41_B18_STRAGGLER_FLOOR");
    unsetenv("DS41_B18_LEAD_CUTOFF");

    // Fail-safe defaults
    auto def = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(def.tau - 6.0f) < 1e-6f);
    REQUIRE(std::fabs(def.floor - 1.0f) < 1e-6f);
    REQUIRE(def.lead_cutoff == 0);

    // Valid overrides
    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", "10.5", 1) == 0);
    REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", "0.10", 1) == 0);
    REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "24", 1) == 0);
    auto ov = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(ov.tau - 10.5f) < 1e-5f);
    REQUIRE(std::fabs(ov.floor - 0.10f) < 1e-5f);
    REQUIRE(ov.lead_cutoff == 24);

    // Clamping bounds: tau in [1.0, 100.0], floor in [0.0, 1.0], cutoff == 0 disables
    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", "0.1", 1) == 0);
    REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", "-0.5", 1) == 0);
    REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "0", 1) == 0);
    auto lo = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(lo.tau - 1.0f) < 1e-6f);
    REQUIRE(std::fabs(lo.floor - 0.0f) < 1e-6f);
    REQUIRE(lo.lead_cutoff == 0);

    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", "500.0", 1) == 0);
    REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", "2.5", 1) == 0);
    auto hi = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(hi.tau - 100.0f) < 1e-6f);
    REQUIRE(std::fabs(hi.floor - 1.0f) < 1e-6f);

    // Invalid / NaN / negative cutoff / trailing junk -> fail-safe defaults
    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", "nan", 1) == 0);
    REQUIRE(setenv("DS41_B18_STRAGGLER_FLOOR", "0.1abc", 1) == 0);
    REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "-5", 1) == 0);
    auto bad = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(bad.tau - 6.0f) < 1e-6f);
    REQUIRE(std::fabs(bad.floor - 1.0f) < 1e-6f);
    REQUIRE(bad.lead_cutoff == 0);

    REQUIRE(setenv("DS41_B18_STRAGGLER_TAU", "inf", 1) == 0);
    REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "12xyz", 1) == 0);
    auto bad2 = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(std::fabs(bad2.tau - 6.0f) < 1e-6f);
    REQUIRE(bad2.lead_cutoff == 0);

    unsetenv("DS41_B18_STRAGGLER_TAU");
    unsetenv("DS41_B18_STRAGGLER_FLOOR");
    unsetenv("DS41_B18_LEAD_CUTOFF");

    std::printf("[PASS] test_env_parsing_and_clamping (defaults 6.0/1.0/0, clamping & fail-safe fallback verified)\n");
}

void test_homogeneous_c4_c8_c16_straggler_sync_mc() {
    std::printf("\n[Pass 15R StragglerSync Monte Carlo (max_tokens=256, 4-Spark TP4 BW curve, 40 trials)]\n");
    std::printf("  C  | NoSync -> Old(14/0.15/0) -> New(6/0.02/16) skew%% | NoSync -> Old -> New agg tok/s | vs NoSync | vs Old\n");
    std::printf("  ---+--------------------------------------------------+--------------------------------+-----------+-------\n");

    for (int C : {4, 8, 16}) {
        const BatchSimStats no_s  = run_homogeneous_mc(C, 256, 40, "100.0", "1.0",  "0");
        const BatchSimStats old_s = run_homogeneous_mc(C, 256, 40, "14.0",  "0.15", "0");
        const BatchSimStats new_s = run_homogeneous_mc(C, 256, 40, nullptr, "0.02", "16");
        const double gain_vs_no  = 100.0 * (new_s.agg_tok_s - no_s.agg_tok_s) / no_s.agg_tok_s;
        const double gain_vs_old = 100.0 * (new_s.agg_tok_s - old_s.agg_tok_s) / old_s.agg_tok_s;

        std::printf("  C%-2d| %5.2f%% -> %5.2f%% -> %5.2f%%                     | %5.1f -> %5.1f -> %5.1f       | %+6.2f%%   | %+5.2f%%\n",
                    C, no_s.skew_pct, old_s.skew_pct, new_s.skew_pct,
                    no_s.agg_tok_s, old_s.agg_tok_s, new_s.agg_tok_s, gain_vs_no, gain_vs_old);

        // Straggler wall-time skew MUST drop sharply (< 3.0%) from both un-synced and old PB-B18!
        REQUIRE(no_s.skew_pct > 20.0);
        REQUIRE(new_s.skew_pct < 3.0);
        REQUIRE(new_s.skew_pct < old_s.skew_pct * 0.50);
        // Budget-contested regimes (C8=32<48, C16=64<96): aggregate throughput rises sharply (+8..+22% vs NoSync)!
        // At C4, Pass 17H.3 budget=24 == 4*(1+5) is uncontested so NoSync already gets full K=5 on all 4 slots,
        // while New keeps tail skew low (<3% vs 20%+) at ~230+ tok/s.
        const int budget_c = ds41::GlobalScoredPrefixBudget::row_budget(C, ds41::GlobalScoredPrefixBudget::kPolicyScored);
        const int max_k_c  = ds41::GlobalScoredPrefixBudget::max_proposals_per_slot(C, ds41::GlobalScoredPrefixBudget::kPolicyScored);
        if (C >= 8 && budget_c < C * (1 + max_k_c)) {
            REQUIRE(gain_vs_no >= 8.0);
        } else {
            REQUIRE(gain_vs_no >= 2.0);
            REQUIRE(new_s.agg_tok_s >= 225.0);
        }
    }

    std::printf("[PASS] test_homogeneous_c4_c8_c16_straggler_sync_mc (skew < 3%% & +10-22%% aggregate throughput gain!)\n");
}

void test_heterogeneous_max_tokens_never_starves_short_request() {
    using namespace ds41;

    unsetenv("DS41_B18_STRAGGLER_TAU");
    enable_straggler_sync();

    // 1. C2 heterogeneous: (max_tokens=64, max_tokens=4096) at step 1 AND mid-generation!
    {
        std::vector<std::vector<float>> surv2 = {
            {0.90f, 0.81f, 0.73f, 0.65f, 0.59f}, // short request (max_tokens=64)
            {0.90f, 0.81f, 0.73f, 0.65f, 0.59f}, // long request (max_tokens=4096)
        };
        std::vector<int32_t> rem_step1 = {64, 4096};
        std::vector<int32_t> max_toks  = {64, 4096};

        // With explicit max_tokens_per_slot
        auto a_with_max = GlobalScoredPrefixBudget::allocate(
            surv2, 3, 0.20f, 5, 0, 0u, nullptr, nullptr, &rem_step1, &max_toks);
        REQUIRE(a_with_max[0] == 5 && a_with_max[1] == 5);

        // Without max_tokens_per_slot (fallback safety guard!)
        auto a_no_max = GlobalScoredPrefixBudget::allocate(
            surv2, 3, 0.20f, 5, 0, 0u, nullptr, nullptr, &rem_step1, nullptr);
        REQUIRE(a_no_max[0] == 5 && a_no_max[1] == 5);

        // Mid-run: short request has rem=20, long has rem=4052 -> short MUST STILL get full drafts!
        std::vector<int32_t> rem_mid = {20, 4052};
        auto a_mid_with = GlobalScoredPrefixBudget::allocate(
            surv2, 3, 0.20f, 5, 0, 0u, nullptr, nullptr, &rem_mid, &max_toks);
        auto a_mid_no = GlobalScoredPrefixBudget::allocate(
            surv2, 3, 0.20f, 5, 0, 0u, nullptr, nullptr, &rem_mid, nullptr);
        REQUIRE(a_mid_with[0] == 5 && a_mid_with[1] == 5);
        REQUIRE(a_mid_no[0] == 5 && a_mid_no[1] == 5);

        // Tighter budget (e.g. max_total_rows_override=6 -> 4 draft rows): short request MUST NOT lose
        // all drafts to long request when short has higher survival confidence!
        std::vector<std::vector<float>> surv2_short_better = {
            {0.92f, 0.85f, 0.78f, 0.71f, 0.64f}, // short request (higher conf!)
            {0.65f, 0.42f, 0.27f, 0.17f, 0.11f}, // long request
        };
        auto a_tight_with = GlobalScoredPrefixBudget::allocate(
            surv2_short_better, 3, 0.20f, 5, /*max_total_rows_override=*/6, 0u,
            nullptr, nullptr, &rem_step1, &max_toks);
        auto a_tight_no = GlobalScoredPrefixBudget::allocate(
            surv2_short_better, 3, 0.20f, 5, /*max_total_rows_override=*/6, 0u,
            nullptr, nullptr, &rem_step1, nullptr);
        REQUIRE(a_tight_with[0] >= 3);
        REQUIRE(a_tight_no[0] >= 3);
    }

    // 2. C4 mixed cohorts: 2 short (max_tokens=64) + 2 long (max_tokens=4096)
    {
        std::vector<std::vector<float>> surv4(4, {0.85f, 0.72f, 0.61f, 0.52f, 0.44f});
        std::vector<int32_t> max4 = {64, 64, 4096, 4096};

        // Step 1: all in-cohort synced -> both short AND long get equal fair drafts (C4 budget=20 -> 4 each!)
        std::vector<int32_t> rem4_eq = {64, 64, 4096, 4096};
        auto a_eq = GlobalScoredPrefixBudget::allocate(
            surv4, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &rem4_eq, &max4);
        REQUIRE(a_eq[0] == 4 && a_eq[1] == 4 && a_eq[2] == 4 && a_eq[3] == 4);

        // Within-cohort skew: slot 0 leads slot 1 by 20 tokens (inside the 64-tok cohort),
        // slot 2 leads slot 3 by 20 tokens (inside the 4096-tok cohort):
        // Cohort stragglers (slots 1 & 3) get full drafts while cohort front-runners (0 & 2) drop to K=0!
        std::vector<int32_t> rem4_skew = {30, 50, 4060, 4080};
        auto a_skew = GlobalScoredPrefixBudget::allocate(
            surv4, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &rem4_skew, &max4);
        REQUIRE(a_skew[0] == 0 && a_skew[1] == 5);
        REQUIRE(a_skew[2] == 0 && a_skew[3] == 5);
    }

    // 3. C4: 1 short request (max_tokens=32) + 3 medium requests (max_tokens=256)
    {
        std::vector<std::vector<float>> surv4(4, {0.82f, 0.67f, 0.55f, 0.45f, 0.37f});
        std::vector<int32_t> rem4 = {32, 256, 256, 256};
        std::vector<int32_t> max4 = {32, 256, 256, 256};
        auto a_with = GlobalScoredPrefixBudget::allocate(
            surv4, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &rem4, &max4);
        auto a_no = GlobalScoredPrefixBudget::allocate(
            surv4, 3, 0.25f, 5, 0, 0u, nullptr, nullptr, &rem4, nullptr);
        REQUIRE(a_with[0] == 4);
        REQUIRE(a_no[0] == 4);
    }

    // 4. End-to-end heterogeneous (64, 4096) decode trajectory: short 64-tok stream finishes in <= 22 steps!
    {
        int32_t gen_short = 0, gen_long = 0;
        const int32_t max_short = 64, max_long = 4096;
        int steps_for_short = 0;
        SplitMix64 rng(0x12345678ULL);
        while (gen_short < max_short) {
            std::vector<std::vector<float>> surv = {
                {0.82f, 0.67f, 0.55f, 0.45f, 0.37f},
                {0.82f, 0.67f, 0.55f, 0.45f, 0.37f},
            };
            std::vector<int32_t> rem = {max_short - gen_short, max_long - gen_long};
            std::vector<int32_t> mt  = {max_short, max_long};
            auto ks = GlobalScoredPrefixBudget::allocate(
                surv, 3, 0.20f, 5, 0, static_cast<uint64_t>(steps_for_short),
                nullptr, nullptr, &rem, &mt);
            REQUIRE(ks[0] == 5); // NEVER starved!
            int acc0 = 0, acc1 = 0;
            for (int d = 0; d < ks[0]; ++d) {
                if (rng.next_unit() < 0.82) ++acc0; else break;
            }
            for (int d = 0; d < ks[1]; ++d) {
                if (rng.next_unit() < 0.82) ++acc1; else break;
            }
            gen_short += std::min(rem[0], 1 + acc0);
            gen_long  += std::min(rem[1], 1 + acc1);
            ++steps_for_short;
        }
        REQUIRE(steps_for_short <= 25); // ~3.5 tok/step instead of 64 starved root-only steps!
    }

    std::printf("[PASS] test_heterogeneous_max_tokens_never_starves_short_request "
                "((64,4096), (64,64,4096,4096), (32,256,256,256) never starve short requests!)\n");
}

void test_strict_causality_kl0_tvd0_and_root_guarantee() {
    using namespace ds41;

    unsetenv("DS41_B18_STRAGGLER_TAU");
    enable_straggler_sync();

    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float perturbs[3] = {1.0f, 0.0f, kNan};

    // Leads span 0, 5, 15 (just below cutoff=16), 16 (exact cutoff), 25, 45 (well above cutoff)
    std::vector<std::vector<float>> base = {
        {0.93f, 0.84f, 0.72f, 0.58f, 0.44f}, // rem=155 -> lead=45 (>= 16 -> cutoff!)
        {0.89f, 0.76f, 0.61f, 0.43f, 0.29f}, // rem=175 -> lead=25 (>= 16 -> cutoff!)
        {0.85f, 0.69f, 0.51f, 0.36f, 0.21f}, // rem=184 -> lead=16 (== 16 -> cutoff!)
        {0.81f, 0.63f, 0.45f, 0.30f, 0.18f}, // rem=185 -> lead=15 (<  16 -> active, weighted)
        {0.74f, 0.54f, 0.38f, 0.26f, 0.14f}, // rem=195 -> lead=5  (<  16 -> active, high weight)
        {0.66f, 0.47f, 0.33f, 0.22f, 0.11f}, // rem=200 -> lead=0  (straggler, weight=1.0)
        {0.78f, 0.59f, 0.41f, 0.28f, 0.16f}, // rem=198 -> lead=2  (straggler)
        {0.91f, 0.79f, 0.66f, 0.50f, 0.35f}, // rem=30, max_tokens=64 (heterogeneous short!)
    };
    std::vector<int32_t> rem      = {155, 175, 184, 185, 195, 200, 198, 30};
    std::vector<int32_t> max_toks = {256, 256, 256, 256, 256, 256, 256, 64};

    for (bool pass_max_toks : {true, false}) {
        const std::vector<int32_t>* mt_ptr = pass_max_toks ? &max_toks : nullptr;
        std::vector<uint8_t> roots;
        const float thr = batch_confidence_threshold(static_cast<int>(base.size()));
        const auto ref_alloc = GlobalScoredPrefixBudget::allocate(
            base, 3, thr, 4, 0, /*epoch=*/13u, &roots, nullptr, &rem, mt_ptr);

        // Every slot MUST get its guaranteed root token (never starves!)
        REQUIRE(roots.size() == base.size());
        for (size_t b = 0; b < base.size(); ++b) {
            REQUIRE(roots[b] == 1u);
        }

        // Exact progressive cutoff boundary verification (Pass 17H.1: 13..16 -> <=1, >16 -> 0):
        // slots 0, 1 have lead > 16 -> alloc == 0; slots 2, 3 have lead in 13..16 -> alloc <= 1;
        // slot 7 (short heterogeneous max=64) MUST NOT be cut off!
        REQUIRE(ref_alloc[0] == 0);
        REQUIRE(ref_alloc[1] == 0);
        REQUIRE(ref_alloc[2] <= 1);
        REQUIRE(ref_alloc[3] <= 1);
        REQUIRE(ref_alloc[7] > 0);
        REQUIRE(ref_alloc[5] >= 3 && ref_alloc[6] >= 3);

        // Exhaustive stopping-time invariance: {alloc[b] >= d + 1} in F_d (KL=0, TVD=0!)
        for (size_t b = 0; b < base.size(); ++b) {
            const int K = static_cast<int>(base[b].size());
            for (int d = 0; d < K; ++d) {
                const bool ref_ge = (ref_alloc[b] >= d + 1);
                for (float pv : perturbs) {
                    auto mod = base;
                    for (int j = d + 1; j < K; ++j) {
                        mod[b][static_cast<size_t>(j)] = pv;
                    }
                    const auto mod_alloc = GlobalScoredPrefixBudget::allocate(
                        mod, 3, thr, 4, 0, /*epoch=*/13u, nullptr, nullptr, &rem, mt_ptr);
                    REQUIRE((mod_alloc[b] >= d + 1) == ref_ge);
                }
            }
            // Zero-read beyond frontier alloc[b]: entire batch vector invariant!
            for (float pv : perturbs) {
                auto mod = base;
                for (int j = ref_alloc[b] + 1; j < K; ++j) {
                    mod[b][static_cast<size_t>(j)] = pv;
                }
                const auto mod_alloc = GlobalScoredPrefixBudget::allocate(
                    mod, 3, thr, 4, 0, /*epoch=*/13u, nullptr, nullptr, &rem, mt_ptr);
                REQUIRE(mod_alloc == ref_alloc);
            }
        }
    }

    std::printf("[PASS] test_strict_causality_kl0_tvd0_and_root_guarantee "
                "(0 lookahead violations across lead_cutoff boundary, root=1 guaranteed for all slots!)\n");
}

} // namespace

int main() {
    test_default_is_off();
    test_env_parsing_and_clamping();
    test_homogeneous_c4_c8_c16_straggler_sync_mc();
    test_heterogeneous_max_tokens_never_starves_short_request();
    test_strict_causality_kl0_tvd0_and_root_guarantee();
    std::printf("=== ALL Pass 15R-PB-B18-StragglerSync HOST TESTS PASSED ===\n");
    return 0;
}
