// tests/test_w4_wpr_dualconf_host.cpp — Wave-4 C1 Speculative Tree Pruning Host + ASan Tests:
//   1. DS41_WPR_NO_STALE_PROMO (default 1; =0 rollback): suppresses WPR Case 4/5 synthetic
//      stale-candidate insertions while preserving genuine DSpark agreement boosts (Cases 1/2/3).
//   2. DS41_C1_DUAL_CONF_CUTOFF (opt-in default 0, DS41_C1_DUAL_CONF_C=0.20,
//      DS41_C1_DUAL_CONF_P=0.75, DS41_C1_DUAL_CONF_MAX_TEMP=0.70): prevalidates all conf/p1
//      entries, respects optional request-local upper temperature gate, keeps depth 0, and
//      bounds primary, sibling, and continuation rows to the surviving depth.
//   3. DS41_W4_PRUNE_STATS (test-only default 0) env parsing and provenance accounting.
//   4. Full forced-trajectory end-to-end speculative verification & KV-commit harness with
//      positive coverage assertions (synthetic sibling hit vs suppression + recovery, genuine
//      WPR agreement hits at depths 0..3, full primary acceptance + DualConf truncation,
//      Y-tree partial/full acceptance, EOS & max_tokens clipping on sibling, ordinary & queued
//      verification, and temperature gate) proving bit-exact TVD=0 parity vs target-only ref.

#include "ds41_c1_routing_tree.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                         ##__VA_ARGS__);                                           \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

bool bit_eq(double a, double b) noexcept {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

// ---------------------------------------------------------------------------
// 1. DS41_WPR_NO_STALE_PROMO env parsing & provenance / suppression semantics
// ---------------------------------------------------------------------------
void test_wpr_no_stale_promo_env_and_cases() {
    using namespace ds41::p23b;

    unsetenv("DS41_WPR_NO_STALE_PROMO");
    CHECK(env_wpr_no_stale_promo(), "DS41_WPR_NO_STALE_PROMO must default ON");
    CHECK(parse_wpr_no_stale_promo(nullptr), "nullptr -> true (default ON)");
    CHECK(parse_wpr_no_stale_promo(""), "empty -> true (default ON)");
    CHECK(!parse_wpr_no_stale_promo("0"), "0 -> false");
    CHECK(!parse_wpr_no_stale_promo("false"), "false -> false");
    CHECK(!parse_wpr_no_stale_promo("off"), "off -> false");
    CHECK(!parse_wpr_no_stale_promo("2"), "non-canonical 2 -> false");
    CHECK(parse_wpr_no_stale_promo("1"), "1 -> true");
    CHECK(parse_wpr_no_stale_promo("true"), "true -> true");
    CHECK(parse_wpr_no_stale_promo("yes"), "yes -> true");
    CHECK(parse_wpr_no_stale_promo("on"), "on -> true");

    setenv("DS41_WPR_NO_STALE_PROMO", "0", 1);
    CHECK(!env_wpr_no_stale_promo(), "DS41_WPR_NO_STALE_PROMO=0 must disable");
    setenv("DS41_WPR_NO_STALE_PROMO", "1", 1);
    CHECK(env_wpr_no_stale_promo(), "DS41_WPR_NO_STALE_PROMO=1 must enable");
    unsetenv("DS41_WPR_NO_STALE_PROMO");

    // --- WPR-v2 F2 Case 1 (primary agreement): bit-identical boost with suppress=false/true ---
    {
        int32_t s2_a = 20, s3_a = 30, s2_b = 20, s3_b = 30;
        double p1_a = 0.60, p2_a = 0.25, p3_a = 0.10;
        double p1_b = 0.60, p2_b = 0.25, p3_b = 0.10;
        WprV2Outcome oa = WprV2Outcome::kNone, ob = WprV2Outcome::kNone;
        const bool ca = apply_wpr_v2_to_fork_depth_f2(10, 0.0f, 0, 10, s2_a, s3_a, p1_a, p2_a, p3_a, true, false, &oa);
        const bool cb = apply_wpr_v2_to_fork_depth_f2(10, 0.0f, 0, 10, s2_b, s3_b, p1_b, p2_b, p3_b, true, true, &ob);
        CHECK(ca && cb, "Case 1 must boost in both modes");
        CHECK(oa == WprV2Outcome::kAgreePrimary && ob == WprV2Outcome::kAgreePrimary, "Case 1 provenance");
        CHECK(bit_eq(p1_a, p1_b) && bit_eq(p2_a, p2_b) && bit_eq(p3_a, p3_b),
              "Case 1 posteriors must match bit-for-bit");
        CHECK(p1_b > 0.60 && (p1_b + p2_b + p3_b) <= 1.0 + 1e-12, "Case 1 simplex preserved");
    }

    // --- WPR-v2 F2 Case 2 (#2 runner-up agreement): bit-identical boost ---
    {
        int32_t s2_a = 20, s3_a = 30, s2_b = 20, s3_b = 30;
        double p1_a = 0.50, p2_a = 0.12, p3_a = 0.08;
        double p1_b = 0.50, p2_b = 0.12, p3_b = 0.08;
        WprV2Outcome oa = WprV2Outcome::kNone, ob = WprV2Outcome::kNone;
        const bool ca = apply_wpr_v2_to_fork_depth_f2(20, 0.0f, 0, 10, s2_a, s3_a, p1_a, p2_a, p3_a, true, false, &oa);
        const bool cb = apply_wpr_v2_to_fork_depth_f2(20, 0.0f, 0, 10, s2_b, s3_b, p1_b, p2_b, p3_b, true, true, &ob);
        CHECK(ca && cb, "Case 2 must boost in both modes");
        CHECK(oa == WprV2Outcome::kAgreeFork2 && ob == WprV2Outcome::kAgreeFork2, "Case 2 provenance");
        CHECK(s2_a == 20 && s2_b == 20 && bit_eq(p2_a, p2_b) && p2_b > 0.25,
              "Case 2 genuine agreement boost must be bit-identical");
    }

    // --- WPR-v2 F2 Case 3 (#3 runner-up agreement + swap to #2): bit-identical ---
    {
        int32_t s2_a = 20, s3_a = 30, s2_b = 20, s3_b = 30;
        double p1_a = 0.50, p2_a = 0.15, p3_a = 0.10;
        double p1_b = 0.50, p2_b = 0.15, p3_b = 0.10;
        WprV2Outcome oa = WprV2Outcome::kNone, ob = WprV2Outcome::kNone;
        const bool ca = apply_wpr_v2_to_fork_depth_f2(30, 0.0f, 0, 10, s2_a, s3_a, p1_a, p2_a, p3_a, true, false, &oa);
        const bool cb = apply_wpr_v2_to_fork_depth_f2(30, 0.0f, 0, 10, s2_b, s3_b, p1_b, p2_b, p3_b, true, true, &ob);
        CHECK(ca && cb, "Case 3 must boost in both modes");
        CHECK(oa == WprV2Outcome::kAgreeFork3 && ob == WprV2Outcome::kAgreeFork3, "Case 3 provenance");
        CHECK(s2_b == 30 && s3_b == 20 && bit_eq(p2_a, p2_b) && bit_eq(p3_a, p3_b),
              "Case 3 genuine #3 agreement + swap to #2 must be bit-identical");
    }

    // --- WPR-v2 F2 Case 4 (absent from top-3, weak #2): suppressed when suppress=true ---
    for (int32_t d = 0; d < kWprV2MaxEntries; ++d) {
        int32_t s2_a = 20, s3_a = 30, s2_b = 20, s3_b = 30;
        double p1_a = 0.50, p2_a = 0.05, p3_a = 0.03;
        double p1_b = 0.50, p2_b = 0.05, p3_b = 0.03;
        WprV2Outcome oa = WprV2Outcome::kNone, ob = WprV2Outcome::kNone;
        const bool ca = apply_wpr_v2_to_fork_depth_f2(999, 0.0f, d, 10, s2_a, s3_a, p1_a, p2_a, p3_a, true, false, &oa);
        const bool cb = apply_wpr_v2_to_fork_depth_f2(999, 0.0f, d, 10, s2_b, s3_b, p1_b, p2_b, p3_b, true, true, &ob);
        CHECK(ca && oa == WprV2Outcome::kPromoteFork2 && s2_a == 999,
              "Case 4 must promote when suppress=false at depth %d", d);
        CHECK(std::fabs(p2_a - 0.22 * kWprV2DepthDecay[d]) < 1e-12,
              "Case 4 synthetic p2 mismatch at depth %d", d);
        CHECK(!cb && ob == WprV2Outcome::kSuppressedPromo,
              "Case 4 must be suppressed when suppress=true at depth %d", d);
        CHECK(s2_b == 20 && s3_b == 30 && bit_eq(p1_b, 0.50) && bit_eq(p2_b, 0.05) && bit_eq(p3_b, 0.03),
              "Case 4 suppression must leave original DSpark candidates & probs bit-identical at depth %d", d);
    }

    // --- WPR-v2 F2 Case 5 (absent from top-3, strong #2, weak #3): suppressed ---
    {
        int32_t s2_a = 20, s3_a = 30, s2_b = 20, s3_b = 30;
        double p1_a = 0.50, p2_a = 0.25, p3_a = 0.04;
        double p1_b = 0.50, p2_b = 0.25, p3_b = 0.04;
        WprV2Outcome oa = WprV2Outcome::kNone, ob = WprV2Outcome::kNone;
        const bool ca = apply_wpr_v2_to_fork_depth_f2(888, 0.0f, 0, 10, s2_a, s3_a, p1_a, p2_a, p3_a, true, false, &oa);
        const bool cb = apply_wpr_v2_to_fork_depth_f2(888, 0.0f, 0, 10, s2_b, s3_b, p1_b, p2_b, p3_b, true, true, &ob);
        CHECK(ca && oa == WprV2Outcome::kPromoteFork3 && s3_a == 888 && std::fabs(p3_a - 0.16) < 1e-12,
              "Case 5 must promote into #3 when suppress=false");
        CHECK(!cb && ob == WprV2Outcome::kSuppressedPromo,
              "Case 5 must be suppressed when suppress=true");
        CHECK(s2_b == 20 && s3_b == 30 && bit_eq(p1_b, 0.50) && bit_eq(p2_b, 0.25) && bit_eq(p3_b, 0.04),
              "Case 5 suppression must leave original #3 bit-identical");
    }

    // --- WPR-v2 F1 (single-fork helper): preserves Cases 1 & 2, suppresses Case 3 ---
    {
        int32_t s2 = 20;
        double p1 = 0.50, p2 = 0.05;
        WprV2Outcome o = WprV2Outcome::kNone;
        CHECK(!apply_wpr_v2_to_fork_depth(999, 0.0f, 0, 10, s2, p1, p2, true, true, &o),
              "F1 synthetic promo must be suppressed");
        CHECK(o == WprV2Outcome::kSuppressedPromo && s2 == 20 && bit_eq(p2, 0.05),
              "F1 suppression must preserve runner-up");
        CHECK(apply_wpr_v2_to_fork_depth(20, 0.0f, 0, 10, s2, p1, p2, true, true, &o),
              "F1 genuine #2 agreement must still boost");
        CHECK(o == WprV2Outcome::kAgreeFork2 && p2 > 0.18, "F1 agreement boost value");
    }

    // --- WPR-v2 multi-depth provenance aggregation across mixed depths ---
    {
        ds41::gumbel_top8::WrongPathReuseState st{};
        const int32_t stale[4] = {10, 21, 999, 888};
        st.record_multi(stale, nullptr, 4, 100, 42ULL, 0.7f, 0.95f, 0);

        const int32_t prim[4] = {10, 11, 12, 13};
        int32_t sib1_off[4] = {20, 21, 22, 23};
        int32_t sib2_off[4] = {30, 31, 32, 33};
        double p1_off[4] = {0.60, 0.50, 0.50, 0.50};
        double p2_off[4] = {0.10, 0.12, 0.04, 0.25};
        double p3_off[4] = {0.05, 0.05, 0.02, 0.03};

        int32_t sib1_on[4] = {20, 21, 22, 23};
        int32_t sib2_on[4] = {30, 31, 32, 33};
        double p1_on[4] = {0.60, 0.50, 0.50, 0.50};
        double p2_on[4] = {0.10, 0.12, 0.04, 0.25};
        double p3_on[4] = {0.05, 0.05, 0.02, 0.03};

        WprV2StepProvenance prov_off{}, prov_on{};
        const int32_t u_off = apply_wpr_v2_multi_depth(
            st, 100, 4, 42ULL, 0.7f, 0.95f, 0,
            prim, sib1_off, sib2_off, p1_off, p2_off, p3_off, true, true, false, &prov_off);
        const int32_t u_on = apply_wpr_v2_multi_depth(
            st, 100, 4, 42ULL, 0.7f, 0.95f, 0,
            prim, sib1_on, sib2_on, p1_on, p2_on, p3_on, true, true, true, &prov_on);

        CHECK(u_off == 4 && prov_off.agree_primary == 1 && prov_off.agree_fork == 1 &&
              prov_off.promo_inserted == 2 && prov_off.promo_suppressed == 0,
              "Multi-depth OFF provenance mismatch");
        CHECK(u_on == 2 && prov_on.agree_primary == 1 && prov_on.agree_fork == 1 &&
              prov_on.promo_inserted == 0 && prov_on.promo_suppressed == 2,
              "Multi-depth ON provenance mismatch");
        CHECK(bit_eq(p1_off[0], p1_on[0]) && bit_eq(p2_off[1], p2_on[1]),
              "Agreement depths 0/1 must match bit-for-bit");
        CHECK(sib1_off[2] == 999 && sib2_off[3] == 888, "OFF must insert stale at d2/d3");
        CHECK(sib1_on[2] == 22 && sib2_on[3] == 33 && bit_eq(p2_on[2], 0.04) && bit_eq(p3_on[3], 0.03),
              "ON must leave original DSpark candidates untouched at d2/d3");
    }

    // --- WPR-v1 depth-0 fallback also honors suppress_stale_promo ---
    {
        int32_t s2 = 20, s3 = 30;
        double p1 = 0.50, p2 = 0.05, p3 = 0.02;
        CHECK(!ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0(
                  999, 10, s2, p1, p2, true, /*suppress=*/true),
              "WPR-v1 F1 must suppress stale promo");
        CHECK(s2 == 20 && bit_eq(p2, 0.05), "WPR-v1 F1 preserved runner-up");
        CHECK(!ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0_f2(
                  999, 10, s2, s3, p1, p2, p3, true, /*suppress=*/true),
              "WPR-v1 F2 must suppress stale promo");
        CHECK(s2 == 20 && s3 == 30 && bit_eq(p2, 0.05) && bit_eq(p3, 0.02), "WPR-v1 F2 preserved runners-up");
        CHECK(ds41::gumbel_top8::apply_wrong_path_reuse_to_fork_depth0_f2(
                  20, 10, s2, s3, p1, p2, p3, true, /*suppress=*/true),
              "WPR-v1 F2 must keep genuine #2 agreement boost");
        CHECK(p2 > 0.18, "WPR-v1 F2 agreement boost applied");
    }
}

// ---------------------------------------------------------------------------
// 2. DS41_C1_DUAL_CONF_CUTOFF env parsing, prevalidation, temp gate & planner
// ---------------------------------------------------------------------------
void test_dual_conf_cutoff_env_prevalidation_and_temp_gate() {
    using namespace ds41::routing;

    unsetenv("DS41_C1_DUAL_CONF_CUTOFF");
    unsetenv("DS41_C1_DUAL_CONF_C");
    unsetenv("DS41_C1_DUAL_CONF_P");
    unsetenv("DS41_C1_DUAL_CONF_MAX_TEMP");
    unsetenv("DS41_W4_PRUNE_STATS");
    unsetenv("DS41_C1_C2T_CALIB");
    {
        const auto cfg = DualConfCutoffConfig::from_env();
        CHECK(cfg.enabled, "DS41_C1_DUAL_CONF_CUTOFF defaults ON since v0.11.0");
        CHECK(bit_eq(cfg.c_thresh, 0.20), "default c_thresh=0.20");
        CHECK(bit_eq(cfg.p_thresh, 0.75), "default p_thresh=0.75");
        CHECK(bit_eq(cfg.max_temp, 0.70), "default max_temp=0.70");
        CHECK(!env_w4_prune_stats_enabled(), "DS41_W4_PRUNE_STATS must stay default OFF");
        CHECK(!C2TCalibratorConfig::from_env().enabled, "DS41_C1_C2T_CALIB must stay default OFF");
    }
    // Explicit rollback and parser edge cases (preserve aliases, conservative fallback on malformed)
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "0", 1);
    CHECK(!DualConfCutoffConfig::from_env().enabled, "DS41_C1_DUAL_CONF_CUTOFF=0 disables");
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "", 1);
    CHECK(DualConfCutoffConfig::from_env().enabled, "DS41_C1_DUAL_CONF_CUTOFF='' uses default ON");
    for (const char* on_v : {"1", "true", "yes", "on"}) {
        setenv("DS41_C1_DUAL_CONF_CUTOFF", on_v, 1);
        CHECK(DualConfCutoffConfig::from_env().enabled, "valid alias enables DualConfCutoff");
    }
    for (const char* off_v : {"0", "false", "no", "off", "2", "bad"}) {
        setenv("DS41_C1_DUAL_CONF_CUTOFF", off_v, 1);
        CHECK(!DualConfCutoffConfig::from_env().enabled, "0/malformed disables DualConfCutoff");
    }

    // Valid overrides including MAX_TEMP and W4_PRUNE_STATS
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "1", 1);
    setenv("DS41_C1_DUAL_CONF_C", "0.15", 1);
    setenv("DS41_C1_DUAL_CONF_P", "0.70", 1);
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "0.70", 1);
    setenv("DS41_W4_PRUNE_STATS", "1", 1);
    {
        const auto cfg = DualConfCutoffConfig::from_env();
        CHECK(cfg.enabled, "enabled=1");
        CHECK(bit_eq(cfg.c_thresh, 0.15), "c_thresh override");
        CHECK(bit_eq(cfg.p_thresh, 0.70), "p_thresh override");
        CHECK(bit_eq(cfg.max_temp, 0.70), "max_temp override");
        CHECK(env_w4_prune_stats_enabled(), "DS41_W4_PRUNE_STATS=1");

        // Temperature gate semantics: greedy (0.0) & high-temp (1.0) bypassed; 0.6 / 0.7 eligible!
        CHECK(!cfg.temp_eligible(0.0f), "greedy T=0 must be bypassed when max_temp > 0");
        CHECK(!cfg.temp_eligible(-0.1f), "negative temp bypassed");
        CHECK(!cfg.temp_eligible(std::numeric_limits<float>::quiet_NaN()), "NaN temp bypassed");
        CHECK(cfg.temp_eligible(0.60f), "T=0.60 eligible under max_temp=0.70");
        CHECK(cfg.temp_eligible(0.70f), "T=0.70 eligible under max_temp=0.70");
        CHECK(!cfg.temp_eligible(0.71f), "T=0.71 bypassed under max_temp=0.70");
        CHECK(!cfg.temp_eligible(1.00f), "T=1.00 bypassed under max_temp=0.70");

        // Binary32 representation boundary: 0.6f (~0.6000000238) must pass max_temp=0.60!
        DualConfCutoffConfig cfg06 = cfg;
        cfg06.max_temp = 0.60;
        CHECK(cfg06.temp_eligible(0.6f), "binary32 0.6f must match max_temp=0.60");
        CHECK(!cfg06.temp_eligible(0.61f), "0.61f must be rejected by max_temp=0.60");
        CHECK(cfg.max_temp_digest_u64() != cfg06.max_temp_digest_u64(),
              "distinct max_temp must yield distinct agreement digest");
        CHECK(cfg.digest_u64() == cfg06.digest_u64(),
              "base digest_u64 unchanged so max_temp=0 stays protocol-compatible");

        DualConfCutoffConfig cfg2 = cfg;
        cfg2.c_thresh = 0.20;
        CHECK(cfg.digest_u64() != cfg2.digest_u64(), "distinct c_thresh must yield distinct startup digest");
    }

    // Invalid/out-of-range overrides fall back cleanly
    setenv("DS41_C1_DUAL_CONF_C", "1.5", 1);
    setenv("DS41_C1_DUAL_CONF_P", "-0.1", 1);
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "-0.5", 1);
    {
        const auto cfg = DualConfCutoffConfig::from_env();
        CHECK(bit_eq(cfg.c_thresh, 0.20) && bit_eq(cfg.p_thresh, 0.75) && bit_eq(cfg.max_temp, 0.70),
              "out-of-range C/P/MAX_TEMP fall back to defaults");
        CHECK(!cfg.temp_eligible(1.0f) && cfg.temp_eligible(0.70f),
              "default max_temp=0.70 gates T=1.0 and admits T=0.70");
    }
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "0", 1);
    {
        const auto cfg = DualConfCutoffConfig::from_env();
        CHECK(bit_eq(cfg.max_temp, 0.0), "explicit MAX_TEMP=0 must set unrestricted mode");
        CHECK(cfg.temp_eligible(1.0f), "max_temp=0.0 is unrestricted");
    }
    // One rank with NVMe offload passes a default of 1.0: T=1 is in, greedy stays out, an explicit cap wins.
    for (const char* v : {"", "-0.5"}) {
        setenv("DS41_C1_DUAL_CONF_MAX_TEMP", v, 1);
        const auto cfg = DualConfCutoffConfig::from_env(1.0);
        CHECK(cfg.temp_eligible(1.0f) && cfg.temp_eligible(0.6f) && !cfg.temp_eligible(1.1f) && !cfg.temp_eligible(0.0f),
              "default cap 1.0 admits 0 < T <= 1");
    }
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "0.70", 1);
    CHECK(!DualConfCutoffConfig::from_env(1.0).temp_eligible(1.0f), "an explicit cap beats the default");
    setenv("DS41_C1_DUAL_CONF_C", "0.20junk", 1);
    setenv("DS41_C1_DUAL_CONF_P", "nan", 1);
    setenv("DS41_C1_DUAL_CONF_MAX_TEMP", "15.0", 1);
    {
        const auto cfg = DualConfCutoffConfig::from_env();
        CHECK(bit_eq(cfg.c_thresh, 0.20) && bit_eq(cfg.p_thresh, 0.75) && bit_eq(cfg.max_temp, 0.70),
              "malformed/over-limit env strings fall back to defaults");
    }
    unsetenv("DS41_C1_DUAL_CONF_CUTOFF");
    unsetenv("DS41_C1_DUAL_CONF_C");
    unsetenv("DS41_C1_DUAL_CONF_P");
    unsetenv("DS41_C1_DUAL_CONF_MAX_TEMP");
    unsetenv("DS41_W4_PRUNE_STATS");

    DualConfCutoffConfig off{};
    DualConfCutoffConfig on{};
    on.enabled = true;

    // Disabled returns k_neural unchanged and invalid_out=false
    {
        const float confs[5] = {0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
        const double p1[5]   = {0.20,  0.20,  0.20,  0.20,  0.20};
        bool inv = true;
        CHECK(dual_conf_prefix_limit(5, confs, p1, off, &inv) == 5 && !inv, "disabled must not cut");
    }

    // Defensive prevalidation of ALL j in [0, k_neural) for both conf and p1!
    {
        bool inv = false;
        // Negative p1[1] must NOT be clamped to 0.0 and cause a spurious cut!
        const float c_negp[2] = {0.40f, 0.40f};
        const double p_neg1[2] = {0.80, -1.0};
        CHECK(dual_conf_prefix_limit(2, c_negp, p_neg1, on, &inv) == 2 && inv,
              "negative p1[1] must fall back to k_neural with invalid_out=true");

        // Late sentinel p1[3] = -0.01 AFTER j=1 would otherwise trigger a cut!
        const float c_late[4]  = {0.30f, 0.30f, 0.30f, 0.30f};
        const double p_late[4] = {0.50,  0.50,  0.50, -0.01};
        inv = false;
        CHECK(dual_conf_prefix_limit(4, c_late, p_late, on, &inv) == 4 && inv,
              "late negative p1[3] must prevalidate whole vector and skip cutoff");

        // Late sentinel conf[3] = -1.0f AFTER j=1 would otherwise trigger a cut!
        const float c_sent3[4]  = {0.30f, 0.30f, 0.30f, -1.0f};
        const double p_valid[4] = {0.50,  0.50,  0.50,  0.50};
        inv = false;
        CHECK(dual_conf_prefix_limit(4, c_sent3, p_valid, on, &inv) == 4 && inv,
              "late negative conf[3] must prevalidate whole vector and skip cutoff");

        // NaN p1[2] and Inf conf[0]
        const double p_nan[4] = {0.50, 0.50, std::numeric_limits<double>::quiet_NaN(), 0.50};
        inv = false;
        CHECK(dual_conf_prefix_limit(4, c_late, p_nan, on, &inv) == 4 && inv, "NaN p1[2] -> fallback");
        const float c_inf[4] = {std::numeric_limits<float>::infinity(), 0.30f, 0.30f, 0.30f};
        inv = false;
        CHECK(dual_conf_prefix_limit(4, c_inf, p_valid, on, &inv) == 4 && inv, "Inf conf[0] -> fallback");

        // Null pointers -> invalid_out=true
        inv = false;
        CHECK(dual_conf_prefix_limit(4, nullptr, p_valid, on, &inv) == 4 && inv, "null conf -> fallback");
        inv = false;
        CHECK(dual_conf_prefix_limit(4, c_late, nullptr, on, &inv) == 4 && inv, "null p1 -> fallback");
    }

    // Core boundary logic: keep depth 0; require BOTH C_j < 0.20 AND p1[j] < 0.75
    {
        const float confs[5] = {0.01f, 0.50f, 0.50f, 0.50f, 0.50f};
        const double p1[5]   = {0.10,  0.50,  0.50,  0.50,  0.50};
        bool inv = true;
        CHECK(dual_conf_prefix_limit(0, confs, p1, on, &inv) == 0 && !inv, "k=0 -> 0");
        CHECK(dual_conf_prefix_limit(1, confs, p1, on, &inv) == 1 && !inv, "k=1 -> 1 (keep depth 0)");
        CHECK(dual_conf_prefix_limit(5, confs, p1, on, &inv) == 1 && !inv, "cut at j=1");

        const float confs2[5] = {0.30f, 0.50f, 0.50f, 0.50f, 0.50f};
        const double p1_2[5]  = {0.60,  0.80,  0.75,  0.74,  0.50};
        CHECK(dual_conf_prefix_limit(5, confs2, p1_2, on, &inv) == 3 && !inv,
              "p1 >= 0.75 blocks cut at j=1,2 and cuts at j=3");

        const float confs3[5] = {0.90f, 0.80f, 0.70f, 0.60f, 0.50f};
        const double p1_3[5]  = {0.50,  0.50,  0.50,  0.50,  0.50};
        CHECK(dual_conf_prefix_limit(5, confs3, p1_3, on, &inv) == 4 && !inv,
              "C_0..3 >= 0.20 survive; cuts at j=4");

        const float confs4[3] = {5.0f, 0.19f, 0.50f};
        const double p1_4[3]  = {0.90, 0.60,  0.60};
        CHECK(dual_conf_prefix_limit(3, confs4, p1_4, on, &inv) == 1 && !inv,
              "conf > 1.0 clamps to 1.0");
    }

    // Flag independence
    unsetenv("DS41_WPR_NO_STALE_PROMO");
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "0", 1);
    setenv("DS41_WPR_NO_STALE_PROMO", "1", 1);
    CHECK(ds41::p23b::env_wpr_no_stale_promo() && !DualConfCutoffConfig::from_env().enabled,
          "Flag 1 independent of Flag 2");
    setenv("DS41_WPR_NO_STALE_PROMO", "0", 1);
    setenv("DS41_C1_DUAL_CONF_CUTOFF", "1", 1);
    CHECK(!ds41::p23b::env_wpr_no_stale_promo() && DualConfCutoffConfig::from_env().enabled,
          "Flag 2 independent of Flag 1");
    unsetenv("DS41_WPR_NO_STALE_PROMO");
    unsetenv("DS41_C1_DUAL_CONF_CUTOFF");
}

// ---------------------------------------------------------------------------
// 3. P1-01 Strengthened End-to-End Speculative Verification + KV-Carry Harness
//    Drives real WPR-v2, DualConfCutoff, and ds41::routing::Planner with forced
//    trajectories & strict positive coverage counters vs target-only reference.
// ---------------------------------------------------------------------------
constexpr int kSimVocab = 32;
constexpr int kSimEos   = 31;

struct SimOracle {
    uint64_t seed = 0xD541BEEF0004ULL;
    float    temp = 0.7f;
    // Optional overrides keyed by absolute pos:
    //   force_tok[pos] >= 0 biases logits strongly toward that token (regardless of last_tok,
    //   modeling context-stable tokens where stale rejected-path tokens or EOS hit!).
    std::vector<int32_t> force_tok;
    bool allow_eos = false;

    int32_t target_sample(const std::vector<int32_t>& prefix, int abs_pos) const noexcept {
        // Compute a deterministic full-prefix hash so KV corruption / wrong parent path
        // immediately diverges from the target-only reference!
        uint64_t ctx_h = 0xCBF29CE484222325ULL;
        for (int32_t t : prefix) {
            ctx_h ^= static_cast<uint64_t>(t + 17);
            ctx_h *= 0x100000001B3ULL;
        }
        const int32_t forced = (abs_pos >= 0 && abs_pos < static_cast<int>(force_tok.size()))
            ? force_tok[static_cast<size_t>(abs_pos)] : -1;
        const int vmax = allow_eos ? kSimVocab : (kSimVocab - 1);
        int32_t best = 0;
        double best_score = -1e300;
        const double inv_t = (temp > 0.0f) ? (1.0 / static_cast<double>(temp)) : 1.0;
        for (int v = 0; v < vmax; ++v) {
            uint64_t h = ctx_h ^
                         (static_cast<uint64_t>(abs_pos + 1) * 0x9E3779B97F4A7C15ULL) ^
                         (static_cast<uint64_t>(v + 13) * 0x94D049BB133111EBULL);
            h ^= h >> 30;
            double logit = static_cast<double>(static_cast<int>(h % 600u) - 300) * 0.01;
            if (forced == v) {
                logit += 40.0; // guaranteed winner under exact Shared-Gumbel
            }
            const double g = (temp > 0.0f)
                ? ds41::Philox4x32::gumbel_f64(seed, static_cast<uint64_t>(abs_pos), static_cast<uint32_t>(v))
                : 0.0;
            const double s = logit * inv_t + g;
            if (s > best_score) {
                best_score = s;
                best = v;
            }
        }
        return best;
    }
};

struct DraftProposal {
    int k = 5;
    int32_t prim[5]{};
    int32_t sib1[5]{};
    int32_t sib2[5]{};
    float   conf[5]{};
    double  p1[5]{};
    double  p2[5]{};
    double  p3[5]{};
    // Optional Markov Y-tree continuations for each (depth, alt_tok)
    int32_t cont_toks[2] = {-1, -1};
    double  cont_p[2]    = {0.0, 0.0};
    int     cont_n       = 0;
};

struct SimResult {
    std::vector<int32_t> emitted;
    std::vector<int32_t> kv_committed;
    int  final_pos            = 0;
    bool hit_eos              = false;
    int  steps                = 0;
    int  queued_steps         = 0;
    int  full_primary_accepts = 0;
    int  synth_fork_hits      = 0;
    int  agree_fork_hits[4]{};
    int  ytree_partial_hits   = 0;
    int  ytree_full_hits      = 0;
    int  eos_on_sibling       = 0;
    int  maxtok_clip_sibling  = 0;
    int  wpr_agree_primary    = 0;
    int  wpr_agree_fork       = 0;
    int  wpr_promo_inserted   = 0;
    int  wpr_promo_suppressed = 0;
    int  exec_promo_forks     = 0;
    int  dual_conf_cuts       = 0;
    int  dual_conf_cut_hist[8]{};
};

SimResult run_target_only(const SimOracle& oracle, const std::vector<int32_t>& prompt, int max_tokens) {
    SimResult res{};
    res.kv_committed = prompt;
    int pos = static_cast<int>(prompt.size());
    for (int t = 0; t < max_tokens; ++t) {
        const int32_t y = oracle.target_sample(res.kv_committed, pos);
        res.emitted.push_back(y);
        res.kv_committed.push_back(y);
        ++pos;
        ++res.steps;
        if (oracle.allow_eos && y == kSimEos) {
            res.hit_eos = true;
            break;
        }
    }
    res.final_pos = pos;
    return res;
}

template <typename ProposerFn>
SimResult run_spec_sim(
    const SimOracle& oracle,
    const std::vector<int32_t>& prompt,
    int max_tokens,
    bool wpr_suppress,
    const ds41::routing::DualConfCutoffConfig& dcc_cfg,
    int f_max,
    bool queued_pipeline,
    ProposerFn&& propose
) {
    SimResult res{};
    res.kv_committed = prompt;
    int pos = static_cast<int>(prompt.size());
    ds41::gumbel_top8::WrongPathReuseState wpr{};
    bool has_queued = false;
    DraftProposal queued_prop{};

    while (static_cast<int>(res.emitted.size()) < max_tokens && !res.hit_eos) {
        const int rem_toks = max_tokens - static_cast<int>(res.emitted.size());
        const int max_k_gen = std::max(0, rem_toks - 1);

        DraftProposal dp = (queued_pipeline && has_queued)
            ? queued_prop
            : propose(res.kv_committed, pos, oracle);
        if (queued_pipeline && has_queued) {
            ++res.queued_steps;
            has_queued = false;
        }
        const int k_neural = std::min(dp.k, max_k_gen);

        if (k_neural <= 0) {
            const int32_t y = oracle.target_sample(res.kv_committed, pos);
            res.emitted.push_back(y);
            res.kv_committed.push_back(y);
            ++pos;
            ++res.steps;
            if (oracle.allow_eos && y == kSimEos) res.hit_eos = true;
            wpr.clear();
            continue;
        }

        // 1. Apply real WPR-v2 with provenance tracking
        ds41::p23b::WprV2StepProvenance prov{};
        const bool use_third = (f_max >= 1);
        (void)ds41::p23b::apply_wpr_v2_multi_depth(
            wpr, pos, k_neural, oracle.seed, oracle.temp, 1.0f, 0,
            dp.prim, dp.sib1, use_third ? dp.sib2 : nullptr,
            dp.p1, dp.p2, use_third ? dp.p3 : nullptr,
            /*is_gumbel_posterior=*/true, use_third, wpr_suppress, &prov);
        wpr.clear();
        res.wpr_agree_primary    += prov.agree_primary;
        res.wpr_agree_fork       += prov.agree_fork;
        res.wpr_promo_inserted   += prov.promo_inserted;
        res.wpr_promo_suppressed += prov.promo_suppressed;

        // Sanitize distinctness (mirrors 12_step_tp4.cuh:2402-2410)
        for (int j = 0; j < k_neural; ++j) {
            if (dp.sib1[j] < 0 || dp.sib1[j] == dp.prim[j]) dp.p2[j] = 0.0;
            if (dp.sib2[j] < 0 || dp.sib2[j] == dp.prim[j] || dp.sib2[j] == dp.sib1[j]) dp.p3[j] = 0.0;
        }

        // 2. Apply real DualConf prefix cutoff with temperature gate
        int k_avail = k_neural;
        if (dcc_cfg.temp_eligible(oracle.temp) && k_neural >= 2) {
            bool inv = false;
            const int k_cut = ds41::routing::dual_conf_prefix_limit(k_neural, dp.conf, dp.p1, dcc_cfg, &inv);
            CHECK(!inv, "unexpected invalid conf/p1 in simulation");
            if (k_cut < k_neural) {
                ++res.dual_conf_cuts;
                if (k_cut >= 1 && k_cut < 8) ++res.dual_conf_cut_hist[k_cut];
                k_avail = k_cut;
            }
        }

        // 3. Plan exact tree using real ds41::routing::Planner (primary + siblings + Y-cont)
        ds41::routing::Planner planner{};
        ds41::joint_survival::Model joint{};
        planner.prepare(k_avail, dp.p1, dp.p2, dp.p3, joint);
        planner.budget = {8, f_max, 1};
        uint8_t pure[5] = {1, 1, 1, 1, 1};
        ds41::ytree_p28a::YTreeForkContConfig ycfg{};
        ycfg.enabled = (dp.cont_n > 0 && k_avail >= 2);
        ycfg.max_fork_len = 3;
        ycfg.min_trigger_ev = 0.01f;

        ds41::c1_dink::Rollout rollout{};
        if (ycfg.enabled && f_max >= 1) {
            const auto trig = planner.preflight(k_neural, pure, dp.sib1, ycfg, dp.cont_n);
            if (trig.should_run && trig.num_cont >= 1) {
                rollout.depth = trig.fork_depth;
                rollout.count = std::min(trig.num_cont, dp.cont_n);
                rollout.conditional[0] = static_cast<float>(dp.cont_p[0]);
                rollout.conditional[1] = static_cast<float>(dp.cont_p[1]);
                rollout.setup_us = 0;
            }
        }
        const auto plan = planner.plan(rollout, nullptr, /*used_graph_y=*/true);
        CHECK(plan.K >= 1 && plan.K <= k_avail, "Planner K=%d must stay within [1..%d]", plan.K, k_avail);

        // 4. Construct explicit verification rows & run target model on EVERY row (exact KV paths)
        std::vector<int32_t> prim_samp(static_cast<size_t>(plan.K + 1), -1);
        {
            std::vector<int32_t> path = res.kv_committed;
            prim_samp[0] = oracle.target_sample(path, pos);
            for (int j = 0; j < plan.K; ++j) {
                path.push_back(dp.prim[j]);
                prim_samp[static_cast<size_t>(j + 1)] = oracle.target_sample(path, pos + j + 1);
            }
        }

        // Verify primary chain
        int acc_prim = 0;
        std::vector<int32_t> step_emit;
        bool step_eos = false;
        step_emit.push_back(prim_samp[0]);
        if (oracle.allow_eos && prim_samp[0] == kSimEos) {
            step_eos = true;
        }
        while (!step_eos && acc_prim < plan.K && static_cast<int>(step_emit.size()) < rem_toks) {
            if (step_emit.back() == dp.prim[acc_prim]) {
                const int32_t yn = prim_samp[static_cast<size_t>(acc_prim + 1)];
                ++acc_prim;
                step_emit.push_back(yn);
                if (oracle.allow_eos && yn == kSimEos) {
                    step_eos = true;
                    break;
                }
            } else {
                break;
            }
        }
        if (acc_prim == plan.K && plan.K == 5) {
            ++res.full_primary_accepts;
        }

        // Check planned sibling forks if primary rejected at depth `acc_prim < plan.K`
        bool took_sib = false;
        for (int fi = 0; fi < plan.F; ++fi) {
            const int fd = plan.fork_depth[fi];
            const int fr = plan.fork_rank[fi];
            CHECK(fd >= 0 && fd < plan.K, "fork_depth=%d out of [0..%d)", fd, plan.K);
            const int32_t alt = (fr == 2) ? dp.sib2[fd] : dp.sib1[fd];
            if (alt < 0 || alt == dp.prim[fd]) continue;
            const auto out_d = (fd < 4) ? static_cast<ds41::p23b::WprV2Outcome>(prov.outcome[fd])
                                        : ds41::p23b::WprV2Outcome::kNone;
            const bool is_promo_fork =
                (fr == 1 && out_d == ds41::p23b::WprV2Outcome::kPromoteFork2) ||
                (fr == 2 && out_d == ds41::p23b::WprV2Outcome::kPromoteFork3);
            if (is_promo_fork) ++res.exec_promo_forks;

            if (!step_eos && !took_sib && acc_prim < plan.K && fd == acc_prim &&
                step_emit.back() == alt && static_cast<int>(step_emit.size()) < rem_toks) {
                took_sib = true;
                if (is_promo_fork) ++res.synth_fork_hits;
                if (fd < 4 && (out_d == ds41::p23b::WprV2Outcome::kAgreeFork2 ||
                               out_d == ds41::p23b::WprV2Outcome::kAgreeFork3)) {
                    ++res.agree_fork_hits[fd];
                }
                // Build exact sibling KV path and sample sibling target row
                std::vector<int32_t> spath = res.kv_committed;
                for (int j = 0; j < fd; ++j) spath.push_back(dp.prim[j]);
                spath.push_back(alt);
                const int32_t y_sib = oracle.target_sample(spath, pos + fd + 1);
                step_emit.push_back(y_sib);
                if (oracle.allow_eos && y_sib == kSimEos) {
                    step_eos = true;
                    ++res.eos_on_sibling;
                } else if (static_cast<int>(step_emit.size()) >= rem_toks) {
                    ++res.maxtok_clip_sibling;
                } else if (fi == 0 && plan.fork_len[0] >= 2 && rollout.depth == fd && rollout.count >= 1) {
                    // Verify Y-tree continuation rows
                    const int c_planned = std::min(plan.fork_len[0] - 1, rollout.count);
                    int c_acc = 0;
                    spath.push_back(y_sib);
                    for (int c = 0; c < c_planned; ++c) {
                        if (step_emit.back() != dp.cont_toks[c]) break;
                        if (static_cast<int>(step_emit.size()) >= rem_toks) {
                            ++res.maxtok_clip_sibling;
                            break;
                        }
                        const int32_t y_c = oracle.target_sample(spath, pos + fd + 2 + c);
                        ++c_acc;
                        step_emit.push_back(y_c);
                        spath.push_back(y_c);
                        if (oracle.allow_eos && y_c == kSimEos) {
                            step_eos = true;
                            ++res.eos_on_sibling;
                            break;
                        }
                    }
                    if (c_acc == c_planned && c_planned >= 2) {
                        ++res.ytree_full_hits;
                    } else if (c_acc >= 1 && c_acc < c_planned) {
                        ++res.ytree_partial_hits;
                    }
                }
            }
        }

        // Commit accepted tokens to KV lineage & emitted stream (rollback everything else)
        for (int32_t t : step_emit) {
            res.emitted.push_back(t);
            res.kv_committed.push_back(t);
        }
        const int emitted_n = static_cast<int>(step_emit.size());
        const int base_pos = pos;
        pos += emitted_n;
        ++res.steps;
        if (step_eos) res.hit_eos = true;

        // Record WPR-v2 from rejected primary rows (exact mirror of 12_step_tp4.cuh:4057-4080)
        if (!took_sib && !res.hit_eos && static_cast<int>(res.emitted.size()) < max_tokens &&
            plan.K > 0 && acc_prim < plan.K) {
            int32_t stale_toks[ds41::gumbel_top8::kWprV2MaxEntries];
            const int stale_n = std::min<int>(ds41::gumbel_top8::kWprV2MaxEntries, plan.K - acc_prim);
            for (int d = 0; d < stale_n; ++d) {
                stale_toks[d] = prim_samp[static_cast<size_t>(acc_prim + 1 + d)];
            }
            wpr.record_multi(stale_toks, nullptr, stale_n, base_pos + acc_prim + 1,
                             oracle.seed, oracle.temp, 1.0f, 0);
        }

        // In queued pipeline mode, pre-draft the next step using full k_neural=5 on the
        // newly committed KV (mirrors C1 GPU pipeline keeping max_k_neural independent of DualConf).
        if (queued_pipeline && !res.hit_eos && static_cast<int>(res.emitted.size()) < max_tokens) {
            queued_prop = propose(res.kv_committed, pos, oracle);
            has_queued = true;
        }
    }

    res.final_pos = pos;
    return res;
}

void assert_parity(const SimResult& got, const SimResult& ref, const char* label) {
    CHECK(got.emitted == ref.emitted, "%s: emitted token mismatch (got len=%zu ref len=%zu)",
          label, got.emitted.size(), ref.emitted.size());
    CHECK(got.kv_committed == ref.kv_committed, "%s: logical KV lineage mismatch", label);
    CHECK(got.final_pos == ref.final_pos, "%s: final_pos mismatch (%d vs %d)",
          label, got.final_pos, ref.final_pos);
    CHECK(got.hit_eos == ref.hit_eos, "%s: hit_eos mismatch (%d vs %d)",
          label, got.hit_eos ? 1 : 0, ref.hit_eos ? 1 : 0);
}

void test_forced_trajectories_tvd0() {
    const std::vector<int32_t> prompt = {1, 4, 9, 16};
    ds41::routing::DualConfCutoffConfig dcc_off{};
    ds41::routing::DualConfCutoffConfig dcc_on{};
    dcc_on.enabled = true;
    dcc_on.max_temp = 0.0; // unrestricted; Scenario C tests both unrestricted and default 0.70 gate

    // -----------------------------------------------------------------------
    // Scenario A: Synthetic Case 4/5 sibling hit (suppress=0) vs suppression
    //             + next-step recovery (suppress=1)
    // -----------------------------------------------------------------------
    {
        SimOracle oracle{};
        oracle.seed = 0xAA01ULL;
        oracle.temp = 0.7f;
        oracle.force_tok.assign(40, -1);
        // At even offsets, force stable target tokens so rejected-path stale token at pos+1
        // genuinely matches the true target at step t+1 depth 0!
        for (int p = 4; p < 36; ++p) oracle.force_tok[static_cast<size_t>(p)] = (p * 5 + 3) % 30;

        auto ref = run_target_only(oracle, prompt, 24);
        auto proposer = [](const std::vector<int32_t>& /*kv*/, int pos, const SimOracle& orc) {
            DraftProposal dp{};
            dp.k = 5;
            for (int j = 0; j < 5; ++j) {
                const int32_t y_true = orc.force_tok[static_cast<size_t>(pos + j)];
                // Deliberately pick wrong primary and weak wrong #2/#3 so WPR Case 4 inserts y_true!
                dp.prim[j] = (y_true + 1) % 30;
                dp.sib1[j] = (y_true + 2) % 30;
                dp.sib2[j] = (y_true + 3) % 30;
                dp.conf[j] = 0.85f;
                dp.p1[j]   = 0.50;
                dp.p2[j]   = 0.04;
                dp.p3[j]   = 0.02;
            }
            return dp;
        };

        auto r_off = run_spec_sim(oracle, prompt, 24, /*wpr_suppress=*/false, dcc_off, 1, false, proposer);
        auto r_on  = run_spec_sim(oracle, prompt, 24, /*wpr_suppress=*/true,  dcc_off, 1, false, proposer);
        assert_parity(r_off, ref, "Scenario A (WPR suppress=0)");
        assert_parity(r_on,  ref, "Scenario A (WPR suppress=1)");
        CHECK(r_off.wpr_promo_inserted > 0 && r_off.exec_promo_forks > 0 && r_off.synth_fork_hits > 0,
              "Scenario A OFF must exercise synthetic promo hits (ins=%d exec=%d hits=%d)",
              r_off.wpr_promo_inserted, r_off.exec_promo_forks, r_off.synth_fork_hits);
        CHECK(r_on.wpr_promo_inserted == 0 && r_on.wpr_promo_suppressed > 0 &&
              r_on.exec_promo_forks == 0 && r_on.synth_fork_hits == 0,
              "Scenario A ON must suppress all synthetic promos (ins=%d sup=%d exec=%d hits=%d)",
              r_on.wpr_promo_inserted, r_on.wpr_promo_suppressed, r_on.exec_promo_forks, r_on.synth_fork_hits);
        CHECK(r_on.steps > r_off.steps,
              "Scenario A ON must take next-step recovery path instead of synthetic fork hit");
    }

    // -----------------------------------------------------------------------
    // Scenario B: Genuine WPR agreement hits at depths 0, 1, 2, 3 (Cases 1/2/3)
    // -----------------------------------------------------------------------
    for (int target_d = 0; target_d < 4; ++target_d) {
        SimOracle oracle{};
        oracle.seed = 0xBB00ULL + static_cast<uint64_t>(target_d);
        oracle.temp = 0.7f;
        oracle.force_tok.assign(48, -1);
        for (int p = 4; p < 44; ++p) oracle.force_tok[static_cast<size_t>(p)] = (p * 7 + 1) % 30;

        auto ref = run_target_only(oracle, prompt, 24);
        int call_idx = 0;
        auto proposer = [target_d, &call_idx](const std::vector<int32_t>& /*kv*/, int pos, const SimOracle& orc) {
            DraftProposal dp{};
            dp.k = 5;
            const bool seed_reject_step = (call_idx % 2 == 0);
            ++call_idx;
            for (int j = 0; j < 5; ++j) {
                const int32_t y_true = orc.force_tok[static_cast<size_t>(pos + j)];
                dp.conf[j] = 0.90f;
                if (seed_reject_step) {
                    // Reject at d=0 so rows 1..4 populate wpr_state for next step's depths 0..3!
                    dp.prim[j] = (y_true + 1) % 30;
                    dp.sib1[j] = (y_true + 2) % 30;
                    dp.sib2[j] = (y_true + 3) % 30;
                    dp.p1[j]   = 0.85;
                    dp.p2[j]   = 0.02;
                    dp.p3[j]   = 0.01;
                } else {
                    // Accept primary for j < target_d (Case 1 agreement!), then at j == target_d
                    // place y_true in #2 (even target_d) or #3 (odd target_d -> Case 3 swap!)
                    if (j < target_d) {
                        dp.prim[j] = y_true;
                        dp.sib1[j] = (y_true + 2) % 30;
                        dp.sib2[j] = (y_true + 3) % 30;
                        dp.p1[j]   = 0.85;
                        dp.p2[j]   = 0.02;
                        dp.p3[j]   = 0.01;
                    } else if (j == target_d) {
                        dp.prim[j] = (y_true + 1) % 30;
                        if (target_d % 2 == 0) {
                            dp.sib1[j] = y_true; // Case 2 genuine #2 agreement
                            dp.sib2[j] = (y_true + 3) % 30;
                            dp.p1[j]   = 0.65;
                            dp.p2[j]   = 0.22;
                            dp.p3[j]   = 0.04;
                        } else {
                            dp.sib1[j] = (y_true + 2) % 30;
                            dp.sib2[j] = y_true; // Case 3 genuine #3 agreement -> swaps into #2!
                            dp.p1[j]   = 0.65;
                            dp.p2[j]   = 0.16;
                            dp.p3[j]   = 0.15;
                        }
                    } else {
                        dp.prim[j] = (y_true + 1) % 30;
                        dp.sib1[j] = (y_true + 2) % 30;
                        dp.sib2[j] = (y_true + 3) % 30;
                        dp.p1[j]   = 0.50;
                        dp.p2[j]   = 0.03;
                        dp.p3[j]   = 0.02;
                    }
                }
            }
            return dp;
        };

        call_idx = 0;
        auto r_off = run_spec_sim(oracle, prompt, 24, false, dcc_off, 2, false, proposer);
        call_idx = 0;
        auto r_on  = run_spec_sim(oracle, prompt, 24, true,  dcc_off, 2, false, proposer);
        assert_parity(r_off, ref, "Scenario B (WPR agree OFF)");
        assert_parity(r_on,  ref, "Scenario B (WPR agree ON)");
        CHECK(r_on.wpr_agree_fork > 0 && r_on.agree_fork_hits[target_d] > 0,
              "Scenario B must hit genuine agreement fork at depth %d (agree=%d hits=%d)",
              target_d, r_on.wpr_agree_fork, r_on.agree_fork_hits[target_d]);
        if (target_d > 0) {
            CHECK(r_on.wpr_agree_primary > 0, "Scenario B depth %d must exercise Case 1 primary agree", target_d);
        }
    }

    // -----------------------------------------------------------------------
    // Scenario C: Full primary acceptance (K=5) + DualConf truncation across
    //             depths 1..4 + Temperature Gate (T=0.6, T=0.7 vs T=1.0)
    // -----------------------------------------------------------------------
    {
        for (float T : {0.6f, 0.7f, 1.0f}) {
            SimOracle oracle{};
            oracle.seed = 0xCC01ULL;
            oracle.temp = T;
            auto ref = run_target_only(oracle, prompt, 36);

            // Oracle-aligned proposer that matches target on all 5 depths, with step-varying
            // confidences that force DualConf cuts at depths 1, 2, 3, and 4!
            auto proposer = [](const std::vector<int32_t>& kv, int pos, const SimOracle& orc) {
                DraftProposal dp{};
                dp.k = 5;
                std::vector<int32_t> path = kv;
                const int target_cut = 1 + (pos % 4); // rotates cuts across depths 1, 2, 3, 4
                for (int j = 0; j < 5; ++j) {
                    const int32_t y = orc.target_sample(path, pos + j);
                    dp.prim[j] = y;
                    dp.sib1[j] = (y + 1) % 30;
                    dp.sib2[j] = (y + 2) % 30;
                    dp.conf[j] = (j < target_cut) ? 0.90f : 0.10f; // crosses C < 0.20 right at j == target_cut
                    dp.p1[j]   = 0.70; // < 0.75 so DualConf triggers cleanly
                    dp.p2[j]   = 0.05;
                    dp.p3[j]   = 0.02;
                    path.push_back(y);
                }
                return dp;
            };

            ds41::routing::DualConfCutoffConfig dcc_gated = dcc_on;
            dcc_gated.max_temp = 0.70;

            auto r_off   = run_spec_sim(oracle, prompt, 36, false, dcc_off,   1, false, proposer);
            auto r_on    = run_spec_sim(oracle, prompt, 36, false, dcc_on,    1, false, proposer);
            auto r_gated = run_spec_sim(oracle, prompt, 36, false, dcc_gated, 1, false, proposer);

            assert_parity(r_off,   ref, "Scenario C (DualConf OFF)");
            assert_parity(r_on,    ref, "Scenario C (DualConf ON unrestricted)");
            assert_parity(r_gated, ref, "Scenario C (DualConf ON max_temp=0.70)");

            CHECK(r_off.full_primary_accepts > 0 && r_off.dual_conf_cuts == 0,
                  "Scenario C OFF must achieve full K=5 primary acceptance");
            CHECK(r_on.dual_conf_cuts > 0, "Scenario C unrestricted ON must cut at T=%.1f", T);
            if (T <= 0.70f) {
                CHECK(r_gated.dual_conf_cuts > 0,
                      "Scenario C max_temp=0.70 must cut at T=%.1f", T);
            } else {
                CHECK(r_gated.dual_conf_cuts == 0 && r_gated.full_primary_accepts == r_off.full_primary_accepts,
                      "Scenario C max_temp=0.70 must bypass T=%.1f completely!", T);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Scenario D: Y-tree partial (1/2) & full (2/2) acceptance under DualConf
    // -----------------------------------------------------------------------
    {
        SimOracle oracle{};
        oracle.seed = 0xDD01ULL;
        oracle.temp = 0.7f;
        auto ref = run_target_only(oracle, prompt, 32);

        int y_step = 0;
        auto proposer = [&y_step](const std::vector<int32_t>& kv, int pos, const SimOracle& orc) {
            DraftProposal dp{};
            dp.k = 5;
            const int32_t y0 = orc.target_sample(kv, pos);
            // Primary misses at d=0; sib1[0] hits y0!
            dp.prim[0] = (y0 + 1) % 30;
            dp.sib1[0] = y0;
            dp.sib2[0] = (y0 + 2) % 30;
            dp.conf[0] = 0.90f;
            dp.p1[0]   = 0.55;
            dp.p2[0]   = 0.40;
            dp.p3[0]   = 0.02;
            for (int j = 1; j < 5; ++j) {
                dp.prim[j] = (y0 + j + 3) % 30;
                dp.sib1[j] = (y0 + j + 4) % 30;
                dp.sib2[j] = (y0 + j + 5) % 30;
                // Keep depths 0..2 alive (C_2 = 0.9*0.9*0.9 = 0.729 >= 0.20), cut at j=3!
                dp.conf[j] = (j < 3) ? 0.90f : 0.10f;
                dp.p1[j]   = 0.70;
                dp.p2[j]   = 0.02;
                dp.p3[j]   = 0.01;
            }
            // Exact Markov continuations behind sib1[0] = y0
            std::vector<int32_t> spath = kv;
            spath.push_back(y0);
            const int32_t y1 = orc.target_sample(spath, pos + 1);
            spath.push_back(y1);
            const int32_t y2 = orc.target_sample(spath, pos + 2);
            dp.cont_n = 2;
            dp.cont_toks[0] = y1;
            // Alternate between full Y-tree acceptance (y2) and partial Y-tree acceptance (wrong y2)
            dp.cont_toks[1] = (y_step % 2 == 0) ? y2 : ((y2 + 1) % 30);
            dp.cont_p[0] = 0.95;
            dp.cont_p[1] = 0.95;
            ++y_step;
            return dp;
        };

        y_step = 0;
        auto r_off = run_spec_sim(oracle, prompt, 32, false, dcc_off, 1, false, proposer);
        y_step = 0;
        auto r_on  = run_spec_sim(oracle, prompt, 32, false, dcc_on,  1, false, proposer);
        assert_parity(r_off, ref, "Scenario D (Y-tree DualConf OFF)");
        assert_parity(r_on,  ref, "Scenario D (Y-tree DualConf ON)");
        CHECK(r_on.ytree_partial_hits > 0 && r_on.ytree_full_hits > 0 && r_on.dual_conf_cuts > 0,
              "Scenario D must exercise partial (%d) and full (%d) Y-tree hits with DualConf cuts (%d)",
              r_on.ytree_partial_hits, r_on.ytree_full_hits, r_on.dual_conf_cuts);
    }

    // -----------------------------------------------------------------------
    // Scenario E: EOS & max_tokens clipping on sibling hit + queued pipeline
    // -----------------------------------------------------------------------
    {
        // E1: EOS emitted on sibling fork hit (ordinary & queued pipeline)
        SimOracle oracle_eos{};
        oracle_eos.seed = 0xEE01ULL;
        oracle_eos.temp = 0.7f;
        oracle_eos.allow_eos = true;
        oracle_eos.force_tok.assign(32, -1);
        oracle_eos.force_tok[7] = kSimEos; // step 1 emits pos 4,5; step 2 root=6, sibling=7 (EOS!)
        auto ref_eos = run_target_only(oracle_eos, prompt, 20);
        CHECK(ref_eos.hit_eos && ref_eos.emitted.size() == 4u, "Scenario E1 ref must hit EOS at pos 7");

        auto sib_proposer = [](const std::vector<int32_t>& kv, int pos, const SimOracle& orc) {
            DraftProposal dp{};
            dp.k = 5;
            const int32_t y0 = orc.target_sample(kv, pos);
            dp.prim[0] = (y0 + 1) % 30;
            dp.sib1[0] = y0; // always hit sibling at depth 0
            dp.sib2[0] = (y0 + 2) % 30;
            dp.conf[0] = 0.40f;
            dp.p1[0]   = 0.55;
            dp.p2[0]   = 0.40;
            dp.p3[0]   = 0.02;
            for (int j = 1; j < 5; ++j) {
                dp.prim[j] = (y0 + j + 3) % 30;
                dp.sib1[j] = (y0 + j + 4) % 30;
                dp.sib2[j] = (y0 + j + 5) % 30;
                dp.conf[j] = 0.30f; // DualConf cuts to k=1 when enabled
                dp.p1[j]   = 0.60;
                dp.p2[j]   = 0.05;
                dp.p3[j]   = 0.02;
            }
            return dp;
        };

        for (bool wpr_s : {false, true}) {
            for (bool dcc_e : {false, true}) {
                for (bool queued : {false, true}) {
                    ds41::routing::DualConfCutoffConfig cfg = dcc_e ? dcc_on : dcc_off;
                    auto r = run_spec_sim(oracle_eos, prompt, 20, wpr_s, cfg, 1, queued, sib_proposer);
                    assert_parity(r, ref_eos, "Scenario E1 (EOS on sibling)");
                    CHECK(r.eos_on_sibling > 0, "Scenario E1 must hit EOS on sibling row");
                    if (queued) CHECK(r.queued_steps > 0, "Scenario E1 queued mode must run queued steps");
                }
            }
        }

        // E2: max_tokens clipping directly on a sibling fork hit (ordinary & queued pipeline)
        SimOracle oracle_clip{};
        oracle_clip.seed = 0xEE02ULL;
        oracle_clip.temp = 0.7f;
        oracle_clip.allow_eos = false;
        auto ref_clip = run_target_only(oracle_clip, prompt, 6); // even count -> sibling hits exact max_tokens!
        for (bool wpr_s : {false, true}) {
            for (bool dcc_e : {false, true}) {
                for (bool queued : {false, true}) {
                    ds41::routing::DualConfCutoffConfig cfg = dcc_e ? dcc_on : dcc_off;
                    auto r = run_spec_sim(oracle_clip, prompt, 6, wpr_s, cfg, 1, queued, sib_proposer);
                    assert_parity(r, ref_clip, "Scenario E2 (max_tokens clip on sibling)");
                    CHECK(r.maxtok_clip_sibling > 0, "Scenario E2 must clip max_tokens on sibling row");
                    if (queued) CHECK(r.queued_steps > 0, "Scenario E2 queued mode must run queued steps");
                }
            }
        }
    }
}

} // namespace

int main() {
    test_wpr_no_stale_promo_env_and_cases();
    test_dual_conf_cutoff_env_prevalidation_and_temp_gate();
    test_forced_trajectories_tvd0();
    std::printf("PASS: test_w4_wpr_dualconf_host (WPR_NO_STALE_PROMO + C1_DUAL_CONF_CUTOFF + MAX_TEMP + forced-trajectory TVD=0)\n");
    return 0;
}
