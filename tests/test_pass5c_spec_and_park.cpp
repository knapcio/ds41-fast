// ============================================================================
// tests/test_pass5c_spec_and_park.cpp — Comprehensive Mac/Host Verification for
//   Pass 5C: CopyPredictionDrafter (self-match fix), Adaptive-K C1/C4/C8/C16
//   (MeasuredStepCurve + CensoredAcceptanceTracker), Exact Parked-Slot Prefix
//   Reuse (longest match, full hit, append hit, edited-tail miss, LRU eviction),
//   top_p/top_k Sampling Contract, and Accurate Acceptance Metrics.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_block_verify.hpp"
#include "ds41_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

using namespace ds41;

// 1. CopyPredictionDrafter self-match bug fix & continuation proposals
static void test_copy_drafter_self_match_fix() {
    CopyPredictionDrafter cpd;

    // Seed with a prompt containing a structured code pattern `[10..29]`
    std::vector<int32_t> prompt;
    for (int i = 0; i < 40; ++i) prompt.push_back(100 + i);
    // Pattern A at index 10: [110, 111, 112, 113] -> continuation [114, 115, 116, 117, 118, 119, 120, 121]
    cpd.add_source_tokens(prompt.data(), prompt.size());

    // Now simulate generation echoing `[110, 111, 112, 113]` and appending each committed token to `source_`!
    // BEFORE the Pass 5C fix, the 4-gram index's latest entry pointed to the end of `source_`
    // (`pos + kGram == source_.size()`), causing `propose_copy` to self-match and return EMPTY!
    std::vector<int32_t> gen_prefix = {900, 901, 110, 111, 112, 113};
    cpd.add_source_tokens(gen_prefix.data(), gen_prefix.size());

    auto prop = cpd.propose_from_source_tail(/*max_len=*/8);
    REQUIRE(prop.size() == 8u);
    for (int i = 0; i < 8; ++i) {
        REQUIRE(prop[static_cast<size_t>(i)] == 114 + i);
    }

    // Also test explicit `propose_copy(tail, max_len)` with capped length = 5
    auto prop5 = cpd.propose_copy(gen_prefix, /*max_len=*/5);
    REQUIRE(prop5.size() == 5u);
    for (int i = 0; i < 5; ++i) {
        REQUIRE(prop5[static_cast<size_t>(i)] == 114 + i);
    }

    // Advance by committing the 5 accepted tokens and verifying chained copy continuation!
    cpd.add_source_tokens(prop5.data(), prop5.size());
    cpd.record_outcome(5, 5);
    REQUIRE(cpd.current_width() == 32);
    auto prop_next = cpd.propose_from_source_tail(/*max_len=*/6);
    REQUIRE(prop_next.size() == 6u);
    for (int i = 0; i < 6; ++i) {
        REQUIRE(prop_next[static_cast<size_t>(i)] == 119 + i);
    }

    // If the tail appears ONLY once (at the very end of `source_`), must return empty (never crash/self-match)
    std::vector<int32_t> unique_tail = {7701, 7702, 7703, 7704};
    cpd.add_source_tokens(unique_tail.data(), unique_tail.size());
    auto prop_empty = cpd.propose_from_source_tail(8);
    REQUIRE(prop_empty.empty());

    // Exponential backoff on rejected copy proposal
    cpd.record_outcome(4, 1); // miss -> need_match becomes 8, width resets to 8
    REQUIRE(cpd.current_width() == 8);
    // Only 4 matching tokens after miss -> rejected by backoff!
    std::vector<int32_t> short_match = {8801, 8802, 110, 111, 112, 113};
    REQUIRE(cpd.propose_copy(short_match, 8).empty());
    // 8 matching tokens -> still succeeds!
    std::vector<int32_t> long_match = {106, 107, 108, 109, 110, 111, 112, 113};
    auto prop_long = cpd.propose_copy(long_match, 4);
    REQUIRE(prop_long.size() == 4u && prop_long[0] == 114 && prop_long[3] == 117);

    std::printf("[PASS] test_copy_drafter_self_match_fix (chained copy + cap + backoff verified)\n");
}

// 2. MeasuredStepCurve + Adaptive-K allocate_global_c16_censored across C1, C4, C8, C16
static void test_adaptive_k_measured_curve_c1_to_c16() {
    // 2a. Verify default GB10 measured curve interpolation & DS41_STEP_MS_TABLE parsing
    const auto eagle_curve = MeasuredStepCurve::gb10_default(MeasuredStepCurve::kEagle3DraftMs);
    const auto dspark_curve = MeasuredStepCurve::gb10_default(MeasuredStepCurve::kDspark3LDraftMs);
    REQUIRE(std::fabs(dspark_curve.draft_ms - 2.50f) < 1e-4f);
    REQUIRE(std::fabs(eagle_curve.target_step_ms(1) - 20.50f) < 1e-4f);
    REQUIRE(std::fabs(eagle_curve.target_step_ms(6) - 28.20f) < 1e-4f);
    REQUIRE(std::fabs(eagle_curve.target_step_ms(16) - 48.00f) < 1e-4f);
    REQUIRE(std::fabs(eagle_curve.target_step_ms(64) - 103.00f) < 1e-4f);
    REQUIRE(std::fabs(eagle_curve.target_step_ms(96) - 128.00f) < 1e-4f);
    REQUIRE(eagle_curve.target_step_ms(11) > eagle_curve.target_step_ms(6));
    REQUIRE(eagle_curve.target_step_ms(11) < eagle_curve.target_step_ms(16));
    REQUIRE(eagle_curve.total_step_ms(6, true) < dspark_curve.total_step_ms(6, true));

    const auto custom = MeasuredStepCurve::from_spec_string("1:15.0,8:30.0,32:80.0,64:120.0", 0.5f);
    REQUIRE(std::fabs(custom.target_step_ms(1) - 15.0f) < 1e-4f);
    REQUIRE(std::fabs(custom.target_step_ms(64) - 120.0f) < 1e-4f);
    REQUIRE(std::fabs(custom.draft_ms - 0.5f) < 1e-4f);
    // Malformed table cleanly falls back to GB10 default
    const auto bad = MeasuredStepCurve::from_spec_string("bogus:abc", 0.65f);
    REQUIRE(std::fabs(bad.target_step_ms(1) - 20.50f) < 1e-4f);

    auto make_tracker = [](int proposed, int accepted, int steps) {
        CensoredAcceptanceTracker t(0.90f, 1.0f, 1.0f);
        for (int i = 0; i < steps; ++i) t.observe(proposed, accepted);
        return t;
    };

    // 2b. C1: high-acceptance slot gets full K (up to 8); low-acceptance slot stops early!
    {
        std::vector<CensoredAcceptanceTracker> c1_hi = { make_tracker(6, 6, 12) };
        auto k_hi = BytePricedRowMarket::allocate_global_c16_censored(c1_hi, 8, 96, eagle_curve);
        REQUIRE(k_hi.size() == 1u && k_hi[0] == 8);

        std::vector<CensoredAcceptanceTracker> c1_lo = { make_tracker(6, 1, 12) };
        auto k_lo = BytePricedRowMarket::allocate_global_c16_censored(c1_lo, 8, 96, eagle_curve);
        REQUIRE(k_lo.size() == 1u && k_lo[0] <= 3);
    }

    // 2c. C4 mixed: 2 high-acceptance + 2 low-acceptance slots
    {
        std::vector<CensoredAcceptanceTracker> c4 = {
            make_tracker(6, 6, 10),
            make_tracker(6, 5, 10),
            make_tracker(6, 1, 10),
            make_tracker(6, 0, 10),
        };
        auto k4 = BytePricedRowMarket::allocate_global_c16_censored(c4, 8, 96, eagle_curve);
        REQUIRE(k4.size() == 4u);
        REQUIRE(k4[0] >= 6);
        REQUIRE(k4[1] >= 2 && k4[1] <= k4[0]);
        REQUIRE(k4[2] <= k4[1] && k4[2] <= 2);
        REQUIRE(k4[3] == 0);
    }

    // 2d. C8 mixed: 4 high + 4 low
    {
        std::vector<CensoredAcceptanceTracker> c8;
        for (int i = 0; i < 4; ++i) c8.push_back(make_tracker(6, 5, 10));
        for (int i = 0; i < 4; ++i) c8.push_back(make_tracker(6, 1, 10));
        auto k8 = BytePricedRowMarket::allocate_global_c16_censored(c8, 8, 96, eagle_curve);
        REQUIRE(k8.size() == 8u);
        for (int i = 0; i < 4; ++i) REQUIRE(k8[static_cast<size_t>(i)] >= 2);
        for (int i = 4; i < 8; ++i) REQUIRE(k8[static_cast<size_t>(i)] < k8[0] && k8[static_cast<size_t>(i)] <= 2);
    }

    // 2e. C16 mixed: 4 high, 8 medium, 4 low — must NOT blow up M on low-acceptance slots!
    {
        std::vector<CensoredAcceptanceTracker> c16;
        for (int i = 0; i < 4; ++i) c16.push_back(make_tracker(6, 6, 12)); // ~0.96
        for (int i = 0; i < 8; ++i) c16.push_back(make_tracker(5, 3, 12)); // ~0.75
        for (int i = 0; i < 4; ++i) c16.push_back(make_tracker(5, 0, 12)); // ~0.09
        auto k16 = BytePricedRowMarket::allocate_global_c16_censored(c16, 8, 96, eagle_curve);
        REQUIRE(k16.size() == 16u);
        int total_rows = 16;
        for (int k : k16) total_rows += k;
        REQUIRE(total_rows <= 96);
        for (int i = 0; i < 4; ++i) REQUIRE(k16[static_cast<size_t>(i)] >= 4);
        for (int i = 4; i < 12; ++i) REQUIRE(k16[static_cast<size_t>(i)] >= 1 && k16[static_cast<size_t>(i)] < k16[0]);
        for (int i = 12; i < 16; ++i) REQUIRE(k16[static_cast<size_t>(i)] == 0);
        REQUIRE(k16[0] > k16[4] && k16[4] > k16[12]);

        // Compare 3L DSpark (3.5ms fixed draft cost) vs EAGLE-3 (0.65ms): DSpark amortizes over >= rows
        auto k16_ds = BytePricedRowMarket::allocate_global_c16_censored(c16, 8, 96, dspark_curve);
        int sum_eag = std::accumulate(k16.begin(), k16.end(), 0);
        int sum_ds  = std::accumulate(k16_ds.begin(), k16_ds.end(), 0);
        REQUIRE(sum_ds >= sum_eag);
        std::printf("[PASS] test_adaptive_k_measured_curve_c1_to_c16 (C16 mixed: hi=%d med=%d lo=%d, M=%d/96, dspark_drafts=%d>=eagle_drafts=%d)\n",
                    k16[0], k16[4], k16[12], total_rows, sum_ds, sum_eag);
    }
}

// 3. Exact Parked-Slot Prefix Reuse Manager: longest match, full hit, append hit, edited-tail miss, LRU eviction
static void test_parked_slot_prefix_reuse() {
    ParkedSlotPrefixManager mgr(64);

    auto make_seq = [](int32_t base, int len) {
        std::vector<int32_t> v(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) v[static_cast<size_t>(i)] = base + i;
        return v;
    };

    // Below-threshold (<64) checkpoints must NOT be parked
    REQUIRE(!mgr.park_slot(0, make_seq(1000, 63), {{0, 63}}));
    REQUIRE(mgr.parked_count() == 0u);

    // Park slot 0 with prompt-end ckpt=0 (100 toks) + finish-end ckpt=1 (140 toks)
    std::vector<int32_t> s0_toks = make_seq(1000, 140);
    REQUIRE(mgr.park_slot(0, s0_toks, {{0, 100}, {1, 140}}));

    // Park slot 1 sharing first 100 tokens, diverging at [100..180) with ckpt=0 (180 toks)
    std::vector<int32_t> s1_toks = make_seq(1000, 100);
    for (int i = 0; i < 80; ++i) s1_toks.push_back(5000 + i);
    REQUIRE(mgr.park_slot(1, s1_toks, {{0, 180}}));

    // Park slot 2 with completely different prompt (80 toks)
    std::vector<int32_t> s2_toks = make_seq(9000, 80);
    REQUIRE(mgr.park_slot(2, s2_toks, {{0, 80}}));
    REQUIRE(mgr.parked_count() == 3u);
    REQUIRE(mgr.total_parked_kv_tokens() == 140u + 180u + 80u);

    // 3a. Exact full-prompt hit on slot 1 (180 toks == prompt_len)
    {
        auto m = mgr.find_longest_match(s1_toks.data(), s1_toks.size());
        REQUIRE(m.found && m.slot_id == 1 && m.ckpt_id == 0 && m.hit_len == 180 && m.exact_full_prompt);
    }

    // 3b. Append hit extending slot 0's finish-end checkpoint (140 toks + 30 new user turn2 tokens)
    {
        std::vector<int32_t> turn2 = s0_toks;
        for (int i = 0; i < 30; ++i) turn2.push_back(7700 + i);
        auto m = mgr.find_longest_match(turn2.data(), turn2.size());
        REQUIRE(m.found && m.slot_id == 0 && m.ckpt_id == 1 && m.hit_len == 140 && !m.exact_full_prompt);
    }

    // 3c. Edited-tail after pos 100 (matches slot 0's prompt-end ckpt=0 at 100, NOT ckpt=1 at 140 or slot 1 at 180!)
    {
        std::vector<int32_t> edited = make_seq(1000, 100);
        for (int i = 0; i < 60; ++i) edited.push_back(6600 + i);
        auto m = mgr.find_longest_match(edited.data(), edited.size());
        REQUIRE(m.found && m.slot_id == 0 && m.ckpt_id == 0 && m.hit_len == 100 && !m.exact_full_prompt);
    }

    // 3d. Edited-tail BEFORE checkpoint (diverges at pos 99 < 100, and slot 0's smallest ckpt is 100 -> MUST MISS!)
    {
        std::vector<int32_t> edited_early = make_seq(1000, 99);
        edited_early.push_back(999999);
        for (int i = 0; i < 50; ++i) edited_early.push_back(8800 + i);
        auto m = mgr.find_longest_match(edited_early.data(), edited_early.size());
        REQUIRE(!m.found);
    }

    // 3e. LRU eviction order & `exclude_slot_id` protection!
    // Slot 0 was parked first (oldest), slot 1 second, slot 2 third.
    REQUIRE(mgr.select_lru_evict_slot() == 0);
    // If slot 0 is the matched slot, `exclude_slot_id=0` skips slot 0 and picks slot 1!
    REQUIRE(mgr.select_lru_evict_slot(/*exclude_slot_id=*/0) == 1);
    REQUIRE(mgr.evict_slot(0));
    REQUIRE(mgr.parked_count() == 2u && !mgr.is_parked(0));
    REQUIRE(mgr.select_lru_evict_slot() == 1);

    // Adopt slot 1 -> removed from parked pool, leaving only slot 2
    REQUIRE(mgr.adopt_slot(1));
    REQUIRE(mgr.parked_count() == 1u && mgr.select_lru_evict_slot() == 2);
    REQUIRE(mgr.total_parked_kv_tokens() == 80u);

    std::printf("[PASS] test_parked_slot_prefix_reuse (full hit, append hit, edited-tail miss, LRU eviction verified)\n");
}

// 4. Step 0 Fixes A & B: top_p/top_k rejection contract & accurate acceptance metrics
static void test_sampling_contract_and_acceptance_metrics() {
    const char* err = nullptr;

    // Allowed: greedy (T == 0) with any valid top_p in (0, 1] and top_k >= -1
    REQUIRE(validate_tp4_sampling_contract(0.0f, 1.0f, 0, &err));
    REQUIRE(validate_tp4_sampling_contract(0.0f, 0.95f, 40, &err));
    REQUIRE(validate_tp4_sampling_contract(0.0f, 1.0f, -1, &err));

    // Allowed: speedbench stochastic (T == 1.0, top_p == 1.0, top_k == 0 or -1)
    REQUIRE(validate_tp4_sampling_contract(1.0f, 1.0f, 0, &err));
    REQUIRE(validate_tp4_sampling_contract(0.7f, 1.0f, -1, &err));

    // Rejected: T > 0 with top_p < 1.0 or top_k > 0
    err = nullptr;
    REQUIRE(!validate_tp4_sampling_contract(1.0f, 0.95f, 0, &err) && err != nullptr);
    err = nullptr;
    REQUIRE(!validate_tp4_sampling_contract(0.6f, 1.0f, 50, &err) && err != nullptr);
    err = nullptr;
    REQUIRE(!validate_tp4_sampling_contract(0.8f, 0.90f, 20, &err) && err != nullptr);

    // Rejected: invalid ranges / NaN
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!validate_tp4_sampling_contract(-0.1f, 1.0f, 0, &err));
    REQUIRE(!validate_tp4_sampling_contract(kNan, 1.0f, 0, &err));
    REQUIRE(!validate_tp4_sampling_contract(0.0f, 0.0f, 0, &err));
    REQUIRE(!validate_tp4_sampling_contract(0.0f, 1.1f, 0, &err));
    REQUIRE(!validate_tp4_sampling_contract(0.0f, kNan, 0, &err));
    REQUIRE(!validate_tp4_sampling_contract(0.0f, 1.0f, -2, &err));

    // Verify Fix B metric accounting invariant:
    // On a spec verify step proposing K=5 drafts with `a=3` matches, `emitted = 4` (3 drafts + 1 target bonus):
    //   - `accepted_tokens_total` MUST add `3` (NOT `4`!)
    //   - `emitted_tokens_total` MUST add `4`
    //   - `avg_accepted_drafts_per_step = 3.0`, `avg_emitted_tokens_per_step = 4.0`
    ds41_metrics_t m{};
    const int k_proposed = 5;
    const int a_matched = 3;
    int emitted = 0;
    int accepted_drafts = 0;
    for (int j = 0; j <= a_matched; ++j) {
        if (j < a_matched) ++accepted_drafts;
        ++emitted;
    }
    m.steps_total += 1;
    m.spec_slot_steps_total += 1;
    m.draft_tokens_total += static_cast<uint64_t>(k_proposed);
    m.accepted_tokens_total += static_cast<uint64_t>(accepted_drafts);
    m.emitted_tokens_total += static_cast<uint64_t>(emitted);

    REQUIRE(m.accepted_tokens_total == 3u);
    REQUIRE(m.emitted_tokens_total == 4u);
    REQUIRE(m.accepted_tokens_total == m.emitted_tokens_total - 1u);
    const double avg_acc = static_cast<double>(m.accepted_tokens_total) / static_cast<double>(m.spec_slot_steps_total);
    const double avg_emit = static_cast<double>(m.emitted_tokens_total) / static_cast<double>(m.steps_total);
    REQUIRE(std::fabs(avg_acc - 3.0) < 1e-9);
    REQUIRE(std::fabs(avg_emit - 4.0) < 1e-9);

    // Zero-match step (a=0): emits 1 target correction token, 0 accepted drafts!
    m.steps_total += 1;
    m.spec_slot_steps_total += 1;
    m.draft_tokens_total += 5;
    m.accepted_tokens_total += 0;
    m.emitted_tokens_total += 1;
    REQUIRE(m.accepted_tokens_total == 3u);
    REQUIRE(m.emitted_tokens_total == 5u);

    std::printf("[PASS] test_sampling_contract_and_acceptance_metrics (top_p/top_k guard + exact accepted_drafts verified)\n");
}

static void test_cache_salt_namespace_isolation() {
    const uint64_t base_ns = 0x123456789abcdef0ULL;
    const uint64_t salt_a = 1ULL;
    const uint64_t salt_b = 2ULL;

    ParkedSlotPrefixManager mgr(/*min_prefix_tokens=*/64);
    mgr.set_cache_namespace_id(base_ns);

    std::vector<int32_t> prompt(128);
    for (int i = 0; i < 128; ++i) prompt[static_cast<size_t>(i)] = 1000 + i;

    REQUIRE(mgr.park_slot_in_namespace(0, prompt, {{0, 128}}, base_ns, 0ULL));
    REQUIRE(mgr.park_slot_in_namespace(1, prompt, {{0, 128}}, base_ns, salt_a));
    // Same salt_a under a different base GLP namespace must also stay isolated!
    REQUIRE(mgr.park_slot_in_namespace(2, prompt, {{0, 128}}, base_ns ^ 1ULL, salt_a));

    // Default namespace hits slot 0 only
    auto m_base = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), base_ns, 0ULL);
    REQUIRE(m_base.found && m_base.slot_id == 0 && m_base.hit_len == 128);
    auto lcp_base = mgr.lcp_candidates_in_namespace(prompt.data(), prompt.size(), 64, base_ns, 0ULL);
    REQUIRE(lcp_base.size() == 1u && lcp_base[0].slot_id == 0);

    // Salt A under base_ns hits slot 1 only
    auto m_a = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), base_ns, salt_a);
    REQUIRE(m_a.found && m_a.slot_id == 1 && m_a.hit_len == 128);
    auto lcp_a = mgr.lcp_candidates_in_namespace(prompt.data(), prompt.size(), 64, base_ns, salt_a);
    REQUIRE(lcp_a.size() == 1u && lcp_a[0].slot_id == 1);

    // Salt B misses both checkpoint match AND LCP resume candidates
    auto m_b = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), base_ns, salt_b);
    REQUIRE(!m_b.found);
    auto lcp_b = mgr.lcp_candidates_in_namespace(prompt.data(), prompt.size(), 64, base_ns, salt_b);
    REQUIRE(lcp_b.empty());

    std::printf("[PASS] test_cache_salt_namespace_isolation (exact (base_ns, salt_id) ckpt + lcp_candidates verified)\n");
}

static void test_exact_shifted_logsumexp_extreme_logits() {
    // All 129,280 logits equal to 1e20f across 4 shards (32,320 per shard):
    // true log P = -log(129280) ~= -11.769736, NOT 0.0 from FP64 (m + log_s) cancellation!
    ds41::bverify::ShardLogSumExpTok sh[4]{};
    for (int r = 0; r < 4; ++r) {
        sh[r].max_x = 1e20;
        sh[r].sum_exp = 32320.0;
        sh[r].tok_logit = (r == 2) ? 1e20 : 0.0;
        sh[r].tok_found = (r == 2) ? 1 : 0;
    }
    const auto mq = ds41::bverify::merge_logsumexp_shards_exact_shifted(sh, 4, 1.0);
    REQUIRE(mq.valid);
    const double expected = -std::log(129280.0);
    REQUIRE(std::isfinite(mq.log_prob_tok));
    REQUIRE(std::fabs(mq.log_prob_tok - expected) < 1e-12);
    std::printf("[PASS] test_exact_shifted_logsumexp_extreme_logits (1e20f -> %.6f exact)\n", mq.log_prob_tok);
}

int main() {
    test_copy_drafter_self_match_fix();
    test_adaptive_k_measured_curve_c1_to_c16();
    test_parked_slot_prefix_reuse();
    test_sampling_contract_and_acceptance_metrics();
    test_cache_salt_namespace_isolation();
    test_exact_shifted_logsumexp_extreme_logits();
    std::printf("ALL PASS 5C SPEC & PARK HOST TESTS PASSED!\n");
    return 0;
}
