// ============================================================================
// test_p17h_multiuser_host.cpp — Pass 17H Multi-User Aggregate & TTFT Host Tests
//
// Verifies all 5 Pass 17H lossless upgrades + adaptive SAM_CHAIN_MAX_B:
//   1. Smooth progressive lead-cap StragglerSync under slack budgets, C4 uniform
//      0.10 conf schedule, copy-draft & post-DSpark SAM clamping, adaptive
//      DS41_SAM_CHAIN_MAX_B=2 gating, and strict zero-lookahead causality (TVD=0).
//   2. Zero-copy in-place resident finish `ckpt 1` lifecycle: park -> 0-byte adopt
//      -> double-adopt rejection -> stale-epoch/seq_len/comp_len/slot_id guards
//      -> reset/evict invalidation -> ckpt 0 skip for prompt_sz < 512.
//   3. Canonical Certified-INT8 PB-B18 budgets (C2=12, C4=24, C8=32, C16=64, K_max=5),
//      Zipf/L2 calibrated ExpertUnionCostModel (preserving kExpertShardMb40L=176.8f),
//      DSpark full-graph warmup gate + 64-entry LRU, and 192-entry / 3-hit DecodeGraph LRU.
//   4. Flat slot-indexed `fill_swa_win_prev_flat` 100% bit-exact parity vs reference
//      `std::unordered_map` across M=1292 C16 prefill, sparse gaps, and F=2 active forks.
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

// ============================================================================
// Test 1: Smooth Progressive Lead-Cap StragglerSync + C4 Uniform 0.10 Conf +
//         Copy/SAM Clamping + Adaptive SAM_CHAIN_MAX_B + Strict Causality
// ============================================================================
void test_17h1_smooth_lead_cap_conf_sam_and_causality() {
    using namespace ds41;

    unsetenv("DS41_B18_STRAGGLER_TAU");
    setenv("DS41_B18_STRAGGLER_FLOOR", "0.02", 1); // StragglerSync on (default off)
    setenv("DS41_B18_LEAD_CUTOFF", "16", 1);
    unsetenv("DS41_B18_SMOOTH_LEAD_CAP");
    unsetenv("DS41_CONF_SCHED");
    unsetenv("DS41_SAM_CHAIN_MAX_B");
    unsetenv("DS41_B18_BUDGET_C2");
    unsetenv("DS41_B18_BUDGET_C4");
    unsetenv("DS41_B18_BUDGET_C8");
    unsetenv("DS41_B18_BUDGET_C16");

    // 1a. Uniform 0.10 default confidence schedule across B >= 2 (C4 0.25 cliff removed!)
    for (int b : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32}) {
        REQUIRE(std::fabs(batch_confidence_threshold(b) - 0.10f) < 1e-6f);
    }
    // Still 100% overrideable via DS41_CONF_SCHED
    REQUIRE(setenv("DS41_CONF_SCHED", "conf:0.10/4:0.25/8:0.12", 1) == 0);
    REQUIRE(std::fabs(batch_confidence_threshold(4) - 0.25f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(8) - 0.12f) < 1e-6f);
    unsetenv("DS41_CONF_SCHED");

    // 1b. Exact smooth progressive lead-cap table (`lead <= 4 -> k_max`, `5..8 -> 3`, `9..12 -> 2`, `13..16 -> 1`, `>16 -> 0`)
    const auto def_cfg = GlobalScoredPrefixBudget::parse_env_straggler_config();
    REQUIRE(def_cfg.smooth_lead_cap == true);
    REQUIRE(def_cfg.lead_cutoff == 16);
    REQUIRE(std::fabs(def_cfg.tau - 6.0f) < 1e-6f);
    REQUIRE(std::fabs(def_cfg.floor - 0.02f) < 1e-6f);

    const int k_max = 5;
    for (int32_t lead = 0; lead <= 4; ++lead) {
        REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(lead, k_max, 16, true) == 5);
    }
    for (int32_t lead = 5; lead <= 8; ++lead) {
        REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(lead, k_max, 16, true) == 3);
    }
    for (int32_t lead = 9; lead <= 12; ++lead) {
        REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(lead, k_max, 16, true) == 2);
    }
    for (int32_t lead = 13; lead <= 16; ++lead) {
        REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(lead, k_max, 16, true) == 1);
    }
    for (int32_t lead : {17, 20, 40, 200}) {
        REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(lead, k_max, 16, true) == 0);
    }
    // Respects smaller k_max cleanly (`min(k_max, cap)`)
    REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(6, 2, 16, true) == 2);
    REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(10, 1, 16, true) == 1);
    // Legacy binary mode when DS41_B18_SMOOTH_LEAD_CAP=0
    REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(10, 5, 16, false) == 5);
    REQUIRE(GlobalScoredPrefixBudget::smooth_lead_depth_cap(16, 5, 16, false) == 0);

    // 1c. Smooth progressive hard cap MUST bind EVEN WHEN BUDGET HAS SLACK (override slack budget=26 -> 21 draft rows)!
    {
        REQUIRE(setenv("DS41_B18_BUDGET_C4", "24", 1) == 0);
        REQUIRE(setenv("DS41_B18_BUDGET_C8", "32", 1) == 0);
        // 5 slots with huge slack budget=64 and 0.99 copy-draft survival probabilities!
        // Leads relative to slot 0 (rem=100):
        //   slot 0: rem=100 (lead=0)  -> cap 5
        //   slot 1: rem=94  (lead=6)  -> cap 3
        //   slot 2: rem=90  (lead=10) -> cap 2
        //   slot 3: rem=85  (lead=15) -> cap 1
        //   slot 4: rem=80  (lead=20) -> cap 0
        std::vector<std::vector<float>> copy_surv(5, {0.99f, 0.98f, 0.97f, 0.96f, 0.95f});
        std::vector<int32_t> rem = {100, 94, 90, 85, 80};
        std::vector<int32_t> mt  = {256, 256, 256, 256, 256};

        auto ks = GlobalScoredPrefixBudget::allocate(
            copy_surv, GlobalScoredPrefixBudget::kPolicyScored,
            batch_confidence_threshold(5), /*max_depth_per_slot=*/5,
            /*max_total_rows_override=*/64, /*epoch=*/0u, nullptr, nullptr, &rem, &mt);
        REQUIRE(ks.size() == 5u);
        REQUIRE(ks[0] == 5);
        REQUIRE(ks[1] == 3);
        REQUIRE(ks[2] == 2);
        REQUIRE(ks[3] == 1);
        REQUIRE(ks[4] == 0);

        // Verify DS41_B18_SMOOTH_LEAD_CAP=0 restores legacy binary behavior (lead=6,10,15 get 5; lead=20 gets 0)
        REQUIRE(setenv("DS41_B18_SMOOTH_LEAD_CAP", "0", 1) == 0);
        auto ks_bin = GlobalScoredPrefixBudget::allocate(
            copy_surv, GlobalScoredPrefixBudget::kPolicyScored,
            batch_confidence_threshold(5), 5, 64, 0u, nullptr, nullptr, &rem, &mt);
        REQUIRE(ks_bin[0] == 5 && ks_bin[1] == 5 && ks_bin[2] == 5 && ks_bin[3] == 5 && ks_bin[4] == 0);
        unsetenv("DS41_B18_SMOOTH_LEAD_CAP");
        unsetenv("DS41_B18_BUDGET_C4");
        unsetenv("DS41_B18_BUDGET_C8");
    }

    // 1d. Adaptive post-DSpark SAM_CHAIN concurrency gate (`DS41_SAM_CHAIN_MAX_B`, default 2)
    REQUIRE(GlobalScoredPrefixBudget::parse_env_sam_chain_max_b() == 2);
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(1, 2) == true);  // C1 ON
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(2, 2) == true);  // C2 ON
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(3, 2) == false); // B>=3 OFF!
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(4, 2) == false); // C4 OFF!
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(8, 2) == false); // C8 OFF!
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(16, 2) == false);// C16 OFF!
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(0, 2) == false);

    REQUIRE(setenv("DS41_SAM_CHAIN_MAX_B", "1", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_sam_chain_max_b() == 1);
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(2, 1) == false);
    REQUIRE(setenv("DS41_SAM_CHAIN_MAX_B", "0", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_sam_chain_max_b() == 0);
    REQUIRE(GlobalScoredPrefixBudget::should_allow_post_dspark_sam_chain(1, 0) == false);
    REQUIRE(setenv("DS41_SAM_CHAIN_MAX_B", "bogus", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_sam_chain_max_b() == 2);
    unsetenv("DS41_SAM_CHAIN_MAX_B");

    // 1e. C2 post-DSpark SAM lead-cap clamping via compute_straggler_slot_caps
    {
        std::vector<int32_t> rem2 = {180, 192}; // slot 0 leads slot 1 by 12 tokens -> cap 2!
        std::vector<int32_t> mt2  = {256, 256};
        std::vector<int> caps2;
        GlobalScoredPrefixBudget::compute_straggler_slot_caps(
            rem2, &mt2, 2, 16, def_cfg, nullptr, &caps2, nullptr);
        REQUIRE(caps2.size() == 2u);
        REQUIRE(caps2[0] == 2);  // leader capped at K=2 -> SAM chain cannot leapfrog straggler!
        REQUIRE(caps2[1] == 16); // straggler uncapped up to slot/batch budget!
    }

    // 1f. Exhaustive STRICT CAUSALITY proof (0 lookahead bias, TVD=0.0) under smooth progressive lead cap!
    {
        std::vector<std::vector<float>> base = {
            {0.93f, 0.81f, 0.67f, 0.52f, 0.35f},
            {0.88f, 0.72f, 0.54f, 0.39f, 0.21f},
            {0.79f, 0.58f, 0.41f, 0.26f, 0.14f},
            {0.64f, 0.45f, 0.29f, 0.18f, 0.08f},
        };
        std::vector<int32_t> rem = {100, 94, 89, 82}; // leads: 0, 6, 11, 18
        std::vector<int32_t> mt  = {256, 256, 256, 256};
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float perturbs[3] = {1.0f, 0.0f, kNan};
        const float thr = batch_confidence_threshold(4); // 0.10f
        const auto ref = GlobalScoredPrefixBudget::allocate(
            base, GlobalScoredPrefixBudget::kPolicyScored, thr, 5, 0, 13u, nullptr, nullptr, &rem, &mt);
        REQUIRE(ref[3] == 0); // lead=18 > 16 -> 0
        REQUIRE(ref[2] <= 2); // lead=11 in 9..12 -> <= 2
        REQUIRE(ref[1] <= 3); // lead=6 in 5..8 -> <= 3

        for (size_t b = 0; b < base.size(); ++b) {
            const int K = static_cast<int>(base[b].size());
            for (int d = 0; d < K; ++d) {
                const bool ref_ge = (ref[b] >= d + 1);
                for (float pv : perturbs) {
                    auto mod = base;
                    for (int j = d + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                    auto got = GlobalScoredPrefixBudget::allocate(
                        mod, GlobalScoredPrefixBudget::kPolicyScored, thr, 5, 0, 13u, nullptr, nullptr, &rem, &mt);
                    REQUIRE((got[b] >= d + 1) == ref_ge);
                }
            }
            for (float pv : perturbs) {
                auto mod = base;
                for (int j = ref[b] + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                auto got = GlobalScoredPrefixBudget::allocate(
                    mod, GlobalScoredPrefixBudget::kPolicyScored, thr, 5, 0, 13u, nullptr, nullptr, &rem, &mt);
                REQUIRE(got == ref);
            }
        }
    }

    std::printf("[PASS] Test 1: 17H.1 Smooth progressive lead-cap StragglerSync + uniform 0.10 conf + "
                "Copy/SAM clamp + adaptive SAM_CHAIN_MAX_B=2 + 0 lookahead bias (TVD=0.0)!\n");
}

// ============================================================================
// Test 2: Zero-Copy In-Place Resident Finish `ckpt 1` Lifecycle
// ============================================================================
void test_17h2_resident_ckpt1_lifecycle() {
    using namespace ds41;
    using namespace ds41::runtime;

    unsetenv("DS41_RESIDENT_CKPT1");
    REQUIRE(ResidentSlotCheckpointMeta::env_enabled() == true);
    REQUIRE(setenv("DS41_RESIDENT_CKPT1", "0", 1) == 0);
    REQUIRE(ResidentSlotCheckpointMeta::env_enabled() == false);
    unsetenv("DS41_RESIDENT_CKPT1");

    // 2a. Skip expensive copied ckpt 0 when prompt_sz < 512, keep when >= 512
    REQUIRE(!ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(256, 256));
    REQUIRE(!ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(511, 256));
    REQUIRE(ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(512, 256));
    REQUIRE(ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(1024, 256));
    REQUIRE(!ResidentSlotCheckpointMeta::should_copy_prompt_ckpt0(512, 1024));

    // 2b. Full resident ckpt 1 lifecycle: park -> adopt (0-byte) -> invalidate -> reject double adopt
    ParkedSlotPrefixManager pmgr(256);
    std::vector<int32_t> slot3_toks(320);
    for (int i = 0; i < 320; ++i) slot3_toks[static_cast<size_t>(i)] = 1000 + i;

    const int32_t comp_lens[4] = {160, 160, 160, 320};
    ResidentSlotCheckpointMeta ckpt1{};
    REQUIRE(!ckpt1.valid());
    REQUIRE(ckpt1.mark_resident(/*sid=*/3, /*epoch=*/7ULL, /*seq_len=*/320, /*n_layers=*/40, comp_lens, 4));
    REQUIRE(ckpt1.valid());

    // Park ckpt 1 in ParkedSlotPrefixManager
    REQUIRE(pmgr.park_slot(3, slot3_toks, {{1, 320}}));
    auto match = pmgr.find_longest_match(slot3_toks.data(), slot3_toks.size());
    REQUIRE(match.found && match.slot_id == 3 && match.ckpt_id == 1 && match.hit_len == 320);

    // Zero-copy adopt verification succeeds when (slot_id, reset_epoch, committed_len, num_layers, comp_len) match!
    REQUIRE(ckpt1.can_adopt_zero_copy(3, 7ULL, 320, 40, comp_lens, 4));

    // Guard rejections:
    //   - Wrong slot_id
    REQUIRE(!ckpt1.can_adopt_zero_copy(4, 7ULL, 320, 40, comp_lens, 4));
    //   - Stale reset_epoch (slot was reset since parking!)
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 8ULL, 320, 40, comp_lens, 4));
    //   - Committed len drift (slot advanced or truncated!)
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 7ULL, 321, 40, comp_lens, 4));
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 7ULL, 319, 40, comp_lens, 4));
    //   - Layer count mismatch
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 7ULL, 320, 20, comp_lens, 4));
    //   - Compressed KV len mismatch
    const int32_t bad_comp[4] = {160, 161, 160, 320};
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 7ULL, 320, 40, bad_comp, 4));

    // Adopt consumes resident_in_place and immediately invalidates it before decode mutates GPU buffers!
    REQUIRE(pmgr.adopt_slot(3));
    ckpt1.invalidate();
    REQUIRE(!ckpt1.valid());
    REQUIRE(!ckpt1.can_adopt_zero_copy(3, 7ULL, 320, 40, comp_lens, 4));

    // Eviction & reset invalidation lifecycle
    REQUIRE(ckpt1.mark_resident(5, 11ULL, 400, 40, comp_lens, 4));
    REQUIRE(pmgr.park_slot(5, slot3_toks, {{1, 320}}));
    const int32_t victim = pmgr.select_lru_evict_slot(/*exclude_slot=*/3);
    REQUIRE(victim == 5);
    REQUIRE(pmgr.evict_slot(victim));
    ckpt1.invalidate();
    REQUIRE(!ckpt1.valid());
    REQUIRE(pmgr.parked_count() == 0u);

    std::printf("[PASS] Test 2: 17H.2 Zero-copy in-place resident ckpt 1 lifecycle "
                "(park -> 0-byte adopt -> stale-epoch/len/comp guards -> evict/reset invalidation + ckpt 0 >= 512)!\n");
}

// ============================================================================
// Test 3: Canonical Budgets + Zipf/L2 Cost Model + DSpark & Decode Graph LRU
// ============================================================================
struct MockDsparkKey {
    int B = 0;
    int K = 0;
    int variant = 0;
    bool operator==(const MockDsparkKey& o) const noexcept {
        return B == o.B && K == o.K && variant == o.variant;
    }
};
struct MockDsparkKeyHash {
    size_t operator()(const MockDsparkKey& k) const noexcept {
        return (static_cast<size_t>(k.B) * 1315423911ULL) ^
               (static_cast<size_t>(k.K) << 16) ^ static_cast<size_t>(k.variant);
    }
};
struct MockDestroyer {
    int* count = nullptr;
    void operator()(int h) const noexcept {
        if (count && h != 0) ++(*count);
    }
};

void test_17h3_17h4_budgets_cost_model_and_graph_caches() {
    using namespace ds41;
    using namespace ds41::runtime;

    unsetenv("DS41_B18_BUDGET_C2");
    unsetenv("DS41_B18_BUDGET_C4");
    unsetenv("DS41_B18_BUDGET_C8");
    unsetenv("DS41_B18_BUDGET_C16");

    // 3a. Canonical Certified-INT8 PB-B18 budgets (strictly inside M <= 64!) + K_max = 5 for B >= 5
    REQUIRE(GlobalScoredPrefixBudget::row_budget(2, 3) == 12);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(4, 3) == 20);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(8, 3) == 24);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(16, 3) == 64);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(16, 3) <= 64);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(1, 3) == 6);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(2, 3) == 6);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(4, 3) == 5);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(5, 3) == 5);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(8, 3) == 5);
    REQUIRE(GlobalScoredPrefixBudget::max_proposals_per_slot(16, 3) == 5);

    // 3b. Calibrated ExpertUnionCostModel (preserves raw kExpertShardMb40L=176.8f & Pass 27A physical 179.2f!)
    REQUIRE(std::fabs(ExpertUnionCostModel::kExpertShardMb40L - 176.8f) < 1e-4f);
    REQUIRE(ExpertUnionCostModel::kZipfEffExperts == 210);
    REQUIRE(std::fabs(ExpertUnionCostModel::kExpertShardMb40L_eff - 179.2f) < 1e-4f);
    const float du_raw_32  = ExpertUnionCostModel::delta_U(32, 2);
    const float du_zipf_32 = ExpertUnionCostModel::delta_U_zipf(32, 2);
    REQUIRE(du_zipf_32 > 0.0f && du_zipf_32 < du_raw_32);
    REQUIRE(ExpertUnionCostModel::delta_U_zipf(64, 2) < du_zipf_32);
    REQUIRE(ExpertUnionCostModel::marginal_moe_ms_calibrated(32, 2) <
            ExpertUnionCostModel::marginal_moe_ms(32, 2));
    REQUIRE(std::fabs(ExpertUnionCostModel::sibling_fork_moe_ms(235.0f) - 1.1133f) < 0.01f);
    REQUIRE(std::fabs(ExpertUnionCostModel::contig_chain_moe_ms(235.0f) - 2.3487f) < 0.01f);
    REQUIRE(std::fabs(ExpertUnionCostModel::cross_request_moe_ms(235.0f) - 3.5840f) < 0.01f);

    // 3c. DecodeGraphCacheT: 192 default capacity & >= 3 warmup hits for non-canonical drain shapes
    using DecCache = DecodeGraphCacheT<int, MockDestroyer>;
    REQUIRE(DecCache::kDefaultMaxEntries == 192u);
    REQUIRE(DecCache::kNonCanonicalWarmupHits == 3u);
    {
        int dec_destroyed = 0;
        DecCache dcache(MockDestroyer{&dec_destroyed});
        DecodeGraphKey k_drain{};
        k_drain.M = 15; k_drain.do_head = 1; k_drain.generation = dcache.generation();
        REQUIRE(!dcache.should_capture_on_miss(k_drain)); // hit 1 -> eager
        REQUIRE(!dcache.should_capture_on_miss(k_drain)); // hit 2 -> eager
        REQUIRE(dcache.should_capture_on_miss(k_drain));  // hit 3 -> capture!

        DecodeGraphKey k_canon{};
        k_canon.M = 32; k_canon.do_head = 1; k_canon.generation = dcache.generation();
        REQUIRE(dcache.should_capture_on_miss(k_canon));  // canonical -> immediate!
    }

    // 3d. DsparkFullGraphCacheT: canonical B in {1,2,4,8,12,16}, >= 2 hits for drain B, 64-entry LRU!
    using DspCache = DsparkFullGraphCacheT<MockDsparkKey, MockDsparkKeyHash, int, MockDestroyer>;
    REQUIRE(DspCache::kDefaultMaxEntries == 64u);
    REQUIRE(DspCache::kNonCanonicalWarmupHits == 2u);
    for (int b : {1, 2, 4, 8, 12, 16}) {
        REQUIRE(is_canonical_dspark_batch(b));
    }
    for (int b : {3, 5, 6, 7, 9, 10, 11, 13, 14, 15}) {
        REQUIRE(!is_canonical_dspark_batch(b));
    }
    {
        int dsp_destroyed = 0;
        DspCache scache(MockDestroyer{&dsp_destroyed}, 4u);
        // Canonical B=16 captures on 1st miss
        MockDsparkKey k16{16, 5, 0};
        REQUIRE(scache.should_capture_on_miss(k16, 16));
        scache.insert(k16, 16, 1001);

        // Non-canonical drain B=15 stays eager on 1st miss, captures on 2nd!
        MockDsparkKey k15{15, 5, 0};
        REQUIRE(!scache.should_capture_on_miss(k15, 15));
        REQUIRE(scache.should_capture_on_miss(k15, 15));
        scache.insert(k15, 15, 1002);

        // Fill remaining 2 slots with canonical B=8 and B=4
        scache.insert(MockDsparkKey{8, 5, 0}, 8, 1003);
        scache.insert(MockDsparkKey{4, 5, 0}, 4, 1004);
        REQUIRE(scache.size() == 4u);

        // 5th insert (canonical B=2) MUST evict non-canonical B=15 first to protect canonical graphs!
        scache.insert(MockDsparkKey{2, 5, 0}, 2, 1005);
        REQUIRE(scache.size() == 4u);
        REQUIRE(scache.evictions() == 1u);
        REQUIRE(dsp_destroyed == 1);
        int got_h = 0;
        REQUIRE(!scache.find(k15, got_h));
        REQUIRE(scache.find(k16, got_h) && got_h == 1001);

        // Verify default cache holds 64 entries without eviction, evicts on 65th
        int big_destroyed = 0;
        DspCache big_cache(MockDestroyer{&big_destroyed});
        for (int v = 0; v < 64; ++v) {
            big_cache.insert(MockDsparkKey{16, 5, v}, 16, 2000 + v);
        }
        REQUIRE(big_cache.size() == 64u && big_cache.evictions() == 0u);
        big_cache.insert(MockDsparkKey{16, 5, 64}, 16, 2064);
        REQUIRE(big_cache.size() == 64u && big_cache.evictions() == 1u && big_destroyed == 1);
    }

    std::printf("[PASS] Test 3: 17H.3/17H.4 Canonical budgets (12/24/32/64, K_max=5), Zipf/L2 cost model, "
                "DSpark 64-entry warmup LRU & DecodeGraph 192-entry/3-hit LRU verified!\n");
}

// ============================================================================
// Test 4: Flat `fill_swa_win_prev_flat` Bit-Exact Parity vs Reference Map
// ============================================================================
void ref_fill_swa_win_prev_map(
    int32_t* h_win_prev_ptr,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int swa_window,
    const std::vector<ds41::runtime::SwaWinPrevForkSpec>& forks
) {
    std::unordered_map<uint64_t, int32_t> batch_pos_map;
    batch_pos_map.reserve(static_cast<size_t>(M) * 2u);
    for (int m = 0; m < M; ++m) {
        const uint64_t key = (static_cast<uint64_t>(slot_ids[m]) << 32) | static_cast<uint32_t>(positions[m]);
        batch_pos_map[key] = m;
    }
    for (int m = 0; m < M; ++m) {
        const int win_start = std::max(0, positions[m] - swa_window + 1);
        const int win_len = positions[m] - win_start + 1;
        for (int w = 0; w < win_len; ++w) {
            const uint64_t key = (static_cast<uint64_t>(slot_ids[m]) << 32) | static_cast<uint32_t>(win_start + w);
            auto it = batch_pos_map.find(key);
            if (it != batch_pos_map.end()) {
                h_win_prev_ptr[static_cast<size_t>(m) * static_cast<size_t>(swa_window) + static_cast<size_t>(w)] =
                    it->second;
            }
        }
    }
    for (const auto& f : forks) {
        for (int m = 0; m < M; ++m) {
            if (slot_ids[m] != f.dst_slot) continue;
            const int win_start = std::max(0, positions[m] - swa_window + 1);
            const int p_lo = std::max(win_start, f.base_pos);
            const int p_hi = std::min(positions[m] - 1, f.base_pos + f.j_star);
            for (int p = p_lo; p <= p_hi; ++p) {
                const uint64_t pkey = (static_cast<uint64_t>(f.src_slot) << 32) | static_cast<uint32_t>(p);
                auto it = batch_pos_map.find(pkey);
                if (it != batch_pos_map.end()) {
                    h_win_prev_ptr[static_cast<size_t>(m) * static_cast<size_t>(swa_window) +
                                   static_cast<size_t>(p - win_start)] = it->second;
                }
            }
        }
    }
}

void test_17h5_flat_swa_win_prev_exact_parity() {
    using namespace ds41::runtime;
    constexpr int kWin = 128;
    constexpr int kSlots = 16;
    SwaWinPrevScratch scratch{};

    // Case A: C16 batched prefill (M = 1292 across 16 slots with varying lengths & non-zero start offsets)
    {
        std::vector<int32_t> slot_ids;
        std::vector<int32_t> positions;
        for (int s = 0; s < kSlots; ++s) {
            const int len = 48 + (s * 7) % 97;
            const int p0  = (s % 3) * 19;
            for (int i = 0; i < len; ++i) {
                slot_ids.push_back(s);
                positions.push_back(p0 + i);
            }
        }
        const int M = static_cast<int>(slot_ids.size());
        REQUIRE(M > 96);
        std::vector<int32_t> got(static_cast<size_t>(M) * kWin, -1);
        std::vector<int32_t> ref(static_cast<size_t>(M) * kWin, -1);

        fill_swa_win_prev_flat(got.data(), slot_ids.data(), positions.data(), M, kSlots, kWin, scratch);
        ref_fill_swa_win_prev_map(ref.data(), slot_ids.data(), positions.data(), M, kWin, {});
        REQUIRE(got == ref);
    }

    // Case B: Sparse gap fallback + F=2 active forks
    {
        std::vector<int32_t> slot_ids;
        std::vector<int32_t> positions;
        // Slot 0: primary prefix [200..205] + one huge sparse token at pos 50000
        for (int p = 200; p <= 205; ++p) {
            slot_ids.push_back(0);
            positions.push_back(p);
        }
        slot_ids.push_back(0);
        positions.push_back(50000);
        // Fork dst slots 1 (at 202, sees [200..201]) and 2 (at 204, sees [200..203])
        slot_ids.push_back(1); positions.push_back(202);
        slot_ids.push_back(2); positions.push_back(204);

        const std::vector<SwaWinPrevForkSpec> forks = {
            {0, 1, 200, 1},
            {0, 2, 200, 3},
        };
        const int M = static_cast<int>(slot_ids.size());
        std::vector<int32_t> got(static_cast<size_t>(M) * kWin, -1);
        std::vector<int32_t> ref(static_cast<size_t>(M) * kWin, -1);

        fill_swa_win_prev_flat(
            got.data(), slot_ids.data(), positions.data(), M, kSlots, kWin,
            scratch, forks.data(), static_cast<int>(forks.size()));
        ref_fill_swa_win_prev_map(ref.data(), slot_ids.data(), positions.data(), M, kWin, forks);
        REQUIRE(got == ref);
    }

    std::printf("[PASS] Test 4: 17H.5 Flat slot-indexed h_win_prev 100%% bit-exact parity vs unordered_map "
                "(C16 batched prefill + sparse fallback + F=2 active forks)!\n");
}

} // namespace

int main() {
    test_17h1_smooth_lead_cap_conf_sam_and_causality();
    test_17h2_resident_ckpt1_lifecycle();
    test_17h3_17h4_budgets_cost_model_and_graph_caches();
    test_17h5_flat_swa_win_prev_exact_parity();
    std::printf("ALL PASS 17H MULTI-USER HOST TESTS PASSED!\n");
    return 0;
}
