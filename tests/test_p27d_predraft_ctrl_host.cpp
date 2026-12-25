#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_dspark_svd_head.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_spec.hpp"

namespace {

struct MockTruncItem {
    int32_t slot_id         = -1;
    int32_t new_len         = 0;
    int32_t tap_batch_row   = -1;
    int32_t batch_start_row = -1;
    int32_t base_pos        = -1;

    bool operator==(const MockTruncItem& o) const noexcept {
        return slot_id == o.slot_id && new_len == o.new_len &&
               tap_batch_row == o.tap_batch_row &&
               batch_start_row == o.batch_start_row && base_pos == o.base_pos;
    }
};

struct MockForkCmd {
    int32_t src_slot         = -1;
    int32_t base_pos         = -1;
    int32_t num_forks        = 0;
    int32_t winner_idx       = -1;
    int32_t fork_slot[2]     = {-1, -1};
    int32_t j_star[2]        = {-1, -1};
    int32_t sib_batch_row[2] = {-1, -1};
    int32_t alt_tok[2]       = {-1, -1};

    bool operator==(const MockForkCmd& o) const noexcept {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};
static_assert(sizeof(MockForkCmd) == 48, "MockForkCmd must match WireForkCmd size");

// ============================================================================
// Test 1: Level-1 Exact Whole-Slot DSpark Compaction & StragglerSync Parity
// ============================================================================
void test_level1_predraft_compaction() {
    using namespace ds41::predraft_p27d;

    // Env parsing checks
    assert(parse_dspark_slot_compact_str(nullptr) == true);
    assert(parse_dspark_slot_compact_str("") == true);
    assert(parse_dspark_slot_compact_str("1") == true);
    assert(parse_dspark_slot_compact_str("on") == true);
    assert(parse_dspark_slot_compact_str("0") == false);
    assert(parse_dspark_slot_compact_str("off") == false);
    assert(parse_dspark_slot_compact_str("false") == false);

    // Realistic C16 batch:
    //   - 7 stragglers with remaining_tokens = 200..216 (lead <= 16 -> k_lead_cap > 0)
    //   - 6 front-runners with remaining_tokens = 160..190 (lead > 16 -> k_lead_cap == 0)
    //   - 2 near-EOS slots with remaining_tokens = 1 (max_k_gen == 0)
    //   - 1 max_model_len boundary slot (next_pos == max_model_len - 1 -> max_k_pos == 0)
    std::vector<PreDraftSlotInput> slots(16);
    for (int i = 0; i < 7; ++i) {
        slots[static_cast<size_t>(i)] = {100 + i, 4096, 216 - i * 2, 256, 4}; // lead 0..12
    }
    for (int i = 7; i < 13; ++i) {
        slots[static_cast<size_t>(i)] = {150 + i, 4096, 195 - (i - 7) * 5, 256, 4}; // lead 21..46 (>16!)
    }
    slots[13] = {300, 4096, 1, 256, 4};       // remaining_tokens <= 1
    slots[14] = {310, 4096, 1, 256, 4};       // remaining_tokens <= 1
    slots[15] = {4095, 4096, 50, 256, 4};     // max_k_pos == 0

    StragglerLeadParams sp{};
    sp.lead_cutoff = 16;
    sp.smooth_lead_cap = true;

    PreDraftCompactionPlan plan{};
    compute_predraft_compaction_plan(
        slots.data(), static_cast<int>(slots.size()),
        /*global_depth_cap=*/4,
        /*slot_compact_enabled=*/true,
        /*straggler_sync_active=*/true,
        /*binv_exact_bv_step=*/false,
        /*requested_c16_blk=*/0,
        sp, plan);

    assert(plan.active_slots == 16);
    assert(plan.eligible_slots == 7);
    assert(plan.straggler_zero_slots == 6);
    assert(plan.budget_zero_slots == 3);
    assert(plan.compacted_slots == 6);
    assert(plan.dspark_rows_before == 13 * 5); // 65
    assert(plan.dspark_rows_after == 7 * 5);   // 35 (exact 5-slot DSpark attn preserved for all 7!)
    for (int i = 0; i < 7; ++i) {
        assert(plan.draft_eligible[static_cast<size_t>(i)] == 1u);
        assert(plan.effective_k_cap[static_cast<size_t>(i)] == 4);
    }
    for (int i = 7; i < 16; ++i) {
        assert(plan.draft_eligible[static_cast<size_t>(i)] == 0u);
        assert(plan.effective_k_cap[static_cast<size_t>(i)] == 0);
    }

    // With slot_compact_enabled == false, the 6 straggler-zero slots stay in DSpark (only zero-budget skipped)
    PreDraftCompactionPlan plan_off{};
    compute_predraft_compaction_plan(
        slots.data(), static_cast<int>(slots.size()),
        4, /*slot_compact_enabled=*/false, /*straggler_sync_active=*/true,
        /*binv_exact_bv_step=*/false, 0, sp, plan_off);
    assert(plan_off.eligible_slots == 13);
    assert(plan_off.compacted_slots == 0);
    assert(plan_off.dspark_rows_after == 65);

    // Exhaustive parity check against GlobalScoredPrefixBudget::compute_straggler_slot_caps across 500 random batches!
    std::mt19937 rng(0x27D0001u);
    for (int trial = 0; trial < 500; ++trial) {
        const int B = static_cast<int>(rng() % 16u) + 1;
        const int k_cap = static_cast<int>(rng() % 6u) + 1;
        const int cutoff = (trial % 5 == 0) ? 0 : static_cast<int>(rng() % 32u) + 4;
        const bool smooth = ((trial & 1) == 0);

        std::vector<PreDraftSlotInput> pin(static_cast<size_t>(B));
        std::vector<int32_t> rem_vec(static_cast<size_t>(B));
        std::vector<int32_t> max_vec(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            const int32_t mt = 128 + static_cast<int32_t>(rng() % 256u);
            const int32_t rm = static_cast<int32_t>(rng() % static_cast<uint32_t>(mt + 1));
            pin[static_cast<size_t>(b)] = {32 + b, 4096, rm, mt, k_cap};
            rem_vec[static_cast<size_t>(b)] = rm;
            max_vec[static_cast<size_t>(b)] = mt;
        }

        ds41::GlobalScoredPrefixBudget::StragglerSyncConfig ref_cfg{};
        ref_cfg.lead_cutoff     = cutoff;
        ref_cfg.smooth_lead_cap = smooth;
        std::vector<int> ref_k_lead;
        std::vector<int32_t> ref_lead;
        ds41::GlobalScoredPrefixBudget::compute_straggler_slot_caps(
            rem_vec, &max_vec, B, k_cap, ref_cfg, nullptr, &ref_k_lead, &ref_lead);

        StragglerLeadParams p27_sp{cutoff, smooth};
        PreDraftCompactionPlan p27_plan{};
        compute_predraft_compaction_plan(
            pin.data(), B, k_cap, true, true, false, 0, p27_sp, p27_plan);

        for (int b = 0; b < B; ++b) {
            assert(p27_plan.lead_tokens[static_cast<size_t>(b)] == ref_lead[static_cast<size_t>(b)]);
            assert(p27_plan.k_lead_cap[static_cast<size_t>(b)] == ref_k_lead[static_cast<size_t>(b)]);
            const bool expect_elig =
                (rem_vec[static_cast<size_t>(b)] > 1) &&
                (ref_k_lead[static_cast<size_t>(b)] > 0);
            assert((p27_plan.draft_eligible[static_cast<size_t>(b)] != 0u) == expect_elig);
        }
    }

    std::printf("[PASS] test_level1_predraft_compaction (500-batch StragglerSync parity + C16 M_d 65->35)\n");
}

// ============================================================================
// Test 2: Level-3 Short-Block Multi-User Proposal (DS41_DSPARK_C16_BLK=0|2|3)
//         & BINV=1 Isolation Guarantee
// ============================================================================
void test_level3_c16_short_blk_and_binv() {
    using namespace ds41::predraft_p27d;

    assert(parse_dspark_c16_blk_str(nullptr) == 0);
    assert(parse_dspark_c16_blk_str("") == 0);
    assert(parse_dspark_c16_blk_str("0") == 0);
    assert(parse_dspark_c16_blk_str("2") == 2);
    assert(parse_dspark_c16_blk_str("3") == 3);
    assert(parse_dspark_c16_blk_str("1") == 0);
    assert(parse_dspark_c16_blk_str("4") == 0);
    assert(parse_dspark_c16_blk_str("5") == 0);
    assert(parse_dspark_c16_blk_str("-2") == 0);
    assert(parse_dspark_c16_blk_str("abc") == 0);

    // B < 8 must NEVER trigger short-block
    for (int b = 1; b < 8; ++b) {
        assert(resolve_c16_short_blk(b, 2, false) == 0);
        assert(resolve_c16_short_blk(b, 3, false) == 0);
    }
    // B >= 8 triggers short-block when not binv_exact_bv_step
    assert(resolve_c16_short_blk(8, 2, false) == 2);
    assert(resolve_c16_short_blk(16, 3, false) == 3);
    assert(resolve_c16_short_blk(16, 0, false) == 0);
    // BINV=1 + Block/Token verify must NEVER condition on B >= 8
    assert(resolve_c16_short_blk(16, 2, true) == 0);
    assert(resolve_c16_short_blk(16, 3, true) == 0);

    // Verify resolve_dspark_body_blk helper
    assert(resolve_dspark_body_blk(16, 2, false, 2, 2048) == 2); // M_d = 32
    assert(resolve_dspark_body_blk(16, 3, false, 3, 2048) == 3); // M_d = 48
    assert(resolve_dspark_body_blk(16, 5, false, 0, 2048) == 5); // M_d = 80
    assert(resolve_dspark_body_blk(4, 2, false, 2, 2048) == 5);  // B < 8 => standard 5
    assert(resolve_dspark_body_blk(16, 2, true, 2, 2048) == 5);  // CausalRefiner keeps blk=5

    // End-to-end C16 plan with DS41_DSPARK_C16_BLK=2 and =3
    std::vector<PreDraftSlotInput> c16(16, {64, 4096, 200, 256, 5});
    StragglerLeadParams sp{};
    PreDraftCompactionPlan p2{}, p3{};
    compute_predraft_compaction_plan(c16.data(), 16, 5, true, true, false, 2, sp, p2);
    compute_predraft_compaction_plan(c16.data(), 16, 5, true, true, false, 3, sp, p3);
    assert(p2.c16_short_blk_applied == 2 && p2.max_k_eligible == 2);
    assert(p2.dspark_rows_before == 80 && p2.dspark_rows_after == 32);
    assert(p3.c16_short_blk_applied == 3 && p3.max_k_eligible == 3);
    assert(p3.dspark_rows_before == 80 && p3.dspark_rows_after == 48);

    // BINV=1 BlockVerify invariance: slot 0 solo == slot 0 co-batched with 15 arbitrary stragglers!
    PreDraftSlotInput solo = {64, 4096, 150, 256, 5};
    std::vector<PreDraftSlotInput> cobatch(16, {64, 4096, 250, 256, 5}); // lead=100 for slot 0!
    cobatch[0] = solo;
    PreDraftCompactionPlan plan_solo{}, plan_co{};
    compute_predraft_compaction_plan(&solo, 1, 5, true, true, /*binv_exact_bv_step=*/true, 2, sp, plan_solo);
    compute_predraft_compaction_plan(cobatch.data(), 16, 5, true, true, /*binv_exact_bv_step=*/true, 2, sp, plan_co);
    assert(plan_solo.effective_k_cap[0] == 5);
    assert(plan_co.effective_k_cap[0] == plan_solo.effective_k_cap[0]);
    assert(plan_co.draft_eligible[0] == plan_solo.draft_eligible[0]);
    assert(plan_co.c16_short_blk_applied == 0);

    std::printf("[PASS] test_level3_c16_short_blk_and_binv (C16 M_d 80->32/48, BINV=1 exact)\n");
}

// ============================================================================
// DS41_DSPARK_BLK_BY_CHATS: the short block follows the chats of the step, not the chats that draft
// ============================================================================
void test_blk_by_chats() {
    using namespace ds41::predraft_p27d;

    // Off when unset. One and two nodes only, whatever the variable says.
    unsetenv("DS41_DSPARK_BLK_BY_CHATS");
    for (int w = 1; w <= 4; ++w) assert(!env_dspark_blk_by_chats(w));
    setenv("DS41_DSPARK_BLK_BY_CHATS", "1", 1);
    assert(env_dspark_blk_by_chats(1) && env_dspark_blk_by_chats(2));
    assert(!env_dspark_blk_by_chats(3) && !env_dspark_blk_by_chats(4));
    setenv("DS41_DSPARK_BLK_BY_CHATS", "0", 1);
    assert(!env_dspark_blk_by_chats(2));
    unsetenv("DS41_DSPARK_BLK_BY_CHATS");
    assert(fold_dspark_blk_by_chats_agreement(12345u, false) == 12345u);
    assert(fold_dspark_blk_by_chats_agreement(12345u, true) != 12345u);

    // What draft_dspark_block computes on every rank from the mark.
    const auto body_blk = [](int B, int K, bool mark, bool binv_exact) {
        const int chats = mark ? std::max(B, kC16ShortBlkMinBatch) : B;
        return resolve_dspark_body_blk(B, K, false, resolve_c16_short_blk(chats, 3, binv_exact), 2048, mark);
    };
    int marked = 0;
    for (int chats = 1; chats <= 16; ++chats) {
        for (int B = 0; B <= chats; ++B) {
            for (int K = 0; K <= 8; ++K) {
                for (const int step_blk : {0, 2, 3}) {
                    assert(!wide_step_mark(false, chats, B, K, step_blk, false)); // off
                    assert(!wide_step_mark(true, chats, B, K, step_blk, true));   // single-chat exactness mode
                    const bool mark = wide_step_mark(true, chats, B, K, step_blk, false);
                    assert(mark == (chats >= 8 && B > 0 && B < 8 && step_blk != 0 && K <= step_blk));
                    if (B == 0 || K == 0) continue;
                    const int before = resolve_dspark_body_blk(B, K, false, resolve_c16_short_blk(B, 3, false), 2048);
                    const int now    = body_blk(B, K, mark, false);
                    if (!mark) assert(now == before);
                    if (mark) {
                        assert(before == 5 && now == 3);
                        ++marked;
                    }
                    assert(now >= K); // a block never holds fewer rows than drafts
                }
            }
        }
    }
    assert(marked > 0);
    // Two nodes, 8 chats, 13 verify rows: 5 chats draft one token. Layers 1 and 2 go from 25 rows to 15.
    assert(wide_step_mark(true, 8, 5, 1, 3, false));
    assert(5 * body_blk(5, 1, true, false) == 15 && 5 * body_blk(5, 1, false, false) == 25);
    // A refiner keeps its block of five, and so does a step that needs more than three tokens.
    assert(resolve_dspark_body_blk(5, 1, true, 3, 2048, true) == 5);
    assert(resolve_dspark_body_blk(5, 4, false, 3, 2048, true) == 5);

    std::printf("[PASS] test_blk_by_chats (%d marked shapes, W=3/W=4 unchanged)\n", marked);
}

// ============================================================================
// Test 3: Candidate-Union Deduplicated SVD-256 Rescore (Host 0-ULP Exactness
//         + Zipfian C16 M=80 Memory Savings Audit)
// ============================================================================
void test_svd_candidate_union_host() {
    using namespace ds41::runtime::dspark_svd;

    assert(parse_dspark_svd_union_str(nullptr) == true);
    assert(parse_dspark_svd_union_str("1") == true);
    assert(parse_dspark_svd_union_mode_str("2") == 2);
    assert(parse_dspark_svd_union_str("0") == false);
    assert(parse_dspark_svd_union_str("off") == false);

    assert(can_use_svd_union_rescore(1, 32320, 128, 256, 1) == false);   // M==1 needs no dedup
    assert(can_use_svd_union_rescore(5, 32320, 128, 256, 1) == false);   // C1 M=5 fits in L2 -> 0 overhead
    assert(can_use_svd_union_rescore(5, 32320, 128, 256, 2) == true);    // mode=2 forces M>=2
    assert(can_use_svd_union_rescore(16, 32320, 128, 256, 1) == true);   // C4+ active by default
    assert(can_use_svd_union_rescore(80, 32320, 128, 256, 1) == true);   // TP4 C16 fits in d_z_f32 (32768)
    assert(can_use_svd_union_rescore(80, 129280, 128, 256, 1) == false); // W=1 falls back safely
    assert(svd_rescore_k_shift(64) == 6);
    assert(svd_rescore_k_shift(128) == 7);
    assert(svd_rescore_k_shift(256) == 8);
    assert(svd_rescore_k_shift(512) == 9);

    // 1. Realistic Zipfian C16 M=80, K=256, V=32320, H=5120 bandwidth savings check
    const int M_big = 80;
    const int K_big = 256;
    const int V_big = 32320;
    const int H_big = 5120;
    std::mt19937 rng(0x27D57D01u);
    std::vector<int32_t> cand_big(static_cast<size_t>(M_big) * static_cast<size_t>(K_big), -1);
    std::vector<uint8_t> seen(static_cast<size_t>(V_big), 0u);
    for (int m = 0; m < M_big; ++m) {
        std::fill(seen.begin(), seen.end(), 0u);
        int filled = 0;
        // 160 shared hot vocab tokens (Zipf head: common English/code/think tokens)
        for (int c = 0; c < 160; ++c) {
            int32_t v = static_cast<int32_t>((c * 13 + (m / 5) * 3) % 400);
            while (seen[static_cast<size_t>(v)]) v = (v + 1) % V_big;
            seen[static_cast<size_t>(v)] = 1u;
            cand_big[static_cast<size_t>(m) * K_big + filled++] = v;
        }
        // 64 per-user topic tokens shared across the 5 positions of each slot
        const int user_base = 1000 + (m / 5) * 120;
        for (int c = 0; c < 64; ++c) {
            int32_t v = user_base + static_cast<int32_t>(rng() % 110u);
            while (seen[static_cast<size_t>(v)]) v = (v + 1) % V_big;
            seen[static_cast<size_t>(v)] = 1u;
            cand_big[static_cast<size_t>(m) * K_big + filled++] = v;
        }
        // 32 long-tail unique tokens
        while (filled < K_big) {
            int32_t v = static_cast<int32_t>(rng() % static_cast<uint32_t>(V_big));
            if (!seen[static_cast<size_t>(v)]) {
                seen[static_cast<size_t>(v)] = 1u;
                cand_big[static_cast<size_t>(m) * K_big + filled++] = v;
            }
        }
    }
    const auto st = compute_candidate_union_stats(cand_big.data(), M_big, K_big, V_big, H_big, 1);
    assert(st.valid_pairs == 20480u);
    assert(st.unique_vids < 6000u);
    assert(st.max_row_deg >= 40);
    const double mb_before = static_cast<double>(st.bytes_per_row) / (1024.0 * 1024.0);
    const double mb_after  = static_cast<double>(st.bytes_union)   / (1024.0 * 1024.0);
    const double mb_saved  = static_cast<double>(st.saved_bytes)   / (1024.0 * 1024.0);
    assert(mb_saved > 65.0);

    // 2. Host bit-exact simulation of the linked-list scatter + tiled union INT8 rescore
    const int M = 24, K = 64, V = 1024, H = 64;
    std::vector<float> X(static_cast<size_t>(M) * H);
    std::vector<int8_t> W(static_cast<size_t>(V) * H);
    std::vector<float> rscale(static_cast<size_t>(V));
    std::vector<float> Y_ref(static_cast<size_t>(M) * V, -12.345f);
    std::vector<float> Y_union = Y_ref;

    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
    std::uniform_int_distribution<int> dist_w(-127, 127);
    for (float& x : X) x = dist_x(rng);
    for (int8_t& w : W) w = static_cast<int8_t>(dist_w(rng));
    for (float& s : rscale) s = 0.005f + std::fabs(dist_x(rng)) * 0.01f;

    std::vector<int32_t> cands(static_cast<size_t>(M) * K, -1);
    std::vector<uint8_t> row_seen(static_cast<size_t>(V), 0u);
    for (int m = 0; m < M; ++m) {
        std::fill(row_seen.begin(), row_seen.end(), 0u);
        for (int c = 0; c < K; ++c) {
            if (c == K - 1 && (m % 5 == 0)) {
                cands[static_cast<size_t>(m) * K + c] = -1; // test invalid sentinel
                continue;
            }
            int32_t v = (c < 20) ? (c * 3) : static_cast<int32_t>(rng() % static_cast<uint32_t>(V));
            while (row_seen[static_cast<size_t>(v)]) v = (v + 1) % V;
            row_seen[static_cast<size_t>(v)] = 1u;
            cands[static_cast<size_t>(m) * K + c] = v;
        }
    }

    auto host_dot4_exact = [](float w0, float w1, float w2, float w3,
                              float x0, float x1, float x2, float x3) noexcept -> float {
        return std::fmaf(w0, x0, std::fmaf(w1, x1, std::fmaf(w2, x2, w3 * x3)));
    };

    // Reference per-row rescore (exact dot4 order matching GPU kernel)
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < K; ++c) {
            const int32_t vid = cands[static_cast<size_t>(m) * K + c];
            if (vid < 0 || vid >= V) continue;
            float acc = 0.0f;
            for (int h = 0; h < H; h += 4) {
                const size_t w_off = static_cast<size_t>(vid) * H + h;
                const size_t x_off = static_cast<size_t>(m) * H + h;
                acc += host_dot4_exact(
                    static_cast<float>(W[w_off + 0]), static_cast<float>(W[w_off + 1]),
                    static_cast<float>(W[w_off + 2]), static_cast<float>(W[w_off + 3]),
                    X[x_off + 0], X[x_off + 1], X[x_off + 2], X[x_off + 3]);
            }
            Y_ref[static_cast<size_t>(m) * V + vid] = acc * rscale[static_cast<size_t>(vid)];
        }
    }

    // Exact host simulation of `dspark_svd_union_init` + `dspark_svd_union_scatter` + `union_rescore`
    std::vector<int32_t> head(static_cast<size_t>(V), -1);
    std::vector<int32_t> cand_next = cands;
    for (int idx = 0; idx < M * K; ++idx) {
        const int32_t vid = cand_next[static_cast<size_t>(idx)];
        if (vid >= 0 && vid < V) {
            const int32_t prev = head[static_cast<size_t>(vid)];
            head[static_cast<size_t>(vid)] = idx;
            cand_next[static_cast<size_t>(idx)] = prev;
        } else {
            cand_next[static_cast<size_t>(idx)] = -1;
        }
    }
    const int k_shift = svd_rescore_k_shift(K);
    for (int vid = 0; vid < V; ++vid) {
        int32_t cur = head[static_cast<size_t>(vid)];
        while (cur >= 0) {
            int m_buf[8];
            int cnt = 0;
            while (cur >= 0 && cnt < 8) {
                m_buf[cnt++] = cur >> k_shift;
                cur = cand_next[static_cast<size_t>(cur)];
            }
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < H; h += 4) {
                const size_t w_off = static_cast<size_t>(vid) * H + h;
                const float w0 = static_cast<float>(W[w_off + 0]);
                const float w1 = static_cast<float>(W[w_off + 1]);
                const float w2 = static_cast<float>(W[w_off + 2]);
                const float w3 = static_cast<float>(W[w_off + 3]);
                for (int k = 0; k < cnt; ++k) {
                    const size_t x_off = static_cast<size_t>(m_buf[k]) * H + h;
                    acc[k] += host_dot4_exact(
                        w0, w1, w2, w3,
                        X[x_off + 0], X[x_off + 1], X[x_off + 2], X[x_off + 3]);
                }
            }
            for (int k = 0; k < cnt; ++k) {
                Y_union[static_cast<size_t>(m_buf[k]) * V + vid] = acc[k] * rscale[static_cast<size_t>(vid)];
            }
        }
    }

    // 0-ULP bit-for-bit check across ALL M*V entries (both rescored and untouched!)
    assert(std::memcmp(Y_ref.data(), Y_union.data(), Y_ref.size() * sizeof(float)) == 0);
    std::printf(
        "[PASS] test_svd_candidate_union_host (0-ULP bit-exact; M=80 K=256 unique=%zu/%zu, %.1f MB -> %.1f MB, saved=%.1f MB / ~%.2f ms @ 240 GB/s)\n",
        st.unique_vids, st.valid_pairs, mb_before, mb_after, mb_saved,
        (mb_saved / (240.0 * 1024.0)) * 1000.0);
}

// ============================================================================
// Test 4: 4-Rank Mock Cluster Control-Plane Coalescing State Machine Test
//   Verifies Rank 0 and Workers 1..3 execute EVERY operation in 100% identical
//   canonical order across 1,000+ randomized steps, RDMA+TCP sync barriers,
//   piggyback into CMD_DRAFT_DSPARK & CMD_FORWARD (including simultaneous
//   prior finish_fork + next prepare_fork!), and fail-closed flush on EOS,
//   cancel, prefill, eviction, reset, checkpoint, adopt, idle, and shutdown!
// ============================================================================
struct MockWireHdr {
    uint32_t magic;
    uint32_t op;
    uint32_t count;
    uint32_t flags;
    uint32_t aux;
};

enum MockOp : uint32_t {
    MOP_FWD       = 1,
    MOP_RESET     = 2,
    MOP_SHUTDOWN  = 3,
    MOP_DRAFT     = 4,
    MOP_TRUNC     = 6,
    MOP_CKPT      = 7,
    MOP_ADOPT     = 8,
    MOP_EVICT     = 9,
    MOP_TCP_SYNC  = 14,
};

constexpr uint32_t kMockMagic              = 0x4453434Du;
constexpr uint32_t kMockFwdPrepareFork     = 512u;
constexpr uint32_t kMockFwdInlineTrunc     = 2048u;
constexpr uint32_t kMockDraftInlineTrunc   = 0x20000000u;

struct MockEvent {
    uint32_t kind = 0; // 1=FINISH_FORK, 2=TRUNC_ITEM, 3=PREPARE_FORK, 4=DRAFT, 5=FWD, 6=RESET, 7=CKPT, 8=ADOPT, 9=EVICT, 10=SHUTDOWN
    int32_t  a = 0;
    int32_t  b = 0;
    int32_t  c = 0;

    bool operator==(const MockEvent& o) const noexcept {
        return kind == o.kind && a == o.a && b == o.b && c == o.c;
    }
};

struct MockWorkerRank {
    ds41::ctrl::RdmaCtrlSyncState sync{};
    ds41::ctrl::CtrlRxBuffer tcp_rx{};
    std::vector<std::vector<uint8_t>> rdma_ring =
        std::vector<std::vector<uint8_t>>(ds41::ctrl::kRdmaCtrlRingSlots);
    std::vector<uint8_t> rdma_valid =
        std::vector<uint8_t>(ds41::ctrl::kRdmaCtrlRingSlots, 0u);
    std::vector<MockEvent> log;
    bool shutdown_seen = false;
    uint32_t sync_acks_sent = 0u;

    void deliver_rdma(uint32_t seq, const uint8_t* data, size_t len) {
        const uint32_t idx = ds41::ctrl::rdma_ctrl_slot_index(seq);
        assert(rdma_valid[idx] == 0u); // credit window must prevent overwrite!
        rdma_ring[idx].assign(data, data + len);
        rdma_valid[idx] = 1u;
    }

    void deliver_tcp(const uint8_t* data, size_t len) {
        assert(tcp_rx.feed_bytes(data, len));
    }

    void apply_trunc(const std::vector<MockTruncItem>& items, bool has_fork, const MockForkCmd& fc) {
        if (has_fork) {
            log.push_back({1u, fc.src_slot, fc.base_pos, fc.winner_idx});
        }
        for (const auto& it : items) {
            log.push_back({2u, it.slot_id, it.new_len, it.tap_batch_row});
        }
    }

    template <typename ReaderT>
    void parse_and_exec(const MockWireHdr& hdr, ReaderT& reader) {
        assert(hdr.magic == kMockMagic);
        if (hdr.op == MOP_SHUTDOWN) {
            log.push_back({10u, 0, 0, 0});
            shutdown_seen = true;
            return;
        }
        if (hdr.op == MOP_RESET) {
            log.push_back({6u, static_cast<int32_t>(hdr.count), 0, 0});
            return;
        }
        if (hdr.op == MOP_CKPT) {
            log.push_back({7u, static_cast<int32_t>(hdr.count), static_cast<int32_t>(hdr.flags), 0});
            return;
        }
        if (hdr.op == MOP_ADOPT) {
            int32_t new_len = 0;
            assert(reader.read_exact(&new_len, sizeof(new_len)));
            log.push_back({8u, static_cast<int32_t>(hdr.count), static_cast<int32_t>(hdr.flags), new_len});
            return;
        }
        if (hdr.op == MOP_EVICT) {
            log.push_back({9u, static_cast<int32_t>(hdr.count), 0, 0});
            return;
        }
        if (hdr.op == MOP_TRUNC) {
            const bool has_fork = (hdr.flags & 1u) != 0u;
            MockForkCmd fc{};
            if (has_fork) assert(reader.read_exact(&fc, sizeof(fc)));
            std::vector<MockTruncItem> items(hdr.count);
            if (hdr.count > 0u) {
                assert(reader.read_exact(items.data(), hdr.count * sizeof(MockTruncItem)));
            }
            apply_trunc(items, has_fork, fc);
            return;
        }
        if (hdr.op == MOP_DRAFT) {
            const int32_t B = static_cast<int32_t>(hdr.count);
            const int32_t K = static_cast<int32_t>(hdr.flags & 0xFFFFu);
            std::vector<int32_t> sids(static_cast<size_t>(B));
            assert(reader.read_exact(sids.data(), static_cast<size_t>(B) * sizeof(int32_t)));
            std::vector<MockTruncItem> items;
            bool has_tf = false;
            MockForkCmd tf{};
            if ((hdr.flags & kMockDraftInlineTrunc) != 0u) {
                assert((ds41::ctrl::CoalescedTruncateState<MockTruncItem, MockForkCmd>::read_inline_trailer(
                    reader, items, has_tf, tf, 64u)));
                apply_trunc(items, has_tf, tf);
            }
            log.push_back({4u, B, K, sids[0]});
            return;
        }
        if (hdr.op == MOP_FWD) {
            const int32_t M = static_cast<int32_t>(hdr.count);
            std::vector<int32_t> sids(static_cast<size_t>(M));
            assert(reader.read_exact(sids.data(), static_cast<size_t>(M) * sizeof(int32_t)));
            MockForkCmd pf{};
            const bool has_pf = (hdr.flags & kMockFwdPrepareFork) != 0u;
            if (has_pf) assert(reader.read_exact(&pf, sizeof(pf)));
            std::vector<MockTruncItem> items;
            bool has_tf = false;
            MockForkCmd tf{};
            if ((hdr.flags & kMockFwdInlineTrunc) != 0u) {
                assert((ds41::ctrl::CoalescedTruncateState<MockTruncItem, MockForkCmd>::read_inline_trailer(
                    reader, items, has_tf, tf, 64u)));
                apply_trunc(items, has_tf, tf);
            }
            if (has_pf) {
                log.push_back({3u, pf.src_slot, pf.base_pos, pf.fork_slot[0]});
            }
            log.push_back({5u, M, static_cast<int32_t>(hdr.aux), sids[0]});
            return;
        }
        assert(false && "Unknown op");
    }

    // Drains all currently queued RDMA/TCP packets in strict FIFO order (mirroring worker_poll_cmd)
    void drain_all() {
        struct BufReader {
            ds41::ctrl::CtrlRxBuffer& b;
            bool read_exact(void* dst, size_t n) noexcept { return b.read_buffered_only(dst, n); }
        };
        for (;;) {
            const uint32_t idx = ds41::ctrl::rdma_ctrl_slot_index(sync.rdma_rx_seq);
            if (rdma_valid[idx] != 0u) {
                const auto pkt = rdma_ring[idx];
                rdma_valid[idx] = 0u;
                bool send_ack = false;
                sync.on_rdma_consumed(&send_ack);
                if (send_ack) sync_acks_sent++;
                ds41::ctrl::SliceByteReader r(pkt.data(), pkt.size());
                MockWireHdr hdr{};
                assert(r.read_exact(&hdr, sizeof(hdr)));
                parse_and_exec(hdr, r);
                continue;
            }
            if (sync.can_read_tcp() && tcp_rx.has_buffered()) {
                BufReader r{tcp_rx};
                MockWireHdr hdr{};
                assert(r.read_exact(&hdr, sizeof(hdr)));
                assert(hdr.magic == kMockMagic);
                if (hdr.op == MOP_TCP_SYNC) {
                    bool send_ack = false;
                    (void)sync.on_tcp_sync_marker(hdr.count, (hdr.flags & 1u) != 0u, &send_ack);
                    if (send_ack) sync_acks_sent++;
                    continue;
                }
                parse_and_exec(hdr, r);
                continue;
            }
            break;
        }
    }
};

void test_multirank_ctrl_coalescing_harness() {
    using namespace ds41::ctrl;

    assert(parse_ctrl_coalesce_trunc_str(nullptr) == true);
    assert(parse_ctrl_coalesce_trunc_str("1") == true);
    assert(parse_ctrl_coalesce_trunc_str("0") == false);
    assert(parse_ctrl_coalesce_trunc_str("off") == false);

    // Fail-closed predicate checks
    assert(should_defer_truncate_broadcast(true, 4, false, false, false, false, false) == true);
    assert(should_defer_truncate_broadcast(false, 4, false, false, false, false, false) == false);
    assert(should_defer_truncate_broadcast(true, 0, false, false, false, false, false) == false);  // idle
    assert(should_defer_truncate_broadcast(true, 4, true, false, false, false, false) == false);   // finished
    assert(should_defer_truncate_broadcast(true, 4, false, true, false, false, false) == false);   // pending finish_ids
    assert(should_defer_truncate_broadcast(true, 4, false, false, true, false, false) == false);   // cancelled
    assert(should_defer_truncate_broadcast(true, 4, false, false, false, true, false) == false);   // pending prefill
    assert(should_defer_truncate_broadcast(true, 4, false, false, false, false, true) == false);   // exact prefix hit

    // Full 4-Rank Mock Cluster (Rank 0 + Workers 1..3)
    MockWorkerRank workers[3];
    std::vector<MockEvent> rank0_log;
    CoalescedTruncateState<MockTruncItem, MockForkCmd> pending_trunc;
    uint32_t rdma_tx_seq = 0u;
    uint32_t unacked_rdma = 0u;
    uint64_t total_pkts_sent = 0u;
    uint64_t coalesced_count = 0u;
    uint64_t flushed_count = 0u;

    auto send_packet = [&](const uint8_t* data, size_t len, bool force_tcp = false) {
        total_pkts_sent++;
        const CtrlSendPlan plan = plan_ctrl_send(RdmaCtrlState::ActiveHealthy, len, unacked_rdma, force_tcp);
        if (plan.use_rdma) {
            if (plan.need_credit_sync_ack) {
                MockWireHdr shdr{kMockMagic, MOP_TCP_SYNC, rdma_tx_seq, 1u, 0u};
                for (auto& w : workers) {
                    w.deliver_tcp(reinterpret_cast<const uint8_t*>(&shdr), sizeof(shdr));
                    w.drain_all();
                }
                unacked_rdma = 0u;
            }
            for (auto& w : workers) {
                w.deliver_rdma(rdma_tx_seq, data, len);
            }
            ++rdma_tx_seq;
            ++unacked_rdma;
        } else {
            if (plan.prepend_tcp_sync) {
                MockWireHdr shdr{kMockMagic, MOP_TCP_SYNC, rdma_tx_seq, 0u, 0u};
                for (auto& w : workers) {
                    w.deliver_tcp(reinterpret_cast<const uint8_t*>(&shdr), sizeof(shdr));
                }
            }
            for (auto& w : workers) {
                w.deliver_tcp(data, len);
            }
        }
    };

    auto flush_pending = [&]() {
        if (!pending_trunc.has_pending()) return;
        flushed_count++;
        const bool has_f = pending_trunc.has_fork;
        const size_t ib = pending_trunc.items.size() * sizeof(MockTruncItem);
        const size_t fb = has_f ? sizeof(MockForkCmd) : 0u;
        MockWireHdr hdr{kMockMagic, MOP_TRUNC, static_cast<uint32_t>(pending_trunc.items.size()),
                        has_f ? 1u : 0u, 0u};
        std::vector<uint8_t> buf(sizeof(hdr) + fb + ib);
        uint8_t* p = buf.data();
        std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
        if (has_f) { std::memcpy(p, &pending_trunc.fork_cmd, sizeof(MockForkCmd)); p += sizeof(MockForkCmd); }
        if (ib > 0u) std::memcpy(p, pending_trunc.items.data(), ib);
        pending_trunc.clear();
        send_packet(buf.data(), buf.size());
    };

    auto rank0_apply_trunc_local = [&](const std::vector<MockTruncItem>& items, const MockForkCmd* fc) {
        if (fc) rank0_log.push_back({1u, fc->src_slot, fc->base_pos, fc->winner_idx});
        for (const auto& it : items) rank0_log.push_back({2u, it.slot_id, it.new_len, it.tap_batch_row});
    };

    auto bcast_draft = [&](int32_t B, int32_t K, int32_t s0) {
        const bool has_it = pending_trunc.has_pending();
        const uint32_t flags = (static_cast<uint32_t>(K) & 0xFFFFu) | (has_it ? kMockDraftInlineTrunc : 0u);
        MockWireHdr hdr{kMockMagic, MOP_DRAFT, static_cast<uint32_t>(B), flags, 0u};
        std::vector<int32_t> sids(static_cast<size_t>(B), s0);
        const size_t tb = has_it ? pending_trunc.inline_payload_bytes() : 0u;
        std::vector<uint8_t> buf(sizeof(hdr) + sids.size() * sizeof(int32_t) + tb);
        uint8_t* p = buf.data();
        std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
        std::memcpy(p, sids.data(), sids.size() * sizeof(int32_t)); p += sids.size() * sizeof(int32_t);
        if (has_it) {
            p += pending_trunc.write_inline_trailer(p);
            pending_trunc.clear();
            coalesced_count++;
        }
        send_packet(buf.data(), buf.size());
        rank0_log.push_back({4u, B, K, s0});
    };

    auto bcast_fwd = [&](int32_t M, int32_t tag, int32_t s0, const MockForkCmd* prep_fork, bool force_tcp = false) {
        const bool has_pf = (prep_fork != nullptr);
        const bool has_it = pending_trunc.has_pending();
        const uint32_t flags = (has_pf ? kMockFwdPrepareFork : 0u) | (has_it ? kMockFwdInlineTrunc : 0u);
        MockWireHdr hdr{kMockMagic, MOP_FWD, static_cast<uint32_t>(M), flags, static_cast<uint32_t>(tag)};
        std::vector<int32_t> sids(static_cast<size_t>(M), s0);
        const size_t pfb = has_pf ? sizeof(MockForkCmd) : 0u;
        const size_t tb  = has_it ? pending_trunc.inline_payload_bytes() : 0u;
        std::vector<uint8_t> buf(sizeof(hdr) + sids.size() * sizeof(int32_t) + pfb + tb);
        uint8_t* p = buf.data();
        std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
        std::memcpy(p, sids.data(), sids.size() * sizeof(int32_t)); p += sids.size() * sizeof(int32_t);
        if (has_pf) { std::memcpy(p, prep_fork, sizeof(MockForkCmd)); p += sizeof(MockForkCmd); }
        if (has_it) {
            p += pending_trunc.write_inline_trailer(p);
            pending_trunc.clear();
            coalesced_count++;
        }
        send_packet(buf.data(), buf.size(), force_tcp);
        if (has_pf) rank0_log.push_back({3u, prep_fork->src_slot, prep_fork->base_pos, prep_fork->fork_slot[0]});
        rank0_log.push_back({5u, M, tag, s0});
    };

    auto bcast_non_piggy = [&](MockOp op, int32_t a, int32_t b, int32_t c) {
        flush_pending(); // FAIL-CLOSED automatic flush!
        MockWireHdr hdr{kMockMagic, op, static_cast<uint32_t>(a), static_cast<uint32_t>(b), 0u};
        if (op == MOP_ADOPT) {
            std::vector<uint8_t> buf(sizeof(hdr) + sizeof(int32_t));
            std::memcpy(buf.data(), &hdr, sizeof(hdr));
            std::memcpy(buf.data() + sizeof(hdr), &c, sizeof(int32_t));
            send_packet(buf.data(), buf.size());
            rank0_log.push_back({8u, a, b, c});
        } else {
            send_packet(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
            if (op == MOP_RESET) rank0_log.push_back({6u, a, 0, 0});
            else if (op == MOP_CKPT) rank0_log.push_back({7u, a, b, 0});
            else if (op == MOP_EVICT) rank0_log.push_back({9u, a, 0, 0});
        }
    };

    auto note_collective_sync = [&]() {
        // Real 4-rank collectives block Rank 0 until all workers have consumed the command!
        for (auto& w : workers) w.drain_all();
        unacked_rdma = 0u;
    };

    // Run 1,200 randomized multi-step transitions exercising ALL paths!
    std::mt19937 rng(0x27DC0A1Eu);
    for (int step = 0; step < 1200; ++step) {
        const uint32_t mode = rng() % 100u;
        const int32_t B = static_cast<int32_t>(rng() % 16u) + 1;

        if (mode < 70u) {
            // Steady-state speculative decode: DRAFT -> FWD -> deferred TRUNC
            bcast_draft(B, 5, step % 16);
            note_collective_sync();
            const bool use_prep_fork = (B == 1 && (step % 3 == 0));
            MockForkCmd pf{};
            pf.src_slot = 0; pf.base_pos = 100 + step; pf.num_forks = 1; pf.fork_slot[0] = 15;
            bcast_fwd(B * 4, step, step % 16, use_prep_fork ? &pf : nullptr);
            note_collective_sync();

            std::vector<MockTruncItem> items;
            for (int i = 0; i < B; ++i) {
                items.push_back({i, 100 + step + i, i * 4, i * 4, 100 + step});
            }
            MockForkCmd ff{};
            ff.src_slot = 0; ff.base_pos = 100 + step; ff.num_forks = 1; ff.winner_idx = (step & 1) ? 0 : -1;
            const MockForkCmd* ff_ptr = use_prep_fork ? &ff : nullptr;
            rank0_apply_trunc_local(items, ff_ptr);
            assert(pending_trunc.stage(items.data(), static_cast<int>(items.size()), ff_ptr));
        } else if (mode < 82u) {
            // Drafting skipped (CopyDraft-only or k=0): piggyback directly onto CMD_FORWARD!
            // Also test simultaneous prior finish_fork + next prepare_fork AND oversize TCP fallback!
            const bool use_prep_fork = ((step % 2) == 0);
            const bool oversize_tcp  = ((step % 4) == 0);
            MockForkCmd pf{};
            pf.src_slot = 2; pf.base_pos = 500 + step; pf.num_forks = 1; pf.fork_slot[0] = 14;
            bcast_fwd(oversize_tcp ? 1200 : B * 2, step, 2, use_prep_fork ? &pf : nullptr, oversize_tcp);
            note_collective_sync();

            std::vector<MockTruncItem> items = {{2, 502 + step, 1, 0, 500 + step}};
            rank0_apply_trunc_local(items, nullptr);
            assert(pending_trunc.stage(items.data(), 1, nullptr));
        } else if (mode < 88u) {
            // Prefill arrival: explicit fail-closed flush BEFORE prefill forward!
            flush_pending();
            bcast_fwd(2048, step, 3, nullptr, /*force_tcp=*/true);
            note_collective_sync();
        } else if (mode < 92u) {
            // EOS / Finish + park or reset
            bcast_non_piggy(MOP_CKPT, step % 16, 1, 0);
            bcast_non_piggy(MOP_RESET, step % 16, 0, 0);
        } else if (mode < 96u) {
            // Adopt / Evict parked slot
            bcast_non_piggy(MOP_EVICT, (step + 1) % 16, 0, 0);
            bcast_non_piggy(MOP_ADOPT, (step + 2) % 16, 0, 128 + (step % 64));
        } else {
            // Cancel / Idle wait: explicit fail-closed flush!
            flush_pending();
        }

        // Periodically drain workers (also tests multi-packet queuing across RDMA+TCP!)
        if ((step % 5) == 0) {
            for (auto& w : workers) w.drain_all();
        }
    }

    // Test credit-window drain (> 48 non-collective commands without collective sync!)
    for (int i = 0; i < 60; ++i) {
        bcast_non_piggy(MOP_RESET, i % 16, 0, 0);
    }

    // Fail-closed shutdown: flushes any pending truncate before CMD_SHUTDOWN!
    flush_pending();
    MockWireHdr shdr{kMockMagic, MOP_SHUTDOWN, 0u, 0u, 0u};
    send_packet(reinterpret_cast<const uint8_t*>(&shdr), sizeof(shdr), /*force_tcp=*/true);
    rank0_log.push_back({10u, 0, 0, 0});

    for (auto& w : workers) {
        w.drain_all();
        assert(w.shutdown_seen);
        assert(w.sync_acks_sent >= 1u); // credit window barrier exercised!
        assert(w.log.size() == rank0_log.size());
        for (size_t i = 0; i < rank0_log.size(); ++i) {
            assert(w.log[i] == rank0_log[i]);
        }
    }
    assert(!pending_trunc.has_pending());
    assert(coalesced_count >= 750u);
    assert(flushed_count >= 50u);

    std::printf(
        "[PASS] test_multirank_ctrl_coalescing_harness (4 ranks x %zu canonical events 100%% identical; coalesced=%llu, fail-closed flushed=%llu, total_pkts=%llu)\n",
        rank0_log.size(),
        static_cast<unsigned long long>(coalesced_count),
        static_cast<unsigned long long>(flushed_count),
        static_cast<unsigned long long>(total_pkts_sent));
}

} // namespace

// Both passes must read the same lead cap from one value (a cap above 256 used to apply to the verify
// budget only).
static void test_lead_cutoff_has_one_parser() {
    using Budget = ds41::GlobalScoredPrefixBudget;
    const struct { const char* value; int want; } cases[] = {
        {"", 0}, {"0", 0}, {"16", 16}, {"256", 256}, {"257", 257}, {"100000", 100000}, {" 8 ", 8},
        {"99999999999999", std::numeric_limits<int>::max()}, {"-5", 0}, {"12xyz", 0}, {"x", 0}};
    for (const auto& c : cases) {
        setenv("DS41_B18_LEAD_CUTOFF", c.value, 1);
        const int pre = ds41::predraft_p27d::StragglerLeadParams::from_env().lead_cutoff;
        const int budget = Budget::parse_env_straggler_config().lead_cutoff;
        if (pre != c.want || budget != c.want) {
            std::fprintf(stderr, "FAIL lead cutoff '%s': pre-draft %d, budget %d, want %d\n", c.value, pre, budget, c.want);
            std::abort();
        }
    }
    unsetenv("DS41_B18_LEAD_CUTOFF");
    std::printf("[PASS] test_lead_cutoff_has_one_parser\n");
}

int main() {
    test_lead_cutoff_has_one_parser();
    test_level1_predraft_compaction();
    test_level3_c16_short_blk_and_binv();
    test_blk_by_chats();
    test_svd_candidate_union_host();
    test_multirank_ctrl_coalescing_harness();
    std::printf("ALL PASS 27D HOST TESTS PASSED!\n");
    return 0;
}
