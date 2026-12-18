#include "ds41_config.h"
#include "ds41_cpu_ref.hpp"
#include "ds41_kv_state.hpp"
#include "ds41_sampler.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

static void test_sampler_no_inf_topp1() {
    // Regression test for Pico/dsgb10 bug: T>0, top_p=1.0 sampled random token ~0.77% of steps.
    // Give token 7 a decisive logit (+30.0 vs -10.0 everywhere else): at T=1.0, top_p=1.0,
    // P(not token 7) < 1e-13. Any +inf Gumbel bug would corrupt ~770/100,000 draws!
    const int V = 256;
    std::vector<float> logits(V, -10.0f);
    logits[7] = 30.0f;
    ds41::SampleParams sp{123456789ULL, 1.0f, 1.0f, 0};
    for (uint64_t pos = 0; pos < 50000; ++pos) {
        int32_t tok = ds41::sample_token_exact(logits.data(), V, pos, sp);
        REQUIRE(tok == 7);
    }

    // Statistical sanity: 4 equal logits at T=1.0, top_p=1.0 -> near uniform 25% each
    float eq[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int counts[4] = {0, 0, 0, 0};
    for (uint64_t pos = 0; pos < 40000; ++pos) {
        int32_t t = ds41::sample_token_exact(eq, 4, pos, sp);
        REQUIRE(t >= 0 && t < 4);
        counts[t]++;
    }
    for (int i = 0; i < 4; ++i) {
        REQUIRE(counts[i] > 9400 && counts[i] < 10600);
    }

    // Canonical tie-break in greedy mode: lowest token_id wins
    float tie_logits[4] = {5.0f, 5.0f, 5.0f, 5.0f};
    ds41::SampleParams greedy{0, 0.0f, 1.0f, 0};
    REQUIRE(ds41::sample_token_exact(tie_logits, 4, 0, greedy) == 0);

    // Deterministic cross-call check (known golden draw)
    double g0 = ds41::Philox4x32::gumbel_f64(42ULL, 100ULL, 129271u);
    REQUIRE(std::isfinite(g0));
    REQUIRE(g0 == ds41::Philox4x32::gumbel_f64(42ULL, 100ULL, 129271u));
    std::printf("[PASS] test_sampler_no_inf_topp1 (50k draws, 0 +inf corruptions)\n");
}

static void test_kv_2to1_pending_carry_rollback() {
    ds41::CedKvStateMachine kv_fresh;
    ds41::CedKvStateMachine kv_spec;

    // Prefill 17 tokens (ODD length -> pending_carry = true on layers 2, 8, 14!)
    for (int i = 0; i < 17; ++i) {
        uint64_t fp = static_cast<uint64_t>(i + 100) * 1315423911ULL;
        kv_fresh.append_token(i + 10, fp);
        kv_spec.append_token(i + 10, fp);
    }
    REQUIRE(kv_spec.check_invariants());
    REQUIRE(kv_spec.source(0).slots.size() == 8 && kv_spec.source(0).has_pending);
    REQUIRE(kv_spec.source(3).slots.size() == 17 && !kv_spec.source(3).has_pending);

    // Simulate speculative drafting of 6 tokens, partial accept of 3 (still even: 17+3=20),
    // then rollback to 17, then re-accept 3 -> MUST match fresh bit-for-bit!
    auto snap17 = kv_spec.snapshot();
    for (int d = 0; d < 6; ++d) {
        kv_spec.append_token(500 + d, static_cast<uint64_t>(999 + d));
    }
    REQUIRE(kv_spec.check_invariants());
    kv_spec.rollback(snap17);
    REQUIRE(kv_spec.check_invariants());
    REQUIRE(kv_spec.state_digest() == kv_fresh.state_digest());

    // Now commit 5 real tokens (17 -> 22, crossing multiple 2:1 boundaries)
    for (int d = 0; d < 5; ++d) {
        uint64_t fp = static_cast<uint64_t>(700 + d) * 2654435761ULL;
        kv_fresh.append_token(1000 + d, fp);
        kv_spec.append_token(1000 + d, fp);
    }
    REQUIRE(kv_spec.check_invariants());
    REQUIRE(kv_spec.state_digest() == kv_fresh.state_digest());

    // REUSE_EXACT boundary alignment test: odd prefix 201 -> snaps back to even 200 - 128 = 72
    REQUIRE(ds41::CedKvStateMachine::reuse_exact_replay_start(201) == 72);
    REQUIRE(ds41::CedKvStateMachine::reuse_exact_replay_start(200) == 72);
    REQUIRE(ds41::CedKvStateMachine::reuse_exact_replay_start(5) == 0);

    // Audit regression: sibling-branch snapshot from prior lineage_gen_id must throw.
    auto root_snap = kv_spec.snapshot();
    kv_spec.append_token(3001, 111ULL);
    auto stale_branch_snap = kv_spec.snapshot();
    kv_spec.rollback(root_snap);          // increments lineage_gen_id!
    kv_spec.append_token(4001, 222ULL);   // same length as stale_branch_snap, different lineage!
    bool caught_stale = false;
    try {
        kv_spec.rollback(stale_branch_snap);
    } catch (const std::runtime_error&) {
        caught_stale = true;
    }
    REQUIRE(caught_stale);
    std::printf("[PASS] test_kv_2to1_pending_carry_rollback (+ stale lineage_gen_id guard)\n");
}

static void test_skeleton_sam_baker_renaming() {
    // Fixed immutable literal syntax tokens: 10="<invoke>", 11="param", 12="=", 13="</invoke>", 14="\n"
    // Parameter tokens: first call uses var 901, second call uses 902, third call uses 903!
    std::unordered_set<int32_t> fixed_lits = {10, 11, 12, 13, 14};
    std::vector<int32_t> hist = {
        10, 11, 12, 901, 11, 12, 901, 13, 14, 10, 11, 12, 13, 14,
        10, 11, 12, 902, 11, 12, 902, 13, 14, 10, 11, 12, 13, 14,
        10, 11, 12, 903, 11, 12, 903, 13, 14, 10, 11, 12, 13, 14
    };
    ds41::SkeletonSamIndex sam(fixed_lits);
    // O(1) incremental indexing (no full rebuild needed!)
    sam.append_tokens(hist.data(), hist.size());

    // Now DSpark drafts the start of a NEW parallel tool call with brand-new identifier 999:
    // [10, 11, 12, 999, 11, 12, 999, 13] -> Skeleton SAM predicts [14, 10, 11, 12, 13]!
    std::vector<int32_t> dspark_tail = {10, 11, 12, 999, 11, 12, 999, 13};
    auto ext = sam.extend_chain(dspark_tail, 5);
    REQUIRE(ext.size() == 5);
    REQUIRE(ext[0] == 14 && ext[1] == 10 && ext[2] == 11 && ext[3] == 12 && ext[4] == 13);

    // Also test renaming IN the continuation itself!
    std::vector<int32_t> dspark_tail2 = {14, 10, 11, 12, 999};
    auto ext2 = sam.extend_chain(dspark_tail2, 4);
    REQUIRE(ext2.size() == 4);
    REQUIRE(ext2[0] == 11 && ext2[1] == 12 && ext2[2] == 999 && ext2[3] == 13);

    // Safety rule: stop immediately on unmapped non-literal (do not emit unmapped token 777).
    std::vector<int32_t> hist_unmapped = {10, 11, 12, 801, 11, 12, 777, 13, 14};
    ds41::SkeletonSamIndex sam2(fixed_lits);
    sam2.append_tokens(hist_unmapped.data(), hist_unmapped.size());
    std::vector<int32_t> q_unmapped = {10, 11, 12, 999, 11};
    auto ext_stop = sam2.extend_chain(q_unmapped, 4);
    REQUIRE(ext_stop.size() == 1 && ext_stop[0] == 12); // stopped right before unmapped 777!

    // Prose 2nd-branch SAM fork at first low-confidence depth (0 ms extra DSpark cost).
    std::vector<int32_t> committed = {14, 10, 11, 12, 999};
    std::vector<int32_t> dspark_toks = {11, 12, 888, 13, 14}; // depth 2 has wrong token 888 w/ low conf!
    std::vector<float>   dspark_conf = {0.95f, 0.90f, 0.35f, 0.40f, 0.30f};
    auto fork = sam.fork_prose_branch(committed, dspark_toks, dspark_conf, 0.55f, 3);
    REQUIRE(fork.fork_depth == 2);
    REQUIRE(!fork.alt_suffix.empty() && fork.alt_suffix[0] == 999 && fork.alt_suffix[1] == 13);
    std::printf("[PASS] test_skeleton_sam_baker_renaming (+ O(1) index, unmapped-stop, prose 2nd-branch fork!)\n");
}

static void test_certified_csa2_zero_diffs() {
    // 4096 tokens organized in 64 sub-pages of 64 tokens each (clustered topics -> high pruning)
    const int N = 4096, D = 32, SUB = 64, TOPK = 64;
    std::mt19937 rng(20261214);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::vector<float> keys(static_cast<size_t>(N) * D);
    for (int sp = 0; sp < N / SUB; ++sp) {
        std::vector<float> topic(D);
        for (int d = 0; d < D; ++d) topic[d] = (sp == 7 || sp == 42) ? 2.5f : nd(rng);
        for (int j = 0; j < SUB; ++j) {
            int pos = sp * SUB + j;
            for (int d = 0; d < D; ++d) keys[pos * D + d] = topic[d] + nd(rng) * 0.25f;
        }
    }
    // Inject exact adversarial ties in sub-page 7
    for (int d = 0; d < D; ++d) keys[(7 * SUB + 1) * D + d] = keys[(7 * SUB + 0) * D + d];

    std::vector<ds41::Csa2SubPageCert> certs;
    for (int sp = 0; sp < N / SUB; ++sp) {
        // Mark the final sub-page as unfinalized (open streaming page) -> MUST NEVER be pruned!
        bool is_finalized = (sp != (N / SUB - 1));
        certs.push_back(ds41::Csa2SubPageCert::build(keys.data() + sp * SUB * D, sp * SUB, SUB, D, is_finalized));
    }

    std::vector<float> q(D, 1.0f);
    int32_t pruned = 0;
    auto fast_ids = ds41::certified_csa2_topk(keys.data(), N, D, certs, q.data(), TOPK, &pruned);

    // Exhaustive brute-force canonical reference using exact FP32 GPU-matched dot order
    std::vector<std::pair<float, int32_t>> ref;
    for (int i = 0; i < N; ++i) {
        float dot = ds41::dot_fp32_exact(q.data(), keys.data() + static_cast<size_t>(i) * D, D);
        ref.push_back({dot, i});
    }
    std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    REQUIRE(static_cast<int>(fast_ids.size()) == TOPK);
    for (int k = 0; k < TOPK; ++k) {
        REQUIRE(fast_ids[k] == ref[k].second);
    }
    REQUIRE(pruned >= 50 && pruned <= 61); // unfinalized last sub-page never pruned!
    // Confirm unfinalized sub-page upper_bound is +inf
    REQUIRE(std::isinf(certs.back().upper_bound(q.data(), 10.0f, D)));
    std::printf("[PASS] test_certified_csa2_zero_diffs (0/%d diffs, Higham bound, pruned %d/63 finalized sub-pages)\n", TOPK, pruned);
}

static void test_scheduler_and_ram_voter() {
    std::vector<ds41::ActiveStreamBid> bids = {
        {101, 0, 0.30f, 6, 100},
        {102, 1, 0.95f, 8, 100},
        {103, 2, 0.90f, 8, 100},
        {104, 3, 0.35f, 6, 100},
    };
    auto a1 = ds41::allocate_rows_confidence_auction(bids, 16);
    // Shuffled input order must yield identical rank-invariant output!
    std::reverse(bids.begin(), bids.end());
    auto a2 = ds41::allocate_rows_confidence_auction(bids, 16);
    REQUIRE(a1.size() == a2.size());
    for (size_t i = 0; i < a1.size(); ++i) {
        REQUIRE(a1[i].request_id == a2[i].request_id && a1[i].rows == a2[i].rows);
    }
    // High-confidence streams (102, 103) must receive strictly more rows than low-confidence (101, 104)
    REQUIRE(a1[1].rows > a1[0].rows);
    REQUIRE(a1[2].rows > a1[3].rows);

    // Audit regression #1: hard budget cap when active streams > total_row_budget
    auto capped = ds41::allocate_rows_confidence_auction(bids, 2);
    REQUIRE(capped.size() == 2);
    REQUIRE(capped[0].request_id == 101 && capped[0].rows == 1);
    REQUIRE(capped[1].request_id == 102 && capped[1].rows == 1);

    // Audit regression #2: Dinkelbach optimal GB10 cutoff stops low-conf stream early
    std::vector<ds41::ActiveStreamBid> low_bid = {{200, 0, 0.20f, 6, 100}};
    auto low_alloc = ds41::allocate_rows_confidence_auction(low_bid, 16, 0.10);
    REQUIRE(low_alloc.size() == 1 && low_alloc[0].rows == 2); // 0.2^1=0.2>0.10 ok, 0.2^2=0.04<=0.10 stop!
    auto dink_alloc = ds41::allocate_rows_confidence_auction(low_bid, 16); // default 0.28 cutoff -> 1 row!
    REQUIRE(dink_alloc.size() == 1 && dink_alloc[0].rows == 1);

    // Dinkelbach C1 adaptive-K controller + K=0 high-entropy skip
    float prose_surv[5] = {0.72f, 0.51f, 0.36f, 0.24f, 0.15f};
    auto d1 = ds41::dinkelbach_select_c1_rows(prose_surv, 5, 0.090, 1.5f, false);
    REQUIRE(!d1.skip_dspark && d1.verify_rows == 4); // cuts off at j=3 (0.24 <= 0.288)!
    auto d_skip = ds41::dinkelbach_select_c1_rows(prose_surv, 5, 0.090, 5.2f, false);
    REQUIRE(d_skip.skip_dspark && d_skip.verify_rows == 1); // high entropy -> skip DSpark (-2.95ms)!

    // Target-Logit Recycler + Strictly-Causal CED L20 Pruning
    ds41::TargetLogitRecycler rec(1024);
    rec.record(100, 200, 300, 0.62f, 301, 0.31f);
    ds41::TargetLogitRecycler::Hint h;
    REQUIRE(rec.lookup(100, 200, h) && h.top1 == 300 && h.top2 == 301);
    float l20_causal[6] = {1.0f, 0.85f, 0.55f, 0.10f, 0.05f, 0.02f};
    REQUIRE(ds41::ced_l20_strictly_causal_keep_rows(l20_causal, 6, 0.090, 1.55) == 3); // drops rows 3..5 before L20..39!

    // Audit regression #3: traffic-invariant interleaved prefill
    // Turn 1: short prompts get dedicated micro-turn (do not alter long prompt's chunk boundary!)
    std::vector<ds41::PrefillQueueItem> pq = {
        {1, 32768, 32768},
        {2, 96, 96},
        {3, 128, 128},
    };
    auto pf_short = ds41::plan_interleaved_prefill(pq, 2048);
    REQUIRE(pf_short.size() == 2);
    REQUIRE(pf_short[0].request_id == 2 && pf_short[0].is_short && pf_short[0].chunk_tokens == 96);
    REQUIRE(pf_short[1].request_id == 3 && pf_short[1].is_short && pf_short[1].chunk_tokens == 128);
    // Turn 2: once shorts clear, long prompt gets exact traffic-invariant 2048-token chunk!
    std::vector<ds41::PrefillQueueItem> pq_long = {{1, 32768, 32768}};
    auto pf_long = ds41::plan_interleaved_prefill(pq_long, 2048);
    REQUIRE(pf_long.size() == 1 && !pf_long[0].is_short && pf_long[0].chunk_tokens == 2048);

    // Worst-rank RAM floor voter
    uint64_t avail_bad[4] = {120000, 120000, 120000, 100000};
    auto rv_bad = ds41::vote_cluster_ram_floor(avail_bad, 95000, 1500, 8192);
    REQUIRE(!rv_bad.can_boot);
    uint64_t avail_ok[4] = {120000, 120000, 120000, 118000};
    auto rv_ok = ds41::vote_cluster_ram_floor(avail_ok, 95000, 1500, 8192);
    REQUIRE(rv_ok.can_boot && rv_ok.admit_prefill_shared_rep);
    std::printf("[PASS] test_scheduler_and_ram_voter (+ hard cap, marginal stop, traffic-invariant prefill)\n");
}

static void test_cpu_ref_0ulp_wide_eq_narrow_and_scale_hybrid() {
    // 0. Audit regression: UE8M0 exp_byte == 0 MUST decode to 2^-127 (NOT 0.0!)
    REQUIRE(ds41::ref::decode_ue8m0(0u) == std::ldexp(1.0f, -127));
    REQUIRE(ds41::ref::decode_ue8m0(127u) == 1.0f);
    REQUIRE(ds41::ref::decode_ue8m0(255u) == 0.0f);

    // 1. Exhaustive hybrid 1-bit / 2-bit / raw UE8M0 scale round-trip
    const int ROWS = 72, COLS = 160;
    std::vector<uint8_t> raw(ROWS * COLS);
    for (int r = 0; r < ROWS; ++r) {
        for (int c = 0; c < COLS; ++c) {
            if (r < 40) raw[r * COLS + c] = static_cast<uint8_t>(120 + ((r + c) & 1));         // 1-bit
            else if (r == 40) raw[r * COLS + c] = static_cast<uint8_t>(254 + (c & 1));         // 1-bit edge max
            else if (r == 41) raw[r * COLS + c] = static_cast<uint8_t>(0 + (c & 1));           // 1-bit edge 0
            else if (r < 62) raw[r * COLS + c] = static_cast<uint8_t>(121 + ((r + c) & 3));    // 2-bit (span=3)
            else raw[r * COLS + c] = static_cast<uint8_t>((r * 7 + c * 13) % 256);             // raw fallback
        }
    }
    auto enc = ds41::ref::encode_ue8m0_scales_hybrid(raw.data(), ROWS, COLS);
    REQUIRE(enc.coded_1bit_rows == 42 && enc.coded_2bit_rows == 20 && enc.raw_rows == 10);
    auto dec = ds41::ref::decode_ue8m0_scales_hybrid(enc.bytes.data(), enc.bytes.size(), ROWS, COLS);
    REQUIRE(dec == raw);

    // 2. Sinkhorn-20 doubly-stochastic check (every row & col sums to 1.0)
    float logits16[16];
    for (int i = 0; i < 16; ++i) logits16[i] = 0.25f * static_cast<float>((i * 5) % 11 - 5);
    float ds16[16];
    ds41::ref::mhc_sinkhorn20(logits16, ds16);
    for (int r = 0; r < 4; ++r) {
        float rs = ds16[r * 4] + ds16[r * 4 + 1] + ds16[r * 4 + 2] + ds16[r * 4 + 3];
        float cs = ds16[r] + ds16[4 + r] + ds16[8 + r] + ds16[12 + r];
        REQUIRE(std::fabs(rs - 1.0f) < 1e-4f);
        REQUIRE(std::fabs(cs - 1.0f) < 1e-4f);
    }

    // 3. Bit-exact 0-ULP wide (M=16) == narrow (M=1) MXFP4 MoE forward!
    const int M = 16, E = 12, H = 64, I = 32, TOPK = 6;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::vector<float> hidden(M * H), gw(E * H), gb(E);
    for (auto& x : hidden) x = uf(rng);
    for (auto& x : gw) x = uf(rng) * 0.2f;
    for (auto& x : gb) x = uf(rng) * 0.05f;

    std::vector<uint8_t> pw1(E * I * (H / 2)), sw1(E * I * (H / 32));
    std::vector<uint8_t> pw3(E * I * (H / 2)), sw3(E * I * (H / 32));
    std::vector<uint8_t> pw2(E * H * (I / 2)), sw2(E * H * (I / 32));
    for (auto& b : pw1) b = static_cast<uint8_t>(rng());
    for (auto& b : pw3) b = static_cast<uint8_t>(rng());
    for (auto& b : pw2) b = static_cast<uint8_t>(rng());
    for (auto& b : sw1) b = static_cast<uint8_t>(122 + (rng() & 1));
    for (auto& b : sw3) b = static_cast<uint8_t>(122 + (rng() & 1));
    for (auto& b : sw2) b = static_cast<uint8_t>(122 + (rng() & 1));

    std::vector<float> out_wide(M * H, 0.0f);
    ds41::ref::moe_mxfp4_forward_0ulp(
        hidden.data(), gw.data(), gb.data(),
        pw1.data(), sw1.data(), pw3.data(), sw3.data(), pw2.data(), sw2.data(),
        M, E, H, I, TOPK, out_wide.data()
    );

    for (int m = 0; m < M; ++m) {
        std::vector<float> out_narrow(H, 0.0f);
        ds41::ref::moe_mxfp4_forward_0ulp(
            hidden.data() + m * H, gw.data(), gb.data(),
            pw1.data(), sw1.data(), pw3.data(), sw3.data(), pw2.data(), sw2.data(),
            1, E, H, I, TOPK, out_narrow.data()
        );
        // Exact bitwise equality (0 ULP!)
        REQUIRE(std::memcmp(out_wide.data() + m * H, out_narrow.data(), H * sizeof(float)) == 0);
    }
    std::printf("[PASS] test_cpu_ref_0ulp_wide_eq_narrow_and_scale_hybrid (0 ULP exact + hybrid 1b/2b/raw!)\n");
}

static void test_coupled_gumbel_mlp_and_copy_prediction() {
    using namespace ds41;
    // 1. Gumbel-Max coupled drafting boosts agreement with exact target sampler at T=1.0!
    constexpr int V = 64;
    float target_logits[V], draft_logits[V];
    for (int i = 0; i < V; ++i) {
        target_logits[i] = (i < 5) ? (3.0f - 0.25f * i) : -2.0f;
        draft_logits[i]  = target_logits[i] + ((i % 2 == 0) ? 0.1f : -0.1f);
    }
    SampleParams sp{1337ULL, 1.0f, 1.0f, 0};
    int coupled_hits = 0, uncoupled_hits = 0;
    for (uint64_t pos = 0; pos < 1000; ++pos) {
        int32_t t_tok = sample_token_exact(target_logits, V, pos, sp);
        int32_t c_tok = sample_coupled_draft_token(draft_logits, V, pos, sp, 0.8);
        SampleParams sp_indep{99999ULL, 1.0f, 1.0f, 0};
        int32_t u_tok = sample_token_exact(draft_logits, V, pos, sp_indep);
        if (c_tok == t_tok) coupled_hits++;
        if (u_tok == t_tok) uncoupled_hits++;
    }
    REQUIRE(coupled_hits > uncoupled_hits + 200); // coupled Gumbel massively raises acceptance!

    // 2. 15-Scalar Confidence MLP Gate + Dynamic 5 -> 7 draft widening
    ConfidenceMlpGate15 gate;
    ConfidenceMlpGate15::DepthScalars sc[5] = {
        {2.5f, 3.0f, -0.05f}, {1.8f, 2.0f, -0.15f}, {0.5f, 0.8f, -0.6f},
        {-0.5f, 0.2f, -1.5f}, {-2.0f, 0.05f, -3.0f}
    };
    float probs[5];
    gate.evaluate(sc, probs);
    REQUIRE(probs[0] > 0.85f && probs[0] > probs[2] && probs[2] > probs[4]);
    REQUIRE(ConfidenceMlpGate15::dynamic_draft_block_size(5, 5) == 7);
    REQUIRE(ConfidenceMlpGate15::dynamic_draft_block_size(5, 3) == 5);

    // 3. 64-Row Copy & OpenAI `prediction` Drafter (8 -> 32 -> 64 + backoff)
    CopyPredictionDrafter copy;
    std::vector<int32_t> pred(100);
    for (int i = 0; i < 100; ++i) pred[i] = 1000 + i;
    copy.add_source_tokens(pred.data(), pred.size());
    std::vector<int32_t> tail = {1000, 1001, 1002, 1003};
    auto d1 = copy.propose_copy(tail);
    REQUIRE(d1.size() == 8 && d1[0] == 1004 && d1[7] == 1011);
    copy.record_outcome(8, 8);
    REQUIRE(copy.current_width() == 32);
    auto d2 = copy.propose_copy(tail);
    REQUIRE(d2.size() == 32 && d2[0] == 1004 && d2[31] == 1035);
    copy.record_outcome(32, 32);
    REQUIRE(copy.current_width() == 64);
    auto d3 = copy.propose_copy(tail);
    REQUIRE(d3.size() == 64 && d3[63] == 1067);
    // Reject triggers backoff & resets width to 8
    copy.record_outcome(64, 5);
    REQUIRE(copy.current_width() == 8);
    REQUIRE(copy.propose_copy(tail).empty()); // now requires 8-token match after miss!

    std::printf("[PASS] test_coupled_gumbel_mlp_and_copy_prediction (coupled=%d/1000 vs indep=%d/1000, 8->32->64 copy!)\n",
                coupled_hits, uncoupled_hits);
}

static void test_r3_markov_tree_ngram_and_byte_priced_market() {
    using namespace ds41;
    // 1. DSparkMarkovHead Depth-1 Conditional Tree Fork (0-ULP exact lossless verification)
    std::vector<int32_t> primary = {101, 102, 103, 104, 105};
    std::vector<float>   p1_low  = {0.55f, 0.90f, 0.85f, 0.80f, 0.70f}; // slot 0 borderline -> fork!
    std::vector<int32_t> alt     = {201, 202, 203, 204, 205};
    std::vector<int32_t> mnext   = {301, 302, 303, 304, 305};
    auto plan = MarkovConditionalTreeForker::build_plan(100, primary, p1_low, alt, mnext);
    REQUIRE(plan.verify_tokens.size() == 6);
    REQUIRE(plan.fork_pos == 0 && plan.alt_slot == 4 && plan.alt_next_slot == 5);
    REQUIRE(plan.verify_tokens[4] == 201 && plan.verify_tokens[5] == 301);
    // Suppose target rejects primary[0]=101 and picks alt=201, then accepts Markov continuation 301, then emits 999!
    std::vector<int32_t> target_sampled = {201, 0, 0, 0, 301, 999};
    auto acc = MarkovConditionalTreeForker::verify_exact_tree(plan, target_sampled);
    REQUIRE(acc.size() == 3 && acc[0] == 201 && acc[1] == 301 && acc[2] == 999);

    // High confidence -> linear chain (no fork)
    std::vector<float> p1_hi = {0.95f, 0.92f, 0.88f, 0.80f, 0.75f};
    auto plan_lin = MarkovConditionalTreeForker::build_plan(100, primary, p1_hi, alt, mnext);
    REQUIRE(plan_lin.fork_pos == -1 && plan_lin.verify_tokens.size() == 6);

    // 2. Online Per-Session N-Gram Drafter Bias
    OnlineSessionNgramBias nbias;
    std::vector<int32_t> seq = {10, 20, 30, 10, 20, 30, 10, 20, 40};
    nbias.observe_sequence(seq.data(), seq.size());
    float b30 = nbias.draft_logit_bias(10, 20, 30);
    float b40 = nbias.draft_logit_bias(10, 20, 40);
    float b99 = nbias.draft_logit_bias(10, 20, 99);
    REQUIRE(b30 > b40 && b40 > 0.0f && b99 == 0.0f);

    // 3. Byte-Priced Speculative Row Market (C1 + Global C16)
    int k_uncertain = BytePricedRowMarket::optimal_c1_draft_len({0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f});
    int k_confident = BytePricedRowMarket::optimal_c1_draft_len({0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f});
    REQUIRE(k_uncertain >= 1 && k_uncertain <= 4 && k_confident == 6);

    // C16 global market gives more draft rows to high-confidence requests than uncertain ones!
    std::vector<std::vector<float>> batch_p = {
        {0.96f, 0.95f, 0.94f, 0.92f}, // req 0: code/copy-like -> should get all 4 rows
        {0.40f, 0.40f, 0.40f, 0.40f}, // req 1: uncertain prose -> should get 0-1 rows
    };
    auto alloc = BytePricedRowMarket::allocate_batch_drafts(batch_p, 8);
    REQUIRE(alloc[0] > alloc[1] && alloc[0] == 4);

    // 4. Audit #3-1: 12 KiB (256-row, 16-row API compatible) In-Flight Router-Driven Branch Discontinuation
    RouterBranchDiscontinuer rbd;
    int32_t root_e[6] = {1, 2, 3, 4, 5, 6};
    int32_t free_b[6] = {1, 2, 3, 4, 5, 6};    // shares ALL experts -> dU = 0 (FREE!)
    int32_t cold_b[6] = {10, 11, 12, 13, 14, 15}; // 6 brand-new cold experts!
    rbd.record_row_top6(0, root_e);
    rbd.record_row_top6(1, free_b);
    rbd.record_row_top6(2, cold_b);
    REQUIRE(rbd.total_unique_experts() == 12);
    REQUIRE(rbd.marginal_experts(1u << 1) == 0);
    REQUIRE(rbd.marginal_experts(1u << 2) == 6);
    REQUIRE(rbd.should_keep_branch(1u << 1, 0.05f, 40));      // FREE -> always keep!
    REQUIRE(!rbd.should_keep_branch(1u << 2, 0.20f, 40));     // 6 cold experts (4.48 ms) vs 0.20 tok -> prune!
    REQUIRE(rbd.should_keep_branch(1u << 2, 0.90f, 40));      // high yield -> keep!

    // 5. Audit P1-15: Cross-request KV snapshot MUST be rejected even at identical lineage_gen_id!
    CedKvStateMachine kv_a, kv_b;
    kv_a.append_token(10, 111);
    kv_b.append_token(20, 222);
    auto snap_a = kv_a.snapshot();
    bool cross_rejected = false;
    try { kv_b.rollback(snap_a); } catch (const std::runtime_error&) { cross_rejected = true; }
    REQUIRE(cross_rejected);

    // 6. Audit #3-5: 256-row multi-occurrence CopyPredictionDrafter
    CopyPredictionDrafter copy256;
    std::vector<int32_t> big(400);
    for (int i = 0; i < 400; ++i) big[i] = 5000 + i;
    copy256.add_source_tokens(big.data(), big.size());
    std::vector<int32_t> t256 = {5000, 5001, 5002, 5003};
    for (int expected_w : {8, 32, 64, 128, 192, 256}) {
        auto prop = copy256.propose_copy(t256);
        REQUIRE(static_cast<int>(prop.size()) == expected_w);
        copy256.record_outcome(expected_w, expected_w);
    }

    std::printf("[PASS] test_r3_markov_tree_ngram_and_byte_priced_market (fork_acc=%zu, k_unc=%d vs k_conf=%d, alloc=[%d,%d], rbd=OK, copy256=OK)\n",
                acc.size(), k_uncertain, k_confident, alloc[0], alloc[1]);
}

static void test_v050_censored_tracker_cast_tree_and_clean_prefix_pass2() {
    using namespace ds41;

    // 1. Right-Censoring Kaplan-Meier / Per-Token Hazard Acceptance Tracker
    CensoredAcceptanceTracker tr_censored(0.90f, 1.0f, 1.0f);
    for (int step = 0; step < 20; ++step) {
        tr_censored.observe(1, 1); // right-censored at k=1 -> eff_rejections MUST NOT increase!
    }
    REQUIRE(tr_censored.eff_rejections() == 0.0f);
    REQUIRE(tr_censored.censored_streak() == 20u);
    REQUIRE(tr_censored.p_token() > 0.85f);

    // Post-starvation recovery: 5 rejections followed by 20 right-censored (1,1) steps recovers > 0.85!
    CensoredAcceptanceTracker tr_recover(0.90f, 1.0f, 1.0f);
    for (int i = 0; i < 5; ++i) tr_recover.observe(4, 0);
    float p_dipped = tr_recover.p_token();
    REQUIRE(p_dipped < 0.25f);
    for (int i = 0; i < 20; ++i) tr_recover.observe(1, 1);
    REQUIRE(tr_recover.p_token() > 0.85f);

    // Uncensored stream: proposed=4, accepted=1 (1 accept + 1 reject per step) converges near p_token ~ 0.50
    CensoredAcceptanceTracker tr_half(0.90f, 1.0f, 1.0f);
    for (int step = 0; step < 40; ++step) {
        tr_half.observe(4, 1);
    }
    REQUIRE(std::fabs(tr_half.p_token() - 0.50f) < 0.02f);
    REQUIRE(tr_half.censored_streak() == 0u);

    // Global C16 right-censoring allocator scales recovered stream back up instead of starving at k=1
    std::vector<CensoredAcceptanceTracker> batch_trackers = {tr_censored, tr_half};
    auto c16_alloc = BytePricedRowMarket::allocate_global_c16_censored(batch_trackers, 6, 16);
    REQUIRE(c16_alloc.size() == 2);
    REQUIRE(c16_alloc[0] >= 4 && c16_alloc[0] > c16_alloc[1]);
    auto c16_alloc_free = allocate_global_c16_censored(batch_trackers, 6, 16);
    REQUIRE(c16_alloc_free == c16_alloc);

    // 2. Cost-Aware SpecTree Builder (CastTreeBuilder)
    // Intentionally pass nodes in SCRAMBLED (non-topological) order!
    std::vector<CastTreeBuilder::CandidateNode> cands = {
        {4, 3, 5, 0.68f, 2.0f},  // deep high-prob chain (child of 3)
        {10, 0, 2, 0.10f, 6.0f}, // wide low-prob sibling: 0.10 <= 0.025*6 = 0.15 -> MUST prune!
        {11, 10, 3, 0.90f, 1.0f},// child of pruned node 10 -> MUST NOT be admitted!
        {2, 1, 3, 0.82f, 2.5f},  // deep chain (child of 1)
        {12, 0, 2, 0.08f, 5.5f}, // wide low-prob sibling: 0.08 <= 0.025*5.5 -> MUST prune!
        {3, 2, 4, 0.75f, 2.0f},  // deep chain (child of 2)
        {13, 1, 3, 0.22f, 6.0f}, // marginal net utility 0.22 - 0.15 = +0.07 (loses to deep chain)
        {1, 0, 2, 0.90f, 3.0f},  // deep chain (child of root 0)
        {0, -1, 1, 0.96f, 4.0f}, // root / depth-1 token
    };
    auto tree = CastTreeBuilder::build(cands, 5, 0.025f);
    REQUIRE(tree.valid);
    REQUIRE(tree.selected.size() == 5);

    // Verify strict topological parent-before-child invariant
    std::unordered_set<int32_t> seen_ids;
    for (const auto& node : tree.selected) {
        if (node.parent_id >= 0) {
            REQUIRE(seen_ids.find(node.parent_id) != seen_ids.end());
        }
        seen_ids.insert(node.node_id);
    }
    // Deep high-prob chain [0, 1, 2, 3, 4] preserved; wide low-prob siblings [10, 11, 12] pruned!
    REQUIRE(tree.selected[0].node_id == 0);
    REQUIRE(tree.selected[1].node_id == 1);
    REQUIRE(tree.selected[2].node_id == 2);
    REQUIRE(tree.selected[3].node_id == 3);
    REQUIRE(tree.selected[4].node_id == 4);
    REQUIRE(seen_ids.find(10) == seen_ids.end());
    REQUIRE(seen_ids.find(11) == seen_ids.end());
    REQUIRE(seen_ids.find(12) == seen_ids.end());

    // Even with huge max_nodes, low-prob high-dU siblings (10, 12) and orphan child (11) stay pruned!
    auto tree_unbounded = CastTreeBuilder::build(cands, 16, 0.025f);
    REQUIRE(tree_unbounded.valid);
    REQUIRE(tree_unbounded.selected.size() == 6); // 0, 1, 2, 3, 4, plus positive-utility node 13
    for (const auto& node : tree_unbounded.selected) {
        REQUIRE(node.node_id != 10 && node.node_id != 11 && node.node_id != 12);
    }

    // Root/depth-1 token is ALWAYS kept even when its own prob <= lambda * dU
    std::vector<CastTreeBuilder::CandidateNode> low_root = {
        {0, -1, 1, 0.05f, 6.0f},
        {1, 0,  2, 0.04f, 6.0f},
    };
    auto tree_root_only = CastTreeBuilder::build(low_root, 4, 0.025f);
    REQUIRE(tree_root_only.valid);
    REQUIRE(tree_root_only.selected.size() == 1 && tree_root_only.selected[0].node_id == 0);

    // 3. Clean-Prefix Pass-2 DSpark Refinement Controller
    using P2 = CleanPrefixPass2Controller;
    // Ultra-low depth-0 confidence -> SKIP
    auto dec_skip = P2::decide({0.15f, 0.40f, 0.30f, 0.25f, 0.20f}, true);
    REQUIRE(dec_skip.mode == P2::Mode::SKIP && dec_skip.clean_prefix_len == 0);

    // Prose (even moderately confident) -> REFINE_DEPTHS_2_TO_5 (clean prefix, no OOD extrapolation)
    auto dec_prose = P2::decide({0.90f, 0.88f, 0.86f, 0.84f, 0.82f}, false);
    REQUIRE(dec_prose.mode == P2::Mode::REFINE_DEPTHS_2_TO_5);
    REQUIRE(dec_prose.clean_prefix_len == 1 && dec_prose.target_start_depth == 2 && dec_prose.target_end_depth == 5);

    // Uncertain structured code (prod5 = 0.237 < 0.50) -> REFINE_DEPTHS_2_TO_5
    auto dec_code_unc = P2::decide({0.80f, 0.75f, 0.72f, 0.70f, 0.65f}, true);
    REQUIRE(dec_code_unc.mode == P2::Mode::REFINE_DEPTHS_2_TO_5);

    // High-confidence structured code/JSON/tool chain (prod5 = 0.692 >= 0.50) -> EXTEND_CHAIN_6_TO_12
    auto dec_code_hi = P2::decide({0.96f, 0.94f, 0.93f, 0.91f, 0.90f}, true);
    REQUIRE(dec_code_hi.mode == P2::Mode::EXTEND_CHAIN_6_TO_12);
    REQUIRE(dec_code_hi.clean_prefix_len == 5 && dec_code_hi.target_start_depth == 6 && dec_code_hi.target_end_depth == 12);
    REQUIRE(dec_code_hi.prefix5_prob >= 0.50f);

    std::printf("[PASS] test_v050_censored_tracker_cast_tree_and_clean_prefix_pass2 "
                "(p_cens=%.3f, p_half=%.3f, c16=[%d,%d], tree=%zu/%zu, p2=OK)\n",
                tr_censored.p_token(), tr_half.p_token(), c16_alloc[0], c16_alloc[1],
                tree.selected.size(), cands.size());
}

static void test_audit_spec_p1_and_256row_regressions() {
    using namespace ds41;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // P1-07: safe_clamp01 NaN/Inf safety
    REQUIRE(safe_clamp01(kNan) == 0.0f);
    REQUIRE(safe_clamp01(kInf) == 0.0f);
    REQUIRE(safe_clamp01(-kInf) == 0.0f);
    REQUIRE(safe_clamp01(-0.5f) == 0.0f);
    REQUIRE(safe_clamp01(1.5f) == 1.0f);
    REQUIRE(safe_clamp01(0.42f) == 0.42f);

    // P1-03: CensoredAcceptanceTracker parameter & observation validation + uint64_t counters
    {
        CensoredAcceptanceTracker bad_g0(0.0f, 1.0f, 1.0f);
        CensoredAcceptanceTracker bad_gneg(-0.5f, 1.0f, 1.0f);
        CensoredAcceptanceTracker bad_ghi(1.2f, 1.0f, 1.0f);
        CensoredAcceptanceTracker bad_gnan(kNan, 1.0f, 1.0f);
        REQUIRE(bad_g0.gamma() == 0.90f && bad_gneg.gamma() == 0.90f &&
                bad_ghi.gamma() == 0.90f && bad_gnan.gamma() == 0.90f);

        CensoredAcceptanceTracker bad_pzero(0.9f, 0.0f, 0.0f);
        CensoredAcceptanceTracker bad_pneg(0.9f, -1.0f, 2.0f);
        CensoredAcceptanceTracker bad_pnan(0.9f, kNan, 1.0f);
        CensoredAcceptanceTracker bad_pinf(0.9f, kInf, 1.0f);
        REQUIRE(bad_pzero.prior_a() == 1.0f && bad_pzero.prior_b() == 1.0f);
        REQUIRE(bad_pneg.prior_a() == 1.0f && bad_pneg.prior_b() == 1.0f);
        REQUIRE(bad_pnan.prior_a() == 1.0f && bad_pnan.prior_b() == 1.0f);
        REQUIRE(bad_pinf.prior_a() == 1.0f && bad_pinf.prior_b() == 1.0f);

        // Edge valid prior: prior_a = 0, prior_b = 2
        CensoredAcceptanceTracker zero_a(1.0f, 0.0f, 2.0f);
        REQUIRE(zero_a.gamma() == 1.0f && zero_a.prior_a() == 0.0f && zero_a.prior_b() == 2.0f);
        REQUIRE(zero_a.p_token() == 0.0f);

        // Reject proposed <= 0 and accepted < 0 without mutating state
        CensoredAcceptanceTracker tr(0.9f, 1.0f, 1.0f);
        static_assert(std::is_same_v<decltype(tr.total_steps()), uint64_t>);
        static_assert(std::is_same_v<decltype(tr.censored_streak()), uint64_t>);
        REQUIRE(!tr.observe(-3, 0));
        REQUIRE(!tr.observe(0, 0));
        REQUIRE(!tr.observe(4, -1));
        REQUIRE(tr.total_steps() == 0u && tr.censored_streak() == 0u &&
                tr.eff_accepted() == 0.0f && tr.eff_rejections() == 0.0f);

        // Clamp accepted > proposed
        REQUIRE(tr.observe(3, 10));
        REQUIRE(tr.total_steps() == 1u && tr.censored_streak() == 1u);
        REQUIRE(tr.eff_accepted() == 3.0f && tr.eff_rejections() == 0.0f);
    }

    // P1-04: BytePricedRowMarket negative / zero max_depth_per_req returns zero drafts before resize
    {
        std::vector<CensoredAcceptanceTracker> trackers(3);
        for (auto& t : trackers) t.observe(2, 2);
        std::vector<std::vector<float>> explicit_probs = {
            {0.95f, 0.90f}, {0.85f, 0.80f}, {0.99f, 0.99f}
        };
        auto z_neg = BytePricedRowMarket::allocate_global_c16_censored(
            trackers, -5, 16, 16.0f, 235.0f, &explicit_probs
        );
        REQUIRE(z_neg.size() == 3 && z_neg[0] == 0 && z_neg[1] == 0 && z_neg[2] == 0);
        auto z_zero = BytePricedRowMarket::allocate_global_c16_censored(
            trackers, 0, 16, 16.0f, 235.0f, &explicit_probs
        );
        REQUIRE(z_zero.size() == 3 && z_zero[0] == 0 && z_zero[1] == 0 && z_zero[2] == 0);
    }

    // P1-05: Root admission (B > max_total_rows) + has_explicit_probs vs empty explicit chain
    {
        std::vector<CensoredAcceptanceTracker> trackers(6);
        for (auto& t : trackers) {
            for (int i = 0; i < 10; ++i) t.observe(2, 2);
        }
        std::vector<uint8_t> root_admitted;
        auto over = BytePricedRowMarket::allocate_global_c16_censored(
            trackers, 4, 3, 16.0f, 235.0f, nullptr, &root_admitted
        );
        REQUIRE(over.size() == 6 && root_admitted.size() == 6);
        int admitted_cnt = 0;
        for (size_t i = 0; i < 6; ++i) {
            REQUIRE(over[i] == 0); // roots alone saturate max_total_rows=3 -> 0 draft rows!
            if (i < 3) {
                REQUIRE(root_admitted[i] == 1u);
                ++admitted_cnt;
            } else {
                REQUIRE(root_admitted[i] == 0u); // deferred streams get 0 rows!
            }
        }
        REQUIRE(admitted_cnt == 3);

        // Explicit empty chain must NOT fall back to tracker.step_probs or receive a probe row!
        std::vector<CensoredAcceptanceTracker> two_tr(2);
        for (int i = 0; i < 10; ++i) {
            two_tr[0].observe(1, 1); // on censored streak!
            two_tr[1].observe(1, 1);
        }
        std::vector<std::vector<float>> explicit_with_empty = {
            {},                         // stream 0: explicit empty draft chain -> MUST get 0!
            {0.96f, 0.95f, 0.94f, 0.92f}// stream 1: explicit chain -> gets draft rows
        };
        auto alloc_exp = BytePricedRowMarket::allocate_global_c16_censored(
            two_tr, 6, 16, 16.0f, 235.0f, &explicit_with_empty
        );
        REQUIRE(alloc_exp.size() == 2);
        REQUIRE(alloc_exp[0] == 0);
        REQUIRE(alloc_exp[1] >= 3);
    }

    // P1-07: NaN confidence handling in BytePricedRowMarket & CleanPrefixPass2Controller
    {
        REQUIRE(BytePricedRowMarket::optimal_c1_draft_len({kNan, 0.99f, 0.99f}) == 0);
        std::vector<std::vector<float>> nan_batch = {
            {kNan, 0.99f, 0.99f},
            {0.96f, 0.95f},
        };
        auto nan_alloc = BytePricedRowMarket::allocate_batch_drafts(nan_batch, 8);
        REQUIRE(nan_alloc.size() == 2 && nan_alloc[0] == 0 && nan_alloc[1] == 2);

        using P2 = CleanPrefixPass2Controller;
        REQUIRE(P2::decide({kNan, 0.99f, 0.99f, 0.99f, 0.99f}, true).mode == P2::Mode::SKIP);
        REQUIRE(P2::decide({0.99f, 0.99f, 0.99f, kNan, 0.99f}, true).mode == P2::Mode::SKIP);
        REQUIRE(P2::decide({kInf, 0.99f, 0.99f, 0.99f, 0.99f}, true).mode == P2::Mode::SKIP);
        REQUIRE(P2::decide({0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, true, kNan, 0.25f).mode == P2::Mode::SKIP);
        REQUIRE(P2::decide({0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, true, 0.50f, kNan).mode == P2::Mode::SKIP);

        ConfidenceMlpGate15 gate;
        ConfidenceMlpGate15::DepthScalars nan_sc[5] = {
            {kNan, 0.0f, 0.0f}, {1.0f, kNan, 0.0f}, {0.0f, 0.0f, kNan}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}
        };
        float out_p[5] = {};
        gate.evaluate(nan_sc, out_p);
        REQUIRE(out_p[0] == 0.0f && out_p[1] == 0.0f && out_p[2] == 0.0f && std::isfinite(out_p[3]));
    }

    // P1-06: CastTreeBuilder malformed candidate rejection
    {
        // Duplicate node_id
        auto r_dup = CastTreeBuilder::build({{0, -1, 1, 0.9f, 1.0f}, {0, -1, 1, 0.8f, 1.0f}}, 4);
        REQUIRE(!r_dup.valid && r_dup.selected.empty());
        // NaN / negative / >1 prob
        auto r_pnan = CastTreeBuilder::build({{0, -1, 1, kNan, 1.0f}}, 4);
        auto r_pneg = CastTreeBuilder::build({{0, -1, 1, -0.1f, 1.0f}}, 4);
        auto r_phi  = CastTreeBuilder::build({{0, -1, 1, 1.05f, 1.0f}}, 4);
        REQUIRE(!r_pnan.valid && !r_pneg.valid && !r_phi.valid);
        // Negative / non-finite est_delta_unique_experts
        auto r_dneg = CastTreeBuilder::build({{0, -1, 1, 0.9f, -0.5f}}, 4);
        auto r_dnan = CastTreeBuilder::build({{0, -1, 1, 0.9f, kNan}}, 4);
        auto r_dinf = CastTreeBuilder::build({{0, -1, 1, 0.9f, kInf}}, 4);
        REQUIRE(!r_dneg.valid && !r_dnan.valid && !r_dinf.valid);
        // Invalid depth <= 0
        auto r_d0 = CastTreeBuilder::build({{0, -1, 0, 0.9f, 1.0f}}, 4);
        auto r_dm = CastTreeBuilder::build({{0, -1, -1, 0.9f, 1.0f}}, 4);
        REQUIRE(!r_d0.valid && !r_dm.valid);
        // Self-cycle & 2-node cycle
        auto r_self = CastTreeBuilder::build({{1, 1, 1, 0.9f, 1.0f}}, 4);
        auto r_cyc  = CastTreeBuilder::build({{0, -1, 1, 0.9f, 1.0f}, {1, 2, 2, 0.8f, 1.0f}, {2, 1, 3, 0.8f, 1.0f}}, 4);
        REQUIRE(!r_self.valid && !r_cyc.valid);
        // Mismatched child.depth != parent.depth + 1
        auto r_gap = CastTreeBuilder::build({{0, -1, 1, 0.9f, 1.0f}, {1, 0, 3, 0.8f, 1.0f}}, 4);
        REQUIRE(!r_gap.valid && r_gap.selected.empty());
        // Non-finite or negative lambda
        auto r_lbad = CastTreeBuilder::build({{0, -1, 1, 0.9f, 1.0f}}, 4, kNan);
        auto r_lneg = CastTreeBuilder::build({{0, -1, 1, 0.9f, 1.0f}}, 4, -0.01f);
        REQUIRE(!r_lbad.valid && !r_lneg.valid);
    }

    // RouterBranchDiscontinuer 256-row bitmask (exact 12 KiB)
    {
        static_assert(sizeof(RouterBranchDiscontinuer::exp_row_mask) == 12288);
        RouterBranchDiscontinuer rbd;
        int32_t e_root[6] = {1, 2, 3, 4, 5, 6};
        int32_t e_hi1[6]  = {1, 2, 3, 4, 5, 6};       // row 200 shares all with row 0 (free!)
        int32_t e_hi2[6]  = {200, 201, 202, 203, 204, 205}; // row 255 pulls 6 cold experts
        int32_t e_mid[6]  = {100, 101, 102, 1, 2, 3}; // row 64 pulls 3 cold experts
        rbd.record_row_top6(0, e_root);
        rbd.record_row_top6(64, e_mid);
        rbd.record_row_top6(200, e_hi1);
        rbd.record_row_top6(255, e_hi2);
        rbd.record_row_top6(-1, e_root);  // OOB safely ignored
        rbd.record_row_top6(256, e_root); // OOB safely ignored
        REQUIRE(rbd.total_unique_experts() == 15); // 6 + 3 + 6

        auto m200 = RouterBranchDiscontinuer::mask_for_row(200);
        auto m255 = RouterBranchDiscontinuer::mask_for_row(255);
        auto m_multi = RouterBranchDiscontinuer::empty_mask();
        RouterBranchDiscontinuer::set_row(m_multi, 64);
        RouterBranchDiscontinuer::set_row(m_multi, 255);

        REQUIRE(rbd.marginal_experts(m200) == 0);
        REQUIRE(rbd.marginal_experts(m255) == 6);
        REQUIRE(rbd.marginal_experts(m_multi) == 9); // 3 from row 64 + 6 from row 255
        REQUIRE(rbd.should_keep_branch(m200, 0.01f, 40));     // FREE -> keep!
        REQUIRE(!rbd.should_keep_branch(m255, 0.20f, 40));    // 6 cold experts vs low yield -> prune!
        REQUIRE(rbd.should_keep_branch(m255, 0.90f, 40));     // high yield -> keep!
        REQUIRE(!rbd.should_keep_branch(m255, kNan, 40));     // NaN yield fails closed!
    }

    std::printf("[PASS] test_audit_spec_p1_and_256row_regressions (P1-03..P1-07 + 256-row 12KiB mask!)\n");
}

static void test_pass11d_recalibrated_curve_expert_union_and_ew_market() {
    using namespace ds41;

    // 1. Recalibrated 4-Spark GB10 MeasuredStepCurve + kDspark3LDraftMs = 2.50 ms
    const auto dspark_curve = MeasuredStepCurve::gb10_default(MeasuredStepCurve::kDspark3LDraftMs);
    REQUIRE(std::fabs(MeasuredStepCurve::kDspark3LDraftMs - 2.50f) < 1e-5f);
    REQUIRE(std::fabs(dspark_curve.draft_ms - 2.50f) < 1e-5f);
    // Real-text M=1..6 scales at ~+1.5-1.6 ms/row (NOT +4.5 ms/row random-expert!)
    for (int m = 1; m < 6; ++m) {
        const float dm = dspark_curve.marginal_row_ms(m);
        REQUIRE(dm >= 1.30f && dm <= 1.70f);
    }

    // 2. ExpertUnionCostModel: exact 40L Golden Teacher U_contig(1..6) & sublinear M->96 taper
    const float expected_u[7] = {0.0f, 6.0f, 10.5f, 14.2f, 17.5f, 20.5f, 23.0f};
    for (int n = 1; n <= 6; ++n) {
        REQUIRE(std::fabs(ExpertUnionCostModel::contig_unique_experts(n) - expected_u[n]) < 1e-4f);
    }
    for (int d = 1; d <= 5; ++d) {
        const float du = ExpertUnionCostModel::delta_U(d, d);
        REQUIRE(std::fabs(du - (expected_u[d + 1] - expected_u[d])) < 1e-3f);
    }
    // Same-slot speculative rows add fewer unique experts than independent streams at low M
    const float du_indep_m1 = ExpertUnionCostModel::delta_U(1, 0);
    const float du_same_d1  = ExpertUnionCostModel::delta_U(1, 1);
    const float du_same_d5  = ExpertUnionCostModel::delta_U(5, 5);
    REQUIRE(du_indep_m1 > 4.7f && du_indep_m1 < 5.0f);
    REQUIRE(du_same_d1 < du_indep_m1);
    REQUIRE(du_same_d5 > 2.4f && du_same_d5 < 2.6f);
    // Strict sublinear tapering as M -> 96 and depth increases
    REQUIRE(ExpertUnionCostModel::delta_U(95, 5) < ExpertUnionCostModel::delta_U(64, 5));
    REQUIRE(ExpertUnionCostModel::delta_U(64, 5) < ExpertUnionCostModel::delta_U(16, 5));
    REQUIRE(ExpertUnionCostModel::delta_U(16, 5) < ExpertUnionCostModel::delta_U(16, 1));
    REQUIRE(ExpertUnionCostModel::delta_U(16, 1) < ExpertUnionCostModel::delta_U(16, 0));

    // 3. BlockVerifySurvivalEstimator: exact E[w_j] convergence + right-censoring safety
    const std::vector<float> c1_prose_surv = {0.79f, 0.65f, 0.52f, 0.39f, 0.28f};
    BlockVerifySurvivalEstimator est(0.90f, 1.0f, 0.80f);
    for (int step = 0; step < 60; ++step) {
        double w[6] = {1.0, 0.79, 0.65, 0.52, 0.39, 0.28};
        REQUIRE(est.observe_weights(w, 5, 3));
    }
    const auto est_surv = est.survival_curve(5);
    REQUIRE(est_surv.size() == 5u);
    for (size_t j = 0; j < 5u; ++j) {
        REQUIRE(std::fabs(est_surv[j] - c1_prose_surv[j]) < 0.03f);
        if (j > 0u) REQUIRE(est_surv[j] <= est_surv[j - 1u] + 1e-6f);
    }
    // Exact E[N] = 1 + sum_{j=1}^K E[w_j] (~3.63 for C1 prose)
    REQUIRE(std::fabs(est.expected_tokens(5) - 3.63f) < 0.12f);

    // Right-censoring safety: shallow (1, 1) accepted observations never suppress deeper depths.
    BlockVerifySurvivalEstimator est_cens(0.90f, 1.0f, 0.80f);
    for (int step = 0; step < 25; ++step) {
        REQUIRE(est_cens.observe_accepted(1, 1));
    }
    REQUIRE(est_cens.censored_streak() == 25u);
    REQUIRE(est_cens.depth_observations(1) == 25u);
    REQUIRE(est_cens.depth_observations(2) == 0u);
    REQUIRE(est_cens.ew_at(1) > 0.90f);
    REQUIRE(est_cens.ew_at(4) > 0.65f); // smoothly extrapolated, never starved!

    // 4. C1 Prose (`p_surv = [0.79, 0.65, 0.52, 0.39, 0.28]`): MUST keep full K = 5!
    REQUIRE(BytePricedRowMarket::optimal_c1_from_survival(c1_prose_surv, dspark_curve, true) == 5);
    REQUIRE(BytePricedRowMarket::prefix_stop_from_survival(c1_prose_surv, dspark_curve, 1, 64, true) == 5);
    auto c1_batch_causal = BytePricedRowMarket::allocate_batch_from_survival(
        {c1_prose_surv}, 64, dspark_curve, true, true);
    auto c1_batch_global = BytePricedRowMarket::allocate_batch_from_survival(
        {c1_prose_surv}, 64, dspark_curve, true, false);
    REQUIRE(c1_batch_causal.size() == 1u && c1_batch_causal[0] == 5);
    REQUIRE(c1_batch_global.size() == 1u && c1_batch_global[0] == 5);

    std::vector<BlockVerifySurvivalEstimator> c1_est = {est};
    auto c1_ew_alloc = BytePricedRowMarket::allocate_global_c16_ew(
        c1_est, 5, 64, dspark_curve, nullptr, true, true);
    REQUIRE(c1_ew_alloc.size() == 1u && c1_ew_alloc[0] == 5);

    // When tail survival truly drops < 0.08, C1 cleanly trims K = 5 -> K = 4!
    const std::vector<float> c1_low_tail = {0.79f, 0.65f, 0.52f, 0.39f, 0.07f};
    REQUIRE(BytePricedRowMarket::optimal_c1_from_survival(c1_low_tail, dspark_curve, true) == 4);
    REQUIRE(BytePricedRowMarket::prefix_stop_from_survival(c1_low_tail, dspark_curve, 1, 64, true) == 4);

    // 5. C16 Prose: chooses throughput-maximizing K in [3..5] (never starving or over-allocating!)
    std::vector<std::vector<float>> c16_prose(16, c1_prose_surv);
    auto c16_causal = BytePricedRowMarket::allocate_batch_from_survival(
        c16_prose, 96, dspark_curve, true, true);
    auto c16_global = BytePricedRowMarket::allocate_batch_from_survival(
        c16_prose, 96, dspark_curve, true, false);
    REQUIRE(c16_causal.size() == 16u && c16_global.size() == 16u);
    for (int b = 0; b < 16; ++b) {
        REQUIRE(c16_causal[static_cast<size_t>(b)] >= 3 && c16_causal[static_cast<size_t>(b)] <= 5);
        REQUIRE(c16_global[static_cast<size_t>(b)] >= 3 && c16_global[static_cast<size_t>(b)] <= 5);
    }
    // Verify the chosen C16 allocation beats both K=0 (no spec) and K=1 (starved) in tok/ms!
    const int k_c16 = c16_causal[0];
    double en_chosen = 16.0;
    for (int j = 0; j < k_c16; ++j) en_chosen += 16.0 * c1_prose_surv[static_cast<size_t>(j)];
    const double tps_chosen = en_chosen / dspark_curve.total_step_ms(16 * (1 + k_c16), true);
    const double tps_k0 = 16.0 / dspark_curve.total_step_ms(16, false);
    const double tps_k1 = (16.0 * (1.0 + c1_prose_surv[0])) / dspark_curve.total_step_ms(32, true);
    REQUIRE(tps_chosen > tps_k0 && tps_chosen > tps_k1);

    // 6. Zero lookahead / non-causal bias: mutating tail survival after stop depth NEVER alters decision!
    const std::vector<float> stop_low  = {0.85f, 0.72f, 0.04f, 0.01f, 0.01f};
    const std::vector<float> stop_high = {0.85f, 0.72f, 0.04f, 1.00f, 1.00f};
    const int ps_lo = BytePricedRowMarket::prefix_stop_from_survival(stop_low, dspark_curve, 1, 64, true);
    const int ps_hi = BytePricedRowMarket::prefix_stop_from_survival(stop_high, dspark_curve, 1, 64, true);
    REQUIRE(ps_lo == 2 && ps_hi == 2);

    std::vector<std::vector<float>> causal_a = {
        {0.88f, 0.75f, 0.03f, 0.01f, 0.01f}, // stops at 2
        {0.92f, 0.86f, 0.80f, 0.72f, 0.64f}, // keeps 5
        {0.02f, 0.01f, 0.01f, 0.01f, 0.01f}, // stops at 0
        {0.82f, 0.03f, 0.01f, 0.01f, 0.01f}, // stops at 1
    };
    auto causal_b = causal_a;
    causal_b[0][3] = 1.0f; causal_b[0][4] = 1.0f;
    causal_b[2][1] = 1.0f; causal_b[2][2] = 1.0f; causal_b[2][3] = 1.0f; causal_b[2][4] = 1.0f;
    causal_b[3][2] = 1.0f; causal_b[3][3] = 1.0f; causal_b[3][4] = 1.0f;

    auto alloc_ca = BytePricedRowMarket::allocate_batch_from_survival(causal_a, 64, dspark_curve, true, true);
    auto alloc_cb = BytePricedRowMarket::allocate_batch_from_survival(causal_b, 64, dspark_curve, true, true);
    REQUIRE(alloc_ca == alloc_cb);
    REQUIRE(alloc_ca[0] == 2 && alloc_ca[1] == 5 && alloc_ca[2] == 0 && alloc_ca[3] == 1);

    std::vector<BlockVerifySurvivalEstimator> est_c4(4, est);
    auto ew_ca = BytePricedRowMarket::allocate_global_c16_ew(
        est_c4, 5, 64, dspark_curve, &causal_a, true, true);
    auto ew_cb = BytePricedRowMarket::allocate_global_c16_ew(
        est_c4, 5, 64, dspark_curve, &causal_b, true, true);
    REQUIRE(ew_ca == ew_cb);

    std::printf("[PASS] test_pass11d_recalibrated_curve_expert_union_and_ew_market "
                "(C1_prose=K%d, C16_prose=K%d, tps=%.1f, 0 lookahead bias!)\n",
                c1_batch_causal[0], k_c16, tps_chosen * 1000.0);
}

static void test_pass11d_stochastic_sam_point_mass_exact_tv() {
    using namespace ds41;

    // 1. Single-step exact point-mass SAM recurrence invariants + log-domain cancellation safety
    {
        const double p_row[4] = {0.15, 0.55, 0.20, 0.10};
        const int32_t copied = 1;
        const double w_j = 0.72;
        const auto st = StochasticSamExtension::step(w_j, p_row[copied]);
        REQUIRE(std::fabs(st.w_next - (w_j * 0.55)) < 1e-15);
        REQUIRE(std::fabs(st.S_j - (w_j * 0.45)) < 1e-15);

        double R[4] = {};
        double S_sum = 0.0;
        StochasticSamExtension::residual_distribution(w_j, p_row, 4, copied, R, &S_sum);
        REQUIRE(R[copied] == 0.0);
        REQUIRE(std::fabs(R[0] - w_j * 0.15) < 1e-15);
        REQUIRE(std::fabs(R[2] - w_j * 0.20) < 1e-15);
        REQUIRE(std::fabs(R[3] - w_j * 0.10) < 1e-15);
        REQUIRE(std::fabs(S_sum - st.S_j) < 1e-15);
        REQUIRE(StochasticSamExtension::residual_at(w_j, p_row[copied], copied, copied) == 0.0);
        REQUIRE(std::fabs(StochasticSamExtension::residual_at(w_j, p_row[2], 2, copied) - R[2]) < 1e-15);

        // Log-domain cancellation stability when p_j(c) = 1 - 1e-12
        const double eps = 1e-12;
        const double log_p_close = std::log1p(-eps);
        const auto st_log = StochasticSamExtension::step_log(std::log(0.8), log_p_close);
        REQUIRE(std::fabs(st_log.S_j - 0.8 * eps) < 1e-22);

        // Edge cases: p_j(c) == 1.0 -> S_j == 0, h_j == 0; p_j(c) == 0.0 -> w_next == 0, S_j == w_j
        const auto st_one = StochasticSamExtension::step(0.6, 1.0);
        REQUIRE(std::fabs(st_one.w_next - 0.6) < 1e-15 && st_one.S_j == 0.0 && st_one.h_j == 0.0);
        const auto st_zero = StochasticSamExtension::step(0.6, 0.0);
        REQUIRE(st_zero.w_next == 0.0 && std::fabs(st_zero.S_j - 0.6) < 1e-15);
        REQUIRE(std::fabs(st_zero.h_j - 0.6) < 1e-15);
    }

    // 2. Exact 4-depth probability enumeration over ALL V^5 = 1024 trajectories (V = 4, K = 4)!
    //    Verifies Total Variation Distance == 0.0 (< 1e-14) for BOTH:
    //      (a) Pure 4-depth point-mass SAM block (q_j(v) = 1[v == c_j])
    //      (b) Hybrid 2-depth stochastic DSpark + 2-depth point-mass SAM block!
    constexpr int V = 4;
    constexpr int K = 4;
    constexpr int N_SEQ = 1024; // V^(K+1) = 4^5

    // Deterministic context-dependent target distribution p_t(v | prefix_hash)
    auto target_dist = [](int depth, int prefix_code, double out_p[V]) {
        // Inject sharp edge cases on specific branches (including exact 0.0 and near-1.0!)
        if (depth == 2 && prefix_code == 7) {
            out_p[0] = 0.0; out_p[1] = 0.60; out_p[2] = 0.40; out_p[3] = 0.0;
            return;
        }
        if (depth == 3 && prefix_code == 29) {
            out_p[0] = 0.0; out_p[1] = 0.0; out_p[2] = 1.0; out_p[3] = 0.0;
            return;
        }
        double sum = 0.0;
        for (int v = 0; v < V; ++v) {
            const int h = ((depth + 1) * 37 + prefix_code * 17 + v * 53) % 19;
            out_p[v] = 0.05 + 0.12 * static_cast<double>(h);
            sum += out_p[v];
        }
        for (int v = 0; v < V; ++v) out_p[v] /= sum;
    };

    auto encode_seq = [](const int y[K + 1]) -> int {
        return (((y[0] * V + y[1]) * V + y[2]) * V + y[3]) * V + y[4];
    };

    // Exact autoregressive target joint distribution P_target(y_0..y_4) over all 1024 sequences
    std::vector<double> p_target(N_SEQ, 0.0);
    for (int idx = 0; idx < N_SEQ; ++idx) {
        int y[K + 1];
        int tmp = idx;
        for (int t = K; t >= 0; --t) { y[t] = tmp % V; tmp /= V; }
        double prob = 1.0;
        int pref = 0;
        for (int t = 0; t <= K; ++t) {
            double pt[V];
            target_dist(t, pref, pt);
            prob *= pt[y[t]];
            pref = pref * V + y[t];
        }
        p_target[static_cast<size_t>(idx)] = prob;
    }

    // Helper: accumulate probability mass of emitting prefix `emitted[0..len-1]` (len in 1..K+1)
    // followed by exact autoregressive continuation from target `p` up to length K+1!
    auto add_prefix_mass = [&](std::vector<double>& dist, const int* emitted, int len, double mass) {
        if (mass == 0.0) return;
        int pref0 = 0;
        for (int t = 0; t < len; ++t) pref0 = pref0 * V + emitted[t];
        const int rem = (K + 1) - len;
        int n_tail = 1;
        for (int r = 0; r < rem; ++r) n_tail *= V;
        for (int tc = 0; tc < n_tail; ++tc) {
            int y[K + 1];
            for (int t = 0; t < len; ++t) y[t] = emitted[t];
            int tmp = tc;
            for (int t = K; t >= len; --t) { y[t] = tmp % V; tmp /= V; }
            double p_tail = 1.0;
            int pref = pref0;
            for (int t = len; t <= K; ++t) {
                double pt[V];
                target_dist(t, pref, pt);
                p_tail *= pt[y[t]];
                pref = pref * V + y[t];
            }
            dist[static_cast<size_t>(encode_seq(y))] += mass * p_tail;
        }
    };

    // (a) Pure 4-depth point-mass SAM enumeration (test multiple copied 4-tuples, incl. p=0 & p=1 hits!)
    const int32_t sam_chains[3][K] = {
        {1, 2, 0, 3},
        {1, 3, 0, 2}, // hits depth=2 prefix_code=7 (p(0)==0!) and depth=3 prefix_code=29 (p(2)==1!)
        {2, 0, 1, 1},
    };
    double max_tv_pure = 0.0;
    for (int ci = 0; ci < 3; ++ci) {
        std::vector<double> p_induced(N_SEQ, 0.0);
        double p_rows[K + 1][V];
        double p_copied[K];
        int pref = 0;
        for (int j = 0; j < K; ++j) {
            target_dist(j, pref, p_rows[j]);
            p_copied[j] = p_rows[j][sam_chains[ci][j]];
            pref = pref * V + sam_chains[ci][j];
        }
        target_dist(K, pref, p_rows[K]);

        double w[K + 1], S[K], h[K + 1];
        StochasticSamExtension::extend_chain(1.0, p_copied, K, w, S, h);

        // Exact backward Block Verify stopping probabilities P(tau = i) for i = K down to 0
        double p_stop[K + 1]{};
        double surv_below = 1.0;
        for (int i = K; i >= 1; --i) {
            p_stop[i] = surv_below * h[i];
            surv_below *= (1.0 - h[i]);
        }
        p_stop[0] = surv_below;

        // Emit residual at tau = 0..K-1 and bonus at tau = K
        for (int i = 0; i < K; ++i) {
            if (p_stop[i] == 0.0) continue;
            double R[V], S_chk = 0.0;
            StochasticSamExtension::residual_distribution(w[i], p_rows[i], V, sam_chains[ci][i], R, &S_chk);
            REQUIRE(std::fabs(S_chk - S[i]) < 1e-14);
            for (int v = 0; v < V; ++v) {
                if (R[v] <= 0.0) continue;
                int emitted[K + 1];
                for (int m = 0; m < i; ++m) emitted[m] = sam_chains[ci][m];
                emitted[i] = v;
                add_prefix_mass(p_induced, emitted, i + 1, p_stop[i] * (R[v] / S_chk));
            }
        }
        if (p_stop[K] > 0.0) {
            for (int v = 0; v < V; ++v) {
                int emitted[K + 1];
                for (int m = 0; m < K; ++m) emitted[m] = sam_chains[ci][m];
                emitted[K] = v;
                add_prefix_mass(p_induced, emitted, K + 1, p_stop[K] * p_rows[K][v]);
            }
        }

        double tv = 0.0;
        for (int idx = 0; idx < N_SEQ; ++idx) {
            tv += 0.5 * std::fabs(p_induced[static_cast<size_t>(idx)] - p_target[static_cast<size_t>(idx)]);
        }
        REQUIRE(tv < 1e-14);
        if (tv > max_tv_pure) max_tv_pure = tv;
    }

    // (b) Hybrid 2-depth stochastic DSpark + 2-depth point-mass SAM exact enumeration!
    //     Enumerates all V^2 = 16 stochastic DSpark prefixes (X_0, X_1), chains a prefix-dependent
    //     2-token SAM continuation (c_2, c_3) using `StochasticSamExtension::extend_chain(w[2], ...)`,
    //     and verifies exact joint TV < 1e-14 against target!
    auto draft_dist = [](int depth, int prefix_code, double out_q[V]) {
        double sum = 0.0;
        for (int v = 0; v < V; ++v) {
            const int h = ((depth + 3) * 29 + prefix_code * 11 + v * 41) % 13;
            out_q[v] = 0.08 + 0.15 * static_cast<double>(h);
            sum += out_q[v];
        }
        for (int v = 0; v < V; ++v) out_q[v] /= sum;
    };

    std::vector<double> p_hybrid(N_SEQ, 0.0);
    double q0[V];
    draft_dist(0, 0, q0);
    for (int x0 = 0; x0 < V; ++x0) {
        double q1[V];
        draft_dist(1, x0, q1);
        for (int x1 = 0; x1 < V; ++x1) {
            const double p_draft_path = q0[x0] * q1[x1];
            const int c2 = (x0 + 2 * x1 + 1) % V;
            const int c3 = (2 * x0 + x1 + 3) % V;
            const int x[K] = {x0, x1, c2, c3};

            double p_rows[K + 1][V];
            int pref = 0;
            for (int j = 0; j < K; ++j) {
                target_dist(j, pref, p_rows[j]);
                pref = pref * V + x[j];
            }
            target_dist(K, pref, p_rows[K]);

            // Stochastic DSpark depths 0..1: standard Sun et al. w, R, S, h
            double w[K + 1]{};
            double S[K]{};
            double h[K + 1]{};
            double R_mat[K][V]{};
            w[0] = 1.0;
            w[1] = std::min(1.0, w[0] * p_rows[0][x0] / q0[x0]);
            w[2] = std::min(1.0, w[1] * p_rows[1][x1] / q1[x1]);

            for (int v = 0; v < V; ++v) {
                R_mat[0][v] = std::max(0.0, w[0] * p_rows[0][v] - q0[v]);
                S[0] += R_mat[0][v];
                R_mat[1][v] = std::max(0.0, w[1] * p_rows[1][v] - q1[v]);
                S[1] += R_mat[1][v];
            }
            h[1] = StochasticSamExtension::stop_prob_h(w[1], S[1]);

            // Point-mass SAM depths 2..3 via StochasticSamExtension::extend_chain(w[2], ...)
            const double p_sam[2] = {p_rows[2][c2], p_rows[3][c3]};
            StochasticSamExtension::extend_chain(w[2], p_sam, 2, w + 2, S + 2, h + 2);
            double s2_chk = 0.0, s3_chk = 0.0;
            StochasticSamExtension::residual_distribution(w[2], p_rows[2], V, c2, R_mat[2], &s2_chk);
            StochasticSamExtension::residual_distribution(w[3], p_rows[3], V, c3, R_mat[3], &s3_chk);
            REQUIRE(std::fabs(s2_chk - S[2]) < 1e-14 && std::fabs(s3_chk - S[3]) < 1e-14);

            double p_stop[K + 1]{};
            double surv_below = 1.0;
            for (int i = K; i >= 1; --i) {
                p_stop[i] = surv_below * h[i];
                surv_below *= (1.0 - h[i]);
            }
            p_stop[0] = surv_below;

            for (int i = 0; i < K; ++i) {
                if (p_stop[i] == 0.0 || S[i] <= 0.0) continue;
                for (int v = 0; v < V; ++v) {
                    if (R_mat[i][v] <= 0.0) continue;
                    int emitted[K + 1];
                    for (int m = 0; m < i; ++m) emitted[m] = x[m];
                    emitted[i] = v;
                    add_prefix_mass(p_hybrid, emitted, i + 1, p_draft_path * p_stop[i] * (R_mat[i][v] / S[i]));
                }
            }
            if (p_stop[K] > 0.0) {
                for (int v = 0; v < V; ++v) {
                    int emitted[K + 1];
                    for (int m = 0; m < K; ++m) emitted[m] = x[m];
                    emitted[K] = v;
                    add_prefix_mass(p_hybrid, emitted, K + 1, p_draft_path * p_stop[K] * p_rows[K][v]);
                }
            }
        }
    }

    double tv_hybrid = 0.0;
    for (int idx = 0; idx < N_SEQ; ++idx) {
        tv_hybrid += 0.5 * std::fabs(p_hybrid[static_cast<size_t>(idx)] - p_target[static_cast<size_t>(idx)]);
    }
    REQUIRE(tv_hybrid < 1e-14);

    std::printf("[PASS] test_pass11d_stochastic_sam_point_mass_exact_tv "
                "(4-depth 1024-seq exact enum: pure_SAM TV=%.2e, hybrid_DSpark+SAM TV=%.2e < 1e-14!)\n",
                max_tv_pure, tv_hybrid);
}

static void test_pass12j_conf_gate_draft_already_paid_no_sunk_cost_hurdle() {
    using namespace ds41;

    // GB10 DSpark-3L step curve: verify(1)=20.50 ms, verify(2)=22.10 ms (d_ms=1.60 ms), draft_ms=2.50 ms.
    //   - Pre-draft (`draft_already_paid=false`): hurdle = (2.50 + 1.60) / 20.50 = 20.0%
    //   - Post-draft (`draft_already_paid=true`): draft_ms is SUNK, so hurdle = 1.60 / 23.00 = 6.96%!
    const MeasuredStepCurve dspark_curve =
        MeasuredStepCurve::gb10_default(MeasuredStepCurve::kDspark3LDraftMs);

    // 1. Direct `allocate_batch_from_survival` (greedy/non-causal mode):
    //    A 0.15-prob draft beats the true ~7% marginal hurdle (1.15/24.60 > 1.0/23.00),
    //    so `draft_already_paid=true` MUST keep k_slot=1 instead of falsely pruning to 0!
    const std::vector<std::vector<float>> surv_015 = {{0.15f, 0.01f, 0.01f, 0.01f, 0.01f}};
    auto pre_draft_alloc = BytePricedRowMarket::allocate_batch_from_survival(
        surv_015, 64, dspark_curve, /*use_expert_union=*/true, /*strictly_causal=*/false,
        /*out_root_admitted=*/nullptr, /*draft_already_paid=*/false);
    auto post_draft_alloc = BytePricedRowMarket::allocate_batch_from_survival(
        surv_015, 64, dspark_curve, /*use_expert_union=*/true, /*strictly_causal=*/false,
        /*out_root_admitted=*/nullptr, /*draft_already_paid=*/true);
    REQUIRE(pre_draft_alloc.size() == 1u && pre_draft_alloc[0] == 0);
    REQUIRE(post_draft_alloc.size() == 1u && post_draft_alloc[0] == 1);

    // Truly negative-EV 0.04-prob draft (< 6.96% marginal hurdle) is STILL pruned when draft_already_paid=true!
    const std::vector<std::vector<float>> surv_004 = {{0.04f, 0.01f, 0.01f, 0.01f, 0.01f}};
    auto neg_ev_alloc = BytePricedRowMarket::allocate_batch_from_survival(
        surv_004, 64, dspark_curve, /*use_expert_union=*/true, /*strictly_causal=*/false,
        /*out_root_admitted=*/nullptr, /*draft_already_paid=*/true);
    REQUIRE(neg_ev_alloc.size() == 1u && neg_ev_alloc[0] == 0);

    // 2. End-to-end `allocate_global_c16_ew` (exact call site of DS41_CONF_GATE in ds41_engine.cu):
    BlockVerifySurvivalEstimator est(0.90f, 1.0f, 0.15f);
    for (int step = 0; step < 40; ++step) {
        double w[6] = {1.0, 0.15, 0.01, 0.01, 0.01, 0.01};
        REQUIRE(est.observe_weights(w, 5, 0));
    }
    std::vector<BlockVerifySurvivalEstimator> ests = {est};
    auto ew_pre = BytePricedRowMarket::allocate_global_c16_ew(
        ests, 5, 64, dspark_curve, &surv_015,
        /*use_expert_union=*/true, /*strictly_causal=*/false,
        /*out_root_admitted=*/nullptr, /*draft_already_paid=*/false);
    auto ew_post = BytePricedRowMarket::allocate_global_c16_ew(
        ests, 5, 64, dspark_curve, &surv_015,
        /*use_expert_union=*/true, /*strictly_causal=*/false,
        /*out_root_admitted=*/nullptr, /*draft_already_paid=*/true);
    REQUIRE(ew_pre.size() == 1u && ew_pre[0] == 0);
    REQUIRE(ew_post.size() == 1u && ew_post[0] == 1);

    std::printf("[PASS] test_pass12j_conf_gate_draft_already_paid_no_sunk_cost_hurdle "
                "(0.15-prob draft: pre_draft=%d vs post_draft=%d, 0.04-prob=%d)\n",
                ew_pre[0], ew_post[0], neg_ev_alloc[0]);
}

// ============================================================================
// Pass 15B Unit Tests:
//   1. GlobalScoredPrefixBudget (B18 Policy 3 + strict causality + env knob)
//   2. BatchConfidenceSchedule (conf:0.1/4:0.25/8:0.1 + DS41_CONF_SCHED)
//   3. DsparkMarginIrls (6-param zero-alloc Newton-IRLS) + TwoBandHorizonCost
//   4. AdaptiveWideCopyPolicy (Kaplan-Meier right-censored adaptive width 2..16)
//   5. MeasuredStepCurve::draft_ms_for_batch(B, K) post-14C curve
// ============================================================================

static void test_pass15b_batch_confidence_schedule() {
    using namespace ds41;

    // Ensure clean default env state
    unsetenv("DS41_CONF_SCHED");

    // 1. Default schedule: uniform 0.10f across all C (Pass 17H.1: C4 0.25 cliff removed!)
    for (int c : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 64}) {
        REQUIRE(std::fabs(batch_confidence_threshold(c) - 0.10f) < 1e-6f);
    }

    // 2. Custom DS41_CONF_SCHED env override
    REQUIRE(setenv("DS41_CONF_SCHED", "conf:0.05/4:0.30/8:0.12/16:0.20", 1) == 0);
    REQUIRE(std::fabs(batch_confidence_threshold(1) - 0.05f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(3) - 0.05f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(4) - 0.30f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(7) - 0.30f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(8) - 0.12f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(15) - 0.12f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(16) - 0.20f) < 1e-6f);

    // Without optional "conf:" prefix & single constant
    REQUIRE(std::fabs(batch_confidence_threshold(4, "0.08/4:0.22/8:0.11") - 0.22f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(8, "0.08/4:0.22/8:0.11") - 0.11f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(5, "conf:0.18") - 0.18f) < 1e-6f);

    // 3. Malformed specs must be rejected by try_parse and fall back safely in parse()
    BatchConfidenceSchedule tmp{};
    REQUIRE(!BatchConfidenceSchedule::try_parse("", tmp));
    REQUIRE(!BatchConfidenceSchedule::try_parse("bogus", tmp));
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:1.5", tmp));
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:-0.1", tmp));
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:0.1/8:0.2/4:0.3", tmp)); // non-ascending
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:0.1/1:0.2", tmp));       // bs < 2
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:0.1/4:nan", tmp));
    REQUIRE(!BatchConfidenceSchedule::try_parse("conf:0.1/4:0.25trailing", tmp));

    REQUIRE(setenv("DS41_CONF_SCHED", "malformed:garbage", 1) == 0);
    REQUIRE(std::fabs(batch_confidence_threshold(4) - 0.10f) < 1e-6f);
    REQUIRE(std::fabs(batch_confidence_threshold(8) - 0.10f) < 1e-6f);
    unsetenv("DS41_CONF_SCHED");

    std::printf("[PASS] test_pass15b_batch_confidence_schedule "
                "(default uniform 0.10 + DS41_CONF_SCHED + malformed fallback verified)\n");
}

static void test_pass15b_global_scored_prefix_budget_and_causality() {
    using namespace ds41;

    // 1. Exact anchors & intermediate interpolation (Pass 17H.3 canonical C2=12, C4=24, C8=32, C16=64)
    unsetenv("DS41_B18_BUDGET_C2");
    unsetenv("DS41_B18_BUDGET_C4");
    unsetenv("DS41_B18_BUDGET_C8");
    unsetenv("DS41_B18_BUDGET_C16");
    REQUIRE(GlobalScoredPrefixBudget::row_budget(0, 3) == 0);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(1, 3) == 6);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(2, 3) == 12);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(3, 3) == 16);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(4, 3) == 20);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(5, 3) == 21);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(6, 3) == 22);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(7, 3) == 23);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(8, 3) == 24);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(10, 3) == 34);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(12, 3) == 44);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(16, 3) == 64);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(16, 5) == 28); // tight policy preserved

    // 1b. DS41_B18_BUDGET_C* env override verification
    REQUIRE(setenv("DS41_B18_BUDGET_C2", "10", 1) == 0);
    REQUIRE(setenv("DS41_B18_BUDGET_C4", "14", 1) == 0);
    REQUIRE(setenv("DS41_B18_BUDGET_C8", "24", 1) == 0);
    REQUIRE(setenv("DS41_B18_BUDGET_C16", "48", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(2, 3) == 10);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(4, 3) == 14);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(8, 3) == 24);
    REQUIRE(GlobalScoredPrefixBudget::row_budget(16, 3) == 48);
    unsetenv("DS41_B18_BUDGET_C2");
    unsetenv("DS41_B18_BUDGET_C4");
    unsetenv("DS41_B18_BUDGET_C8");
    unsetenv("DS41_B18_BUDGET_C16");

    // 2. DS41_B18_POLICY env knob parsing
    unsetenv("DS41_B18_POLICY");
    REQUIRE(GlobalScoredPrefixBudget::parse_env_policy() == 3);
    REQUIRE(setenv("DS41_B18_POLICY", "5", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_policy() == 5);
    REQUIRE(setenv("DS41_B18_POLICY", "0", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_policy() == 0);
    REQUIRE(setenv("DS41_B18_POLICY", "99", 1) == 0); // out of range -> default 3
    REQUIRE(GlobalScoredPrefixBudget::parse_env_policy() == 3);
    REQUIRE(setenv("DS41_B18_POLICY", "3abc", 1) == 0); // trailing junk -> default 3
    REQUIRE(GlobalScoredPrefixBudget::parse_env_policy() == 3);
    unsetenv("DS41_B18_POLICY");

    auto eval_expected_toks = [](const std::vector<std::vector<float>>& surv, const std::vector<int>& alloc) {
        double tot = static_cast<double>(surv.size());
        for (size_t b = 0; b < surv.size(); ++b) {
            float prev = 1.0f;
            for (int d = 0; d < alloc[b]; ++d) {
                prev = std::min(prev, safe_clamp01(surv[b][static_cast<size_t>(d)]));
                tot += static_cast<double>(prev);
            }
        }
        return tot;
    };

    // 3. C4 / C8 / C16 global budget optimality: Policy 3 strictly beats uniform round-robin Policy 6!
    {
        // C4 mixed: 1 code stream, 1 good prose, 1 uncertain, 1 very uncertain
        std::vector<std::vector<float>> c4 = {
            {0.95f, 0.90f, 0.85f, 0.80f, 0.75f},
            {0.82f, 0.65f, 0.45f, 0.30f, 0.20f},
            {0.40f, 0.22f, 0.10f, 0.05f, 0.02f},
            {0.18f, 0.08f, 0.03f, 0.01f, 0.01f},
        };
        const float thr4 = batch_confidence_threshold(4); // 0.10f (Pass 17H.1 uniform!)
        auto a4_scored = GlobalScoredPrefixBudget::allocate(c4, 3, thr4, 0, /*max_total_rows_override=*/16);
        auto a4_rr     = GlobalScoredPrefixBudget::allocate(c4, 6, 0.0f, 0, /*max_total_rows_override=*/16);
        int rows4 = 4;
        for (int k : a4_scored) rows4 += k;
        REQUIRE(rows4 == 16); // full 16-row budget filled by highest-survival prefixes!
        REQUIRE(a4_scored[0] == 5); // code gets full depth
        REQUIRE(a4_scored[3] <= 1); // very uncertain slot pruned to 0..1
        double ev4_scored = eval_expected_toks(c4, a4_scored);
        double ev4_rr     = eval_expected_toks(c4, a4_rr);
        REQUIRE(ev4_scored > ev4_rr + 1.0);

        // C8 mixed: 2 high-conf, 2 medium, 4 low-conf
        std::vector<std::vector<float>> c8;
        for (int i = 0; i < 2; ++i) c8.push_back({0.94f, 0.88f, 0.82f, 0.76f, 0.70f});
        for (int i = 0; i < 2; ++i) c8.push_back({0.65f, 0.42f, 0.25f, 0.12f, 0.05f});
        for (int i = 0; i < 4; ++i) c8.push_back({0.18f, 0.06f, 0.02f, 0.01f, 0.01f});
        auto a8_scored = GlobalScoredPrefixBudget::allocate(c8, 3, batch_confidence_threshold(8), 0, 26);
        auto a8_rr     = GlobalScoredPrefixBudget::allocate(c8, 6, 0.0f, 0, 26);
        int rows8 = 8;
        for (int k : a8_scored) rows8 += k;
        REQUIRE(rows8 <= 26 && rows8 >= 22);
        REQUIRE(a8_scored[0] >= 3 && a8_scored[7] == 0);
        REQUIRE(eval_expected_toks(c8, a8_scored) > eval_expected_toks(c8, a8_rr) + 1.5);

        // C16 mixed: 4 high-conf, 6 medium, 6 low-conf
        std::vector<std::vector<float>> c16;
        for (int i = 0; i < 4; ++i) c16.push_back({0.93f, 0.86f, 0.79f, 0.72f, 0.65f});
        for (int i = 0; i < 6; ++i) c16.push_back({0.58f, 0.34f, 0.18f, 0.08f, 0.03f});
        for (int i = 0; i < 6; ++i) c16.push_back({0.15f, 0.05f, 0.02f, 0.01f, 0.01f});
        auto a16_scored = GlobalScoredPrefixBudget::allocate(c16, 3, batch_confidence_threshold(16), 0, 50);
        auto a16_rr     = GlobalScoredPrefixBudget::allocate(c16, 6, 0.0f, 0, 50);
        int rows16 = 16;
        for (int k : a16_scored) rows16 += k;
        REQUIRE(rows16 <= 50 && rows16 >= 44);
        REQUIRE(a16_scored[0] >= 3 && a16_scored[15] == 0);
        REQUIRE(eval_expected_toks(c16, a16_scored) > eval_expected_toks(c16, a16_rr) + 2.0);
    }

    // 4. STRICT CAUSALITY (ZERO LOOKAHEAD BIAS) EXHAUSTIVE PROOF TEST:
    //    For every slot `b` and every depth `d`, perturbing `p_surv[b][d+1..K-1]` to
    //    {1.0f, 0.0f, NaN} MUST NEVER change the stopping-time event `{alloc[b] >= d + 1}`!
    //    And perturbing `p_surv[b][alloc[b]+1..K-1]` MUST leave the ENTIRE batch allocation identical!
    {
        std::vector<std::vector<float>> base = {
            {0.91f, 0.78f, 0.62f, 0.44f, 0.31f},
            {0.85f, 0.55f, 0.39f, 0.24f, 0.12f},
            {0.73f, 0.49f, 0.28f, 0.19f, 0.09f},
            {0.61f, 0.33f, 0.21f, 0.14f, 0.05f},
            {0.47f, 0.29f, 0.17f, 0.11f, 0.04f},
            {0.23f, 0.18f, 0.12f, 0.07f, 0.02f},
        };
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float perturbs[3] = {1.0f, 0.0f, kNan};

        for (int mode : {3, 4}) {
            const float thr = batch_confidence_threshold(static_cast<int>(base.size())); // 0.25f
            const auto ref_alloc = GlobalScoredPrefixBudget::allocate(base, mode, thr, 0, 0, /*epoch=*/7u);

            for (size_t b = 0; b < base.size(); ++b) {
                const int K = static_cast<int>(base[b].size());
                // Check stopping-time invariance for every depth d: {alloc[b] >= d+1} in F_d
                for (int d = 0; d < K; ++d) {
                    const bool ref_ge = (ref_alloc[b] >= d + 1);
                    for (float pv : perturbs) {
                        auto mod = base;
                        for (int j = d + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                        auto mod_alloc = GlobalScoredPrefixBudget::allocate(mod, mode, thr, 0, 0, /*epoch=*/7u);
                        REQUIRE((mod_alloc[b] >= d + 1) == ref_ge);
                    }
                }
                // Check strict zero-read beyond frontier alloc[b]: entire batch vector invariant!
                for (float pv : perturbs) {
                    auto mod = base;
                    for (int j = ref_alloc[b] + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                    auto mod_alloc = GlobalScoredPrefixBudget::allocate(mod, mode, thr, 0, 0, /*epoch=*/7u);
                    REQUIRE(mod_alloc == ref_alloc);
                }
            }
        }
    }

    // 5. Integration with CensoredAcceptanceTracker + epoch rotation tie-break
    {
        std::vector<CensoredAcceptanceTracker> trackers(4);
        for (int i = 0; i < 10; ++i) {
            trackers[0].observe(5, 5);
            trackers[1].observe(5, 4);
            trackers[2].observe(5, 2);
            trackers[3].observe(5, 0);
        }
        auto alloc_tr = GlobalScoredPrefixBudget::allocate_from_trackers(trackers, 5, 3, -1.0f);
        int sum_rows = 4;
        for (int k : alloc_tr) sum_rows += k;
        REQUIRE(sum_rows <= 24);
        REQUIRE(alloc_tr[0] >= alloc_tr[1] && alloc_tr[1] >= alloc_tr[2] && alloc_tr[2] > alloc_tr[3]);
        REQUIRE(alloc_tr[3] <= 1);

        // Equal-score tie rotation via epoch
        std::vector<std::vector<float>> tied(4, {0.80f, 0.60f});
        auto rot0 = GlobalScoredPrefixBudget::allocate(tied, 3, 0.0f, 2, /*max_total_rows_override=*/5, /*epoch=*/0u);
        auto rot2 = GlobalScoredPrefixBudget::allocate(tied, 3, 0.0f, 2, /*max_total_rows_override=*/5, /*epoch=*/2u);
        REQUIRE(rot0[0] == 1 && rot0[2] == 0);
        REQUIRE(rot2[2] == 1 && rot2[0] == 0);
    }

    std::printf("[PASS] test_pass15b_global_scored_prefix_budget_and_causality "
                "(C2=12/C4=16/C8=26/C16=50 + DS41_B18_BUDGET_C*, 0 lookahead bias across all depths & modes!)\n");
}

static void test_pass15l_pb_b18_causality_straggler_and_c1_non_pruning() {
    using namespace ds41;

    // 1. Default prefix-park threshold raised to 256 (avoids 90MB D2H tax on short prompts)
    REQUIRE(ParkedSlotPrefixManager::kDefaultMinPrefixTokens == 256);

    // 2. B == 1 (C1) is NEVER pruned by PB-B18 / CONF_GATE unless DS41_CONF_GATE_C1=1!
    unsetenv("DS41_CONF_GATE_C1");
    REQUIRE(!GlobalScoredPrefixBudget::parse_env_conf_gate_c1());
    REQUIRE(!GlobalScoredPrefixBudget::should_prune_batch(1));
    REQUIRE(GlobalScoredPrefixBudget::should_prune_batch(2));
    REQUIRE(GlobalScoredPrefixBudget::should_prune_batch(16));

    // Even with low per-depth confidence & high threshold, B==1 keeps ALL 5 (or 7) drafts!
    std::vector<std::vector<float>> c1_low = {{0.22f, 0.10f, 0.05f, 0.02f, 0.01f}};
    std::vector<int32_t> c1_rem = {200};
    auto a_c1 = GlobalScoredPrefixBudget::allocate(
        c1_low, 3, /*min_conf_threshold=*/0.25f, /*max_depth_per_slot=*/5, 0, 0u, nullptr, nullptr, &c1_rem);
    REQUIRE(a_c1.size() == 1u && a_c1[0] == 5);

    std::vector<std::vector<float>> c1_k7 = {{0.60f, 0.40f, 0.25f, 0.15f, 0.09f, 0.05f, 0.03f}};
    auto a_c1_k7 = GlobalScoredPrefixBudget::allocate(
        c1_k7, 3, /*min_conf_threshold=*/0.25f, /*max_depth_per_slot=*/7);
    REQUIRE(a_c1_k7.size() == 1u && a_c1_k7[0] == 7);

    // Opt-in DS41_CONF_GATE_C1=1 re-enables C1 pruning explicitly
    REQUIRE(setenv("DS41_CONF_GATE_C1", "1", 1) == 0);
    REQUIRE(GlobalScoredPrefixBudget::parse_env_conf_gate_c1());
    REQUIRE(GlobalScoredPrefixBudget::should_prune_batch(1));
    auto a_c1_optin = GlobalScoredPrefixBudget::allocate(
        c1_low, 3, /*min_conf_threshold=*/0.25f, /*max_depth_per_slot=*/5);
    REQUIRE(a_c1_optin[0] == 0);
    unsetenv("DS41_CONF_GATE_C1");

    // 3. PB-B18 straggler priority: lagging streams (higher remaining_tokens) beat front-runners!
    {
        unsetenv("DS41_B18_STRAGGLER_TAU");
        setenv("DS41_B18_STRAGGLER_FLOOR", "0.02", 1); // StragglerSync on (default off)
        setenv("DS41_B18_LEAD_CUTOFF", "16", 1);

        // 4 identical survival curves, but slots 2 & 3 are 45-50 tokens behind slots 0 & 1!
        std::vector<std::vector<float>> eq4(4, {0.75f, 0.56f, 0.42f, 0.31f, 0.23f});
        std::vector<int32_t> rem4 = {40, 45, 85, 90};
        auto pb4 = GlobalScoredPrefixBudget::allocate(
            eq4, 3, /*min_conf_threshold=*/0.25f, 5, 0, 0u, nullptr, nullptr, &rem4);
        int rows4 = 4;
        for (int k : pb4) rows4 += k;
        // Pass 17H.1 smooth progressive lead cap (default lead_cutoff=16, smooth=1):
        //   slot 0 (lead=50) -> 0, slot 1 (lead=45) -> 0, slot 2 (lead=5 -> cap 3) -> 3, slot 3 (lead=0) -> 4!
        REQUIRE(rows4 == 11);
        REQUIRE(pb4[0] == 0 && pb4[1] == 0);
        REQUIRE(pb4[2] == 3 && pb4[3] == 4);
        REQUIRE(pb4[3] > pb4[0] && pb4[2] > pb4[1]);

        // With DS41_B18_LEAD_CUTOFF=0, all eligible drafts (4*4=16 -> 20 rows <= 24 C4 budget) are utilized!
        REQUIRE(setenv("DS41_B18_LEAD_CUTOFF", "0", 1) == 0);
        auto pb4_nocut = GlobalScoredPrefixBudget::allocate(
            eq4, 3, /*min_conf_threshold=*/0.25f, 5, 0, 0u, nullptr, nullptr, &rem4);
        int rows4_nocut = 4;
        for (int k : pb4_nocut) rows4_nocut += k;
        REQUIRE(rows4_nocut == 20);
        REQUIRE(pb4_nocut[2] + pb4_nocut[3] == 8);
        setenv("DS41_B18_LEAD_CUTOFF", "16", 1);

        // C16 PB-B18 check: budget == 50, stragglers win 100% of drafts when front-runners are +45 ahead!
        std::vector<std::vector<float>> eq16(16, {0.78f, 0.60f, 0.46f, 0.35f});
        std::vector<int32_t> rem16(16);
        for (int i = 0; i < 8; ++i) rem16[static_cast<size_t>(i)] = 50;  // front-runners
        for (int i = 8; i < 16; ++i) rem16[static_cast<size_t>(i)] = 95; // stragglers (+45 behind)
        auto pb16 = GlobalScoredPrefixBudget::allocate(
            eq16, 3, batch_confidence_threshold(16), 4, 0, 0u, nullptr, nullptr, &rem16);
        int rows16 = 16;
        int front_k = 0, stag_k = 0;
        for (int i = 0; i < 16; ++i) {
            rows16 += pb16[static_cast<size_t>(i)];
            if (i < 8) front_k += pb16[static_cast<size_t>(i)];
            else stag_k += pb16[static_cast<size_t>(i)];
        }
        REQUIRE(rows16 == 48); // 16 roots + 8*4 straggler drafts (8 front-runners capped at K=0)
        REQUIRE(front_k == 0 && stag_k == 32);
        REQUIRE(stag_k > front_k * 2); // stragglers dominate draft budget to erase tail skew!
    }

    // 4. Exhaustive PB-B18 STRICT CAUSALITY proof with non-uniform remaining_tokens!
    {
        std::vector<std::vector<float>> base = {
            {0.91f, 0.78f, 0.62f, 0.44f, 0.31f},
            {0.85f, 0.55f, 0.39f, 0.24f, 0.12f},
            {0.73f, 0.49f, 0.28f, 0.19f, 0.09f},
            {0.61f, 0.33f, 0.21f, 0.14f, 0.05f},
            {0.47f, 0.29f, 0.17f, 0.11f, 0.04f},
            {0.55f, 0.41f, 0.27f, 0.18f, 0.08f},
        };
        std::vector<int32_t> rem = {30, 55, 72, 40, 95, 88};
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float perturbs[3] = {1.0f, 0.0f, kNan};
        const float thr = batch_confidence_threshold(static_cast<int>(base.size()));
        const auto ref_alloc = GlobalScoredPrefixBudget::allocate(
            base, 3, thr, 0, 0, /*epoch=*/11u, nullptr, nullptr, &rem);

        for (size_t b = 0; b < base.size(); ++b) {
            const int K = static_cast<int>(base[b].size());
            for (int d = 0; d < K; ++d) {
                const bool ref_ge = (ref_alloc[b] >= d + 1);
                for (float pv : perturbs) {
                    auto mod = base;
                    for (int j = d + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                    auto mod_alloc = GlobalScoredPrefixBudget::allocate(
                        mod, 3, thr, 0, 0, /*epoch=*/11u, nullptr, nullptr, &rem);
                    REQUIRE((mod_alloc[b] >= d + 1) == ref_ge);
                }
            }
            for (float pv : perturbs) {
                auto mod = base;
                for (int j = ref_alloc[b] + 1; j < K; ++j) mod[b][static_cast<size_t>(j)] = pv;
                auto mod_alloc = GlobalScoredPrefixBudget::allocate(
                    mod, 3, thr, 0, 0, /*epoch=*/11u, nullptr, nullptr, &rem);
                REQUIRE(mod_alloc == ref_alloc);
            }
        }
    }

    std::printf("[PASS] test_pass15l_pb_b18_causality_straggler_and_c1_non_pruning "
                "(PB-B18 causal KL=0, straggler priority, C1 non-pruning, min_prefix=256 verified!)\n");
}

static void test_pass15b_dspark_margin_irls_and_two_band_horizon() {
    using namespace ds41;

    static_assert(std::is_trivially_copyable<DsparkMarginIrls>::value, "zero-alloc IRLS");
    static_assert(std::is_trivially_copyable<TwoBandHorizonCost>::value, "zero-alloc horizon");

    // 1. Feature monotonicity & NaN/Inf safety
    {
        DsparkMarginIrls short_irls(/*prompt_tokens=*/1024u, /*warm_start=*/true);
        DsparkMarginIrls long_irls(/*prompt_tokens=*/49152u, /*warm_start=*/true);
        // Short prompt warm prior predicts higher deep acceptance than long prompt at same margin
        REQUIRE(short_irls.predict(2.0f, 2, 0.0f, 0.5f) > long_irls.predict(2.0f, 2, 0.0f, 0.5f));

        // Monotonicity in margin, temp, rolling_acc
        REQUIRE(short_irls.predict(5.0f, 0, 0.0f, 0.5f) > short_irls.predict(0.5f, 0, 0.0f, 0.5f));
        REQUIRE(short_irls.predict(2.0f, 0, 0.0f, 0.5f) > short_irls.predict(2.0f, 0, 1.0f, 0.5f));
        REQUIRE(short_irls.predict(2.0f, 0, 0.0f, 0.85f) > short_irls.predict(2.0f, 0, 0.0f, 0.20f));

        // NaN/Inf sanitization
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        const float p_nan = short_irls.predict(kNan, -3, kNan, kNan, kNan);
        const float p_inf = short_irls.predict(kInf, 99, kInf, kInf, kInf);
        REQUIRE(std::isfinite(p_nan) && p_nan > 0.0f && p_nan < 1.0f);
        REQUIRE(std::isfinite(p_inf) && p_inf > 0.0f && p_inf < 1.0f);
    }

    // 2. Online Newton-IRLS Convergence Test on synthetic ground-truth logistic DSpark model
    {
        const double true_slope = 1.20;
        const double true_b[5] = {-0.75, -1.10, -1.55, -1.95, -2.30};

        DsparkMarginIrls irls(/*prompt_tokens=*/1024u, /*warm_start=*/false);
        REQUIRE(irls.refits() == 0u);

        // Deterministic xorshift64* PRNG
        uint64_t rng = 0xD54115B0C0FFEE01ULL;
        auto next_u01 = [&]() -> double {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint64_t v = rng * 2685821657736338717ULL;
            return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
        };

        auto eval_kl_and_mae = [&](const DsparkMarginIrls& model, double& out_mae) -> double {
            double kl = 0.0;
            double mae = 0.0;
            int cnt = 0;
            for (int d = 0; d < 5; ++d) {
                for (int mi = 0; mi < 10; ++mi) {
                    const float margin = 0.2f + 0.7f * static_cast<float>(mi);
                    const double f = static_cast<double>(DsparkMarginIrls::make_feature(margin, 0.0f, 0.5f, 0.5f));
                    const double p_true = 1.0 / (1.0 + std::exp(-(true_slope * f + true_b[d])));
                    const double p_hat = static_cast<double>(model.predict(margin, d, 0.0f, 0.5f, 0.5f));
                    kl += p_true * std::log(p_true / p_hat) +
                          (1.0 - p_true) * std::log((1.0 - p_true) / (1.0 - p_hat));
                    mae += std::fabs(p_hat - p_true);
                    ++cnt;
                }
            }
            out_mae = mae / static_cast<double>(cnt);
            return kl / static_cast<double>(cnt);
        };

        double init_mae = 0.0;
        const double init_kl = eval_kl_and_mae(irls, init_mae);

        // Run 20 rounds of 250 synthetic binary observations across all 5 depth bins
        for (int round = 0; round < 20; ++round) {
            for (int i = 0; i < 250; ++i) {
                const int d = i % 5;
                const float margin = static_cast<float>(next_u01() * 8.0);
                const double f = static_cast<double>(DsparkMarginIrls::make_feature(margin, 0.0f, 0.5f, 0.5f));
                const double p_true = 1.0 / (1.0 + std::exp(-(true_slope * f + true_b[d])));
                const bool acc = (next_u01() < p_true);
                irls.observe(margin, d, acc, 0.0f, 0.5f, 0.5f);
            }
            REQUIRE(irls.refit());
        }

        double final_mae = 0.0;
        const double final_kl = eval_kl_and_mae(irls, final_mae);
        REQUIRE(final_kl < init_kl * 0.05); // >95% KL reduction toward Bayes optimum!
        REQUIRE(final_kl < 0.005);
        REQUIRE(final_mae < 0.035);
        REQUIRE(std::fabs(static_cast<double>(irls.slope()) - true_slope) < 0.20);

        // Verify automatic step schedule: first refit at step 24, second at step 124, right-censoring safe!
        DsparkMarginIrls step_irls(/*prompt_tokens=*/4096u, /*warm_start=*/true);
        const float step_margins[5] = {4.0f, 3.0f, 2.0f, 1.5f, 1.0f};
        for (int s = 1; s <= 125; ++s) {
            const bool fired = step_irls.observe_step(step_margins, 5, (s % 2 == 0) ? 5 : 2, 0.0f);
            if (s == 24) {
                REQUIRE(fired && step_irls.refits() == 1u);
            } else if (s == 124) {
                REQUIRE(fired && step_irls.refits() == 2u);
            } else {
                REQUIRE(!fired);
            }
        }
        // Right-censoring check: 62 even steps observed 5 depths (310), 63 odd steps observed 3 depths (189) = 499!
        REQUIRE(step_irls.total_observations() == 499u);
    }

    // 3. 2-Band Horizon Cost (< 2K vs >= 32K) + strictly causal optimal K
    {
        TwoBandHorizonCost horizon;
        REQUIRE(TwoBandHorizonCost::classify_band(512)   == TwoBandHorizonCost::Band::SHORT_LT_2K);
        REQUIRE(TwoBandHorizonCost::classify_band(2047)  == TwoBandHorizonCost::Band::SHORT_LT_2K);
        REQUIRE(TwoBandHorizonCost::classify_band(16384) == TwoBandHorizonCost::Band::MID_INTERP);
        REQUIRE(TwoBandHorizonCost::classify_band(32768) == TwoBandHorizonCost::Band::LONG_GE_32K);
        REQUIRE(TwoBandHorizonCost::classify_band(65536) == TwoBandHorizonCost::Band::LONG_GE_32K);

        // Long context has both higher absolute step cost and higher relative marginal row cost!
        REQUIRE(horizon.step_ms(6, 32768) > horizon.step_ms(6, 1024));
        REQUIRE(horizon.marginal_row_ms(32768) > horizon.marginal_row_ms(1024));
        REQUIRE(horizon.relative_row_cost(6, 32768) > horizon.relative_row_cost(6, 1024));

        // On a borderline decaying survival curve, >=32K trims low-prob tail rows earlier than <2K!
        const float borderline_surv[6] = {0.82f, 0.62f, 0.42f, 0.24f, 0.14f, 0.08f};
        const int k_short = horizon.optimal_k(borderline_surv, 6, /*ctx_len=*/1024, 1, /*strictly_causal=*/true);
        const int k_long  = horizon.optimal_k(borderline_surv, 6, /*ctx_len=*/49152, 1, /*strictly_causal=*/true);
        REQUIRE(k_short >= 3);
        REQUIRE(k_long >= 2 && k_long <= k_short);

        // High-confidence code still keeps full K=6 even at 64K!
        const float code_surv[6] = {0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        REQUIRE(horizon.optimal_k(code_surv, 6, 65536, 1, true) == 6);

        // Strict causality of optimal_k: perturbing surv[k_short+1..] NEVER changes k_short!
        float mod_surv[6];
        for (int i = 0; i < 6; ++i) mod_surv[i] = borderline_surv[i];
        if (k_short + 1 < 6) {
            mod_surv[k_short + 1] = 1.0f;
            REQUIRE(horizon.optimal_k(mod_surv, 6, 1024, 1, true) == k_short);
            mod_surv[k_short + 1] = 0.0f;
            REQUIRE(horizon.optimal_k(mod_surv, 6, 1024, 1, true) == k_short);
        }

        // End-to-end zero-alloc IRLS -> 2-band optimal K
        DsparkMarginIrls short_cal(1024u, true);
        DsparkMarginIrls long_cal(49152u, true);
        const float prose_margins[5] = {3.2f, 2.4f, 1.8f, 1.3f, 0.9f};
        const int k_e2e_short = horizon.optimal_k_from_irls(short_cal, prose_margins, 5, 1024, 0.0f);
        const int k_e2e_long  = horizon.optimal_k_from_irls(long_cal, prose_margins, 5, 49152, 0.0f);
        REQUIRE(k_e2e_short >= 1 && k_e2e_long >= 0 && k_e2e_long <= k_e2e_short);
    }

    std::printf("[PASS] test_pass15b_dspark_margin_irls_and_two_band_horizon "
                "(6-param Newton-IRLS converged + step24/124 refit + <2K vs >=32K horizon verified!)\n");
}

static void test_pass15b_adaptive_wide_copy_kaplan_meier() {
    using namespace ds41;

    static_assert(std::is_trivially_copyable<AdaptiveWideCopyPolicy>::value, "zero-alloc wide copy");

    // 1. Initial full-width probe at cap=16 (and declines short match < min_match_len)
    AdaptiveWideCopyPolicy pol(/*initial_narrow_rate=*/0.115);
    REQUIRE(pol.should_full_probe());
    auto d0 = pol.choose(/*available_match_len=*/24, /*ctx_len=*/1024, /*match_context_len=*/8);
    REQUIRE(d0.full_probe && d0.copy_len == 16 && !d0.lost_to_narrow);
    auto d_short_match = pol.choose(24, 1024, /*match_context_len=*/2);
    REQUIRE(d_short_match.copy_len == 0);

    // 2. Exact Right-Censored Kaplan-Meier Product-Limit Survival Math:
    //    Obs 1: (proposed=16, accepted=4) -> uncensored failure at k=5
    //    Obs 2: (proposed=16, accepted=8) -> uncensored failure at k=9
    //    Obs 3: (proposed=6,  accepted=6) -> right-censored at k=6 (leaves risk set at k=7!)
    {
        AdaptiveWideCopyPolicy km_pol(0.115);
        km_pol.observe_wide(16, 4);
        km_pol.observe_wide(16, 8);
        km_pol.observe_wide(6, 6);
        // k=1..4: risk=3, fail=0 -> S=1.0
        REQUIRE(std::fabs(km_pol.km_survival(4) - 1.0) < 1e-12);
        // k=5: risk=3, fail=1 -> S = 2/3
        REQUIRE(std::fabs(km_pol.km_survival(5) - (2.0 / 3.0)) < 1e-12);
        // k=6: risk=2 (obs2 + obs3), fail=0 -> S = 2/3
        REQUIRE(std::fabs(km_pol.km_survival(6) - (2.0 / 3.0)) < 1e-12);
        // k=7..8: obs3 left risk set (censored!), risk=1 (obs2), fail=0 -> S = 2/3 (NOT penalized!)
        REQUIRE(std::fabs(km_pol.km_survival(7) - (2.0 / 3.0)) < 1e-12);
        REQUIRE(std::fabs(km_pol.km_survival(8) - (2.0 / 3.0)) < 1e-12);
        // k=9: risk=1 (obs2), fail=1 -> S = 0.0
        REQUIRE(std::fabs(km_pol.km_survival(9) - 0.0) < 1e-12);
    }

    // 3. Repeated right-censored hits stay at full width 16 (zero starvation!)
    {
        AdaptiveWideCopyPolicy hi_pol(0.115);
        for (int i = 0; i < 4; ++i) hi_pol.observe_wide(16, 16);
        REQUIRE(std::fabs(hi_pol.km_survival(16) - 1.0) < 1e-12);
        auto d = hi_pol.choose(32, 1024, 8);
        REQUIRE(d.copy_len == 16 && d.full_probe);
    }

    // 4. Consistent mid-length matches (5/16 accepted) adapt width down into [4..7] instead of wasting 16 rows!
    {
        AdaptiveWideCopyPolicy mid_pol(0.115);
        for (int i = 0; i < 6; ++i) mid_pol.observe_wide(16, 5);
        REQUIRE(!mid_pol.should_full_probe());
        auto d = mid_pol.choose(24, 1024, 8);
        REQUIRE(!d.full_probe && !d.lost_to_narrow);
        REQUIRE(d.copy_len >= 4 && d.copy_len <= 8);
        REQUIRE(d.copy_len < 16);
    }

    // 5. Consistent immediate misses (0/16) decline wide copy (lost_to_narrow=true), then re-probe after 8 narrow steps!
    {
        AdaptiveWideCopyPolicy bad_pol(0.130);
        for (int i = 0; i < 6; ++i) bad_pol.observe_wide(16, 0);
        auto d_declined = bad_pol.choose(24, 1024, 8);
        REQUIRE(d_declined.copy_len == 0 && d_declined.lost_to_narrow);

        // After 7 narrow steps, still declined; on 8th narrow step, periodic re-probe triggers!
        for (int s = 0; s < 7; ++s) bad_pol.observe_narrow(4, 30.0);
        REQUIRE(!bad_pol.should_full_probe());
        bad_pol.observe_narrow(4, 30.0);
        REQUIRE(bad_pol.should_full_probe());
        auto d_reprobe = bad_pol.choose(24, 1024, 8);
        REQUIRE(d_reprobe.full_probe && d_reprobe.copy_len == 16);
    }

    std::printf("[PASS] test_pass15b_adaptive_wide_copy_kaplan_meier "
                "(exact right-censored KM, adaptive 2..16 shrink, narrow decline & 8-step re-probe verified!)\n");
}

static void test_pass15b_measured_draft_ms_for_batch() {
    using namespace ds41;

    // Backwards compatibility of existing constants
    REQUIRE(std::fabs(MeasuredStepCurve::kEagle3DraftMs - 0.65f) < 1e-6f);
    REQUIRE(std::fabs(MeasuredStepCurve::kDspark3LDraftMs - 2.50f) < 1e-6f);

    // Zero cost for degenerate inputs
    REQUIRE(draft_ms_for_batch(0, 5) == 0.0f);
    REQUIRE(draft_ms_for_batch(4, 0) == 0.0f);
    REQUIRE(draft_ms_for_batch(-2, 5) == 0.0f);

    // Exact post-14C measured anchors (~2.0 ms @ C1, ~5.5 ms @ C16 at K=5)
    REQUIRE(std::fabs(draft_ms_for_batch(1, 5) - 2.00f) < 1e-4f);
    REQUIRE(std::fabs(MeasuredStepCurve::draft_ms_for_batch(16, 5) - 5.50f) < 1e-4f);
    REQUIRE(draft_ms_for_batch(4, 5) > 2.50f && draft_ms_for_batch(4, 5) < 3.00f);
    REQUIRE(draft_ms_for_batch(8, 5) > 3.40f && draft_ms_for_batch(8, 5) < 4.00f);

    // Strict monotonicity in B (1..24) and K (1..12)
    for (int B = 1; B < 24; ++B) {
        REQUIRE(draft_ms_for_batch(B + 1, 5) > draft_ms_for_batch(B, 5));
    }
    for (int K = 1; K < 12; ++K) {
        REQUIRE(draft_ms_for_batch(4, K + 1) > draft_ms_for_batch(4, K));
        REQUIRE(draft_ms_for_batch(16, K + 1) > draft_ms_for_batch(16, K));
    }

    // total_step_ms_for_batch integrates measured verify + batch-dependent DSpark cost
    const auto curve = MeasuredStepCurve::gb10_default(MeasuredStepCurve::kDspark3LDraftMs);
    const float t_c1  = curve.total_step_ms_for_batch(6, 1, 5, true);
    const float t_c16 = curve.total_step_ms_for_batch(32, 16, 5, true);
    REQUIRE(std::fabs(t_c1 - (28.20f + 2.00f)) < 1e-4f);
    REQUIRE(std::fabs(t_c16 - (72.00f + 5.50f)) < 1e-4f);

    std::printf("[PASS] test_pass15b_measured_draft_ms_for_batch "
                "(C1=%.2fms, C4=%.2fms, C8=%.2fms, C16=%.2fms, monotone in B & K verified!)\n",
                draft_ms_for_batch(1, 5), draft_ms_for_batch(4, 5),
                draft_ms_for_batch(8, 5), draft_ms_for_batch(16, 5));
}

int main() {
    test_sampler_no_inf_topp1();
    test_kv_2to1_pending_carry_rollback();
    test_skeleton_sam_baker_renaming();
    test_certified_csa2_zero_diffs();
    test_scheduler_and_ram_voter();
    test_cpu_ref_0ulp_wide_eq_narrow_and_scale_hybrid();
    test_coupled_gumbel_mlp_and_copy_prediction();
    test_r3_markov_tree_ngram_and_byte_priced_market();
    test_v050_censored_tracker_cast_tree_and_clean_prefix_pass2();
    test_audit_spec_p1_and_256row_regressions();
    test_pass11d_recalibrated_curve_expert_union_and_ew_market();
    test_pass11d_stochastic_sam_point_mass_exact_tv();
    test_pass12j_conf_gate_draft_already_paid_no_sunk_cost_hurdle();
    test_pass15b_batch_confidence_schedule();
    test_pass15b_global_scored_prefix_budget_and_causality();
    test_pass15l_pb_b18_causality_straggler_and_c1_non_pruning();
    test_pass15b_dspark_margin_irls_and_two_band_horizon();
    test_pass15b_adaptive_wide_copy_kaplan_meier();
    test_pass15b_measured_draft_ms_for_batch();
    std::printf("ALL CORE HOST TESTS PASSED!\n");
    return 0;
}
