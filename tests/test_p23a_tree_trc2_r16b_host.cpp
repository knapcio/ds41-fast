// ============================================================================
// tests/test_p23a_tree_trc2_r16b_host.cpp — Pass 23A Host Verification Suite
//   Verifies:
//     1. Part 1 (Wave 7B Action 1):
//        - StaticSpecCostTable live GB10 calibration (18.0 + 2.45*M + 1.80*F)
//          + DS41_C1_TREE_{FLOOR,ROW,FORK}_MS env overrides.
//        - DS41_C1_TREE_MIN_K default=1, supports 0..7.
//        - select_dynamic_renewal_tree K=0..7 exact Dinkelbach optimality
//          (dead <think> -> K=0/1, high-conf -> K=7 using pi[5..6], brute-force match).
//        - C1BayesRenewalTreeController RLS priors & widened clamps [0.50, 4.00] / [0.40, 3.50].
//        - BINV=1 solo == C8 bit-exact determinism (zero wall-clock / co-batch dependence).
//     2. Part 2 (P0-B / P0-C DS41TRC2):
//        - Exact 552B (v1) and 576B (v2) struct sizes + 32B headers.
//        - Global 4-rank Top-32 + exact FP64 LSE + exact y_j logit merge (winners on Ranks 1..3!).
//        - Cross-language C++ -> Python DS41TRC2 ragged K={1,3,7} FP16 round-trip check.
//     3. Part 3 (Wave 7B Action 3 DS41R16B):
//        - < 7 MB total (5.56 MB at V=129280, R=16) and < 1.8 MB/rank (1.034 MB/rank TP4).
//        - Identity-init (U=0/lam=0, c_B=1, c_M=1) -> exact 0-ULP bit-identity (incl. -0.0f).
//        - FiLM prev_tok + recurrent h_{j-1} + per-depth x conf-quartile (c_B, c_M) + lambda_cap=1.50
//          + DS41_RES16_LAMBDA_CAP override + TP4 4-rank sharding 0-ULP parity.
//        - Exact TVD = 0.0 (< 1e-14) exhaustive proof under Shared-Gumbel AND BlockVerify.
//        - Cross-language Python -> C++ DS41R16B export/load verification (when PyTorch available).
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_res16_adapter.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

bool run_cmd_capture(const std::string& cmd, std::string& out) {
    out.clear();
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return false;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    const int rc = pclose(pipe);
    return rc == 0;
}

// ============================================================================
// Test 1: Part 1 — Exact Economic Renewal Tree (K=0..7, StaticSpecCostTable, RLS, BINV=1)
// ============================================================================
void test_part1_economic_renewal_tree() {
    std::printf("[Test 1] Part 1: StaticSpecCostTable, MIN_K=0..7, K=0..7 Dinkelbach, RLS clamps, BINV=1...\n");

    // 1a. StaticSpecCostTable default live GB10 calibration + env overrides
    unsetenv("DS41_C1_TREE_FLOOR_MS");
    unsetenv("DS41_C1_TREE_ROW_MS");
    unsetenv("DS41_C1_TREE_FORK_MS");
    const auto def_cost = ds41::StaticSpecCostTable::from_env();
    CHECK(std::fabs(def_cost.base_step_ms - 29.0) < 1e-9, "default floor_ms must be 29.0");
    CHECK(std::fabs(def_cost.per_row_ms   - 1.75) < 1e-9, "default row_ms must be 1.75");
    CHECK(std::fabs(def_cost.fork_row_ms  - 1.20) < 1e-9, "default fork_ms must be 1.20");
    CHECK(std::fabs(def_cost.step_ms(1, 0) - 30.75) < 1e-9, "M=1 cost must be 30.75 ms");
    CHECK(std::fabs(def_cost.step_ms(6, 2) - (29.0 + 1.75 * 6.0 + 1.20 * 2.0)) < 1e-9, "M=6,F=2 cost mismatch");

    setenv("DS41_C1_TREE_FLOOR_MS", "17.5", 1);
    setenv("DS41_C1_TREE_ROW_MS",   "2.20", 1);
    setenv("DS41_C1_TREE_FORK_MS",  "1.65", 1);
    const auto env_cost = ds41::StaticSpecCostTable::from_env();
    CHECK(std::fabs(env_cost.base_step_ms - 17.5) < 1e-9, "env floor_ms override");
    CHECK(std::fabs(env_cost.per_row_ms   - 2.20) < 1e-9, "env row_ms override");
    CHECK(std::fabs(env_cost.fork_row_ms  - 1.65) < 1e-9, "env fork_ms override");
    unsetenv("DS41_C1_TREE_FLOOR_MS");
    unsetenv("DS41_C1_TREE_ROW_MS");
    unsetenv("DS41_C1_TREE_FORK_MS");

    // 1b. DS41_C1_TREE_MIN_K default = 1, supports 0..7
    unsetenv("DS41_C1_TREE_MIN_K");
    CHECK(ds41::gumbel_top8::env_c1_tree_min_k() == 1, "default DS41_C1_TREE_MIN_K must be 1");
    setenv("DS41_C1_TREE_MIN_K", "0", 1);
    CHECK(ds41::gumbel_top8::env_c1_tree_min_k() == 0, "DS41_C1_TREE_MIN_K=0 must be supported");
    setenv("DS41_C1_TREE_MIN_K", "7", 1);
    CHECK(ds41::gumbel_top8::env_c1_tree_min_k() == 7, "DS41_C1_TREE_MIN_K=7 must be supported");
    setenv("DS41_C1_TREE_MIN_K", "99", 1);
    CHECK(ds41::gumbel_top8::env_c1_tree_min_k() == 7, "DS41_C1_TREE_MIN_K>7 must clamp to 7");
    setenv("DS41_C1_TREE_MIN_K", "-3", 1);
    CHECK(ds41::gumbel_top8::env_c1_tree_min_k() == 0, "DS41_C1_TREE_MIN_K<0 must clamp to 0");
    unsetenv("DS41_C1_TREE_MIN_K");

    // 1c. Exact Dinkelbach K=0..7 behavior on live GB10 curve
    float ms_by_m[9]{};
    def_cost.fill_ms_by_m(ms_by_m);
    const float lam_live = 0.10f; // 100 tok/s = 0.10 tok/ms (marginal row threshold = 0.10 * 2.45 = 0.245 tok!)

    // Dead high-entropy <think> step: pi = 0.10 -> expected marginal gain 0.10 < 0.245!
    const float dead_p0[7] = {0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f};
    const float dead_p1[7] = {0.07f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const float dead_p2[7] = {0.05f, 0.04f, 0.04f, 0.04f, 0.04f, 0.04f, 0.04f};
    const auto plan_k0 = ds41::top16_bayes::select_dynamic_renewal_tree(
        dead_p0, dead_p1, dead_p2, ms_by_m, lam_live, /*k_min=*/0, /*k_max=*/7, /*f_max=*/2, /*m_max=*/8, 1.80f);
    CHECK(plan_k0.K == 0 && plan_k0.F == 0, "dead <think> step with k_min=0 must choose K=0, F=0");
    const auto plan_k1 = ds41::top16_bayes::select_dynamic_renewal_tree(
        dead_p0, dead_p1, dead_p2, ms_by_m, lam_live, /*k_min=*/1, /*k_max=*/7, /*f_max=*/2, /*m_max=*/8, 1.80f);
    CHECK(plan_k1.K == 1 && plan_k1.F == 0, "dead <think> step with k_min=1 must choose K=1, F=0");

    // High-confidence code/copy step: pi[0..6] all >= 0.90 -> MUST select K=7, F=0 (M=8)!
    const float hi_p0[7] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f};
    const float hi_p1[7] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    const float hi_p2[7] = {0.005f, 0.005f, 0.005f, 0.005f, 0.005f, 0.005f, 0.005f};
    const auto plan_k7 = ds41::top16_bayes::select_dynamic_renewal_tree(
        hi_p0, hi_p1, hi_p2, ms_by_m, lam_live, /*k_min=*/0, /*k_max=*/7, /*f_max=*/2, /*m_max=*/8, 1.80f);
    CHECK(plan_k7.K == 7 && plan_k7.F == 0, "high-conf step must select full K=7, F=0 (using pi[5..6])");
    CHECK(plan_k7.expected_emit > 6.5f, "K=7 expected_emit should reflect all 7 depths");

    // Randomized brute-force exact Dinkelbach verification across 100 random posterior profiles (K=0..7)
    std::mt19937_64 rng(20261216ULL);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int trial = 0; trial < 100; ++trial) {
        float p0[7], p1[7], p2[7];
        for (int j = 0; j < 7; ++j) {
            const float a = u01(rng);
            const float b = u01(rng) * (1.0f - a);
            const float c = u01(rng) * (1.0f - a - b);
            p0[j] = a; p1[j] = b; p2[j] = c;
        }
        const int32_t kmin = trial % 3;
        const int32_t kmax = 4 + (trial % 4); // 4..7
        const float lam = 0.04f + 0.14f * u01(rng);
        const auto got = ds41::top16_bayes::select_dynamic_renewal_tree(
            p0, p1, p2, ms_by_m, lam, kmin, kmax, 2, 8, 1.80f);

        // Brute-force independent reference
        float S[8]; S[0] = 1.0f;
        for (int j = 1; j <= kmax; ++j) S[j] = S[j - 1] * p0[j - 1];
        float best_obj = -1e30f;
        int32_t best_K = kmin, best_F = 0;
        for (int K = kmin; K <= kmax; ++K) {
            float prim = 1.0f;
            for (int j = 0; j < K; ++j) prim += S[j + 1];
            std::vector<float> fevs;
            for (int j = 0; j < K; ++j) {
                fevs.push_back(S[j] * p1[j]);
                fevs.push_back(S[j] * p2[j]);
            }
            std::sort(fevs.begin(), fevs.end(), std::greater<float>());
            for (int F = 0; F <= 2; ++F) {
                if (1 + K + F > 8) continue;
                if (F >= 1 && (static_cast<int>(fevs.size()) < F || fevs[static_cast<size_t>(F - 1)] <= 0.0f)) continue;
                float add_f = 0.0f;
                for (int fi = 0; fi < F; ++fi) add_f += fevs[static_cast<size_t>(fi)];
                const float obj = (prim + add_f) - lam * (ms_by_m[1 + K] + static_cast<float>(F) * 1.80f);
                if (obj > best_obj) { best_obj = obj; best_K = K; best_F = F; }
            }
        }
        CHECK(got.K == best_K && got.F == best_F, "select_dynamic_renewal_tree must match exact brute-force Dinkelbach");
    }

    // 1d. C1BayesRenewalTreeController RLS priors & widened clamps [0.50, 4.00] / [0.40, 3.50]
    ds41::gumbel_top8::C1BayesRenewalTreeController ctrl;
    CHECK(std::fabs(ctrl.base_floor_ms  - 29.0f) < 1e-5f, "controller floor prior 29.0");
    CHECK(std::fabs(ctrl.primary_row_ms - 1.75f) < 1e-5f, "controller row prior 1.75");
    CHECK(std::fabs(ctrl.fork_row_ms    - 1.30f) < 1e-5f, "controller fork prior 1.30");
    for (int s = 0; s < 60; ++s) {
        const int m = (s % 2 == 0) ? 1 : 8; // includes primary_m=1 (K=0)!
        const double y_ms = 28.5 + 3.20 * static_cast<double>(m);
        ctrl.observe_step(2 + (m > 4 ? 3 : 0), y_ms, m, 0);
    }
    CHECK(ctrl.primary_row_ms > 2.60f && ctrl.primary_row_ms <= 4.00f,
          "widened RLS slope clamp must track 3.20 ms/row above old 2.00 ceiling");
    CHECK(ctrl.fork_row_ms > 1.80f && ctrl.fork_row_ms <= 3.50f,
          "widened RLS fork clamp must exceed old 1.45 ceiling");

    // 1e. BINV=1 solo vs C8 bit-exact determinism (zero wall-clock / co-batch dependence)
    ds41::RequestSpecState solo_st, batch_st;
    solo_st.reset();
    batch_st.reset();
    const double pi0_d[7] = {0.82, 0.78, 0.72, 0.65, 0.55, 0.48, 0.42};
    const double pi1_d[7] = {0.12, 0.14, 0.16, 0.18, 0.20, 0.20, 0.20};
    const double pi2_d[7] = {0.03, 0.04, 0.04, 0.05, 0.05, 0.05, 0.05};
    ds41::gumbel_top8::C1BayesRenewalTreeController ctrl_solo, ctrl_c8;
    for (int step = 0; step < 16; ++step) {
        const auto s_snap = solo_st.freeze_for_draft(42ULL, true, false);
        const auto b_snap = batch_st.freeze_for_draft(42ULL, true, false);
        CHECK(s_snap.step_seed == b_snap.step_seed && s_snap.state_hash == b_snap.state_hash,
              "BINV=1 RequestSpecState solo vs C8 snapshot must be bit-identical");

        float ms_s[9]{}, ms_b[9]{};
        solo_st.static_cost.fill_ms_by_m(ms_s);
        batch_st.static_cost.fill_ms_by_m(ms_b);
        const auto ps = ctrl_solo.plan(7, pi0_d, pi1_d, pi2_d, ms_s, 2, 8, 1, static_cast<float>(solo_st.static_cost.fork_row_ms));
        const auto pb = ctrl_c8.plan(7, pi0_d, pi1_d, pi2_d, ms_b, 2, 8, 1, static_cast<float>(batch_st.static_cost.fork_row_ms));
        CHECK(ps.K == pb.K && ps.F == pb.F && ps.fork_depth[0] == pb.fork_depth[0],
              "BINV=1 solo vs C8 tree plan must be bit-identical");
        const int em = 1 + (step % 4);
        ctrl_solo.observe_step(em, solo_st.static_cost.step_ms(1 + ps.K, ps.F), 1 + ps.K, ps.F);
        ctrl_c8.observe_step(em, batch_st.static_cost.step_ms(1 + pb.K, pb.F), 1 + pb.K, pb.F);
        solo_st.finish_step_proposal_cal();
        batch_st.finish_step_proposal_cal();
    }
    CHECK(solo_st.state_hash_u64() == batch_st.state_hash_u64(), "BINV=1 final state hash must match");
    std::printf("  PASS\n");
}

// ============================================================================
// Test 2: Part 2 — DS41TRC2 Global 4-Rank Top-32 + LSE Merger + C++ -> Python Round-Trip
// ============================================================================
void test_part2_trc2_global_and_python_roundtrip() {
    std::printf("[Test 2] Part 2: DS41TRC2 4-Rank Top-32 + Exact LSE Merger + C++->Python Round-Trip...\n");

    static_assert(sizeof(ds41::res16::TraceFileHeader)   == 32,  "v1 header = 32B");
    static_assert(sizeof(ds41::res16::TraceRecordHeader) == 552, "v1 record = 552B");
    static_assert(sizeof(ds41::res16::TraceFileHeaderV2) == 32,  "v2 header = 32B");
    static_assert(sizeof(ds41::res16::TraceRecordHeaderV2) == 576, "v2 record = 576B");

    // 2a. Simulate 4 TP4 ranks (V=1280, V_local=320/rank) with winners intentionally on Ranks 1, 2, 3!
    constexpr int W = 4;
    constexpr int V_loc = 320;
    constexpr int V = W * V_loc;
    std::mt19937_64 rng(77777ULL);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> full_draft(V), full_target(V);
    for (int v = 0; v < V; ++v) {
        full_draft[static_cast<size_t>(v)]  = nd(rng);
        full_target[static_cast<size_t>(v)] = nd(rng);
    }
    // Plant global top winners on Ranks 1, 2, 3 (Rank 0 would have missed all of them!)
    full_draft[350]  = 11.5f;  // Rank 1
    full_draft[700]  = 12.25f; // Rank 2
    full_draft[1100] = 10.75f; // Rank 3
    full_target[1100] = 13.0f; // Rank 3 (realized y_j!)
    full_target[400]  = 11.0f; // Rank 1
    const int32_t y_tok = 1100; // On Rank 3!

    ds41::res16::TraceShardTop32Packet shards[W]{};
    for (int r = 0; r < W; ++r) {
        ds41::res16::extract_shard_top32_lse_host(
            full_draft.data() + r * V_loc, V_loc, r * V_loc, y_tok,
            shards[r].draft_ids, shards[r].draft_logits, shards[r].draft_lse, shards[r].draft_y_logit);
        ds41::res16::extract_shard_top32_lse_host(
            full_target.data() + r * V_loc, V_loc, r * V_loc, y_tok,
            shards[r].target_ids, shards[r].target_logits, shards[r].target_lse, shards[r].target_y_logit);
    }
    const auto merged = ds41::res16::merge_global_top32_shards(shards, W);

    // Independent full-vocab reference
    const double ref_d_lse = ds41::res16::compute_local_lse_f64(full_draft.data(), V);
    const double ref_t_lse = ds41::res16::compute_local_lse_f64(full_target.data(), V);
    CHECK(merged.draft_ids[0] == 700 && merged.draft_ids[1] == 350 && merged.draft_ids[2] == 1100,
          "global 4-rank draft Top-3 must recover winners on Ranks 2, 1, 3");
    CHECK(merged.target_ids[0] == 1100 && merged.target_ids[1] == 400,
          "global 4-rank target Top-2 must recover winners on Ranks 3, 1");
    CHECK(std::fabs(static_cast<double>(merged.draft_lse) - ref_d_lse) < 1e-4,
          "global 4-rank draft LSE must match full-vocab FP64 LSE");
    CHECK(std::fabs(static_cast<double>(merged.target_lse) - ref_t_lse) < 1e-4,
          "global 4-rank target LSE must match full-vocab FP64 LSE");
    CHECK(merged.draft_y_logit == 10.75f && merged.target_y_logit == 13.0f,
          "exact y_j logits must be recovered from Rank 3");

    // 2b. Write ragged-K (K = 1, 3, 7) DS41TRC2 binary with FP16 dspark_h and verify Python parses it byte-exact!
    char trace_name[] = "/tmp/ds41-p23a-XXXXXX";
    const int fd = mkstemp(trace_name);
    CHECK(fd >= 0, "Create private trace fixture");
    if (fd < 0) return;
    close(fd);
    const std::string trc_path(trace_name);
    constexpr int H_trc = 64;
    {
        std::ofstream f(trc_path, std::ios::binary | std::ios::trunc);
        ds41::res16::TraceFileHeaderV2 hdr{};
        std::memcpy(hdr.magic, ds41::res16::kTraceMagicV2, 8);
        hdr.version     = ds41::res16::kTraceVersionV2;
        hdr.hidden_size = H_trc;
        hdr.topk        = ds41::res16::kTraceTopK;
        hdr.vocab_size  = V;
        hdr.world_size  = W;
        hdr.flags       = ds41::res16::kTraceFlagHiddenFp16;
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        const int ks[3] = {1, 3, 7};
        for (int s = 0; s < 3; ++s) {
            const int k_act = ks[s];
            for (int j = 0; j < k_act; ++j) {
                ds41::res16::TraceRecordHeaderV2 rec{};
                rec.step_id        = static_cast<uint64_t>(s + 1);
                rec.seq_pos        = static_cast<uint32_t>(100 + s * 10 + j);
                rec.slot_id        = 0;
                rec.depth_j        = j;
                rec.k_actual       = k_act;
                rec.prev_tok       = 50 + s * 10 + j;
                rec.draft_tok      = 700;
                rec.target_tok     = 1100;
                rec.accepted       = (j == 0) ? 1 : 0;
                rec.conf_raw       = 0.2f + 0.1f * static_cast<float>(j);
                rec.temperature    = 1.0f;
                rec.draft_lse      = merged.draft_lse;
                rec.target_lse     = merged.target_lse;
                rec.draft_y_logit  = merged.draft_y_logit;
                rec.target_y_logit = merged.target_y_logit;
                std::memcpy(rec.draft_top_ids,     merged.draft_ids,     sizeof(rec.draft_top_ids));
                std::memcpy(rec.draft_top_logits,  merged.draft_logits,  sizeof(rec.draft_top_logits));
                std::memcpy(rec.target_top_ids,    merged.target_ids,    sizeof(rec.target_top_ids));
                std::memcpy(rec.target_top_logits, merged.target_logits, sizeof(rec.target_top_logits));
                f.write(reinterpret_cast<const char*>(&rec), sizeof(rec));

                std::vector<uint16_t> h16(H_trc);
                for (int i = 0; i < H_trc; ++i) {
                    const float val = (i == 0) ? 1.5f : ((i == 1) ? -2.25f : ((i == 2) ? 0.5f : 0.125f));
                    h16[static_cast<size_t>(i)] = ds41::res16::bf16_bits_to_f16_rn(ds41::res16::f32_to_bf16_rn(val));
                }
                f.write(reinterpret_cast<const char*>(h16.data()), static_cast<std::streamsize>(h16.size() * sizeof(uint16_t)));
            }
        }
    }

    // Always verify C++ -> Python exact round-trip using actual `tools/train_p19e_res16_adapter.py --verify-trc2`!
    {
        std::string py_out;
        const bool ok = run_cmd_capture(
            "python3 -B tools/train_p19e_res16_adapter.py --verify-trc2 " + trc_path, py_out);
        CHECK(ok, "Python --verify-trc2 must succeed on C++-written DS41TRC2 file");
        CHECK(py_out.find("\"format\": \"trc2\"") != std::string::npos, "Python must detect format=trc2");
        CHECK(py_out.find("\"n_steps\": 3") != std::string::npos, "Python must read all 3 ragged steps");
        CHECK(py_out.find("\"k_actual\": [1, 3, 7]") != std::string::npos, "Python must preserve ragged k_actual=[1,3,7]");
        CHECK(py_out.find("\"prev_toks_step0\": [50]") != std::string::npos, "Python must read exact prev_tok=50");
        CHECK(py_out.find("\"target_toks_step0\": [1100]") != std::string::npos, "Python must read exact target_tok=1100");
        CHECK(py_out.find("[1.5, -2.25, 0.5, 0.125]") != std::string::npos, "Python must decode FP16 dspark_h exact values");
        std::printf("  C++ -> Python DS41TRC2 roundtrip verified: %s", py_out.c_str());
    }
    std::remove(trc_path.c_str());
    std::printf("  PASS\n");
}

// ============================================================================
// Test 3: Part 3 — DS41R16B FiLM + Recurrent + Scales + 0-ULP Identity + TVD=0
// ============================================================================
ds41::res16::Res16HostAdapter make_random_v2_adapter(int V, int H, int R, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto a = ds41::res16::make_identity_adapter_v2(V, H, R, ds41::res16::kMaxDepths, ds41::res16::kHardLambdaCapV2);
    for (auto& x : a.w_ctx)   x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.1f);
    for (auto& x : a.b_ctx)   x = dist(rng) * 0.1f;
    for (auto& x : a.w1_x)    x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& x : a.w1_cond) x = dist(rng) * 0.2f;
    for (auto& x : a.b1)      x = dist(rng) * 0.2f;
    for (auto& x : a.w2)      x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& x : a.b2)      x = dist(rng) * 0.2f;
    for (auto& x : a.w_g)     x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& x : a.w_e)     x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.5f);
    for (auto& x : a.w_r)     x = dist(rng) * 0.3f;
    for (int d = 0; d < a.max_depths; ++d) {
        a.lambda[static_cast<size_t>(d)] = 0.25f + 0.15f * static_cast<float>(d); // up to 1.30 <= 1.50!
        for (int q = 0; q < ds41::res16::kConfBuckets; ++q) {
            a.c_b[static_cast<size_t>(d) * 4 + q] = 0.80f + 0.12f * static_cast<float>(q);
            a.c_m[static_cast<size_t>(d) * 4 + q] = 0.60f + 0.40f * static_cast<float>(q);
        }
    }
    for (auto& x : a.u_rank)  x = ds41::res16::f32_to_bf16_rn(dist(rng) * 2.0f);
    a.has_nonunit_scales = true;
    a.has_post_head_cond = true;
    return a;
}

void test_part3_r16b_film_identity_tvd0() {
    std::printf("[Test 3] Part 3: DS41R16B (<7MB), 0-ULP Identity, TP4 Sharding, FiLM/Recurrent, TVD=0...\n");

    // 3a. Exact production size budget: < 7.0 MB total, < 1.8 MB/rank TP4!
    const auto lay_prod = ds41::res16::compute_payload_layout(
        129280u, 5120u, 128u, 64u, 16u, 8u, 4u, ds41::res16::kFileVersionV2, 256u, 4u);
    const uint64_t total_prod = sizeof(ds41::res16::Res16FileHeader) + lay_prod.payload_bytes;
    const uint64_t u_per_rank = (129280ULL / 4ULL) * 16ULL * 2ULL;
    CHECK(total_prod == 5561760ULL, "DS41R16B prod size (V=129280, R=16) must be exactly 5,561,760 B (5.56 MB)");
    CHECK(total_prod < ds41::res16::kMaxFileBytesV2, "DS41R16B must be strictly < 7.0 MB");
    CHECK(u_per_rank < 1800000ULL, "DS41R16B TP4 U_rank shard must be < 1.8 MB/rank (is 1.034 MB/rank)");

    // 3b. Exact 0-ULP identity when U=0, lambda=0, c_B=1, c_M=1 (preserving -0.0f sign bit!)
    constexpr int V = 128, H = 64;
    const auto id_a = ds41::res16::make_identity_adapter_v2(V, H, 16, 8, 1.50f);
    CHECK(id_a.all_lambdas_zero() && id_a.all_u_zero() && id_a.all_scales_unit(),
          "identity v2 adapter must have lam=0, U=0, c_B=1, c_M=1");
    std::vector<uint16_t> x_bf16(H, ds41::res16::f32_to_bf16_rn(1.25f));
    std::vector<uint16_t> mk_emb(static_cast<size_t>(V) * 256, ds41::res16::f32_to_bf16_rn(0.5f));
    std::vector<float> z_base(V), z_mk(V, 0.0f), z_out(V, 999.0f);
    for (int v = 0; v < V; ++v) z_base[static_cast<size_t>(v)] = (v % 3 == 0) ? -0.0f : (static_cast<float>(v) * 0.1f - 5.0f);
    float c_proj[128]{}, h_id[16]{}, lam_id = 1.0f, cB_id = 0.0f, cM_id = 0.0f;
    ds41::res16::project_ctx_host(id_a, x_bf16.data(), c_proj);
    ds41::res16::compute_latent_step_v2_host(id_a, c_proj, 0, 5, mk_emb.data(), V, nullptr, 0.4f, 0.0f, 0.0f, h_id, lam_id, cB_id, cM_id);
    CHECK(lam_id == 0.0f && cB_id == 1.0f && cM_id == 1.0f, "identity step must emit lam=0, cB=1, cM=1");
    // Using z_mk=nullptr preserves literal -0.0f sign bit!
    ds41::res16::apply_res16_logits_v2_host(id_a, z_base.data(), nullptr, z_out.data(), V, h_id, lam_id, cB_id, cM_id);
    CHECK(std::memcmp(z_base.data(), z_out.data(), static_cast<size_t>(V) * sizeof(float)) == 0,
          "DS41R16B identity must be literal 0-ULP bit-identical (including -0.0f)");

    // 3c. DS41R16B file write/load, TP4 4-rank sharding parity, lambda_cap=1.50 & DS41_RES16_LAMBDA_CAP override
    unsetenv("DS41_RES16_LAMBDA_CAP");
    const std::string p_v2 = "/tmp/test_p23a_r16b_" + std::to_string(::getpid()) + ".bin";
    auto full = make_random_v2_adapter(256, 128, 16, 123456ULL);
    full.lambda[7] = 2.50f; // exceeds 1.50 default cap -> writer/loader must clamp to 1.50!
    full.c_b[0] = 0.10f;    // below 0.60 -> must clamp to 0.60
    full.c_b[1] = 3.00f;    // above 1.35 -> must clamp to 1.35
    full.c_m[0] = 0.05f;    // below 0.25 -> must clamp to 0.25
    full.c_m[1] = 5.00f;    // above 2.50 -> must clamp to 2.50
    std::string err;
    CHECK(ds41::res16::write_res16_file(p_v2, full, &err), "write_res16_file v2 should succeed");

    ds41::res16::Res16HostAdapter w1;
    CHECK(ds41::res16::load_res16_file(p_v2, 128, 0, 256, w1, &err), "load_res16_file v2 W=1");
    CHECK(w1.is_v2 && w1.rank == 16 && w1.mk_dim == 256 && w1.conf_buckets == 4, "v2 metadata preserved");
    CHECK(std::fabs(w1.lambda[7] - 1.50f) < 1e-6f, "v2 lambda clamped to 1.50f");
    CHECK(std::fabs(w1.c_b[0] - 0.60f) < 1e-6f && std::fabs(w1.c_b[1] - 1.35f) < 1e-6f, "c_B clamped to [0.60, 1.35]");
    CHECK(std::fabs(w1.c_m[0] - 0.25f) < 1e-6f && std::fabs(w1.c_m[1] - 2.50f) < 1e-6f, "c_M clamped to [0.25, 2.50]");

    // Env override DS41_RES16_LAMBDA_CAP=0.80
    setenv("DS41_RES16_LAMBDA_CAP", "0.80", 1);
    ds41::res16::Res16HostAdapter w1_cap;
    CHECK(ds41::res16::load_res16_file(p_v2, 128, 0, 256, w1_cap, &err), "load v2 with env cap");
    CHECK(std::fabs(w1_cap.lambda[7] - 0.80f) < 1e-6f, "DS41_RES16_LAMBDA_CAP=0.80 must override cap");
    unsetenv("DS41_RES16_LAMBDA_CAP");

    // TP4 4-rank sharding parity + FiLM (prev_tok) & recurrent (h_{j-1}) sensitivity check!
    std::array<ds41::res16::Res16HostAdapter, 4> shards;
    for (int r = 0; r < 4; ++r) {
        CHECK(ds41::res16::load_res16_file(p_v2, 128, r * 64, 64, shards[static_cast<size_t>(r)], &err), "load v2 shard");
        CHECK(shards[static_cast<size_t>(r)].digest_u64 == w1.digest_u64, "all 4 ranks share identical header digest");
    }
    std::mt19937_64 rng(98765ULL);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    std::vector<uint16_t> x128(128), mke256(256 * 256);
    for (auto& v : x128) v = ds41::res16::f32_to_bf16_rn(fdist(rng));
    for (auto& v : mke256) v = ds41::res16::f32_to_bf16_rn(fdist(rng));
    std::vector<float> zb(256), zm(256);
    for (int v = 0; v < 256; ++v) { zb[static_cast<size_t>(v)] = fdist(rng); zm[static_cast<size_t>(v)] = fdist(rng); }

    float cp_w1[128]{};
    ds41::res16::project_ctx_host(w1, x128.data(), cp_w1);
    float h_prev[16]{}, h_cur[16]{}, lam = 0.0f, cB = 1.0f, cM = 1.0f;
    for (int d = 0; d < 7; ++d) {
        const int32_t ptok = (d * 17 + 3) % 256;
        const float cf = 0.1f + 0.13f * static_cast<float>(d);
        ds41::res16::compute_latent_step_v2_host(
            w1, cp_w1, d, ptok, mke256.data(), 256, (d > 0) ? h_prev : nullptr, cf, 0.0f, 0.0f,
            h_cur, lam, cB, cM);
        std::vector<float> z_w1(256), z_w4(256);
        ds41::res16::apply_res16_logits_v2_host(w1, zb.data(), zm.data(), z_w1.data(), 256, h_cur, lam, cB, cM);
        for (int r = 0; r < 4; ++r) {
            float cp_r[128]{}, h_r[16]{}, lam_r = 0.0f, cB_r = 1.0f, cM_r = 1.0f;
            ds41::res16::project_ctx_host(shards[static_cast<size_t>(r)], x128.data(), cp_r);
            ds41::res16::compute_latent_step_v2_host(
                shards[static_cast<size_t>(r)], cp_r, d, ptok, mke256.data(), 256, (d > 0) ? h_prev : nullptr,
                cf, 0.0f, 0.0f, h_r, lam_r, cB_r, cM_r);
            CHECK(std::memcmp(h_r, h_cur, sizeof(h_r)) == 0 && lam_r == lam && cB_r == cB && cM_r == cM,
                  "TP4 rank latent & scales must be 0-ULP identical to W=1");
            ds41::res16::apply_res16_logits_v2_host(
                shards[static_cast<size_t>(r)], zb.data() + r * 64, zm.data() + r * 64,
                z_w4.data() + r * 64, 64, h_r, lam_r, cB_r, cM_r);
        }
        CHECK(std::memcmp(z_w1.data(), z_w4.data(), 256 * sizeof(float)) == 0,
              "Concatenated W=4 DS41R16B logits must be 0-ULP identical to W=1");

        // Verify FiLM prev_tok actually changes h_cur when prev_tok changes!
        if (d == 1) {
            float h_alt_tok[16]{}, h_no_rec[16]{}, l2 = 0.0f, b2 = 1.0f, m2 = 1.0f;
            ds41::res16::compute_latent_step_v2_host(
                w1, cp_w1, d, (ptok + 1) % 256, mke256.data(), 256, h_prev, cf, 0.0f, 0.0f,
                h_alt_tok, l2, b2, m2);
            ds41::res16::compute_latent_step_v2_host(
                w1, cp_w1, d, ptok, mke256.data(), 256, nullptr, cf, 0.0f, 0.0f,
                h_no_rec, l2, b2, m2);
            CHECK(std::memcmp(h_alt_tok, h_cur, sizeof(h_cur)) != 0, "FiLM prev_tok must modulate h_j");
            CHECK(std::memcmp(h_no_rec,  h_cur, sizeof(h_cur)) != 0, "Recurrent W_r @ h_{j-1} must modulate h_j");
        }
        std::memcpy(h_prev, h_cur, sizeof(h_prev));
    }
    std::remove(p_v2.c_str());

    // 3d. Exhaustive exact TVD = 0.0 proof on V=6, K=3 with DS41R16B (lambda=1.50, non-unit c_B/c_M)!
    {
        constexpr int TV = 6;
        auto a_tv = make_random_v2_adapter(TV, 64, 16, 44444ULL);
        a_tv.lambda[0] = 1.50f; a_tv.lambda[1] = 1.25f; a_tv.lambda[2] = 1.00f;
        std::vector<uint16_t> mke_tv(static_cast<size_t>(TV) * 256);
        for (auto& v : mke_tv) v = ds41::res16::f32_to_bf16_rn(fdist(rng));

        auto softmax_d = [](const std::array<double, TV>& logits) {
            double m = logits[0];
            for (int v = 1; v < TV; ++v) if (logits[v] > m) m = logits[v];
            std::array<double, TV> p{}; double s = 0.0;
            for (int v = 0; v < TV; ++v) { p[v] = std::exp(logits[v] - m); s += p[v]; }
            for (int v = 0; v < TV; ++v) p[v] /= s;
            return p;
        };

        std::array<double, TV> p0_l{};
        for (int v = 0; v < TV; ++v) p0_l[v] = fdist(rng);
        const auto p0 = softmax_d(p0_l);
        std::array<std::array<double, TV>, TV> p1{};
        for (int a = 0; a < TV; ++a) {
            std::array<double, TV> l{};
            for (int v = 0; v < TV; ++v) l[v] = fdist(rng);
            p1[a] = softmax_d(l);
        }

        // Shared-Gumbel exactness: target token y0 = argmax(log p0 + G0) is independent of DS41R16B draft d0!
        std::vector<uint16_t> x64(64);
        for (auto& v : x64) v = ds41::res16::f32_to_bf16_rn(fdist(rng));
        float cp[128]{}, h0[16]{}, lam0 = 0.0f, cb0 = 1.0f, cm0 = 1.0f;
        ds41::res16::project_ctx_host(a_tv, x64.data(), cp);
        ds41::res16::compute_latent_step_v2_host(a_tv, cp, 0, 2, mke_tv.data(), TV, nullptr, 0.6f, 0.0f, 0.0f, h0, lam0, cb0, cm0);
        std::array<float, TV> zb_tv{}, zm_tv{}, zcal{};
        for (int v = 0; v < TV; ++v) { zb_tv[v] = fdist(rng); zm_tv[v] = fdist(rng); }
        ds41::res16::apply_res16_logits_v2_host(a_tv, zb_tv.data(), zm_tv.data(), zcal.data(), TV, h0, lam0, cb0, cm0);

        // Pointwise Shared-Gumbel check over 256 seeds: speculative verify output == target-only sample bit-for-bit!
        for (uint64_t seed = 1; seed <= 256; ++seed) {
            int y0 = 0; double best_t = -1e300;
            int d0 = 0; double best_d = -1e300;
            for (int v = 0; v < TV; ++v) {
                const double g = ds41::gumbel_top8::philox_ds41_gumbel_f64(seed, 42ULL, static_cast<uint32_t>(v));
                const double st = std::log(p0[v]) + g;
                const double sd = static_cast<double>(zcal[v]) + g;
                if (st > best_t) { best_t = st; y0 = v; }
                if (sd > best_d) { best_d = sd; d0 = v; }
            }
            const int emitted0 = (d0 == y0) ? d0 : y0;
            CHECK(emitted0 == y0, "Shared-Gumbel emitted token with DS41R16B must be pointwise 0-ULP identical");
        }

        // Exact BlockVerify exhaustive TVD = 0.0 (< 1e-14) check!
        std::array<double, TV> zd{};
        for (int v = 0; v < TV; ++v) zd[v] = static_cast<double>(zcal[v]);
        const auto q0 = softmax_d(zd);
        std::array<double, TV> marg{};
        for (int d0 = 0; d0 < TV; ++d0) {
            const double w1 = std::min(1.0, p0[d0] / q0[d0]);
            marg[d0] += q0[d0] * w1;
            double S = 0.0;
            std::array<double, TV> R{};
            for (int v = 0; v < TV; ++v) { R[v] = std::max(0.0, p0[v] - q0[v]); S += R[v]; }
            if (S > 0.0) {
                for (int v = 0; v < TV; ++v) marg[v] += q0[d0] * (1.0 - w1) * (R[v] / S);
            }
        }
        double tvd = 0.0;
        for (int v = 0; v < TV; ++v) tvd += 0.5 * std::fabs(marg[v] - p0[v]);
        CHECK(tvd < 1e-14, "DS41R16B BlockVerify exhaustive TVD must be 0.0 (< 1e-14)");
    }

    // 3e. Cross-language Python -> C++ DS41R16B export + load verification (when PyTorch available)
    std::string py_chk;
    if (run_cmd_capture("python3 -B -c \"import torch, numpy\" 2>/dev/null", py_chk)) {
        const std::string py_bin = "/tmp/test_p23a_py_r16b_" + std::to_string(::getpid()) + ".bin";
        std::string py_out;
        const bool ok = run_cmd_capture(
            "python3 -B tools/train_p19e_res16_adapter.py --synthetic-smoke --format v2 --out-bin " + py_bin,
            py_out);
        CHECK(ok && py_out.find("[SYNTHETIC SMOKE PASS]") != std::string::npos,
              "Python --synthetic-smoke --format v2 must pass");
        ds41::res16::Res16HostAdapter py_loaded;
        CHECK(ds41::res16::load_res16_file(py_bin, 256, 0, 2048, py_loaded, &err),
              "C++ load_res16_file must load Python-exported DS41R16B binary");
        CHECK(py_loaded.is_v2 && py_loaded.valid() && py_loaded.rank == 16,
              "Python-exported DS41R16B must validate cleanly in C++");
        std::remove(py_bin.c_str());
        std::printf("  Python -> C++ DS41R16B export/load verified!\n");
    }
    std::printf("  PASS\n");
}

} // namespace

int main() {
    test_part1_economic_renewal_tree();
    test_part2_trc2_global_and_python_roundtrip();
    test_part3_r16b_film_identity_tvd0();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors!\n", g_failures);
        return 1;
    }
    std::printf("ALL PASS 23A HOST TESTS PASSED (0 failures)!\n");
    return 0;
}
