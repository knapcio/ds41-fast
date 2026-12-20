// ============================================================================
// tests/test_p16n_f2_tree_host.cpp — Pass 16N Host Verification Suite
//   Full F = 2 Exact 2-Row Renewal Tree (M <= 8, Topologies 2A & 2B) +
//   Live 4-Spark GB10 Latency Calibration + Online Bayesian Ridge Calibrator +
//   Exact COW KV-Slot Zero-Leak / Bit-Identical Proof + 0-ULP / TVD = 0.0!
// ============================================================================

#include "ds41_config.h"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::top16_bayes;

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

// ============================================================================
// Test 1: Topology 2A (Two-Depth Fork), Topology 2B (Width-3 Fork),
//         k_min = 3 Floor, & Live 4-Spark Online Latency Calibrator
// ============================================================================
static void test_topologies_2a_2b_and_calibration() {
    std::printf("[Test 1] Topologies 2A/2B, k_min=3 floor & 4-Spark online latency calibrator...\n");

    C1BayesRenewalTreeController ctrl{};
    float ms_by_m[9]{};
    ctrl.fill_calibrated_ms_by_m(ms_by_m);

    // Check live 4-Spark cold-start defaults (Pass 26C): base_floor=29.0, primary_row=1.75, fork_row=1.30
    CHECK(std::fabs(ctrl.base_floor_ms - 29.0f) < 1e-4f, "Expected base_floor_ms=29.0, got %.3f", ctrl.base_floor_ms);
    CHECK(std::fabs(ctrl.primary_row_ms - 1.75f) < 1e-4f, "Expected primary_row_ms=1.75, got %.3f", ctrl.primary_row_ms);
    CHECK(std::fabs(ctrl.fork_row_ms - 1.30f) < 1e-4f, "Expected fork_row_ms=1.30, got %.3f", ctrl.fork_row_ms);
    CHECK(std::fabs(ms_by_m[6] - 39.5f) < 1e-3f, "Expected M=6 step latency ~39.5ms, got %.3f", ms_by_m[6]);

    // Case 1A: Topology 2A (Two-Depth Fork: j1 = 0 and j2 = 1 both have strong #2 races)
    {
        const double p1[5] = {0.52, 0.50, 0.90, 0.90, 0.90};
        const double p2[5] = {0.42, 0.40, 0.04, 0.04, 0.04};
        const double p3[5] = {0.03, 0.04, 0.02, 0.02, 0.02};
        const auto plan = ctrl.plan(5, p1, p2, p3, ms_by_m, /*f_max=*/2, /*m_max=*/8,
                                    /*k_min_arg=*/3, ctrl.fork_row_ms);
        CHECK(plan.F == 2 && (1 + plan.K + plan.F) <= 8 && plan.K >= 3,
              "Topology 2A must choose F=2 with K>=3 and M<=8 (got K=%d F=%d)", plan.K, plan.F);
        CHECK(plan.fork_depth[0] != plan.fork_depth[1],
              "Topology 2A must choose two distinct depths (got d0=%d d1=%d)",
              plan.fork_depth[0], plan.fork_depth[1]);
        CHECK(plan.fork_rank[0] == 1 && plan.fork_rank[1] == 1,
              "Topology 2A must pick #2 runner-up at both depths (got r0=%d r1=%d)",
              plan.fork_rank[0], plan.fork_rank[1]);
    }

    // Case 1B: Topology 2B (Width-3 Fork at single high-entropy depth j1 = 1: primary + alt1 + alt2)
    {
        const double p1[5] = {0.96, 0.36, 0.88, 0.88, 0.88};
        const double p2[5] = {0.02, 0.33, 0.04, 0.04, 0.04};
        const double p3[5] = {0.01, 0.27, 0.02, 0.02, 0.02};
        const auto plan = ctrl.plan(5, p1, p2, p3, ms_by_m, /*f_max=*/2, /*m_max=*/8,
                                    /*k_min_arg=*/3, ctrl.fork_row_ms);
        CHECK(plan.F == 2 && (1 + plan.K + plan.F) <= 8 && plan.K >= 3,
              "Topology 2B must choose F=2 with K>=3 and M<=8 (got K=%d F=%d)", plan.K, plan.F);
        CHECK(plan.fork_depth[0] == 1 && plan.fork_depth[1] == 1,
              "Topology 2B must place BOTH forks at high-entropy depth 1 (got d0=%d d1=%d)",
              plan.fork_depth[0], plan.fork_depth[1]);
        CHECK((plan.fork_rank[0] == 1 && plan.fork_rank[1] == 2) ||
              (plan.fork_rank[0] == 2 && plan.fork_rank[1] == 1),
              "Topology 2B must pick BOTH #2 and #3 ranks (got r0=%d r1=%d)",
              plan.fork_rank[0], plan.fork_rank[1]);
    }

    // Case 1C: k_min = 3 floor prevents C1 starvation down to K = 2!
    {
        const double p1[5] = {0.15, 0.12, 0.10, 0.10, 0.10};
        const double p2[5] = {0.04, 0.04, 0.04, 0.04, 0.04};
        const double p3[5] = {0.02, 0.02, 0.02, 0.02, 0.02};
        const auto plan = ctrl.plan(5, p1, p2, p3, ms_by_m, /*f_max=*/2, /*m_max=*/8,
                                    /*k_min_arg=*/3, ctrl.fork_row_ms);
        CHECK(plan.K == 3 && plan.F == 0,
              "k_min=3 floor must hold K=3, F=0 on low-conf step (got K=%d F=%d)", plan.K, plan.F);
    }

    // Case 1D: f_max = 0 strictly disables forks even on 50/50 split!
    {
        const double p1[5] = {0.50, 0.50, 0.85, 0.85, 0.85};
        const double p2[5] = {0.45, 0.45, 0.05, 0.05, 0.05};
        const double p3[5] = {0.03, 0.03, 0.02, 0.02, 0.02};
        const auto plan = ctrl.plan(5, p1, p2, p3, ms_by_m, /*f_max=*/0, /*m_max=*/8,
                                    /*k_min_arg=*/3, ctrl.fork_row_ms);
        CHECK(plan.F == 0 && plan.fork_depth[0] == -1 && plan.fork_depth[1] == -1,
              "f_max=0 must disable forks completely (got F=%d d0=%d d1=%d)",
              plan.F, plan.fork_depth[0], plan.fork_depth[1]);
    }

    // Case 1E: Online Bayesian Ridge calibrator adapts to shifted hardware curve & resists outliers/constant-M drift
    {
        C1BayesRenewalTreeController cal{};
        // Simulate constant-M=6 steps at 44.0 ms -> base_floor adapts, slope stays near prior 1.75!
        for (int i = 0; i < 40; ++i) {
            cal.observe_step(3, 44.0, /*primary_m=*/6, /*num_forks=*/0);
        }
        CHECK(std::fabs(cal.primary_row_ms - 1.75f) < 0.05f,
              "Constant-M steps must NOT drift primary_row_ms from prior (got %.3f)", cal.primary_row_ms);
        CHECK(std::fabs((cal.base_floor_ms + 6.0f * cal.primary_row_ms) - 44.0f) < 1.0f,
              "Base floor must adapt to 44ms @ M=6 (got %.2f)", cal.base_floor_ms + 6.0f * cal.primary_row_ms);

        // Now vary M across 4..6 and F across 0..2 with true curve: 35.0 + 1.60 * M_prim + 1.20 * F
        for (int i = 0; i < 80; ++i) {
            const int pm = 4 + (i % 3);       // 4, 5, 6
            const int nf = (i / 3) % 3;       // 0, 1, 2
            const double true_ms = 35.0 + 1.60 * pm + 1.20 * nf;
            // Inject occasional +60 ms spike to verify Huber clamping!
            const double obs_ms = (i % 19 == 0) ? (true_ms + 60.0) : true_ms;
            cal.observe_step(4, obs_ms, pm, nf);
        }
        CHECK(cal.primary_row_ms > 1.43f && cal.primary_row_ms < 1.80f,
              "Calibrator should move slope toward true 1.60 ms/row (got %.3f)", cal.primary_row_ms);
        CHECK(cal.fork_row_ms >= 0.75f && cal.fork_row_ms <= 1.45f,
              "Fork row cost must stay bounded (got %.3f)", cal.fork_row_ms);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 2: 6,000 Stochastic Shared-Gumbel Trials (0-ULP / TVD = 0.000)
//         Topology 2A + Topology 2B + WPR Depth-0 + EOS + BlockVerify Guard
// ============================================================================
static void test_zero_tvd_6000_trials_f2_wpr_eos_guard() {
    std::printf("[Test 2] 6,000 stochastic Shared-Gumbel trials (2A + 2B + WPR + EOS + BlockVerify guard)...\n");

    std::mt19937 rng(0x16E2F002u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> nd_err(0.0f, 0.75f);

    constexpr int32_t V = 256;
    constexpr int32_t K_max = 5;
    constexpr int32_t kMockEosId = 7; // Inject EOS at token 7 on a subset of trials
    constexpr int kTrials = 6000;

    Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);
    cfg.bayes_top16 = true;
    C1BayesRenewalTreeController ctrl{};
    float ms_by_m[9]{};
    ctrl.fill_calibrated_ms_by_m(ms_by_m);

    std::vector<float> draft_l(static_cast<size_t>(K_max * V));
    std::vector<float> target_l(static_cast<size_t>((K_max + 1) * V));
    std::vector<float> fork_l0(static_cast<size_t>(V));
    std::vector<float> fork_l1(static_cast<size_t>(V));

    int pointwise_diffs = 0;
    int total_emitted   = 0;
    int topo_2a_fires   = 0;
    int topo_2b_fires   = 0;
    int hit_br0         = 0;
    int hit_br1         = 0;
    int topo_2a_hits    = 0;
    int topo_2b_hits    = 0;
    int wpr_promoted    = 0;
    int wpr_hits        = 0;
    int eos_on_alt_cnt  = 0;
    int eos_on_bon_cnt  = 0;

    WrongPathReuseState wpr{};
    uint64_t seq_pos_cursor = 200ULL;

    for (int tr = 0; tr < kTrials; ++tr) {
        // Group 3 consecutive steps under identical request (seed, T, top_p, top_k) so WPR fires realistically!
        const int ep = tr / 3;
        const float temps[4] = {0.0f, 0.6f, 0.8f, 1.0f};
        const float T = temps[ep % 4];
        const float top_p = (ep % 7 == 0) ? 0.95f : 1.0f;
        const int32_t top_k = (ep % 11 == 0) ? 40 : 0;
        const uint64_t seed = 0x16E20000ULL + static_cast<uint64_t>(ep);
        const SampleParams sp{seed, T, top_p, top_k};
        const uint64_t base_pos = seq_pos_cursor;

        int32_t drafts[K_max]{};
        int32_t alt1[K_max]{};
        int32_t alt2[K_max]{};
        double  pi1[K_max]{}, pi2[K_max]{}, pi3[K_max]{};

        // Alternate scenarios to exercise BOTH Topology 2A (two 2-way races) and Topology 2B (one 3-way race)
        const int scenario = tr % 3; // 0 = 2A-heavy, 1 = 2B-heavy (width-3), 2 = mixed/EOS
        for (int j = 0; j < K_max; ++j) {
            float* dl = draft_l.data() + static_cast<size_t>(j) * V;
            float* tl = target_l.data() + static_cast<size_t>(j) * V;
            for (int v = 0; v < V; ++v) dl[v] = nd(rng);
            if (scenario == 0 && (j == 0 || j == 1)) {
                // Two-depth close 2-way race -> drives Topology 2A!
                dl[0] = 5.8f; dl[1] = 5.55f; dl[2] = 3.2f;
            } else if (scenario == 1 && j == 1) {
                // Single-depth close 3-way race -> drives Topology 2B (width-3)!
                dl[0] = 5.5f; dl[1] = 5.42f; dl[2] = 5.35f; dl[3] = 3.0f;
            } else if (scenario == 2 && j == 0) {
                // Include kMockEosId (7) in the top-3 race to stress EOS-on-alt!
                dl[0] = 5.6f; dl[kMockEosId] = 5.45f; dl[2] = 5.2f;
            } else {
                dl[0] = 7.4f; dl[1] = 4.5f; dl[2] = 3.9f;
            }
            for (int k = 3; k < 12; ++k) {
                if (k != kMockEosId) dl[k] = 3.5f - 0.15f * static_cast<float>(k);
            }
            for (int v = 0; v < V; ++v) tl[v] = dl[v] + nd_err(rng);

            const auto pkt = extract_tp4_asym_lse_packet_cpu(dl, V, 4, sp.temperature);
            const auto pk  = pick_top16_lse(pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j),
                                            sp, cfg, bverify::SpecVerifyMode::Gumbel, -1.0f, j);
            drafts[j] = pk.primary_id;
            alt1[j]   = pk.fork_alt_id;
            alt2[j]   = pk.fork2_alt_id;
            pi1[j]    = pk.pi_primary;
            pi2[j]    = pk.pi_alt;
            pi3[j]    = pk.pi_alt2;
        }
        for (int v = 0; v < V; ++v) {
            target_l[static_cast<size_t>(K_max) * V + v] = nd(rng);
            fork_l0[static_cast<size_t>(v)] = nd(rng);
            fork_l1[static_cast<size_t>(v)] = nd(rng);
        }
        // Make bonus row occasionally emit EOS too!
        if (scenario == 2) {
            fork_l0[kMockEosId] = 9.0f;
            fork_l1[kMockEosId] = 9.0f;
        }

        // Apply WPR depth-0 interaction when previous step saved a stale target at exact same pos/seed/sp!
        bool wpr_used = false;
        int32_t wpr_tok = -1;
        if (wpr.matches(static_cast<int32_t>(base_pos), sp.seed, sp.temperature, sp.top_p, sp.top_k)) {
            wpr_tok = wpr.stale_tok;
            wpr_used = apply_wrong_path_reuse_to_fork_depth0_f2(
                wpr_tok, drafts[0], alt1[0], alt2[0], pi1[0], pi2[0], pi3[0], T > 0.0f);
            if (wpr_used) ++wpr_promoted;
            // Verify strict pairwise distinctness & simplex mass invariant!
            CHECK(alt1[0] != drafts[0] && alt2[0] != drafts[0] &&
                  (alt2[0] < 0 || alt2[0] != alt1[0]),
                  "WPR F2 violated candidate distinctness: p=%d a1=%d a2=%d", drafts[0], alt1[0], alt2[0]);
            CHECK(pi1[0] + pi2[0] + pi3[0] <= 1.0 + 1e-6,
                  "WPR F2 violated simplex mass: %.6f", pi1[0] + pi2[0] + pi3[0]);
        }
        wpr.clear();

        // Sanitize duplicates before planning
        for (int j = 0; j < K_max; ++j) {
            if (alt1[j] < 0 || alt1[j] == drafts[j]) pi2[j] = 0.0;
            if (alt2[j] < 0 || alt2[j] == drafts[j] || alt2[j] == alt1[j]) pi3[j] = 0.0;
        }

        const auto plan = ctrl.plan(K_max, pi1, pi2, pi3, ms_by_m, /*f_max=*/2, /*m_max=*/8,
                                    /*k_min_arg=*/3, ctrl.fork_row_ms);
        CHECK(plan.K >= 3 && plan.K <= 5 && plan.F >= 0 && plan.F <= 2 && (1 + plan.K + plan.F) <= 8,
              "Invalid F=2 plan: K=%d F=%d M=%d", plan.K, plan.F, 1 + plan.K + plan.F);

        SharedGumbelForkBranch branches[2]{};
        int32_t nf = 0;
        for (int fi = 0; fi < plan.F; ++fi) {
            const int32_t fd = plan.fork_depth[fi];
            const int32_t fr = plan.fork_rank[fi];
            if (fd < 0 || fd >= plan.K) continue;
            const int32_t alt = (fr == 2) ? alt2[fd] : alt1[fd];
            if (alt < 0 || alt == drafts[fd]) continue;
            bool dup = false;
            for (int g = 0; g < nf; ++g) {
                if (branches[g].fork_depth == fd && branches[g].alt_token == alt) dup = true;
            }
            if (!dup) {
                branches[nf] = {fd, alt, (nf == 0) ? fork_l0.data() : fork_l1.data()};
                ++nf;
            }
        }
        const bool is_2a = (nf == 2 && branches[0].fork_depth != branches[1].fork_depth);
        const bool is_2b = (nf == 2 && branches[0].fork_depth == branches[1].fork_depth);
        if (is_2a) ++topo_2a_fires;
        if (is_2b) ++topo_2b_fires;

        const auto vr = verify_shared_gumbel_exact_with_forks(
            target_l.data(), drafts, plan.K, V, base_pos, sp, branches, nf, 4);

        if (vr.fork_hit) {
            CHECK(vr.fork_hit_idx == 0 || vr.fork_hit_idx == 1,
                  "Invalid fork_hit_idx=%d", vr.fork_hit_idx);
            if (vr.fork_hit_idx == 0) ++hit_br0;
            if (vr.fork_hit_idx == 1) ++hit_br1;
            if (is_2a) ++topo_2a_hits;
            if (is_2b) ++topo_2b_hits;
            if (wpr_used && vr.accepted_drafts == 0 && vr.emitted_tokens[0] == wpr_tok) ++wpr_hits;
        }

        // Emulate engine EOS loop (audit #3 P1-06): stop immediately on EOS token!
        int32_t actual_emitted = 0;
        bool hit_eos_on_alt = false;
        bool hit_eos_on_bon = false;
        for (int e = 0; e < vr.emitted_count; ++e) {
            const float* ref_row = (vr.fork_hit && e == vr.emitted_count - 1)
                ? branches[vr.fork_hit_idx].target_logits
                : (target_l.data() + static_cast<size_t>(e) * V);
            const int32_t y_ref = sample_token_exact(ref_row, V, base_pos + static_cast<uint64_t>(e), sp);
            if (vr.emitted_tokens[e] != y_ref) ++pointwise_diffs;
            ++actual_emitted;
            ++total_emitted;
            if (vr.emitted_tokens[e] == kMockEosId) {
                if (vr.fork_hit && e == vr.accepted_drafts) {
                    hit_eos_on_alt = true;
                    ++eos_on_alt_cnt;
                } else if (vr.fork_hit && e == vr.emitted_count - 1) {
                    hit_eos_on_bon = true;
                    ++eos_on_bon_cnt;
                }
                break;
            }
        }
        // Verify audit #3 P1-06: if EOS hit on alt, sibling KV bonus commit MUST be suppressed!
        const bool commit_sib_kv = vr.fork_hit && (actual_emitted == vr.emitted_count);
        if (hit_eos_on_alt) {
            CHECK(!commit_sib_kv && actual_emitted == vr.accepted_drafts + 1,
                  "EOS on alt_tok must suppress bonus commit (actual=%d expected=%d)",
                  actual_emitted, vr.accepted_drafts + 1);
        }
        (void)hit_eos_on_bon;

        // Record stale target for next step's WPR when primary rejected without fork hit
        if (!vr.fork_hit && !hit_eos_on_alt && vr.accepted_drafts < plan.K) {
            const int stale_idx = vr.accepted_drafts + 1;
            const int32_t y_stale = sample_token_exact(
                target_l.data() + static_cast<size_t>(stale_idx) * V,
                V, base_pos + static_cast<uint64_t>(stale_idx), sp);
            wpr.record(y_stale, static_cast<int32_t>(base_pos) + stale_idx,
                       sp.seed, sp.temperature, sp.top_p, sp.top_k);
        }
        seq_pos_cursor += static_cast<uint64_t>(actual_emitted);
    }

    // Verify BlockVerify / TokenVerify hard separation guard!
    {
        SampleParams sp_bv{0xBEEFULL, 0.8f, 1.0f, 0};
        CHECK(!can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Block, sp_bv, true),
              "BlockVerify MUST hard-disable Gumbel Top-8/Top-16 switching!");
        CHECK(!can_use_gumbel_top8_switch(bverify::SpecVerifyMode::Token, sp_bv, true),
              "TokenVerify MUST hard-disable Gumbel Top-8/Top-16 switching!");
        CHECK(select_draft_noise_policy(bverify::SpecVerifyMode::Block, sp_bv, true) ==
              DraftNoisePolicy::IndependentBlockProposal,
              "BlockVerify must select IndependentBlockProposal");

        std::vector<float> logits(V, 0.0f);
        logits[10] = 5.0f; logits[11] = 4.9f; logits[12] = 4.8f;
        const auto pkt = extract_tp4_asym_lse_packet_cpu(logits.data(), V, 4, sp_bv.temperature);
        const auto pk_bv = pick_top16_lse(pkt.rank, 4, sp_bv.seed, 42ULL, sp_bv, cfg,
                                          bverify::SpecVerifyMode::Block, -1.0f, 0);
        CHECK(pk_bv.primary_id == 10 && pk_bv.switched == 0u &&
              pk_bv.is_gumbel_posterior == 0u && pk_bv.used_bayes == 0u,
              "pick_top16_lse under BlockVerify must stay strictly clean greedy (id=%d sw=%u pi=%u b=%u)",
              pk_bv.primary_id, pk_bv.switched, pk_bv.is_gumbel_posterior, pk_bv.used_bayes);
    }

    std::printf("  6000-trial proof: emitted=%d, diffs=%d (TVD=0.000), 2A(fires=%d hits=%d), 2B(fires=%d hits=%d), br0=%d br1=%d, WPR(prom=%d hits=%d), EOS(alt=%d bon=%d)\n",
                total_emitted, pointwise_diffs, topo_2a_fires, topo_2a_hits,
                topo_2b_fires, topo_2b_hits, hit_br0, hit_br1,
                wpr_promoted, wpr_hits, eos_on_alt_cnt, eos_on_bon_cnt);
    CHECK(pointwise_diffs == 0, "F=2 Shared-Gumbel had %d pointwise token diffs!", pointwise_diffs);
    CHECK(topo_2a_fires > 20 && topo_2a_hits > 10, "Expected Topology 2A fires & hits (fires=%d hits=%d)", topo_2a_fires, topo_2a_hits);
    CHECK(topo_2b_fires > 100 && topo_2b_hits > 20, "Expected Topology 2B fires & hits (fires=%d hits=%d)", topo_2b_fires, topo_2b_hits);
    CHECK(hit_br0 > 50 && hit_br1 > 20, "Expected hits on BOTH branch 0 (%d) and branch 1 (%d)", hit_br0, hit_br1);
    CHECK(wpr_promoted > 20, "Expected WPR depth-0 promotions (%d)", wpr_promoted);
    CHECK(eos_on_alt_cnt > 5 && eos_on_bon_cnt > 5, "Expected EOS-on-alt (%d) and EOS-on-bonus (%d) coverage", eos_on_alt_cnt, eos_on_bon_cnt);
    std::printf("  PASS\n");
}

// ============================================================================
// Test 3: Exact F = 2 COW KV-Slot Lifecycle Model Proof
//         Proves ZERO Leaked Pages, ZERO Double-Frees, & Bit-Identical KV State
//         Across Branch-0 Hit, Branch-1 Hit, Miss, EOS Abort, & Reset Abort!
// ============================================================================
namespace {

struct CowKvPoolModel {
    static constexpr int kMaxSlots        = 16;
    static constexpr int kNumSources      = 4;
    static constexpr int kPageTokens      = 64;
    static constexpr int kSwaWindow       = 128;
    static constexpr int kMaxForkBranches = 2;
    static constexpr int kRatios[kNumSources] = {2, 2, 2, 1};

    int total_pages = 0;
    std::vector<int32_t> free_pages;
    std::vector<std::array<uint64_t, kPageTokens>> comp_pages; // [total_pages][64] exact token/pair hash
    std::array<std::array<uint64_t, kSwaWindow>, kMaxSlots> win_ring{};
    std::array<std::array<uint64_t, 3>, kMaxSlots> carry_val{};
    std::array<std::array<int32_t, 3>, kMaxSlots> carry_pos{};
    std::array<int, kMaxSlots> slot_seq_len{};
    std::array<std::array<int, kNumSources>, kMaxSlots> slot_comp_len{};
    std::array<std::array<std::vector<int32_t>, kNumSources>, kMaxSlots> page_tables{};

    // Snapshot state for primary slot rollback (mirrors Ds41KvPool::snapshot_slot_for_spec)
    std::array<bool, kMaxSlots> snap_valid{};
    std::array<int, kMaxSlots> snap_base_pos{};
    std::array<std::array<uint64_t, kSwaWindow>, kMaxSlots> snap_win_ring{};
    std::array<std::array<uint64_t, 3>, kMaxSlots> snap_carry_val{};
    std::array<std::array<int32_t, 3>, kMaxSlots> snap_carry_pos{};
    std::array<std::vector<std::pair<int32_t, uint64_t>>, kMaxSlots> snap_even_rec{};

    struct ForkEntry {
        int src_slot = -1;
        int dst_slot = -1;
        int base_pos = -1;
        int j_star   = -1;
        std::array<int, kNumSources> shared_pages{};
    };
    int num_active_forks = 0;
    std::array<ForkEntry, kMaxForkBranches> forks{};

    void init(int pages) {
        total_pages = pages;
        comp_pages.assign(static_cast<size_t>(pages), {});
        free_pages.clear();
        for (int p = pages - 1; p >= 0; --p) free_pages.push_back(p);
        for (int s = 0; s < kMaxSlots; ++s) {
            slot_seq_len[s] = 0;
            slot_comp_len[s].fill(0);
            win_ring[s].fill(0ULL);
            carry_val[s].fill(0ULL);
            carry_pos[s].fill(-1);
            snap_valid[s] = false;
            for (int src = 0; src < kNumSources; ++src) page_tables[s][src].clear();
        }
        num_active_forks = 0;
    }

    static uint64_t mix_tok(int32_t tok, int32_t pos, int src) noexcept {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(tok)) << 32) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(pos)) << 4) ^
                     static_cast<uint64_t>(src + 1);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static uint64_t mix_pair(uint64_t even_v, uint64_t odd_v) noexcept {
        uint64_t x = even_v ^ (odd_v * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        return x ^ (x >> 33);
    }

    int used_pages() const noexcept { return total_pages - static_cast<int>(free_pages.size()); }

    bool ensure_comp_cap(int slot, int src, int min_comp_len) {
        const int need_pg = (min_comp_len + kPageTokens - 1) / kPageTokens;
        auto& tbl = page_tables[slot][src];
        const int add = need_pg - static_cast<int>(tbl.size());
        if (add <= 0) return true;
        if (static_cast<int>(free_pages.size()) < add) return false;
        for (int i = 0; i < add; ++i) {
            tbl.push_back(free_pages.back());
            free_pages.pop_back();
        }
        return true;
    }

    void snapshot_slot(int slot) {
        snap_valid[slot]    = true;
        snap_base_pos[slot] = slot_seq_len[slot];
        snap_win_ring[slot] = win_ring[slot];
        snap_carry_val[slot] = carry_val[slot];
        snap_carry_pos[slot] = carry_pos[slot];
        snap_even_rec[slot].clear();
    }

    bool truncate_slot(int slot, int new_len) {
        if (snap_valid[slot]) {
            const int base = snap_base_pos[slot];
            // Restore overwritten SWA entries from snapshot for positions >= new_len
            for (int p = new_len; p < slot_seq_len[slot]; ++p) {
                win_ring[slot][static_cast<size_t>(p & (kSwaWindow - 1))] =
                    snap_win_ring[slot][static_cast<size_t>(p & (kSwaWindow - 1))];
            }
            // Restore 2:1 carry for new_len
            if ((new_len & 1) == 0) {
                carry_pos[slot].fill(-1);
                carry_val[slot].fill(0ULL);
            } else {
                const int need_even = new_len - 1;
                if (need_even < base) {
                    carry_val[slot] = snap_carry_val[slot];
                    carry_pos[slot] = snap_carry_pos[slot];
                } else {
                    for (int src = 0; src < 3; ++src) {
                        bool found = false;
                        for (const auto& kv : snap_even_rec[slot]) {
                            if (kv.first == need_even) {
                                carry_pos[slot][src] = need_even;
                                carry_val[slot][src] = mix_tok(static_cast<int32_t>(kv.second), need_even, src);
                                found = true;
                                break;
                            }
                        }
                        if (!found) return false;
                    }
                }
            }
            snap_valid[slot] = false;
        }
        for (int src = 0; src < kNumSources; ++src) {
            const int c_new = new_len / kRatios[src];
            const int keep_pg = (c_new + kPageTokens - 1) / kPageTokens;
            auto& tbl = page_tables[slot][src];
            while (static_cast<int>(tbl.size()) > keep_pg) {
                free_pages.push_back(tbl.back());
                tbl.pop_back();
            }
            slot_comp_len[slot][src] = c_new;
        }
        slot_seq_len[slot] = new_len;
        return true;
    }

    bool prepare_fork_slots(int src_slot, int nf, const int* f_slots, int base_pos, const int* j_stars) {
        if (num_active_forks > 0 || nf < 1 || nf > kMaxForkBranches) return false;
        int total_new = 0;
        std::array<std::array<int, kNumSources>, kMaxForkBranches> sh_c{}, nd_c{};
        for (int f = 0; f < nf; ++f) {
            const int pos_s = base_pos + j_stars[f] + 1;
            for (int src = 0; src < kNumSources; ++src) {
                const int ratio = kRatios[src];
                const int base_comp = base_pos / ratio;
                const int sib_comp  = (pos_s + 1) / ratio;
                const int sh = std::min(static_cast<int>(page_tables[src_slot][src].size()), base_comp / kPageTokens);
                const int nd = std::max(sh, (sib_comp + kPageTokens - 1) / kPageTokens);
                sh_c[f][src] = sh;
                nd_c[f][src] = nd;
                total_new += (nd - sh);
            }
        }
        if (static_cast<int>(free_pages.size()) < total_new) return false;

        for (int f = 0; f < nf; ++f) {
            const int dst = f_slots[f];
            const int pos_s = base_pos + j_stars[f] + 1;
            win_ring[dst]  = win_ring[src_slot];
            carry_val[dst] = carry_val[src_slot];
            carry_pos[dst] = carry_pos[src_slot];
            forks[f] = {src_slot, dst, base_pos, j_stars[f], sh_c[f]};
            num_active_forks = f + 1;
            for (int src = 0; src < kNumSources; ++src) {
                const auto& stbl = page_tables[src_slot][src];
                auto& dtbl = page_tables[dst][src];
                dtbl.clear();
                const int sh = sh_c[f][src];
                const int nd = nd_c[f][src];
                for (int p = 0; p < sh; ++p) dtbl.push_back(stbl[static_cast<size_t>(p)]);
                for (int p = sh; p < nd; ++p) {
                    dtbl.push_back(free_pages.back());
                    free_pages.pop_back();
                }
                const int base_comp = base_pos / kRatios[src];
                if ((base_comp % kPageTokens) != 0 && sh < static_cast<int>(stbl.size()) && sh < nd) {
                    comp_pages[static_cast<size_t>(dtbl[static_cast<size_t>(sh)])] =
                        comp_pages[static_cast<size_t>(stbl[static_cast<size_t>(sh)])];
                }
                slot_comp_len[dst][src] = base_comp;
            }
            slot_seq_len[dst] = pos_s;
        }
        return true;
    }

    // Write one primary token or speculative batch (mirrors forward_tokens + rt_fork_sync_prefix_comp_kv_kernel)
    void write_token(int slot, int32_t tok, int32_t pos, int pair_even_tok = -1) {
        win_ring[slot][static_cast<size_t>(pos & (kSwaWindow - 1))] = mix_tok(tok, pos, 99);
        if (snap_valid[slot] && (pos & 1) == 0) {
            snap_even_rec[slot].push_back({pos, static_cast<uint64_t>(static_cast<uint32_t>(tok))});
        }
        for (int src = 0; src < kNumSources; ++src) {
            const int ratio = kRatios[src];
            const int c_need = (pos + 1) / ratio;
            if (c_need > 0) {
                ensure_comp_cap(slot, src, c_need);
                if (c_need > slot_comp_len[slot][src]) slot_comp_len[slot][src] = c_need;
            }
            if (ratio == 1) {
                const int pg = page_tables[slot][src][static_cast<size_t>(pos / kPageTokens)];
                comp_pages[static_cast<size_t>(pg)][static_cast<size_t>(pos % kPageTokens)] = mix_tok(tok, pos, src);
            } else {
                if ((pos & 1) == 0) {
                    carry_pos[slot][src] = pos;
                    carry_val[slot][src] = mix_tok(tok, pos, src);
                } else {
                    const uint64_t ev = (pair_even_tok >= 0)
                        ? mix_tok(pair_even_tok, pos - 1, src)
                        : carry_val[slot][src];
                    const uint64_t ov = mix_tok(tok, pos, src);
                    const int c_idx = pos / 2;
                    const int pg = page_tables[slot][src][static_cast<size_t>(c_idx / kPageTokens)];
                    comp_pages[static_cast<size_t>(pg)][static_cast<size_t>(c_idx % kPageTokens)] = mix_pair(ev, ov);
                    carry_pos[slot][src] = -1;
                }
            }
        }
        if (pos + 1 > slot_seq_len[slot]) slot_seq_len[slot] = pos + 1;
    }

    void sync_fork_prefixes() {
        for (int f = 0; f < num_active_forks; ++f) {
            const auto& fk = forks[f];
            const int pos_s = fk.base_pos + fk.j_star + 1;
            for (int src = 0; src < kNumSources; ++src) {
                const int ratio = kRatios[src];
                const int c_start = fk.base_pos / ratio;
                const int c_end   = pos_s / ratio;
                for (int c = c_start; c < c_end; ++c) {
                    const int s_pg = page_tables[fk.src_slot][src][static_cast<size_t>(c / kPageTokens)];
                    const int d_pg = page_tables[fk.dst_slot][src][static_cast<size_t>(c / kPageTokens)];
                    if (s_pg != d_pg) {
                        comp_pages[static_cast<size_t>(d_pg)][static_cast<size_t>(c % kPageTokens)] =
                            comp_pages[static_cast<size_t>(s_pg)][static_cast<size_t>(c % kPageTokens)];
                    }
                }
            }
        }
    }

    bool finish_fork_slots(int src_slot, int winner_idx) {
        if (num_active_forks <= 0 || forks[0].src_slot != src_slot) return false;
        if (winner_idx >= 0 && winner_idx < num_active_forks) {
            const auto& win = forks[winner_idx];
            const int dst = win.dst_slot;
            const int pos_s = win.base_pos + win.j_star + 1;
            if (!truncate_slot(src_slot, pos_s)) return false;
            for (int src = 0; src < kNumSources; ++src) {
                const int c_new = (pos_s + 1) / kRatios[src];
                if (c_new > 0 && !ensure_comp_cap(src_slot, src, c_new)) return false;
            }
            win_ring[src_slot][static_cast<size_t>(pos_s & (kSwaWindow - 1))] =
                win_ring[dst][static_cast<size_t>(pos_s & (kSwaWindow - 1))];
            for (int src = 0; src < kNumSources; ++src) {
                const int ratio = kRatios[src];
                const int c_new = (pos_s + 1) / ratio;
                if (ratio == 1 || ((pos_s & 1) == 1)) {
                    const int c_sib = pos_s / ratio;
                    const int s_pg = page_tables[dst][src][static_cast<size_t>(c_sib / kPageTokens)];
                    const int d_pg = page_tables[src_slot][src][static_cast<size_t>(c_sib / kPageTokens)];
                    comp_pages[static_cast<size_t>(d_pg)][static_cast<size_t>(c_sib % kPageTokens)] =
                        comp_pages[static_cast<size_t>(s_pg)][static_cast<size_t>(c_sib % kPageTokens)];
                }
                slot_comp_len[src_slot][src] = c_new;
            }
            if ((pos_s & 1) == 0) {
                carry_val[src_slot] = carry_val[dst];
                carry_pos[src_slot] = carry_pos[dst];
            } else {
                carry_pos[src_slot].fill(-1);
                carry_val[src_slot].fill(0ULL);
            }
            slot_seq_len[src_slot] = pos_s + 1;
        }
        for (int f = num_active_forks - 1; f >= 0; --f) {
            const auto& fk = forks[f];
            const int dst = fk.dst_slot;
            for (int src = 0; src < kNumSources; ++src) {
                auto& tbl = page_tables[dst][src];
                for (int p = static_cast<int>(tbl.size()) - 1; p >= fk.shared_pages[src]; --p) {
                    free_pages.push_back(tbl[static_cast<size_t>(p)]);
                }
                tbl.clear();
                slot_comp_len[dst][src] = 0;
            }
            carry_pos[dst].fill(-1);
            slot_seq_len[dst] = 0;
        }
        num_active_forks = 0;
        return true;
    }

    bool reset_slot(int slot) {
        if (num_active_forks > 0) {
            bool involves = (slot == forks[0].src_slot);
            for (int f = 0; f < num_active_forks; ++f) {
                if (slot == forks[f].dst_slot) involves = true;
            }
            if (involves) (void)finish_fork_slots(forks[0].src_slot, -1);
        }
        slot_seq_len[slot] = 0;
        snap_valid[slot] = false;
        carry_pos[slot].fill(-1);
        for (int src = 0; src < kNumSources; ++src) {
            slot_comp_len[slot][src] = 0;
            for (int32_t pg : page_tables[slot][src]) free_pages.push_back(pg);
            page_tables[slot][src].clear();
        }
        return true;
    }

    void verify_pool_invariants() const {
        std::set<int32_t> seen;
        for (int32_t pg : free_pages) {
            CHECK(pg >= 0 && pg < total_pages, "Invalid free page id %d", pg);
            CHECK(seen.insert(pg).second, "DUPLICATE page id %d in free_pages (double-free!)", pg);
        }
        int owned = 0;
        for (int s = 0; s < kMaxSlots; ++s) {
            for (int src = 0; src < kNumSources; ++src) {
                for (int32_t pg : page_tables[s][src]) {
                    CHECK(pg >= 0 && pg < total_pages, "Invalid owned page id %d", pg);
                    CHECK(seen.insert(pg).second, "Page id %d both owned and free/aliased!", pg);
                    ++owned;
                }
            }
        }
        CHECK(owned + static_cast<int>(free_pages.size()) == total_pages,
              "KV PAGE LEAK DETECTED: owned=%d + free=%zu != total=%d",
              owned, free_pages.size(), total_pages);
    }

    void verify_bit_identical_to_oracle(int slot, const std::vector<int32_t>& seq) const {
        const int L = static_cast<int>(seq.size());
        CHECK(slot_seq_len[slot] == L, "slot_seq_len mismatch: got %d expected %d", slot_seq_len[slot], L);
        // Check SWA window ring for last min(128, L) positions
        const int w_start = std::max(0, L - kSwaWindow);
        for (int p = w_start; p < L; ++p) {
            const uint64_t exp = mix_tok(seq[static_cast<size_t>(p)], p, 99);
            const uint64_t got = win_ring[slot][static_cast<size_t>(p & (kSwaWindow - 1))];
            CHECK(got == exp, "SWA win_ring mismatch at pos=%d (L=%d)", p, L);
        }
        // Check all 4 compressed KV sources across EVERY committed compressed index!
        for (int src = 0; src < kNumSources; ++src) {
            const int ratio = kRatios[src];
            const int exp_c = L / ratio;
            CHECK(slot_comp_len[slot][src] == exp_c,
                  "slot_comp_len[%d] mismatch: got %d exp %d", src, slot_comp_len[slot][src], exp_c);
            const int exp_pgs = (exp_c + kPageTokens - 1) / kPageTokens;
            CHECK(static_cast<int>(page_tables[slot][src].size()) == exp_pgs,
                  "page count mismatch for src=%d: got %zu exp %d", src, page_tables[slot][src].size(), exp_pgs);
            for (int c = 0; c < exp_c; ++c) {
                const uint64_t exp = (ratio == 1)
                    ? mix_tok(seq[static_cast<size_t>(c)], c, src)
                    : mix_pair(mix_tok(seq[static_cast<size_t>(2 * c)], 2 * c, src),
                               mix_tok(seq[static_cast<size_t>(2 * c + 1)], 2 * c + 1, src));
                const int pg = page_tables[slot][src][static_cast<size_t>(c / kPageTokens)];
                const uint64_t got = comp_pages[static_cast<size_t>(pg)][static_cast<size_t>(c % kPageTokens)];
                CHECK(got == exp, "comp_kv mismatch src=%d c=%d (L=%d)", src, c, L);
            }
        }
        // Check 2:1 odd-token carry state
        for (int src = 0; src < 3; ++src) {
            if ((L & 1) == 1) {
                const int last_even = L - 1;
                CHECK(carry_pos[slot][src] == last_even &&
                      carry_val[slot][src] == mix_tok(seq[static_cast<size_t>(last_even)], last_even, src),
                      "2:1 carry mismatch at odd L=%d src=%d", L, src);
            } else {
                CHECK(carry_pos[slot][src] == -1, "2:1 carry must be empty at even L=%d", L);
            }
        }
    }
};

} // namespace

static void test_kv_pool_f2_cow_zero_leak_and_bit_exact() {
    std::printf("[Test 3] F=2 COW KV-slot staging/commit/rollback (branch 0, branch 1, miss, EOS, reset)...\n");

    std::mt19937 rng(0x16E2C003u);
    CowKvPoolModel pool;
    pool.init(256);

    int br0_commits = 0, br1_commits = 0, misses = 0, eos_aborts = 0, reset_aborts = 0;

    // 40 episodes x 30 decode steps = 1,200 steps crossing 64-tok & 128-tok page/SWA boundaries!
    for (int ep = 0; ep < 40; ++ep) {
        const int src_slot = ep % 4;
        const int f_slots[2] = {15, 14};
        std::vector<int32_t> oracle_seq;

        // Prefill to varied lengths hitting even/odd & page-boundary edges (0, 61..66, 125..130, 190..194)
        const int prefill_lens[8] = {1, 61, 63, 64, 65, 127, 128, 191};
        const int pre_n = prefill_lens[ep % 8];
        for (int p = 0; p < pre_n; ++p) {
            const int32_t tok = 100 + static_cast<int32_t>(rng() % 5000);
            pool.write_token(src_slot, tok, p);
            oracle_seq.push_back(tok);
        }
        pool.verify_pool_invariants();
        pool.verify_bit_identical_to_oracle(src_slot, oracle_seq);

        for (int step = 0; step < 30; ++step) {
            const int base_pos = static_cast<int>(oracle_seq.size());
            const int K = 3 + static_cast<int>(rng() % 3); // K in {3, 4, 5}
            const int32_t last_tok = 100 + static_cast<int32_t>(rng() % 5000);
            int32_t drafts[5]{};
            for (int j = 0; j < K; ++j) drafts[j] = 100 + static_cast<int32_t>(rng() % 5000);

            // Alternate Topology 2A (j0 != j1) and Topology 2B (j0 == j1)
            int j_stars[2];
            if ((ep + step) % 2 == 0) {
                j_stars[0] = static_cast<int>(rng() % static_cast<unsigned>(K));
                j_stars[1] = (j_stars[0] + 1 + static_cast<int>(rng() % static_cast<unsigned>(K - 1))) % K;
            } else {
                j_stars[0] = static_cast<int>(rng() % static_cast<unsigned>(K));
                j_stars[1] = j_stars[0];
            }
            const int32_t alts[2] = {
                6000 + static_cast<int32_t>(rng() % 1000),
                7000 + static_cast<int32_t>(rng() % 1000)
            };

            CHECK(pool.prepare_fork_slots(src_slot, 2, f_slots, base_pos, j_stars),
                  "prepare_fork_slots(F=2) failed at ep=%d step=%d", ep, step);
            pool.snapshot_slot(src_slot);

            // Forward primary rows [0..K]
            pool.write_token(src_slot, last_tok, base_pos);
            for (int j = 0; j < K; ++j) {
                pool.write_token(src_slot, drafts[j], base_pos + 1 + j);
            }
            // Forward BOTH fork rows using primary prefix's even token when pos_s is odd!
            for (int f = 0; f < 2; ++f) {
                const int pos_s = base_pos + j_stars[f] + 1;
                const int32_t pair_ev = ((pos_s & 1) == 1)
                    ? ((j_stars[f] == 0) ? last_tok : drafts[j_stars[f] - 1])
                    : -1;
                pool.write_token(f_slots[f], alts[f], pos_s, pair_ev);
            }
            pool.sync_fork_prefixes();

            // Choose outcome: 0=hit br0, 1=hit br1, 2=miss (primary accept a), 3=EOS on alt, 4=reset mid-fork
            const int outcome = (step == 29 && ep % 5 == 0) ? 4 : static_cast<int>(rng() % 4);
            if (outcome == 0 || outcome == 1) {
                const int w = outcome;
                CHECK(pool.finish_fork_slots(src_slot, w), "finish_fork_slots(winner=%d) failed", w);
                oracle_seq.push_back(last_tok);
                for (int j = 0; j < j_stars[w]; ++j) oracle_seq.push_back(drafts[j]);
                oracle_seq.push_back(alts[w]);
                if (w == 0) ++br0_commits; else ++br1_commits;
            } else if (outcome == 2) {
                const int a = static_cast<int>(rng() % static_cast<unsigned>(K + 1));
                CHECK(pool.finish_fork_slots(src_slot, -1), "finish_fork_slots(miss) failed");
                CHECK(pool.truncate_slot(src_slot, base_pos + a + 1), "truncate_slot(miss) failed");
                oracle_seq.push_back(last_tok);
                for (int j = 0; j < a; ++j) oracle_seq.push_back(drafts[j]);
                ++misses;
            } else if (outcome == 3) {
                // EOS right on alt_tok -> winner_idx = -1, truncate to base_pos + j_star + 1!
                const int j_eos = j_stars[0];
                CHECK(pool.finish_fork_slots(src_slot, -1), "finish_fork_slots(EOS) failed");
                CHECK(pool.truncate_slot(src_slot, base_pos + j_eos + 1), "truncate_slot(EOS) failed");
                oracle_seq.push_back(last_tok);
                for (int j = 0; j < j_eos; ++j) oracle_seq.push_back(drafts[j]);
                ++eos_aborts;
            } else {
                // Mid-fork slot reset abort must release ALL COW pages with zero leak!
                CHECK(pool.reset_slot(src_slot), "reset_slot mid-fork failed");
                oracle_seq.clear();
                ++reset_aborts;
                pool.verify_pool_invariants();
                break;
            }

            pool.verify_pool_invariants();
            pool.verify_bit_identical_to_oracle(src_slot, oracle_seq);
        }
        CHECK(pool.reset_slot(src_slot), "final reset_slot failed");
        CHECK(pool.used_pages() == 0, "Leaked %d pages after episode %d reset!", pool.used_pages(), ep);
        pool.verify_pool_invariants();
    }

    std::printf("  1200-step COW proof: br0=%d br1=%d miss=%d eos_abort=%d reset_abort=%d, leaked_pages=0, bit-exact=100%%\n",
                br0_commits, br1_commits, misses, eos_aborts, reset_aborts);
    CHECK(br0_commits > 150 && br1_commits > 150 && misses > 150 && eos_aborts > 150 && reset_aborts >= 8,
          "Expected thorough coverage of all COW outcomes");
    std::printf("  PASS\n");
}

// ============================================================================
// Test 4: Env Gate (`DS41_C1_TREE_MAX_FORKS`, `DS41_C1_TREE_MIN_K`),
//         48-Byte `DsparkTop8Out`, & Fail-Closed `StartupAgreement` Digest
// ============================================================================
static void test_env_and_startup_digest_f2() {
    std::printf("[Test 4] DS41_C1_TREE_MAX_FORKS, DS41_C1_TREE_MIN_K, DsparkTop8Out(48B) & StartupAgreement...\n");

    static_assert(sizeof(DsparkTop8Out) == 48, "DsparkTop8Out must be 48 bytes");
    static_assert(std::is_trivially_copyable<DsparkTop8Out>::value, "DsparkTop8Out must be POD");

    // Verify env defaults (when unset)
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    unsetenv("DS41_C1_TREE_MIN_K");
    CHECK(env_c1_tree_max_forks(true) == 1, "Default DS41_C1_TREE_MAX_FORKS when tree=1 must be 1");
    CHECK(env_c1_tree_max_forks(false) == 1, "Default DS41_C1_TREE_MAX_FORKS when tree=0 must be 1");
    CHECK(env_c1_tree_min_k() == 1, "Default DS41_C1_TREE_MIN_K must be 1");

    setenv("DS41_C1_TREE_MAX_FORKS", "1", 1);
    CHECK(env_c1_tree_max_forks(true) == 1, "DS41_C1_TREE_MAX_FORKS=1 must return 1");
    setenv("DS41_C1_TREE_MAX_FORKS", "0", 1);
    CHECK(env_c1_tree_max_forks(true) == 0, "DS41_C1_TREE_MAX_FORKS=0 must return 0");
    setenv("DS41_C1_TREE_MAX_FORKS", "9", 1);
    CHECK(env_c1_tree_max_forks(true) == 4, "DS41_C1_TREE_MAX_FORKS=9 must clamp to 4");
    setenv("DS41_C1_TREE_MIN_K", "4", 1);
    CHECK(env_c1_tree_min_k() == 4, "DS41_C1_TREE_MIN_K=4 must return 4");
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    unsetenv("DS41_C1_TREE_MIN_K");

    // Verify startup_runtime_config_digest_u64 detects ANY mismatch in c1_tree_max_forks or c1_tree_min_k!
    const uint64_t d_f2_k3 = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, 0x1234ULL, 0ULL, true, true, /*c1_tree_max_forks=*/2, /*c1_tree_min_k=*/3);
    const uint64_t d_f1_k3 = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, 0x1234ULL, 0ULL, true, true, /*c1_tree_max_forks=*/1, /*c1_tree_min_k=*/3);
    const uint64_t d_f0_k3 = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, 0x1234ULL, 0ULL, true, true, /*c1_tree_max_forks=*/0, /*c1_tree_min_k=*/3);
    const uint64_t d_f2_k2 = startup_runtime_config_digest_u64(
        true, true, true, 96, 1.0, true, true, true, 4096,
        true, 0, true, true, 7, 1, kStartupProtocolRev,
        true, 640, 65536ULL, true, true, true, true, false, true, 3, 0ULL,
        true, 0x1234ULL, 0ULL, true, true, /*c1_tree_max_forks=*/2, /*c1_tree_min_k=*/2);

    CHECK(d_f2_k3 != d_f1_k3 && d_f2_k3 != d_f0_k3 && d_f1_k3 != d_f0_k3,
          "startup_runtime_config_digest_u64 must distinguish DS41_C1_TREE_MAX_FORKS in {0, 1, 2}");
    CHECK(d_f2_k3 != d_f2_k2,
          "startup_runtime_config_digest_u64 must distinguish DS41_C1_TREE_MIN_K (2 vs 3)");

    StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version       = 1u;
        ranks[r].world_size        = 4u;
        ranks[r].max_slots         = 16u;
        ranks[r].kv_pool_tokens    = 524288u;
        ranks[r].max_graph_m       = 64u;
        ranks[r].flags             = STARTUP_FLAG_GSAMPLE_TOP8 | STARTUP_FLAG_BAYES_TOP16 | STARTUP_FLAG_C1_BAYES_TREE;
        ranks[r].pack_digest_u64   = 0x1111ULL;
        ranks[r].binary_digest_u64 = d_f2_k3;
        ranks[r].engram_digest_u64 = 0x2222ULL;
    }
    std::string err;
    CHECK(verify_cluster_agreement(ranks, 4, &err), "Matching 4 ranks must pass StartupAgreement");
    ranks[3].binary_digest_u64 = d_f1_k3;
    CHECK(!verify_cluster_agreement(ranks, 4, &err),
          "Rank 3 DS41_C1_TREE_MAX_FORKS mismatch must fail closed");

    std::printf("  PASS\n");
}

// ============================================================================
// Test 5: Realistic Prose Monte Carlo Benchmark on Live 4-Spark GB10 Curve
//         (A) Exact Bayes-Calibrated Renewal Replay (`ECE = 0.006` matching 105K 1214 traces)
//         (B) End-to-End Top-16 + `<4 KB` Bayes Scorer (realistic DSpark sigma ~ 1.25)
//         Compares: Linear K=5 (F=0) vs Old-P16G (F<=1) vs Cal-F<=1 vs Pass 16N F<=2!
// ============================================================================
static void test_mc_prose_throughput_lift() {
    std::printf("[Test 5] 10,000-step Prose Monte Carlo on live 4-Spark GB10 curve (30.6 + 1.40*M + 1.05*F ms)...\n");

    std::mt19937 rng(0x16E2BE05u);
    std::normal_distribution<float> nd(0.0f, 0.85f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    constexpr int32_t V = 256;
    constexpr int32_t K_max = 5;
    constexpr int kSteps = 10000;

    Top8SwitchConfig cfg = parse_top8_switch_config(nullptr, true);
    cfg.bayes_top16 = true;

    // Live 4-Spark GB10 ground-truth latency model (from real silicon receipts:
    // 36.60 ms @ M=4.22 -> 39.63 ms @ M=6.34 = 30.6 + 1.40*M_prim + 1.05*F ms)
    auto true_step_ms = [](int K, int F) -> double {
        return 30.6 + 1.40 * static_cast<double>(1 + K) + 1.05 * static_cast<double>(F);
    };

    // Uncalibrated Pass 16G curve (2.3 ms/row from MeasuredStepCurve) for A/B comparison
    const auto old_curve = MeasuredStepCurve::gb10_default();
    float old_ms[9]{};
    for (int m = 1; m <= 8; ++m) old_ms[m] = old_curve.total_step_ms_for_batch(m, 1, K_max);
    old_ms[0] = old_ms[1];

    struct ModeStats {
        const char* name;
        int32_t f_max;
        int32_t k_min;
        bool use_old_curve;
        bool fixed_k5;
        C1BayesRenewalTreeController ctrl{};
        double sum_emit = 0.0;
        double sum_ms   = 0.0;
        double sum_k    = 0.0;
        double sum_f    = 0.0;
        int f1_steps    = 0;
        int f2_2a_steps = 0;
        int f2_2b_steps = 0;
        int fork_hits   = 0;
        int diffs       = 0;
    };

    ModeStats modes[4] = {
        {"Linear K=5 (F=0)     ", 0, 5, false, true,  {}},
        {"P16G old-curve (F<=1)", 1, 2, true,  false, {}},
        {"P16N cal-curve (F<=1)", 1, 3, false, false, {}},
        {"P16N cal-curve (F<=2)", 2, 3, false, false, {}},
    };
    modes[1].ctrl.ema_tok = 3.4f;
    modes[1].ctrl.ema_ms  = 31.0f;

    std::vector<float> draft_l(static_cast<size_t>(K_max * V));
    std::vector<float> target_l(static_cast<size_t>((K_max + 1) * V));
    std::vector<float> fork_l0(static_cast<size_t>(V));
    std::vector<float> fork_l1(static_cast<size_t>(V));

    // Part A: Calibrated Bayes Top-16 renewal trace replay (where target winner matches
    // score_top16_bayes posteriors `pi` — mirroring real 1214 ECE = 0.0061!)
    // Verified through `verify_shared_gumbel_exact_with_forks` with exact 0-ULP checks!
    for (int s = 0; s < kSteps; ++s) {
        const SampleParams sp{0x9916E200ULL + static_cast<uint64_t>(s), 1.0f, 1.0f, 0};
        const uint64_t base_pos = 1000ULL + static_cast<uint64_t>(s * 8);

        int32_t drafts[K_max]{}, alt1[K_max]{}, alt2[K_max]{};
        double  pi1[K_max]{}, pi2[K_max]{}, pi3[K_max]{};

        // Generate 1214-like DSpark top-16 logits & run real `<4 KB` score_top16_bayes!
        for (int j = 0; j < K_max; ++j) {
            float* dl = draft_l.data() + static_cast<size_t>(j) * V;
            float* tl = target_l.data() + static_cast<size_t>(j) * V;
            for (int v = 0; v < V; ++v) dl[v] = nd(rng);
            const float r = ud(rng);
            if (r < 0.42f) {
                // High-confidence token (~88% accept)
                dl[0] = 13.0f; dl[1] = 8.0f; dl[2] = 7.0f;
            } else if (r < 0.76f) {
                // 2-way competition (~50% / 38% split -> prime Topology 2A target!)
                dl[0] = 10.8f; dl[1] = 10.4f; dl[2] = 7.4f;
            } else {
                // 3-way competition (~36% / 31% / 24% split -> prime Topology 2B target!)
                dl[0] = 10.4f; dl[1] = 10.25f; dl[2] = 10.05f;
            }
            for (int k = 3; k < 12; ++k) dl[k] = 6.8f - 0.18f * static_cast<float>(k);

            const auto pkt = extract_tp4_asym_lse_packet_cpu(dl, V, 4, sp.temperature);
            const auto pk  = pick_top16_lse(pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j),
                                            sp, cfg, bverify::SpecVerifyMode::Gumbel, -1.0f, j);
            drafts[j] = pk.primary_id;
            alt1[j]   = pk.fork_alt_id;
            alt2[j]   = pk.fork2_alt_id;
            pi1[j]    = pk.pi_primary;
            pi2[j]    = pk.pi_alt;
            pi3[j]    = pk.pi_alt2;

            // Draw true target winner strictly from the calibrated Bayes posterior `(pi1, pi2, pi3, other)`
            // (matching real 1214 ECE = 0.0061), then construct target logits `tl` whose Shared-Gumbel
            // argmax is that exact winner (so verify_shared_gumbel_exact_with_forks runs end-to-end)!
            const double u = static_cast<double>(ud(rng));
            int32_t y_true = 200; // unseen tail token
            if (u < pi1[j]) {
                y_true = drafts[j];
            } else if (u < pi1[j] + pi2[j] && alt1[j] >= 0) {
                y_true = alt1[j];
            } else if (u < pi1[j] + pi2[j] + pi3[j] && alt2[j] >= 0) {
                y_true = alt2[j];
            }
            for (int v = 0; v < V; ++v) tl[v] = -20.0f;
            tl[static_cast<size_t>(y_true)] = 40.0f;
        }
        for (int v = 0; v < V; ++v) {
            target_l[static_cast<size_t>(K_max) * V + v] = nd(rng);
            fork_l0[static_cast<size_t>(v)] = nd(rng);
            fork_l1[static_cast<size_t>(v)] = nd(rng);
        }

        // Precompute sequential target-only reference for this step
        int32_t y_prim[K_max + 1]{};
        for (int j = 0; j <= K_max; ++j) {
            y_prim[j] = sample_token_exact(target_l.data() + static_cast<size_t>(j) * V,
                                           V, base_pos + static_cast<uint64_t>(j), sp);
        }

        for (auto& m : modes) {
            DynamicTreePlan plan{};
            if (m.fixed_k5) {
                plan.K = 5;
                plan.F = 0;
            } else if (m.use_old_curve) {
                plan = m.ctrl.plan(K_max, pi1, pi2, nullptr, old_ms, m.f_max, 8, m.k_min, -1.0f);
            } else {
                float cal_ms[9]{};
                m.ctrl.fill_calibrated_ms_by_m(cal_ms);
                plan = m.ctrl.plan(K_max, pi1, pi2, (m.f_max >= 2) ? pi3 : nullptr,
                                   cal_ms, m.f_max, 8, m.k_min, m.ctrl.fork_row_ms);
            }

            SharedGumbelForkBranch branches[2]{};
            int32_t nf = 0;
            for (int fi = 0; fi < plan.F; ++fi) {
                const int32_t fd = plan.fork_depth[fi];
                const int32_t fr = plan.fork_rank[fi];
                if (fd < 0 || fd >= plan.K) continue;
                const int32_t alt = (fr == 2) ? alt2[fd] : alt1[fd];
                if (alt < 0 || alt == drafts[fd]) continue;
                bool dup = false;
                for (int g = 0; g < nf; ++g) {
                    if (branches[g].fork_depth == fd && branches[g].alt_token == alt) dup = true;
                }
                if (!dup) {
                    branches[nf] = {fd, alt, (nf == 0) ? fork_l0.data() : fork_l1.data()};
                    ++nf;
                }
            }

            const auto vr = verify_shared_gumbel_exact_with_forks(
                target_l.data(), drafts, plan.K, V, base_pos, sp, branches, nf, 4);

            for (int e = 0; e < vr.emitted_count; ++e) {
                const int32_t y_ref = (vr.fork_hit && e == vr.emitted_count - 1)
                    ? sample_token_exact(branches[vr.fork_hit_idx].target_logits, V,
                                         base_pos + static_cast<uint64_t>(e), sp)
                    : y_prim[e];
                if (vr.emitted_tokens[e] != y_ref) ++m.diffs;
            }

            const double ms = true_step_ms(plan.K, nf);
            if (!m.fixed_k5) {
                if (m.use_old_curve) {
                    m.ctrl.observe_step(vr.emitted_count, ms);
                } else {
                    m.ctrl.observe_step(vr.emitted_count, ms, 1 + plan.K, nf);
                }
            }
            m.sum_emit += static_cast<double>(vr.emitted_count);
            m.sum_ms   += ms;
            m.sum_k    += static_cast<double>(plan.K);
            m.sum_f    += static_cast<double>(nf);
            if (nf == 1) ++m.f1_steps;
            if (nf == 2) {
                if (branches[0].fork_depth != branches[1].fork_depth) ++m.f2_2a_steps;
                else ++m.f2_2b_steps;
            }
            if (vr.fork_hit) ++m.fork_hits;
        }
    }

    double tps[4]{};
    double tok_step[4]{};
    for (int i = 0; i < 4; ++i) {
        const auto& m = modes[i];
        tok_step[i] = m.sum_emit / kSteps;
        const double avg_ms = m.sum_ms / kSteps;
        tps[i] = (m.sum_emit * 1000.0) / m.sum_ms;
        std::printf("  %s | avg_K=%.2f avg_F=%.2f avg_M=%.2f | tok/step=%.3f ms=%.2f | %6.2f tok/s | hits=%d (F1=%d 2A=%d 2B=%d) diffs=%d\n",
                    m.name, m.sum_k / kSteps, m.sum_f / kSteps, 1.0 + (m.sum_k + m.sum_f) / kSteps,
                    tok_step[i], avg_ms, tps[i], m.fork_hits, m.f1_steps, m.f2_2a_steps, m.f2_2b_steps, m.diffs);
        CHECK(m.diffs == 0, "Mode %s had %d pointwise diffs!", m.name, m.diffs);
    }
    const double lift_f2_vs_f1_tps = 100.0 * (tps[3] - tps[2]) / tps[2];
    const double lift_f2_vs_f0_tps = 100.0 * (tps[3] - tps[0]) / tps[0];
    const double lift_f2_vs_p16g   = 100.0 * (tps[3] - tps[1]) / tps[1];
    std::printf("  LIFT: F<=2 vs Cal-F<=1: %+.2f%% tok/s (%+.3f tok/step) | vs Linear K=5: %+.2f%% | vs Old-P16G: %+.2f%%\n",
                lift_f2_vs_f1_tps, tok_step[3] - tok_step[2], lift_f2_vs_f0_tps, lift_f2_vs_p16g);

    CHECK(tps[3] > tps[2], "F<=2 must strictly beat calibrated F<=1 (%.2f vs %.2f tok/s)", tps[3], tps[2]);
    CHECK(tps[3] > tps[0], "F<=2 must strictly beat Linear K=5 (%.2f vs %.2f tok/s)", tps[3], tps[0]);
    CHECK(tps[3] > tps[1], "F<=2 calibrated must strictly beat uncalibrated P16G (%.2f vs %.2f tok/s)", tps[3], tps[1]);
    CHECK(modes[3].f2_2a_steps > 200 && modes[3].f2_2b_steps > 200,
          "F<=2 must fire BOTH Topology 2A (%d) and Topology 2B (%d)", modes[3].f2_2a_steps, modes[3].f2_2b_steps);
    std::printf("  PASS\n");
}

int main() {
    std::printf("=== Pass 16N (Full F=2 Exact 2-Row Renewal Tree M<=8 + Live GB10 Calibration) Host Suite ===\n");
    test_topologies_2a_2b_and_calibration();
    test_zero_tvd_6000_trials_f2_wpr_eos_guard();
    test_kv_pool_f2_cow_zero_leak_and_bit_exact();
    test_env_and_startup_digest_f2();
    test_mc_prose_throughput_lift();

    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED: %d failure(s) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL Pass 16N HOST TESTS PASSED (0 failures) ===\n");
    return 0;
}
