// ============================================================================
// tests/test_p15s_wave1_clairvoyant_host.cpp — Clairvoyant Speculation Host Verification
//
// Verifies six lossless (0-ULP / TVD = 0.0) speculation and routing-cost upgrades:
//   1. Top-4/rank + Cancellation-Free Residual LSE (48 B/rank -> 192 B < 256 B
//      inline RDMA): associative multi-partition merge, exact full-V softmax Z_full,
//      missing global-#4/#8 elimination, 4-rank bit-exact DsparkTop8Out.
//   2. Exact Gumbel-Realized Posterior pi(v, g) & pi-Gate Fork Planner:
//      tail-trap rejection, clear-Gumbel skip, close-race fire, MC fork-hit gain,
//      strict 0-ULP pointwise parity & TVD = 0.0!
//   3. Clairvoyant C2..C16 PB-B18 Survival (compute_clairvoyant_b18_survival +
//      GlobalScoredPrefixBudget::allocate): strict causality & higher E[acc/step]
//      at identical verify-row budget M with TVD = 0.0!
//   4. Wrong-Path Reuse (Stale-Row Target Recycling): exact invalidation on
//      pos/seed/temp/top_p/top_k mismatch, agreement boost & promotion, 0-ULP
//      pointwise parity (TVD = 0.0) across multi-step decode!
//   5. T > 0 Shared-Gumbel Post-DSpark SAM Chaining + Simultaneous 1-Row Fork:
//      0 pointwise diffs & TVD = 0.0 vs non-speculative sample_token_exact!
//   6. ExpertUnionCostModel::kExpertShardMb40L == 176.8f check.
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_spec.hpp"
#include "ds41_spec_fork_exact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::gumbel_top8;
using namespace ds41::spec_fork;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,        \
                         ##__VA_ARGS__);                                               \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

// Exact FP64 reference softmax logZ over full vocab
static double ref_full_logz(const std::vector<float>& logits, double inv_t) {
    double m = -std::numeric_limits<double>::infinity();
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double x = static_cast<double>(lf) * inv_t;
            if (x > m) m = x;
        }
    }
    if (!std::isfinite(m)) return -std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (float lf : logits) {
        if (std::isfinite(lf)) {
            const double dx = static_cast<double>(lf) * inv_t - m;
            if (dx > -745.0) s += std::exp(dx);
        }
    }
    return m + std::log(s);
}

// ============================================================================
// Test 1: Top-4/Rank + Cancellation-Free Residual LSE (192 B inline RDMA)
// ============================================================================
static void test_top16_lse_exactness_and_associativity() {
    std::printf("[Test 1] Top-4/rank + exact residual LSE (192 B packet), associativity & Z_full...\n");
    static_assert(sizeof(RankTop4LseCand) == 48, "RankTop4LseCand must be 48 bytes");
    static_assert(sizeof(Top16LseGatherPacket) == 192, "Top16LseGatherPacket must be 192 bytes");
    CHECK(sizeof(Top16LseGatherPacket) <= 256u, "Top16LseGatherPacket must fit inside 256B inline RDMA");

    std::mt19937 rng(0x1551A001u);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    // 1a. Same-rank concentration: put ALL top-4 global logits on rank 0 (Top-2/rank misses #3 & #4!)
    {
        const int32_t V = 4096;
        std::vector<float> logits(static_cast<size_t>(V));
        for (float& x : logits) x = nd(rng);
        logits[10] = 15.0f;
        logits[20] = 14.5f;
        logits[30] = 14.2f;
        logits[40] = 13.9f;
        // Inject NaN and -inf + exact tie
        logits[50] = std::numeric_limits<float>::quiet_NaN();
        logits[60] = -std::numeric_limits<float>::infinity();
        logits[1024 + 5] = 13.9f; // exact tie with 40; smaller ID 40 must rank ahead!

        for (float T : {0.0f, 0.6f, 1.0f, 1.5f}) {
            const Top16LseGatherPacket pkt = extract_tp4_top4_lse_packet_cpu(logits.data(), V, 4, T);
            Top8Cand cands[kTop16MaxCands];
            double tail_lse = -1e300;
            const double inv_t = (T > 0.0f) ? (1.0 / static_cast<double>(T)) : 1.0;
            const int32_t n = gather_top16_lse_from_ranks(pkt.rank, 4, cands, tail_lse, inv_t);
            CHECK(n == 16, "Expected 16 unique candidates, got %d", n);
            CHECK(cands[0].id == 10 && cands[1].id == 20 && cands[2].id == 30 &&
                  cands[3].id == 40 && cands[4].id == 1029,
                  "Top-4/rank must recover all 4 same-rank winners + canonical tie-break");

            // Check exact full-V softmax Z_full vs FP64 reference
            const double ref_lz = ref_full_logz(logits, inv_t);
            SampleParams sp{42ULL, T, 1.0f, 0};
            const Top16PickResult pick = pick_top16_lse(pkt.rank, 4, 42ULL, 100ULL, sp);
            const double ref_p_prim = std::exp(static_cast<double>(logits[static_cast<size_t>(pick.primary_id)]) * inv_t - ref_lz);
            const double ref_p_alt  = std::exp(static_cast<double>(logits[static_cast<size_t>(pick.fork_alt_id)]) * inv_t - ref_lz);
            CHECK(std::fabs(pick.clean_p1 - ref_p_prim) < 1e-5,
                  "Full-V clean_p1 mismatch at T=%.1f: got=%.8f ref=%.8f", T, pick.clean_p1, ref_p_prim);
            CHECK(std::fabs(pick.clean_p2 - ref_p_alt) < 1e-5,
                  "Full-V clean_p2 mismatch at T=%.1f: got=%.8f ref=%.8f", T, pick.clean_p2, ref_p_alt);
            if (T <= 0.0f) {
                CHECK(pick.is_gumbel_posterior == 0u, "Greedy T=0 must not set is_gumbel_posterior");
                CHECK(std::fabs(pick.pi_primary - ref_p_prim) < 1e-5, "Greedy pi_primary must equal exact full-V p_top1");
            } else {
                CHECK(pick.is_gumbel_posterior == 1u, "T>0 Shared-Gumbel must set is_gumbel_posterior");
            }
        }
    }

    // 1b. Cancellation-free residual LSE even when top-4 dominate 99.999999% mass!
    {
        const int32_t V_local = 2048;
        std::vector<float> local(static_cast<size_t>(V_local), 0.0f);
        local[0] = 40.0f;
        local[1] = 39.5f;
        local[2] = 39.0f;
        local[3] = 38.5f;
        // All remaining 2044 entries are 0.0f -> exact res_lse = log(2044) = 7.622664!
        const RankTop4LseCand c = extract_local_top4_lse(local.data(), V_local, 0, 1.0f);
        const double ref_tail = std::log(2044.0);
        CHECK(std::fabs(static_cast<double>(c.res_lse) - ref_tail) < 1e-4,
              "Cancellation-free res_lse failed: got=%.6f ref=%.6f", c.res_lse, ref_tail);

        // Associative multi-chunk merge (simulating 16 CTAs reducing disjoint slices)
        RankTop4LseCand merged{};
        merged.res_max = -std::numeric_limits<float>::infinity();
        merged.res_sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            merged.v[k] = -std::numeric_limits<float>::infinity();
            merged.id[k] = -1;
        }
        const int chunks = 16;
        const int stride = V_local / chunks;
        for (int ch = 0; ch < chunks; ++ch) {
            const RankTop4LseCand part = extract_local_top4_lse(
                local.data() + ch * stride, stride, ch * stride, 1.0f);
            top4_lse_merge(merged.v, merged.id, merged.res_max, merged.res_sum,
                           part.v, part.id, part.res_max, part.res_sum, 1.0f);
        }
        merged.res_lse = lse_finalize_scaled(merged.res_max, merged.res_sum);
        for (int k = 0; k < 4; ++k) {
            CHECK(merged.id[k] == c.id[k] && merged.v[k] == c.v[k],
                  "Associative top4 merge mismatch at k=%d", k);
        }
        CHECK(std::fabs(static_cast<double>(merged.res_lse) - ref_tail) < 1e-4,
              "Associative res_lse mismatch: got=%.6f ref=%.6f", merged.res_lse, ref_tail);
    }

    // 1c. Tail-inflation fix: heavy flat tail where top-8 alone vastly overestimates p_top1
    {
        const int32_t V = 8192;
        std::vector<float> logits(static_cast<size_t>(V), 0.0f);
        logits[0] = 6.0f; // exp(6) = 403.4, tail = 8191 * 1 = 8191 -> true p1 = 403.4 / 8594.4 = 0.0469!
        logits[1] = 5.5f;
        const Top8GatherPacket pkt8  = extract_tp4_top2_packet_cpu(logits.data(), V, 4);
        const Top16LseGatherPacket pkt16 = extract_tp4_top4_lse_packet_cpu(logits.data(), V, 4, 1.0f);
        SampleParams sp{7ULL, 0.0f, 1.0f, 0};
        const auto pick8  = pick_top8(pkt8.rank, 4, 7ULL, 1ULL, sp);
        float old_p1 = 0.0f, old_p2 = 0.0f;
        compute_top8_fork_probs(pkt8.rank, 4, pick8, 1.0f, old_p1, old_p2);
        const auto pick16 = pick_top16_lse(pkt16.rank, 4, 7ULL, 1ULL, sp);
        const double ref_p1 = std::exp(6.0 - ref_full_logz(logits, 1.0));
        CHECK(old_p1 > 0.55f, "Sanity: legacy top-8 inflates p_top1 (got %.4f)", old_p1);
        CHECK(std::fabs(pick16.clean_p1 - ref_p1) < 1e-4,
              "Top-16+LSE must match true full-V p1=%.5f, got=%.5f", ref_p1, pick16.clean_p1);
    }

    // 1d. 4-rank bit-exact DsparkTop8Out + reserved alt_score_gap round-trip
    {
        const int32_t V = 1024;
        std::vector<float> logits(static_cast<size_t>(V));
        for (float& x : logits) x = nd(rng);
        const Top16LseGatherPacket pkt = extract_tp4_top4_lse_packet_cpu(logits.data(), V, 4, 1.0f);
        SampleParams sp{0xCAFE1234ULL, 1.0f, 1.0f, 0};
        DsparkTop8Out out[4];
        for (int r = 0; r < 4; ++r) {
            const auto p = pick_top16_lse(pkt.rank, 4, sp.seed, 55ULL, sp);
            out[r].primary_id  = p.primary_id;
            out[r].fork_alt_id = p.fork_alt_id;
            out[r].conf        = 0.77f;
            out[r].p_top1      = static_cast<float>(p.pi_primary);
            out[r].p_top2      = static_cast<float>(p.pi_alt);
            out[r].gap_12      = p.gap_12;
            out[r].switched    = p.switched;
            out[r].n_cands     = p.n_cands;
            out[r].pad         = 0u;
            out[r].set_gumbel_posterior(p.is_gumbel_posterior != 0u);
            out[r].set_alt_score_gap_f32(static_cast<float>(p.alt_score_gap));
        }
        for (int r = 1; r < 4; ++r) {
            CHECK(std::memcmp(&out[0], &out[r], sizeof(DsparkTop8Out)) == 0,
                  "4-rank DsparkTop8Out mismatch on rank %d", r);
        }
        CHECK(out[0].is_gumbel_posterior(), "is_gumbel_posterior flag must be set for T=1.0");
        CHECK(std::isfinite(out[0].alt_score_gap_f32()), "alt_score_gap_f32 must be finite");
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 2: Gumbel-Realized Posterior pi(v, g) & Exact pi-Gate Fork Planner
// ============================================================================
static void test_pi_posterior_and_fork_gate() {
    std::printf("[Test 2] Gumbel-realized posterior pi(v, g), pi-gate fork & MC hit-rate + TVD=0...\n");

    // 2a. Unit checks on pi-gate behavior (clear winner vs close race vs tail trap)
    {
        SelectiveForkConfig cfg{};
        cfg.use_gumbel_posterior = true;
        cfg.base_step_ms         = 36.5;
        cfg.extra_row1_ms        = 1.35;
        cfg.min_pi_alt           = 0.14;
        cfg.max_pi_primary       = 0.85;

        // Case A: Clear Gumbel winner (pi_primary=0.94, pi_alt=0.04) -> MUST NOT fork!
        const double pi1_clear[5] = {0.94, 0.91, 0.90, 0.88, 0.87};
        const double pi2_clear[5] = {0.04, 0.05, 0.06, 0.06, 0.07};
        const auto p_clear = plan_selective_fork(5, pi1_clear, pi2_clear, nullptr, cfg);
        CHECK(!p_clear.should_fork, "pi-gate must NOT fork when primary has clear Gumbel lead");

        // Case B: Close Gumbel race at j=1 (pi_primary=0.51, pi_alt=0.44) -> MUST fork at j=1!
        const double pi1_race[5]  = {0.93, 0.51, 0.85, 0.85, 0.85};
        const double pi2_race[5]  = {0.04, 0.44, 0.07, 0.07, 0.07};
        const int32_t alts[5]     = {10, 20, 30, 40, 50};
        const auto p_race = plan_selective_fork(5, pi1_race, pi2_race, alts, cfg);
        CHECK(p_race.should_fork && p_race.fork_depth == 1 && p_race.alt_tok == 20,
              "pi-gate must fork at j=1 (got should=%d j=%d alt=%d)",
              p_race.should_fork ? 1 : 0, p_race.fork_depth, p_race.alt_tok);

        // Case C: Tail trap (unseen tail dominates -> pi_primary=0.04, pi_alt=0.03) -> MUST NOT fork!
        const double pi1_tail[5]  = {0.04, 0.88, 0.88, 0.88, 0.88};
        const double pi2_tail[5]  = {0.03, 0.05, 0.05, 0.05, 0.05};
        const auto p_tail = plan_selective_fork(5, pi1_tail, pi2_tail, alts, cfg);
        CHECK(!p_tail.should_fork, "pi-gate must NOT waste fork row on tail-trap step");
    }

    // 2b. Monte Carlo comparison: pi-gate vs clean (p1, p2) gate at T=1.0 + exact 0-ULP TVD=0 check
    {
        std::mt19937 rng(0x1551B002u);
        std::normal_distribution<float> nd_draft(0.0f, 1.0f);
        std::normal_distribution<float> nd_err(0.0f, 0.75f);
        constexpr int32_t V = 512;
        constexpr int32_t K = 5;
        constexpr int kTrials = 2000;
        const Top8SwitchConfig sw_cfg = parse_top8_switch_config(nullptr, true);

        SelectiveForkConfig cfg_pi{};
        cfg_pi.use_gumbel_posterior = true;
        cfg_pi.base_step_ms         = 36.5;
        cfg_pi.extra_row1_ms        = 1.35;
        cfg_pi.min_pi_alt           = 0.14;
        cfg_pi.max_pi_primary       = 0.85;

        SelectiveForkConfig cfg_clean{};
        cfg_clean.use_gumbel_posterior = false;
        cfg_clean.base_step_ms         = 36.5;
        cfg_clean.extra_row1_ms        = 1.35;
        cfg_clean.max_p_top1           = 0.65;
        cfg_clean.min_p_top2           = 0.18;

        int pi_forks = 0, pi_hits = 0;
        int cl_forks = 0, cl_hits = 0;
        int pointwise_diffs = 0;
        int total_emitted = 0;

        std::vector<float> draft_l(static_cast<size_t>(K * V));
        std::vector<float> target_l(static_cast<size_t>((K + 1) * V));
        std::vector<float> fork_target_l(static_cast<size_t>(V));

        for (int tr = 0; tr < kTrials; ++tr) {
            SampleParams sp{0x10000ULL + static_cast<uint64_t>(tr), 1.0f, 1.0f, 0};
            const uint64_t base_pos = 100ULL + static_cast<uint64_t>(tr * 7);

            int32_t draft_toks[K];
            int32_t alt_toks[K];
            double pi1[K], pi2[K], cp1[K], cp2[K];
            for (int j = 0; j < K; ++j) {
                float* dl = draft_l.data() + static_cast<size_t>(j) * V;
                float* tl = target_l.data() + static_cast<size_t>(j) * V;
                for (int v = 0; v < V; ++v) dl[v] = nd_draft(rng);
                // Create realistic bimodal / concentrated prose distributions
                dl[0] = 6.2f;
                dl[1] = (j == (tr % K)) ? 5.9f : 3.2f;
                dl[2] = 4.6f;
                dl[3] = 4.1f;
                for (int v = 0; v < V; ++v) tl[v] = dl[v] + nd_err(rng);

                const auto pkt = extract_tp4_top4_lse_packet_cpu(dl, V, 4, sp.temperature);
                const auto pk  = pick_top16_lse(pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j), sp, sw_cfg);
                draft_toks[j] = pk.primary_id;
                alt_toks[j]   = pk.fork_alt_id;
                pi1[j]        = pk.pi_primary;
                pi2[j]        = pk.pi_alt;
                cp1[j]        = pk.clean_p1;
                cp2[j]        = pk.clean_p2;
                CHECK(pk.pi_primary >= 0.0 && pk.pi_primary <= 1.0 &&
                      pk.pi_alt >= 0.0 && pk.pi_alt <= 1.0 &&
                      pk.pi_primary + pk.pi_alt + pk.pi_tail <= 1.0001,
                      "Posterior bounds violated: pi1=%.4f pi2=%.4f pit=%.4f",
                      pk.pi_primary, pk.pi_alt, pk.pi_tail);
            }
            for (int v = 0; v < V; ++v) {
                target_l[static_cast<size_t>(K) * V + v] = nd_draft(rng);
                fork_target_l[static_cast<size_t>(v)]    = nd_draft(rng);
            }

            const auto plan_pi = plan_selective_fork(K, pi1, pi2, alt_toks, cfg_pi);
            const auto plan_cl = plan_selective_fork(K, cp1, cp2, alt_toks, cfg_clean);

            const auto vr_pi = verify_shared_gumbel_exact_with_fork(
                target_l.data(), draft_toks, K, V, base_pos, sp,
                plan_pi.should_fork ? plan_pi.fork_depth : -1,
                plan_pi.should_fork ? plan_pi.alt_tok : -1,
                plan_pi.should_fork ? fork_target_l.data() : nullptr,
                4);
            if (plan_pi.should_fork) {
                ++pi_forks;
                if (vr_pi.fork_hit) ++pi_hits;
            }
            if (plan_cl.should_fork) {
                ++cl_forks;
                const auto vr_cl = verify_shared_gumbel_exact_with_fork(
                    target_l.data(), draft_toks, K, V, base_pos, sp,
                    plan_cl.fork_depth, plan_cl.alt_tok, fork_target_l.data(), 4);
                if (vr_cl.fork_hit) ++cl_hits;
            }

            // 0-ULP pointwise identity check against non-speculative sample_token_exact!
            for (int e = 0; e < vr_pi.emitted_count; ++e) {
                const float* row_ref = (vr_pi.fork_hit && e == vr_pi.emitted_count - 1)
                    ? fork_target_l.data()
                    : (target_l.data() + static_cast<size_t>(e) * V);
                const int32_t y_ref = sample_token_exact(
                    row_ref, V, base_pos + static_cast<uint64_t>(e), sp);
                if (vr_pi.emitted_tokens[e] != y_ref) ++pointwise_diffs;
                ++total_emitted;
            }
        }
        const double pi_hit_rate = (pi_forks > 0) ? (100.0 * pi_hits / pi_forks) : 0.0;
        const double cl_hit_rate = (cl_forks > 0) ? (100.0 * cl_hits / cl_forks) : 0.0;
        std::printf("  MC-2000 (T=1.0): pi-gate hit_rate=%.2f%% (%d/%d) vs clean-gate hit_rate=%.2f%% (%d/%d), diffs=%d/%d\n",
                    pi_hit_rate, pi_hits, pi_forks, cl_hit_rate, cl_hits, cl_forks, pointwise_diffs, total_emitted);
        CHECK(pointwise_diffs == 0, "Shared-Gumbel Top-16+LSE + pi-fork had %d pointwise diffs!", pointwise_diffs);
        CHECK(pi_forks > 100 && cl_forks > 100, "Both gates should fire enough trials to compare");
        CHECK(pi_hit_rate > cl_hit_rate,
              "pi-gate fork hit rate (%.2f%%) must beat clean gate (%.2f%%)!", pi_hit_rate, cl_hit_rate);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 3: Clairvoyant C2..C16 PB-B18 Survival (Causality & Acc/Step Lift)
// ============================================================================
static void test_clairvoyant_b18_survival() {
    std::printf("[Test 3] Clairvoyant C2..C16 PB-B18 survival causality & multi-stream lift...\n");

    // 3a. Strict causality: mutating pi_primary[d+1..] MUST NOT alter surv[0..d]!
    {
        const float pi_a[5]   = {0.90f, 0.80f, 0.70f, 0.20f, 0.10f};
        const float pi_b[5]   = {0.90f, 0.80f, 0.70f, 0.99f, 0.99f};
        const float conf_a[5] = {0.75f, 0.75f, 0.75f, 0.10f, 0.10f};
        const float conf_b[5] = {0.75f, 0.75f, 0.75f, 0.99f, 0.99f};
        float sa[5]{}, sb[5]{};
        compute_clairvoyant_b18_survival(pi_a, conf_a, 5, 0.80f, sa);
        compute_clairvoyant_b18_survival(pi_b, conf_b, 5, 0.80f, sb);
        for (int j = 0; j < 3; ++j) {
            CHECK(std::memcmp(&sa[j], &sb[j], sizeof(float)) == 0,
                  "Clairvoyant survival violated causality at j=%d!", j);
        }
        CHECK(sa[3] < sb[3], "Depth 3 must respond to depth-3 pi_primary");
        // Verify null conf_head uses pi_primary directly (weight=1.0)
        float sn[5]{};
        compute_clairvoyant_b18_survival(pi_a, nullptr, 5, 0.80f, sn);
        CHECK(std::fabs(sn[0] - 0.90f) < 1e-6f && std::fabs(sn[1] - 0.72f) < 1e-6f,
              "Null conf_head fallback failed: sn[0]=%.4f sn[1]=%.4f", sn[0], sn[1]);
    }

    // 3b. Multi-stream C8 Monte Carlo under GlobalScoredPrefixBudget::allocate (same M budget!)
    {
        std::mt19937 rng(0x1551C003u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::normal_distribution<float> nd_err(0.0f, 0.70f);
        constexpr int B = 8;
        constexpr int K = 4;
        constexpr int V = 256;
        constexpr int kSteps = 500;
        const Top8SwitchConfig sw_cfg = parse_top8_switch_config(nullptr, true);

        int64_t acc_clairvoyant = 0, rows_clairvoyant = 0;
        int64_t acc_noise_avg   = 0, rows_noise_avg   = 0;
        int pointwise_diffs = 0;

        std::vector<float> dl(static_cast<size_t>(V));
        std::vector<float> tl(static_cast<size_t>((K + 1) * V));
        std::vector<int32_t> rem_toks(B, 256);
        std::vector<int32_t> max_toks(B, 256);
        const auto curve = MeasuredStepCurve::gb10_default();

        for (int st = 0; st < kSteps; ++st) {
            std::vector<std::vector<float>> surv_cl(B, std::vector<float>(K));
            std::vector<std::vector<float>> surv_na(B, std::vector<float>(K));
            int32_t drafts[B][K];
            int32_t exact_acc_full[B];

            for (int b = 0; b < B; ++b) {
                SampleParams sp{0x20000ULL + static_cast<uint64_t>(st * B + b), 1.0f, 1.0f, 0};
                const uint64_t base_pos = 50ULL + static_cast<uint64_t>(st * 5);
                float pi1[K], clean_conf[K];
                for (int j = 0; j < K; ++j) {
                    for (int v = 0; v < V; ++v) dl[v] = nd(rng);
                    dl[0] = 5.5f;
                    dl[1] = 4.9f;
                    dl[2] = 4.2f;
                    for (int v = 0; v < V; ++v) {
                        tl[static_cast<size_t>(j) * V + v] = dl[v] + nd_err(rng);
                    }
                    const auto pkt = extract_tp4_top4_lse_packet_cpu(dl.data(), V, 4, sp.temperature);
                    const auto pk  = pick_top16_lse(pkt.rank, 4, sp.seed, base_pos + static_cast<uint64_t>(j), sp, sw_cfg);
                    drafts[b][j]  = pk.primary_id;
                    pi1[j]        = static_cast<float>(pk.pi_primary);
                    // Noise-averaged confidence sees only clean_p1 (blind to realized Gumbel!)
                    clean_conf[j] = static_cast<float>(pk.clean_p1);
                }
                for (int v = 0; v < V; ++v) tl[static_cast<size_t>(K) * V + v] = nd(rng);

                compute_clairvoyant_b18_survival(pi1, clean_conf, K, 0.85f, surv_cl[b].data());
                float cum_na = 1.0f;
                for (int j = 0; j < K; ++j) {
                    cum_na *= clean_conf[j];
                    surv_na[b][j] = cum_na;
                }

                const auto vr = verify_shared_gumbel_exact(tl.data(), drafts[b], K, V, base_pos, sp, 4);
                exact_acc_full[b] = vr.accepted_drafts;
                // Pointwise check: verify_shared_gumbel_exact truncated to ANY k_alloc emits exact prefix!
                for (int e = 0; e < vr.emitted_count; ++e) {
                    const int32_t y_ref = sample_token_exact(
                        tl.data() + static_cast<size_t>(e) * V, V, base_pos + static_cast<uint64_t>(e), sp);
                    if (vr.emitted_tokens[e] != y_ref) ++pointwise_diffs;
                }
            }

            const auto ks_cl = GlobalScoredPrefixBudget::allocate(
                surv_cl, GlobalScoredPrefixBudget::kPolicyScored, 0.10f, K, 32,
                static_cast<uint64_t>(st + 1), nullptr, &curve, &rem_toks, &max_toks);
            const auto ks_na = GlobalScoredPrefixBudget::allocate(
                surv_na, GlobalScoredPrefixBudget::kPolicyScored, 0.10f, K, 32,
                static_cast<uint64_t>(st + 1), nullptr, &curve, &rem_toks, &max_toks);

            for (int b = 0; b < B; ++b) {
                acc_clairvoyant  += std::min(exact_acc_full[b], ks_cl[b]);
                rows_clairvoyant += (ks_cl[b] + 1);
                acc_noise_avg    += std::min(exact_acc_full[b], ks_na[b]);
                rows_noise_avg   += (ks_na[b] + 1);
            }
        }

        const double cl_per_step = static_cast<double>(acc_clairvoyant) / kSteps;
        const double na_per_step = static_cast<double>(acc_noise_avg) / kSteps;
        std::printf("  C8 PB-B18 (500 steps): Clairvoyant acc/step=%.3f (avgM=%.1f) vs NoiseAvg=%.3f (avgM=%.1f), diffs=%d\n",
                    cl_per_step, static_cast<double>(rows_clairvoyant) / kSteps,
                    na_per_step, static_cast<double>(rows_noise_avg) / kSteps, pointwise_diffs);
        CHECK(pointwise_diffs == 0, "Clairvoyant B18 had %d pointwise diffs!", pointwise_diffs);
        CHECK(cl_per_step > na_per_step,
              "Clairvoyant B18 (%.3f) must beat noise-averaged B18 (%.3f) at same budget!",
              cl_per_step, na_per_step);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 4: Wrong-Path Reuse (Causality, Invalidation & TVD = 0.0)
// ============================================================================
static void test_wrong_path_reuse_exactness() {
    std::printf("[Test 4] Wrong-Path Reuse (stale-row recycling): invalidation, boost & TVD=0...\n");

    // 4a. Exact invalidation checks
    {
        WrongPathReuseState st{};
        CHECK(!st.matches(10, 42ULL, 1.0f, 1.0f, 0), "Empty state must not match");
        st.record(777, 10, 42ULL, 1.0f, 1.0f, 0);
        CHECK(st.matches(10, 42ULL, 1.0f, 1.0f, 0),  "Exact params must match");
        CHECK(!st.matches(11, 42ULL, 1.0f, 1.0f, 0), "pos mismatch must invalidate");
        CHECK(!st.matches(10, 43ULL, 1.0f, 1.0f, 0), "seed mismatch must invalidate");
        CHECK(!st.matches(10, 42ULL, 0.8f, 1.0f, 0), "temp mismatch must invalidate");
        CHECK(!st.matches(10, 42ULL, 1.0f, 0.9f, 0), "top_p mismatch must invalidate");
        CHECK(!st.matches(10, 42ULL, 1.0f, 1.0f, 40),"top_k mismatch must invalidate");
        st.clear();
        CHECK(!st.matches(10, 42ULL, 1.0f, 1.0f, 0), "Cleared state must not match");
    }

    // 4b. Depth-0 fork alternative boost / promotion + primary immutability
    {
        int32_t alt = 20;
        double p1 = 0.55, p2 = 0.20;
        // Never fires if y_stale == primary_0
        CHECK(!apply_wrong_path_reuse_to_fork_depth0(10, 10, alt, p1, p2, true),
              "Must not touch fork when y_stale == primary_0");
        CHECK(alt == 20 && p2 == 0.20, "State must remain unchanged");

        // Agreement boost when y_stale == alt
        CHECK(apply_wrong_path_reuse_to_fork_depth0(20, 10, alt, p1, p2, true),
              "Should boost p2 when y_stale agrees with fork_alt_0");
        CHECK(alt == 20 && p2 > 0.20 && p1 + p2 <= 1.0 + 1e-12, "Boosted p2 must stay valid");

        // Promotion when DSpark runner-up is weak (p2 < 0.18) and y_stale is distinct
        alt = 20; p1 = 0.58; p2 = 0.08;
        CHECK(apply_wrong_path_reuse_to_fork_depth0(99, 10, alt, p1, p2, true),
              "Should promote y_stale when runner-up is weak");
        CHECK(alt == 99 && p2 >= 0.20 && p1 + p2 <= 1.0 + 1e-12,
              "Promoted alt must be y_stale=99 with valid p2");
    }

    // 4c. End-to-end 2-step causal recycling under Shared-Gumbel: 0 pointwise diffs & real fork hits!
    {
        std::mt19937 rng(0x1551D004u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int32_t V = 256;
        constexpr int32_t K = 4;
        constexpr int kPairs = 600;
        int wpr_hits = 0;
        int diffs = 0;
        int total_emitted = 0;

        std::vector<float> t0_logits(static_cast<size_t>((K + 1) * V));
        std::vector<float> t1_logits(static_cast<size_t>((K + 1) * V));
        std::vector<float> t1_fork_logits(static_cast<size_t>(V));

        for (int tr = 0; tr < kPairs; ++tr) {
            SampleParams sp{0x30000ULL + static_cast<uint64_t>(tr), 1.0f, 1.0f, 0};
            const uint64_t pos0 = 20ULL + static_cast<uint64_t>(tr * 9);
            for (float& x : t0_logits) x = nd(rng);
            for (float& x : t1_logits) x = nd(rng);
            for (float& x : t1_fork_logits) x = nd(rng);

            // Step t: force mismatch at j*=0 with row j*+1 = 1 computing y_stale at pos0 + 1
            const int32_t y0_true = sample_token_exact(t0_logits.data(), V, pos0, sp);
            int32_t d0_step0[K] = {(y0_true + 1) % V, 1, 2, 3};
            const auto vr0 = verify_shared_gumbel_exact(t0_logits.data(), d0_step0, K, V, pos0, sp, 4);
            CHECK(vr0.accepted_drafts == 0 && vr0.emitted_count == 1, "Expected mismatch at j=0");

            // Stale row j* + 1 = 1 computed at exact same pos = pos0 + 1!
            const int32_t y_stale = sample_token_exact(t0_logits.data() + V, V, pos0 + 1, sp);
            WrongPathReuseState wpr{};
            wpr.record(y_stale, static_cast<int32_t>(pos0 + 1), sp.seed, sp.temperature, sp.top_p, sp.top_k);

            // Simulate control-independence on step t+1 row 0 (same pos0 + 1!): blend t0_logits[1] into t1_logits[0]
            for (int v = 0; v < V; ++v) {
                t1_logits[static_cast<size_t>(v)] = 0.85f * t0_logits[static_cast<size_t>(V + v)] + 0.15f * nd(rng);
            }

            // Step t+1 at base_pos = pos0 + 1: DSpark misses y_stale, WPR exposes y_stale as fork_alt_0!
            int32_t d_step1[K] = {(y_stale + 2) % V, 4, 5, 6};
            int32_t fork_alt0 = (y_stale + 3) % V;
            double fp1 = 0.55, fp2 = 0.09;
            if (wpr.matches(static_cast<int32_t>(pos0 + 1), sp.seed, sp.temperature, sp.top_p, sp.top_k)) {
                (void)apply_wrong_path_reuse_to_fork_depth0(
                    wpr.stale_tok, d_step1[0], fork_alt0, fp1, fp2, true);
            }
            const auto vr1 = verify_shared_gumbel_exact_with_fork(
                t1_logits.data(), d_step1, K, V, pos0 + 1, sp,
                0, fork_alt0, t1_fork_logits.data(), 4);
            if (vr1.fork_hit && fork_alt0 == y_stale) ++wpr_hits;

            for (int e = 0; e < vr1.emitted_count; ++e) {
                const float* ref_row = (vr1.fork_hit && e == vr1.emitted_count - 1)
                    ? t1_fork_logits.data()
                    : (t1_logits.data() + static_cast<size_t>(e) * V);
                const int32_t y_ref = sample_token_exact(ref_row, V, pos0 + 1 + static_cast<uint64_t>(e), sp);
                if (vr1.emitted_tokens[e] != y_ref) ++diffs;
                ++total_emitted;
            }
        }
        std::printf("  Wrong-Path Reuse (600 pairs, T=1.0): wpr_fork_hits=%d/600, diffs=%d/%d\n",
                    wpr_hits, diffs, total_emitted);
        CHECK(diffs == 0, "Wrong-Path Reuse had %d pointwise diffs!", diffs);
        CHECK(wpr_hits > 100, "Wrong-Path Reuse should rescue control-independent tokens (got %d)", wpr_hits);
    }

    std::printf("  PASS\n");
}

// ============================================================================
// Test 5: T > 0 Shared-Gumbel Post-DSpark SAM Chaining + Simultaneous 1-Row Fork
// ============================================================================
static void test_gumbel_t_gt_0_sam_chain_with_fork() {
    std::printf("[Test 5] T > 0 Shared-Gumbel post-DSpark SAM chaining + 1-row Fork (0-ULP / TVD=0)...\n");

    std::mt19937 rng(0x1551E005u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int32_t V = 256;
    constexpr int32_t K_neural = 4;
    constexpr int32_t K_sam = 3;
    constexpr int32_t K_total = K_neural + K_sam; // 7 drafts + 1 anchor + 1 fork = 9 rows
    constexpr int kTrials = 1500;

    std::vector<float> target_l(static_cast<size_t>((K_total + 1) * V));
    std::vector<float> fork_l(static_cast<size_t>(V));
    int sam_accepted = 0;
    int fork_hits = 0;
    int diffs = 0;
    int total_emitted = 0;

    for (int tr = 0; tr < kTrials; ++tr) {
        SampleParams sp{0x40000ULL + static_cast<uint64_t>(tr), 1.0f, 1.0f, 0};
        const uint64_t base_pos = 10ULL + static_cast<uint64_t>(tr * 11);
        for (float& x : target_l) x = nd(rng);
        for (float& x : fork_l)   x = nd(rng);

        // Build K_neural neural drafts + K_sam deterministic SAM suffix drafts
        int32_t drafts[K_total];
        for (int j = 0; j < K_total; ++j) {
            const int32_t peak = (tr * 17 + j * 13) % V;
            // Make neural + SAM tokens frequently match target so both SAM tail accepts AND internal fork hits occur!
            target_l[static_cast<size_t>(j) * V + peak] = (j == 1 && (tr % 3 == 0)) ? 4.0f : 9.0f;
            if (j == 1 && (tr % 3 == 0)) {
                target_l[static_cast<size_t>(j) * V + ((peak + 1) % V)] = 8.5f;
            }
            drafts[j] = peak;
        }
        const int32_t fork_depth = 1; // strictly < K_neural
        const int32_t fork_alt   = (drafts[fork_depth] + 1) % V;

        const auto vr = verify_shared_gumbel_exact_with_fork(
            target_l.data(), drafts, K_total, V, base_pos, sp,
            fork_depth, fork_alt, fork_l.data(), 4);
        if (vr.accepted_drafts > K_neural) sam_accepted += (vr.accepted_drafts - K_neural);
        if (vr.fork_hit) ++fork_hits;

        for (int e = 0; e < vr.emitted_count; ++e) {
            const float* ref_row = (vr.fork_hit && e == vr.emitted_count - 1)
                ? fork_l.data()
                : (target_l.data() + static_cast<size_t>(e) * V);
            const int32_t y_ref = sample_token_exact(ref_row, V, base_pos + static_cast<uint64_t>(e), sp);
            if (vr.emitted_tokens[e] != y_ref) ++diffs;
            ++total_emitted;
        }
    }

    std::printf("  T=1.0 SAM+Fork (1500 trials): emitted=%d, sam_tail_acc=%d, fork_hits=%d, diffs=%d\n",
                total_emitted, sam_accepted, fork_hits, diffs);
    CHECK(diffs == 0, "Shared-Gumbel T>0 SAM+Fork had %d pointwise diffs!", diffs);
    CHECK(sam_accepted > 500, "SAM tail chaining should accept tokens at T=1.0 (got %d)", sam_accepted);
    CHECK(fork_hits > 100, "Internal 1-row fork should fire alongside SAM tail (got %d)", fork_hits);
    std::printf("  PASS\n");
}

// ============================================================================
// Test 6: ExpertUnionCostModel::kExpertShardMb40L Fix
// ============================================================================
static void test_expert_shard_mb_fix() {
    std::printf("[Test 6] ExpertUnionCostModel::kExpertShardMb40L == 176.8f...\n");
    CHECK(std::fabs(ExpertUnionCostModel::kExpertShardMb40L - 176.8f) < 1e-4f,
          "kExpertShardMb40L must be 176.8f, got %.3f", ExpertUnionCostModel::kExpertShardMb40L);
    std::printf("  PASS\n");
}

int main() {
    std::printf("=== Pass 15S Wave 1 (Clairvoyant Top-16+LSE) Host Verification Suite ===\n");
    test_top16_lse_exactness_and_associativity();
    test_pi_posterior_and_fork_gate();
    test_clairvoyant_b18_survival();
    test_wrong_path_reuse_exactness();
    test_gumbel_t_gt_0_sam_chain_with_fork();
    test_expert_shard_mb_fix();

    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED: %d failure(s) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL Pass 15S Wave 1 HOST TESTS PASSED (0 failures) ===\n");
    return 0;
}
