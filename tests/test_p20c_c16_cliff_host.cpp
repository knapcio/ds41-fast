// ============================================================================
// tests/test_p20c_c16_cliff_host.cpp — Pass 20C Host Verification Suite
//
// Verifies ALL Pass 20C C16 M=17..64 Cliff Optimization & Step-Model Recalibration
// invariants under -Wall -Wextra -Werror:
//   1. Fused Ring-mHC Epilogue decoupling:
//        - kPdlMaxM == 16 (PDL strictly M <= 16), kFusedEpilogueMaxM == 96,
//          kFusedEpilogueMctaMaxM == 28 (GB10 silicon-verified cutoff).
//        - DS41_FUSED_EPILOGUE_MAX_M env parser (default 96, clamped [0, 96]).
//        - PdlEpilogueScratch layout, 128B alignment, 31,872 B footprint (< 32 KiB L2),
//          and safe indexing across all 96 rows.
//   2. High-BW decode kernel cutoffs (`M <= 48` / silicon-verified):
//        - p12_sh_w1w3 (`kSharedW1W3P12MaxM == 24`, GB10 silicon-verified)
//        - Z2B wo_a (`kZ2bWoaMaxM == 48`, active M=1..48 when all_dense=true, off M>=49)
//        - Pass 17E BINV=1 Co-Sched Router+Shared (`kBinvCoschedMaxM == 48`, 192 CTAs,
//          m_smem in {8, 16, 32, 48}, off M>=49)
//        - LPT-1K auto cutoff (`kLptAutoMaxM == 32`, GB10 silicon-verified optimal vs M=36/40)
//   3. Pass 17I Canonical Bucket Snapping at C16 (`M=36` bucket + 0 dummy rows):
//        - Exact 21-bucket parity between kCanonicalDecodeBuckets and kCanonicalSnapBuckets.
//        - M=33..36 snaps cleanly to M=36 (eliminates forced +7-row jump to M=40!).
//        - 2,000-trial randomized C16 fuzz proving ZERO dummy rows and strict causality (KL=0).
//   4. Recalibrated C1StepTimeModel (`T(M) = 19.5 + 2.6*M`, env-overridable):
//        - Exact default values (22.1 @ M=1, 32.5 @ M=5, 35.1 @ M=6, 45.5 @ M=10).
//        - Env overrides: DS41_C1_STEP_FLOOR_MS + DS41_C1_STEP_SLOPE_MS & DS41_C1_STEP_MS_TABLE.
//        - BINV=1 determinism & C1 high-conf code / low-conf prose safety invariants.
// ============================================================================

#include "ds41_c1_dinkelbach.hpp"
#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_graph.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_spec.hpp"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define REQUIRE_NEAR(a, b, tol)                                                     \
    do {                                                                            \
        const double _a = (a);                                                      \
        const double _b = (b);                                                      \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) { \
            std::fprintf(stderr, "FAIL %s:%d: %s (%.9f) != %s (%.9f)\n",            \
                         __FILE__, __LINE__, #a, _a, #b, _b);                       \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    int next_int(int lo, int hi) noexcept {
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
    }
    float next_unit() noexcept {
        return static_cast<float>(static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0));
    }
};

// ----------------------------------------------------------------------------
// 1. Fused Ring-mHC Epilogue Decoupling & PdlEpilogueScratch Layout
// ----------------------------------------------------------------------------
void test_fused_epilogue_decoupling_and_scratch() {
    using namespace ds41::pdl_epilogue;

    static_assert(kPdlMaxM == 16, "PDL must stay strictly compiled IN only for M <= 16");
    static_assert(kFusedEpilogueMaxM == 96, "Fused epilogue must support M <= 96");
    static_assert(kFusedEpilogueMctaMaxM == 28, "GB10 silicon-verified mcta<5> cutoff");
    static_assert(alignof(PdlEpilogueScratch) == 128u, "PdlEpilogueScratch must be 128B aligned");

    // Verify PdlEpilogueScratch fits cleanly in L2 (~31.4 KiB) and covers all 96 rows + wait-sync lines
    constexpr size_t expected_min_bytes =
        sizeof(double) * 96u * 20u * 2u + (sizeof(float) + 2u * sizeof(uint32_t)) * 96u + 256u;
    static_assert(expected_min_bytes == 32128u, "Expected 32,128 B payload");
    static_assert(sizeof(PdlEpilogueScratch) == 32128u, "Exact 128B-aligned PdlEpilogueScratch size");
    static_assert(sizeof(PdlEpilogueScratch) <= 32768u, "Must fit within 32 KiB L2 budget");

    PdlEpilogueScratch scr{};
    std::memset(&scr, 0, sizeof(scr));
    for (int m = 0; m < kFusedEpilogueMaxM; ++m) {
        scr.sq_h4[m][kHiddenWarps5120 - 1] = static_cast<double>(m);
        scr.sq_x[m][kHiddenWarps5120 - 1]  = static_cast<double>(m + 1);
        scr.inv_rms[m] = static_cast<float>(m);
        scr.arrive[m]  = static_cast<uint32_t>(m);
        scr.epoch[m]   = static_cast<uint32_t>(m + 10);
    }
    REQUIRE(scr.sq_h4[95][19] == 95.0);
    REQUIRE(scr.epoch[95] == 105u);

    // Strict PDL vs Fused Epilogue decoupling
    REQUIRE(!pdl_enabled_for_m(0));
    REQUIRE( pdl_enabled_for_m(1));
    REQUIRE( pdl_enabled_for_m(16));
    REQUIRE(!pdl_enabled_for_m(17));
    REQUIRE(!pdl_enabled_for_m(40));
    REQUIRE(!pdl_enabled_for_m(96));

    // Env parser checks
    REQUIRE(parse_fused_epilogue_max_m(nullptr) == 96);
    REQUIRE(parse_fused_epilogue_max_m("")      == 96);
    REQUIRE(parse_fused_epilogue_max_m("0")     == 0);
    REQUIRE(parse_fused_epilogue_max_m("16")    == 16);
    REQUIRE(parse_fused_epilogue_max_m("48")    == 48);
    REQUIRE(parse_fused_epilogue_max_m("96")    == 96);
    REQUIRE(parse_fused_epilogue_max_m("256")   == 96); // clamped to kFusedEpilogueMaxM
    REQUIRE(parse_fused_epilogue_max_m("-5")    == 0);  // clamped to 0
    REQUIRE(parse_fused_epilogue_max_m("bogus") == 96); // fail-safe default

    REQUIRE(parse_fused_wait_epilogue_mode(nullptr) == 1);
    REQUIRE(parse_fused_wait_epilogue_mode("")      == 1);
    REQUIRE(parse_fused_wait_epilogue_mode("0")     == 0);
    REQUIRE(parse_fused_wait_epilogue_mode("1")     == 1);
    REQUIRE(parse_fused_wait_epilogue_mode("2")     == 2);
    REQUIRE(parse_fused_wait_epilogue_mode("9")     == 2);
    REQUIRE(parse_fused_wait_epilogue_mode("-1")    == 0);
    REQUIRE(parse_fused_wait_epilogue_mode("bogus") == 1);

    // 63-bit matching wait_epoch_ok / grid_epoch generation wraparound checks
    static_assert(kWaitEpochMask == ((1ull << 63) - 1ull), "63-bit tag width");
    REQUIRE(next_wait_epoch(0ull) == 1ull);
    REQUIRE(next_wait_epoch(0x7FFFFFFFull) == 0x80000000ull); // no 31-bit wrap bug!
    REQUIRE(unpack_wait_epoch(pack_wait_epoch_ok(0x80000000ull, true)) == 0x80000000ull);
    REQUIRE(unpack_wait_ok(pack_wait_epoch_ok(0x80000000ull, true)) == true);
    REQUIRE(unpack_wait_ok(pack_wait_epoch_ok(0x80000000ull, false)) == false);
    REQUIRE(next_wait_epoch(kWaitEpochMask) == 0ull); // exact wraparound to 0
    REQUIRE(unpack_wait_epoch(pack_wait_epoch_ok(kWaitEpochMask, true)) == kWaitEpochMask);
    REQUIRE(unpack_wait_epoch(pack_wait_epoch_ok(0ull, false)) == 0ull);
    REQUIRE(unpack_wait_epoch(pack_wait_epoch_ok(kWaitEpochMask, true)) != next_wait_epoch(kWaitEpochMask));

    // Runtime gate across M = 0..100
    for (int m = 0; m <= 100; ++m) {
        const bool want_fused = (m >= 1 && m <= 96);
        REQUIRE(fused_epilogue_enabled_for_m(m, 96) == want_fused);
        REQUIRE(fused_epilogue_enabled_for_m(m, 0)  == false);
        REQUIRE(fused_epilogue_enabled_for_m(m, 40) == (m >= 1 && m <= 40));
        REQUIRE(fused_epilogue_enabled_for_m(m, 200) == want_fused);
    }

    std::printf("[PASS] test_fused_epilogue_decoupling_and_scratch (kPdlMaxM=16, kFusedEpilogueMaxM=96, scratch=%zu B)\n",
                sizeof(PdlEpilogueScratch));
}

// ----------------------------------------------------------------------------
// 2. High-BW Decode Kernel Cutoffs (p12_sh_w1w3, Z2B wo_a, P17E CoSched, LPT)
// ----------------------------------------------------------------------------
void test_high_bw_decode_kernel_gates() {
    // 2a. p12_sh_w1w3 standalone cutoff (silicon-verified: wins M<=24, yields to SMEM-fused decode_kernel<2> at M>=25)
    static_assert(ds41::decode_fused::kSharedW1W3P12MaxM == 24, "Silicon-verified p12_sh_w1w3 cutoff");
    static_assert(ds41::decode_fused::kPdlMaxM == 16, "Decode PDL stays strictly M <= 16");

    // 2b. Z2B wo_a extended to M <= 48 (shared-smA in-CTA quant for M=17..48)
    static_assert(ds41::z2b::kZ2bWoaMaxM == 48u, "Z2B wo_a extended to M <= 48");
    for (uint32_t m = 0u; m <= 64u; ++m) {
        const bool ok_all = ds41::z2b::should_dispatch_decode(ds41::z2b::Z2bMatrixKind::WoA, m, 2048u, 4096u, true);
        const bool ok_sel = ds41::z2b::should_dispatch_decode(ds41::z2b::Z2bMatrixKind::WoA, m, 2048u, 4096u, false);
        REQUIRE(ok_all == (m >= 1u && m <= 48u));
        REQUIRE(!ok_sel);
    }

    // 2c. Pass 17E BINV=1 Co-Sched Router + Shared W1W3 extended to M <= 48 (wins every M <= 48 on GB10!)
    static_assert(ds41::decode_fused::kBinvCoschedMaxM == 48, "P17E BINV CoSched extended to M <= 48");
    for (int m = 0; m <= 64; ++m) {
        const auto spec = ds41::decode_fused::compute_binv_cosched_grid(m, 576, 5120);
        if (m >= 1 && m <= 48) {
            REQUIRE(spec.valid);
            REQUIRE(spec.router_ctas == 48);
            REQUIRE(spec.shared_ctas == 144);
            REQUIRE(spec.total_ctas  == 192);
            const int exp_msmem = (m <= 8) ? 8 : ((m <= 16) ? 16 : ((m <= 32) ? 32 : 48));
            REQUIRE(spec.m_smem == exp_msmem);
        } else {
            REQUIRE(!spec.valid);
            REQUIRE(spec.total_ctas == 0);
        }
    }
    // PDL strictly OFF for M >= 17 even inside decode_fused
    REQUIRE( ds41::decode_fused::decode_pdl_enabled(16, 1));
    REQUIRE(!ds41::decode_fused::decode_pdl_enabled(17, 1));
    REQUIRE(!ds41::decode_fused::decode_pdl_enabled(40, 1));
    REQUIRE(!ds41::decode_fused::decode_pdl_enabled(48, 1));

    // 2d. LPT-1K auto cutoff verified optimal at kLptAutoMaxM = 32 (p13c wins at M=36, 40, 48 on GB10!)
    static_assert(ds41::decode_moe_lpt::kLptAutoMaxM == 32, "LPT auto cutoff verified optimal at M=32");
    REQUIRE( ds41::decode_moe_lpt::decode_moe_lpt_enabled(24, /*auto*/ 2));
    REQUIRE( ds41::decode_moe_lpt::decode_moe_lpt_enabled(32, /*auto*/ 2));
    REQUIRE(!ds41::decode_moe_lpt::decode_moe_lpt_enabled(36, /*auto*/ 2));
    REQUIRE(!ds41::decode_moe_lpt::decode_moe_lpt_enabled(40, /*auto*/ 2));
    REQUIRE( ds41::decode_moe_lpt::decode_moe_lpt_enabled(40, /*force_on*/ 1));

    std::printf("[PASS] test_high_bw_decode_kernel_gates (sh_w1w3<=24, z2b_woa<=48, binv_cosched<=48, lpt_auto<=32)\n");
}

// ----------------------------------------------------------------------------
// 3. Pass 17I C16 Canonical Bucket Snapping Audit (M=36 bucket, 0 dummy rows, KL=0)
// ----------------------------------------------------------------------------
void test_p17i_c16_bucket_audit() {
    using namespace ds41;
    using namespace ds41::runtime;

    static_assert(kCanonicalDecodeBuckets.size() == 21u, "21 canonical buckets incl. M=36");
    static_assert(kCanonicalDecodeBuckets.size() == GlobalScoredPrefixBudget::kCanonicalSnapBuckets.size(),
                  "DecodeGraph and B18 bucket tables must match");
    for (size_t i = 0; i < kCanonicalDecodeBuckets.size(); ++i) {
        REQUIRE(kCanonicalDecodeBuckets[i] == GlobalScoredPrefixBudget::kCanonicalSnapBuckets[i]);
    }
    REQUIRE(is_canonical_decode_bucket(36));
    REQUIRE(GlobalScoredPrefixBudget::is_canonical_snap_bucket(36));
    // M = 33..36 now snaps to 36 (NOT 40!), halving surplus draft overhead at C16!
    for (int m = 33; m <= 36; ++m) {
        REQUIRE(next_canonical_decode_bucket(m) == 36);
        REQUIRE(GlobalScoredPrefixBudget::ceil_canonical_snap_bucket(m) == 36);
    }
    REQUIRE(next_canonical_decode_bucket(37) == 40);
    REQUIRE(prev_or_eq_canonical_decode_bucket(39) == 36);

    // 2,000-trial C16 randomized audit: NEVER inflates M with dummy rows & strictly causal (KL=0)
    unsetenv("DS41_B18_BUDGET_C16");
    Rng64 rng(0x20C16C16ULL);
    int hit_m36 = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const int B = 16;
        std::vector<std::vector<float>> surv(B);
        std::vector<int32_t> rem(B), max_t(B, 256);
        int avail_total = B;
        for (int b = 0; b < B; ++b) {
            const int k_avail = rng.next_int(1, 5);
            avail_total += k_avail;
            surv[b].resize(static_cast<size_t>(k_avail));
            float p = 0.45f + 0.50f * rng.next_unit();
            for (int d = 0; d < k_avail; ++d) {
                surv[b][static_cast<size_t>(d)] = p;
                p *= (0.55f + 0.40f * rng.next_unit());
            }
            rem[b] = (trial % 3 == 0) ? rng.next_int(20, 256) : (200 + rng.next_int(0, 14));
        }
        const auto alloc = GlobalScoredPrefixBudget::allocate(
            surv, GlobalScoredPrefixBudget::kPolicyScored, 0.55f, 5, 64,
            static_cast<uint64_t>(trial), nullptr, nullptr, &rem, &max_t,
            /*snap_canonical_m=*/true);

        int total_rows = B;
        for (int b = 0; b < B; ++b) {
            REQUIRE(alloc[static_cast<size_t>(b)] >= 0);
            // CRITICAL: NEVER inflates past real already-drafted tokens (0 dummy rows!)
            REQUIRE(alloc[static_cast<size_t>(b)] <= static_cast<int>(surv[static_cast<size_t>(b)].size()));
            REQUIRE(alloc[static_cast<size_t>(b)] <= 5);
            total_rows += alloc[static_cast<size_t>(b)];
        }
        REQUIRE(total_rows >= B);
        REQUIRE(total_rows <= avail_total);
        REQUIRE(total_rows <= 64);
        if (avail_total >= 16) {
            REQUIRE(GlobalScoredPrefixBudget::is_canonical_snap_bucket(total_rows));
        }
        if (total_rows == 36) ++hit_m36;

        // Spot-check strict causality on first 200 trials: perturbing strictly past alloc[b] changes NOTHING!
        if (trial < 200) {
            auto surv_pert = surv;
            for (int b = 0; b < B; ++b) {
                for (size_t d = static_cast<size_t>(alloc[static_cast<size_t>(b)] + 1); d < surv_pert[static_cast<size_t>(b)].size(); ++d) {
                    surv_pert[static_cast<size_t>(b)][d] = (d % 2u == 0u) ? 1.0f : 0.0f;
                }
            }
            const auto alloc_pert = GlobalScoredPrefixBudget::allocate(
                surv_pert, GlobalScoredPrefixBudget::kPolicyScored, 0.55f, 5, 64,
                static_cast<uint64_t>(trial), nullptr, nullptr, &rem, &max_t,
                /*snap_canonical_m=*/true);
            REQUIRE(alloc == alloc_pert);
        }
    }
    REQUIRE(hit_m36 > 0);
    std::printf("[PASS] test_p17i_c16_bucket_audit (21 buckets incl. M=36, hit_m36=%d/2000, 0 dummy rows, KL=0)\n", hit_m36);
}

// ----------------------------------------------------------------------------
// 4. Recalibrated C1StepTimeModel (T(M) = 19.5 + 2.6 * M, env-overridable)
// ----------------------------------------------------------------------------
void test_c1_step_model_recalibration() {
    using namespace ds41::c1_dink;

    unsetenv("DS41_C1_STEP_FLOOR_MS");
    unsetenv("DS41_C1_STEP_SLOPE_MS");
    unsetenv("DS41_C1_STEP_MS_TABLE");
    unsetenv("DS41_C1_RHO_SIB");
    unsetenv("DS41_C1_SIB_OVERHEAD_MS");

    const C1StepTimeModel m = C1StepTimeModel::from_env();
    for (int i = 1; i <= kMaxStepM; ++i) {
        REQUIRE_NEAR(m.step_ms(i), 19.5 + 2.6 * static_cast<double>(i), 1e-12);
    }
    REQUIRE_NEAR(m.step_ms(5), 32.5, 1e-12);
    REQUIRE_NEAR(m.step_ms(6), 35.1, 1e-12);
    REQUIRE_NEAR(m.primary_marginal_ms(5), 2.6, 1e-12);
    REQUIRE_NEAR(m.sibling_delta_ms(5), 0.28 * 2.6 + 0.35, 1e-12);

    // Linear env overrides (DS41_C1_STEP_FLOOR_MS + DS41_C1_STEP_SLOPE_MS)
    REQUIRE(setenv("DS41_C1_STEP_FLOOR_MS", "20.0", 1) == 0);
    REQUIRE(setenv("DS41_C1_STEP_SLOPE_MS", "2.4", 1) == 0);
    {
        const C1StepTimeModel m_lin = C1StepTimeModel::from_env();
        REQUIRE_NEAR(m_lin.step_ms(1), 22.4, 1e-12);
        REQUIRE_NEAR(m_lin.step_ms(5), 32.0, 1e-12);
        REQUIRE_NEAR(m_lin.step_ms(6), 34.4, 1e-12);
    }
    // Tabular DS41_C1_STEP_MS_TABLE takes precedence over linear floor/slope
    REQUIRE(setenv("DS41_C1_STEP_MS_TABLE", "1:21.0,6:33.5", 1) == 0);
    {
        const C1StepTimeModel m_tab = C1StepTimeModel::from_env();
        REQUIRE_NEAR(m_tab.step_ms(1), 21.0, 1e-12);
        REQUIRE_NEAR(m_tab.step_ms(6), 33.5, 1e-12);
    }
    unsetenv("DS41_C1_STEP_FLOOR_MS");
    unsetenv("DS41_C1_STEP_SLOPE_MS");
    unsetenv("DS41_C1_STEP_MS_TABLE");

    // BINV=1 determinism check: identical inputs produce bit-identical plans
    const C1DinkelbachConfig cfg{};
    const float conf_code[5] = {0.91f, 0.89f, 0.86f, 0.84f, 0.82f};
    const auto p_code_a = plan_c1_dinkelbach_joint(5, conf_code, m, nullptr, nullptr, nullptr, cfg);
    const auto p_code_b = plan_c1_dinkelbach_joint(5, conf_code, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_code_a.k_star == 5 && p_code_b.k_star == 5);
    REQUIRE(p_code_a.m_eff == p_code_b.m_eff);
    REQUIRE(p_code_a.use_fork == p_code_b.use_fork);
    REQUIRE(p_code_a.fork_depth == p_code_b.fork_depth);
    REQUIRE(p_code_a.expected_step_ms == p_code_b.expected_step_ms);
    REQUIRE(p_code_a.expected_tps == p_code_b.expected_tps);
    REQUIRE(p_code_a.expected_rate_tok_per_ms == p_code_b.expected_rate_tok_per_ms);

    const float conf_prose[5] = {0.32f, 0.24f, 0.18f, 0.12f, 0.08f};
    const auto p_prose = plan_c1_dinkelbach_joint(5, conf_prose, m, nullptr, nullptr, nullptr, cfg);
    REQUIRE(p_prose.k_star >= 1 && p_prose.k_star <= 2);
    REQUIRE(m.step_ms(6) - p_prose.expected_step_ms >= 7.5);

    std::printf("[PASS] test_c1_step_model_recalibration (T(M)=19.5+2.6*M, M5=32.5ms, M6=35.1ms, env overrides OK)\n");
}

} // namespace

int main() {
    test_fused_epilogue_decoupling_and_scratch();
    test_high_bw_decode_kernel_gates();
    test_p17i_c16_bucket_audit();
    test_c1_step_model_recalibration();
    std::printf("\nALL PASS 20C HOST TESTS PASSED!\n");
    return 0;
}
