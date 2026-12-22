// ============================================================================
// tests/test_conc_unify_host.cpp — Concurrent Decode C=2..64 Unification Host
//   Verification Suite (`DS41_CONC_UNIFY=1`, CertINT8 M<=96, ProfiledBudget
//   C=2..64, DSpark M3 M<=16, StartupAgreement fail-closed parity)
// ============================================================================

#include "ds41_conc_unify.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

using namespace ds41::conc_unify;
namespace pb = ds41::profiled_budget;

void clear_conc_env() {
    const char* keys[] = {
        "DS41_CONC_UNIFY",
        "DS41_CERT_INT8_MAX_M",
        "DS41_CERT_INT8_WIDE_FUSED",
        "DS41_C64_K0_MIN_SLOTS",
        "DS41_DSPARK_C16_BLK",
        "DS41_PROFILED_BUDGET",
        "DS41_PROFILED_BUDGET_MAX_C",
        "DS41_PROFILED_BUDGET_MAX_M",
        "DS41_PROFILED_BUDGET_TABLE",
        "DS41_PROFILED_BUDGET_SWEEP",
        "DS41_DSPARK_MOE_M3_MAX_M",
        "DS41_DSPARK_C8_ADAPT_BLK",
        "DS41_DSPARK_C2_ADAPT_K7",
    };
    for (const char* k : keys) unsetenv(k);
}

void test_strict_opt_in_and_v090_defaults() {
    clear_conc_env();

    // Shared parse_strict_opt_in stays strict literal "1" for opt-in flags.
    REQUIRE(!parse_strict_opt_in(nullptr));
    REQUIRE(!parse_strict_opt_in(""));
    REQUIRE(!parse_strict_opt_in("0"));
    REQUIRE( parse_strict_opt_in("1"));
    REQUIRE(!parse_strict_opt_in("2"));

    // DS41_CONC_UNIFY promoted default-ON parser: unset/empty/"1" -> true; "0"/malformed -> false.
    REQUIRE( parse_conc_unify_env(nullptr));
    REQUIRE( parse_conc_unify_env(""));
    REQUIRE(!parse_conc_unify_env("0"));
    REQUIRE( parse_conc_unify_env("1"));
    REQUIRE(!parse_conc_unify_env("2"));
    REQUIRE(!parse_conc_unify_env("01"));
    REQUIRE(!parse_conc_unify_env("1 "));
    REQUIRE(!parse_conc_unify_env("true"));

    // Unset => v0.11.0 promoted unified defaults active
    const auto def_on = EffectiveConfig::from_env();
    REQUIRE(def_on.conc_unify);
    REQUIRE(def_on.cert_int8_max_m == 96);
    REQUIRE(def_on.cert_int8_wide_fused);
    REQUIRE(def_on.c64_k0_min_slots == 0);
    REQUIRE(def_on.dspark_c16_blk == 3);
    REQUIRE(def_on.profiled_budget_enabled);
    REQUIRE(def_on.profiled_budget_max_c == 64);
    REQUIRE(def_on.profiled_budget_max_m == 192);
    REQUIRE(def_on.dspark_m3_allow_m16);
    REQUIRE(def_on.dspark_c8_adapt_blk);
    REQUIRE(def_on.dspark_c2_adapt_k7);
    REQUIRE(def_on.any_extended_active());
    REQUIRE(startup_tag(def_on) != 0ULL);

    const auto pb_def_on = pb::Config::from_env();
    REQUIRE(pb_def_on.enabled);
    REQUIRE(pb_def_on.max_batch == 64);
    REQUIRE(pb_def_on.max_rows == 192);
    REQUIRE(!pb_def_on.applies(1));
    REQUIRE( pb_def_on.applies(8));
    REQUIRE( pb_def_on.applies(32));

    // Explicit DS41_CONC_UNIFY=0 => 100% legacy v0.9.0 parity, startup_tag == 0ULL
    setenv("DS41_CONC_UNIFY", "0", 1);
    const auto def = EffectiveConfig::from_env();
    REQUIRE(!def.conc_unify);
    REQUIRE(def.cert_int8_max_m == 64);
    REQUIRE(!def.cert_int8_wide_fused);
    REQUIRE(def.c64_k0_min_slots == 0);
    REQUIRE(def.dspark_c16_blk == 0);
    REQUIRE(!def.profiled_budget_enabled);
    REQUIRE(def.profiled_budget_max_c == 16);
    REQUIRE(def.profiled_budget_max_m == 64);
    REQUIRE(!def.dspark_m3_allow_m16);
    REQUIRE(!def.dspark_c8_adapt_blk);
    REQUIRE(!def.dspark_c2_adapt_k7);
    REQUIRE(!def.any_extended_active());
    REQUIRE(startup_tag(def) == 0ULL);

    const uint64_t base_digest = 0x123456789ABCDEF0ULL;
    REQUIRE(fold_startup_agreement(base_digest, startup_tag(def)) == base_digest);

    const auto pb_def = pb::Config::from_env();
    REQUIRE(!pb_def.enabled);
    REQUIRE(pb_def.max_batch == 16);
    REQUIRE(pb_def.max_rows == 64);
    REQUIRE(!pb_def.applies(1));
    REQUIRE(!pb_def.applies(8));
    REQUIRE(!pb_def.applies(32));

    clear_conc_env();
    std::puts("[PASS] test_strict_opt_in_and_v090_defaults");
}

void test_conc_unify_enabled_and_overrides() {
    clear_conc_env();
    setenv("DS41_CONC_UNIFY", "1", 1);

    const auto cu = EffectiveConfig::from_env();
    REQUIRE(cu.conc_unify);
    REQUIRE(cu.cert_int8_max_m == 96);
    REQUIRE(cu.cert_int8_wide_fused);
    REQUIRE(cu.c64_k0_min_slots == 0);
    REQUIRE(cu.dspark_c16_blk == 3);    // Cuts C=16 80->48, C=8 40->24; C=1..7 untouched!
    REQUIRE(cu.profiled_budget_enabled);
    REQUIRE(cu.profiled_budget_max_c == 64);
    REQUIRE(cu.profiled_budget_max_m == 192);
    REQUIRE(cu.dspark_m3_allow_m16);
    REQUIRE(cu.any_extended_active());
    REQUIRE(startup_tag(cu) != 0ULL);

    // C=1 is NEVER touched by profiled_budget, c64_k0_min_slots, or dspark_c16_blk!
    const auto pb_cu = pb::Config::from_env();
    REQUIRE(pb_cu.enabled);
    REQUIRE(pb_cu.max_batch == 64);
    REQUIRE(pb_cu.max_rows == 192);
    REQUIRE(!pb_cu.applies(1));
    REQUIRE( pb_cu.applies(2));
    REQUIRE( pb_cu.applies(16));
    REQUIRE( pb_cu.applies(24));
    REQUIRE( pb_cu.applies(32));
    REQUIRE( pb_cu.applies(64));
    REQUIRE(!pb_cu.applies(65));

    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(1, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(16, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(24, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(31, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(32, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(48, cu.c64_k0_min_slots));
    REQUIRE(!ds41::GlobalScoredPrefixBudget::target_only(64, cu.c64_k0_min_slots));

    REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(1, cu.dspark_c16_blk, false) == 0);
    REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(7, cu.dspark_c16_blk, false) == 0);
    REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(8, cu.dspark_c16_blk, false) == 3);
    REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(16, cu.dspark_c16_blk, false) == 3);
    // BINV=1 + BlockVerify isolation stays intact
    REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(16, cu.dspark_c16_blk, true) == 0);

    // Mid-concurrency B18 cap: C=17..31 capped at 64 under DS41_CONC_UNIFY=1
    REQUIRE(resolve_conc_b18_row_cap(16, true, 64) == 64);
    REQUIRE(resolve_conc_b18_row_cap(24, true, 96) == 64);
    REQUIRE(resolve_conc_b18_row_cap(31, true, 96) == 64);
    REQUIRE(resolve_conc_b18_row_cap(32, true, 96) == 96);
    REQUIRE(resolve_conc_b18_row_cap(24, false, 96) == 96);

    REQUIRE(decode_max_m(nullptr) == 192 && decode_max_m("384") == 192);
    REQUIRE(decode_max_m("96x") == 192 && decode_max_m("96") == 96);
    REQUIRE(decode_max_m("128") == 128 && decode_max_m("160") == 160);
    REQUIRE(decode_max_m("192") == 192);

    // Explicit env overrides ALWAYS take precedence over DS41_CONC_UNIFY=1!
    setenv("DS41_C64_K0_MIN_SLOTS", "24", 1);
    setenv("DS41_DSPARK_C16_BLK", "2", 1);
    setenv("DS41_CERT_INT8_MAX_M", "64", 1);
    setenv("DS41_CERT_INT8_WIDE_FUSED", "0", 1);
    setenv("DS41_PROFILED_BUDGET", "0", 1);
    setenv("DS41_PROFILED_BUDGET_MAX_C", "32", 1);
    setenv("DS41_DSPARK_MOE_M3_MAX_M", "8", 1);

    const auto ov = EffectiveConfig::from_env();
    REQUIRE(ov.conc_unify);
    REQUIRE(ov.c64_k0_min_slots == 24);
    REQUIRE(ov.dspark_c16_blk == 2);
    REQUIRE(ov.cert_int8_max_m == 64);
    REQUIRE(!ov.cert_int8_wide_fused);
    REQUIRE(!ov.profiled_budget_enabled);
    REQUIRE(ov.profiled_budget_max_c == 32);
    REQUIRE(ov.profiled_budget_max_m == 192); // decoupled from DS41_CERT_INT8_MAX_M=64!
    REQUIRE(!ov.dspark_m3_allow_m16);
    setenv("DS41_PROFILED_BUDGET_MAX_M", "48", 1);
    REQUIRE(EffectiveConfig::from_env().profiled_budget_max_m == 48);
    REQUIRE(pb::Config::from_env().max_rows == 48);
    unsetenv("DS41_PROFILED_BUDGET_MAX_M");

    // Verify P1-1: DS41_CONC_UNIFY=1 with DS41_DSPARK_C16_BLK unset resolves blk=3 -> M_d = 24, 48, 72, 93
    // for C=8, 16, 24, 31 (and 120/155 only when causal refiner or BINV exact BV disables short_blk).
    clear_conc_env();
    setenv("DS41_CONC_UNIFY", "1", 1);
    const int eff_c16_blk = env_dspark_c16_blk();
    REQUIRE(eff_c16_blk == 3);
    for (int B : {8, 16, 24, 31, 40, 48, 64}) {
        const int sb = ds41::predraft_p27d::resolve_c16_short_blk(B, eff_c16_blk, false);
        REQUIRE(sb == 3);
        // compute_predraft_compaction_plan caps per-slot K to short_blk=3, then resolve_dspark_body_blk runs blk=3!
        std::vector<ds41::predraft_p27d::PreDraftSlotInput> pins(static_cast<size_t>(B));
        for (auto& p : pins) { p.next_pos = 128; p.max_model_len = 8192; p.remaining_tokens = 256; p.max_tokens = 256; p.base_k_cap = 5; }
        ds41::predraft_p27d::PreDraftCompactionPlan plan{};
        ds41::predraft_p27d::compute_predraft_compaction_plan(
            pins.data(), B, 5, true, false, false, eff_c16_blk, {}, plan);
        REQUIRE(plan.c16_short_blk_applied == 3);
        REQUIRE(plan.max_k_eligible == 3);
        REQUIRE(plan.dspark_rows_after == B * 3);
        const int blk = ds41::predraft_p27d::resolve_dspark_body_blk(B, plan.max_k_eligible, false, sb, 16384);
        REQUIRE(blk == 3);
        REQUIRE(B * blk == B * 3);
        // Without short-block K compaction (K=5), body stays blk=5 so drafts are never truncated.
        REQUIRE(ds41::predraft_p27d::resolve_dspark_body_blk(B, 5, false, sb, 16384) == 5);
        // Exact BINV Block/Token verification stays on blk=5!
        REQUIRE(ds41::predraft_p27d::resolve_c16_short_blk(B, eff_c16_blk, true) == 0);
    }

    // Verify P1-2 & Round-2 P1-1: K=0 crossover + bounded exact-BV microbatching across C=1..64!
    for (int c : {1, 16, 31, 32, 47, 48, 49, 64}) {
        const bool k0_cand = ds41::GlobalScoredPrefixBudget::target_only(c, 32);
        REQUIRE(k0_cand == (c >= 32));
        REQUIRE(allow_k0_target_only_crossover(false, false));
        REQUIRE(allow_k0_target_only_crossover(false, true));
        REQUIRE(allow_k0_target_only_crossover(true, false));
        REQUIRE(!allow_k0_target_only_crossover(true, true));
        // Exact-BV microbatch cap accounts for verify_limit, max proposal depth (incl. wide-copy K=8),
        // AND rectangular DSpark body footprint (blk >= 5) even when C <= 16 under small prefill chunks!
        const int cap5 = exact_bv_microbatch_cap(96, 5, 16384, 5);
        const int cap7 = exact_bv_microbatch_cap(96, 7, 16384, 7);
        const int cap_chunk64_k5   = exact_bv_microbatch_cap(64, 5, 64, 5); // C=11 chunk=64 K=5 -> 10
        const int cap_chunk64_copy = exact_bv_microbatch_cap(64, 8, 64, 7); // C=17 chunk=64 wide-copy K=8 -> 7
        const int cap_chunk64_k3   = exact_bv_microbatch_cap(64, 3, 64, 5); // C=17 chunk=64 K=3 blk=5 -> 12 (12*5=60<=64!)
        REQUIRE(cap5 == 16 && cap5 * 6 <= 96);
        REQUIRE(cap7 == 12 && cap7 * 8 <= 96);
        REQUIRE(cap_chunk64_k5 == 10 && cap_chunk64_k5 * 6 <= 64);
        REQUIRE(cap_chunk64_copy == 7 && cap_chunk64_copy * 9 <= 64);
        REQUIRE(cap_chunk64_k3 == 12 && cap_chunk64_k3 * 5 <= 64 && cap_chunk64_k3 * 4 <= 64);
        std::vector<uint64_t> ids(static_cast<size_t>(c));
        std::iota(ids.begin(), ids.end(), 100ULL);
        std::vector<int> seen(static_cast<size_t>(c), 0);
        uint64_t rr_cursor = 0ULL;
        const int epochs = (c + cap5 - 1) / cap5;
        for (int ep = 0; ep < epochs; ++ep) {
            uint64_t win[64]{};
            const size_t chosen = select_exact_bv_microbatch(
                ids.data(), nullptr, ids.size(), static_cast<size_t>(cap5), rr_cursor, win);
            REQUIRE(chosen == static_cast<size_t>(std::min(c, cap5)));
            REQUIRE(chosen <= 16u);
            for (size_t i = 0; i < chosen; ++i) {
                const size_t idx = static_cast<size_t>(win[i] - 100ULL);
                REQUIRE(idx < static_cast<size_t>(c));
                // No duplicates within a single microbatch
                for (size_t j = 0; j < i; ++j) REQUIRE(win[j] != win[i]);
                ++seen[idx];
            }
        }
        // Every slot is served at least once within ceil(C / cap) epochs (zero starvation!)
        for (int s : seen) REQUIRE(s >= 1);
    }

    // Verify Round-4 P1-1 & P2-1:
    //  (a) Heterogeneous frozen proposal scales (e.g. 6 warmed-up + 5 un-warmed across C=11, cap=10)
    //      partition into 100% scale-uniform microbatches (never triggering default-scale fallback!).
    //  (b) Dedicated rotation cursor (immune to skipped prefill-slice epochs) serves both halves of
    //      C=20 cap=10 without starvation!
    {
        uint64_t ids11[11], keys11[11], win11[11];
        for (int i = 0; i < 11; ++i) {
            ids11[i]  = static_cast<uint64_t>(200 + i);
            keys11[i] = (i < 6) ? 0xAAA1ULL : 0xBBB2ULL;
        }
        uint64_t cur = 0ULL;
        const size_t n1 = select_exact_bv_microbatch(ids11, keys11, 11u, 10u, cur, win11);
        REQUIRE(n1 == 6u);
        for (size_t i = 0; i < n1; ++i) REQUIRE(win11[i] < 206ULL);
        const size_t n2 = select_exact_bv_microbatch(ids11, keys11, 11u, 10u, cur, win11);
        REQUIRE(n2 == 5u);
        for (size_t i = 0; i < n2; ++i) REQUIRE(win11[i] >= 206ULL);
        REQUIRE(cur == 0ULL);

        uint64_t ids20[20], win20[20];
        for (int i = 0; i < 20; ++i) ids20[i] = static_cast<uint64_t>(300 + i);
        uint64_t cur20 = 0ULL;
        const size_t h1 = select_exact_bv_microbatch(ids20, nullptr, 20u, 10u, cur20, win20);
        REQUIRE(h1 == 10u && win20[0] == 300ULL && win20[9] == 309ULL);
        // Simulate arbitrary skipped prefill-slice steps: cur20 is unchanged -> next call serves 310..319!
        const size_t h2 = select_exact_bv_microbatch(ids20, nullptr, 20u, 10u, cur20, win20);
        REQUIRE(h2 == 10u && win20[0] == 310ULL && win20[9] == 319ULL && cur20 == 0ULL);
    }

    // Explicit DS41_C64_K0_MIN_SLOTS=0 disables K=0 crossover even under DS41_CONC_UNIFY=1
    setenv("DS41_C64_K0_MIN_SLOTS", "0", 1);
    REQUIRE(EffectiveConfig::from_env().c64_k0_min_slots == 0);
    // Explicit DS41_DSPARK_C16_BLK=0 restores standard blk=5 even under DS41_CONC_UNIFY=1
    setenv("DS41_DSPARK_C16_BLK", "0", 1);
    REQUIRE(EffectiveConfig::from_env().dspark_c16_blk == 0);
    // Invalid values fall back cleanly to DS41_CONC_UNIFY=1 defaults
    setenv("DS41_C64_K0_MIN_SLOTS", "bogus", 1);
    setenv("DS41_DSPARK_C16_BLK", "9", 1);
    setenv("DS41_CERT_INT8_MAX_M", "128", 1);
    setenv("DS41_DSPARK_MOE_M3_MAX_M", "32", 1);
    const auto inv = EffectiveConfig::from_env();
    REQUIRE(inv.c64_k0_min_slots == 0);
    REQUIRE(inv.dspark_c16_blk == 3);
    REQUIRE(inv.cert_int8_max_m == 96);
    REQUIRE(inv.dspark_m3_allow_m16);

    clear_conc_env();
    std::puts("[PASS] test_conc_unify_enabled_and_overrides");
}

void test_startup_agreement_fail_closed() {
    clear_conc_env();
    const uint64_t base = 0xCAFEBABEDEADBEEFULL;

    // 1. Default off => exact frozen digest
    EffectiveConfig off{};
    REQUIRE(startup_tag(off) == 0ULL);
    REQUIRE(fold_startup_agreement(base, startup_tag(off)) == base);

    // 2. Full DS41_CONC_UNIFY=1 => non-zero digest distinct from base
    setenv("DS41_CONC_UNIFY", "1", 1);
    const EffectiveConfig on = EffectiveConfig::from_env();
    clear_conc_env();
    const uint64_t tag_on = startup_tag(on);
    REQUIRE(tag_on != 0ULL);
    const uint64_t dig_on = fold_startup_agreement(base, tag_on);
    REQUIRE(dig_on != base);

    // 3. Single-field mutation on EVERY field must produce a distinct tag!
    auto check_diff = [&](EffectiveConfig mut, const char* label) {
        const uint64_t t = startup_tag(mut);
        if (t == tag_on) {
            std::fprintf(stderr, "FAIL startup_tag did not change for field: %s\n", label);
            std::exit(1);
        }
    };
    { auto m = on; m.conc_unify = false; check_diff(m, "conc_unify"); }
    { auto m = on; m.cert_int8_max_m = 64; check_diff(m, "cert_int8_max_m"); }
    { auto m = on; m.cert_int8_wide_fused = false; check_diff(m, "cert_int8_wide_fused"); }
    { auto m = on; m.c64_k0_min_slots = 32; check_diff(m, "c64_k0_min_slots"); }
    { auto m = on; m.dspark_c16_blk = 2; check_diff(m, "dspark_c16_blk"); }
    { auto m = on; m.profiled_budget_enabled = false; check_diff(m, "profiled_budget_enabled"); }
    { auto m = on; m.profiled_budget_sweep = true; check_diff(m, "profiled_budget_sweep"); }
    { auto m = on; m.profiled_budget_max_c = 32; check_diff(m, "profiled_budget_max_c"); }
    { auto m = on; m.profiled_budget_max_m = 64; check_diff(m, "profiled_budget_max_m"); }
    { auto m = on; m.profiled_budget_table_digest = 0x12345678ULL; check_diff(m, "profiled_budget_table_digest"); }
    { auto m = on; m.dspark_m3_allow_m16 = false; check_diff(m, "dspark_m3_allow_m16"); }
    { auto m = on; m.dspark_c8_adapt_blk = false; check_diff(m, "dspark_c8_adapt_blk"); }
    { auto m = on; m.dspark_c2_adapt_k7 = false; check_diff(m, "dspark_c2_adapt_k7"); }
    {
        auto m = on; // the v0.12.0 default configuration
        m.dspark_c8_adapt_blk = m.dspark_c2_adapt_k7 = false;
        REQUIRE(startup_tag(m) == 0x9B2B4AF86936419DULL);
    }

    // 4. Individual opt-in knobs without DS41_CONC_UNIFY=1 still produce non-zero tags (including profiled budget!)
    { auto m = off; m.cert_int8_max_m = 96; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.cert_int8_wide_fused = true; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.profiled_budget_enabled = true; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.profiled_budget_sweep = true; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.profiled_budget_max_c = 32; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.profiled_budget_max_m = 48; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.dspark_m3_allow_m16 = true; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.dspark_c8_adapt_blk = true; REQUIRE(startup_tag(m) != 0ULL); }
    { auto m = off; m.dspark_c2_adapt_k7 = true; REQUIRE(startup_tag(m) != 0ULL); }
    {
        pb::Config pc{};
        REQUIRE(pc.table_digest() == 0ULL);
        REQUIRE(pc.cost.parse("2:30,40,45,50,55,60,65,75,85"));
        REQUIRE(pc.table_digest() != 0ULL);
        auto m = off;
        m.profiled_budget_table_digest = pc.table_digest();
        REQUIRE(startup_tag(m) != 0ULL);
        // Verify Round-4 P2-2: extra_conc_ms_per_slot changes both equals() and table_digest()!
        pb::Config pc_extra{};
        pc_extra.cost.extra_conc_ms_per_slot = 0.55f;
        REQUIRE(!pc_extra.cost.equals(pb::CostTable{}));
        REQUIRE(pc_extra.table_digest() != 0ULL);
    }

    // 5. End-to-end verify_cluster_agreement rejects rank-1 mismatch!
    ds41::StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 1u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 64u;
        ranks[r].max_graph_m = 96u;
        ranks[r].kv_pool_tokens = 131072u;
        ranks[r].binary_digest_u64 = dig_on;
    }
    std::string err;
    REQUIRE(ds41::verify_cluster_agreement(ranks, 4, &err));
    ranks[2].binary_digest_u64 = fold_startup_agreement(base, startup_tag(off));
    REQUIRE(!ds41::verify_cluster_agreement(ranks, 4, &err));

    std::puts("[PASS] test_startup_agreement_fail_closed");
}

void test_profiled_budget_c2_to_c64_and_m96() {
    const pb::CostTable cost{};

    // Monotone row prices, flat concurrency extrapolation above C=16.
    for (int c : {2, 4, 8, 16, 24, 32, 48, 64}) {
        for (int m = 1; m < 192; ++m) {
            REQUIRE(cost.forward_ms(m + 1, c) > cost.forward_ms(m, c));
        }
    }
    for (int m : {1, 8, 16, 32, 48, 64, 80, 96}) {
        for (int c = 16; c < 64; ++c) {
            REQUIRE(cost.forward_ms(m, c + 1) == cost.forward_ms(m, c));
        }
    }

    // Extended canonical buckets above 64 match kCanonicalDecodeBuckets exactly!
    for (int m = 65; m <= 192; ++m) {
        const bool is_canon = ds41::runtime::is_canonical_decode_bucket(m);
        REQUIRE(pb::feasible_rows_ext(m, 192) == is_canon);
        REQUIRE(!pb::feasible_rows_ext(m, 64));
    }

    for (int c : {48, 64}) {
        REQUIRE(cost.forward_ms(64, c) == 119.6f);
        const std::vector<std::vector<float>> hi(c, {0.99f, 0.98f, 0.97f});
        for (int limit : {96, 128, 160, 192}) {
            const auto plan = pb::plan(hi, 3, limit, 0, 0, cost);
            REQUIRE(plan.rows == limit);
        }
        REQUIRE(ds41::predraft_p27d::resolve_dspark_body_blk(c, 2, false, 3, 4096) * c <= ds41::kMaxVerifyRows);
    }
    // C=32 with high-confidence K=2 drafts can select M=64/80/96 cleanly; low-confidence drops to M=32 (K=0)!
    {
        std::vector<std::vector<float>> hi(32, {0.95f, 0.90f});
        const auto p_hi = pb::plan(hi, 2, 96, 512.0f, 0, cost);
        REQUIRE(p_hi.rows >= 64 && p_hi.rows <= 96 && pb::feasible_rows_ext(p_hi.rows, 96));

        std::vector<std::vector<float>> lo(32, {0.05f, 0.01f});
        const auto p_lo = pb::plan(lo, 2, 96, 512.0f, 0, cost);
        REQUIRE(p_lo.rows == 32);
    }

    // C=24 capped at M=64 picks feasible buckets in [24..64] and stays deterministic!
    {
        std::mt19937_64 rng(0xC24C32ULL);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (int it = 0; it < 100; ++it) {
            std::vector<std::vector<float>> surv(24);
            for (auto& r : surv) {
                float p = 0.3f + 0.65f * u(rng);
                r.push_back(p);
                r.push_back(p * (0.3f + 0.6f * u(rng)));
            }
            const auto a = pb::plan(surv, 2, 64, 1024.0f, 7, cost);
            const auto b = pb::plan(surv, 2, 64, 1024.0f, 7, cost);
            REQUIRE(a.drafts == b.drafts && a.rows == b.rows);
            REQUIRE(a.rows >= 24 && a.rows <= 64);
            REQUIRE(a.rows == 24 || pb::feasible_rows_ext(a.rows, 64));
        }
    }

    // Calibration sweep visits EVERY feasible bucket including C=23 cap=64 (previously skipped by stride 7)
    // and C=32 cap=96 (extended 80, 96 buckets)!
    {
        const std::vector<std::vector<float>> s23(23, {0.1f, 0.1f, 0.1f});
        std::vector<int> seen23(65, 0);
        for (uint64_t ep = 0; ep < 32; ++ep) {
            const int r = pb::plan(s23, 3, 64, 512.0f, ep, cost, true).rows;
            REQUIRE(r >= 23 && r <= 64);
            ++seen23[static_cast<size_t>(r)];
        }
        for (int m : {23, 24, 28, 32, 36, 40, 48, 56, 64}) REQUIRE(seen23[static_cast<size_t>(m)] > 0);

        const std::vector<std::vector<float>> s32(32, {0.1f, 0.1f});
        std::vector<int> seen32(97, 0);
        for (uint64_t ep = 0; ep < 32; ++ep) {
            const int r = pb::plan(s32, 2, 96, 512.0f, ep, cost, true).rows;
            REQUIRE(r >= 32 && r <= 96);
            ++seen32[static_cast<size_t>(r)];
        }
        for (int m : {32, 36, 40, 48, 56, 64, 80, 96}) REQUIRE(seen32[static_cast<size_t>(m)] > 0);
    }

    // C=64 with K=0 (no drafts) returns rows==64 cleanly
    {
        std::vector<std::vector<float>> c64(64);
        const auto p = pb::plan(c64, 0, 96, 512.0f, 0, cost);
        REQUIRE(p.rows == 64);
    }

    std::puts("[PASS] test_profiled_budget_c2_to_c64_and_m96");
}

void test_dspark_m3_allow_m16_guards_and_ctrl_flags() {
    using namespace ds41::dspark_moe_m3;
    DsparkMoeM3DispatchParams p{};
    p.env_enabled                = true;
    p.H                          = 5120;
    p.E_mtp                      = 128;
    p.topk                       = 3;
    p.I_rank                     = 576;
    p.I_shared                   = 576;
    p.sm_count                   = 48;
    p.run_shared                 = true;
    p.shared_replicated          = false;
    p.use_dense_fp4              = false;
    p.hybrid_scales_valid        = true;
    p.gate_weight_bf16_valid     = true;
    p.gate_bias_valid            = true;
    p.shared_weights_valid       = true;
    p.experts_ptrs_valid         = true;
    p.scratch_ptrs_valid         = true;

    // Default allow_m16=false: strictly M <= 8
    p.allow_m16 = false;
    for (int m = 1; m <= 8; ++m) { p.M = m; REQUIRE(can_use_dspark_moe_m3_pdl(p)); }
    for (int m : {9, 10, 15, 16, 17}) { p.M = m; REQUIRE(!can_use_dspark_moe_m3_pdl(p)); }

    // Opt-in allow_m16=true: M = 1..16 accepted, M >= 17 rejected
    p.allow_m16 = true;
    for (int m = 1; m <= 16; ++m) { p.M = m; REQUIRE(can_use_dspark_moe_m3_pdl(p)); }
    for (int m : {0, -1, 17, 24, 32}) { p.M = m; REQUIRE(!can_use_dspark_moe_m3_pdl(p)); }

    // Control flag kCtrlAllowM16 changes StartupAgreement tag when enabled, 0 when off
    const uint32_t f_off = pack_dspark_m3_control_flags(true, true, true, false, false, true, true, true, 0, true, true, true, true, false);
    const uint32_t f_on  = pack_dspark_m3_control_flags(true, true, true, false, false, true, true, true, 0, true, true, true, true, true);
    REQUIRE((f_off & kCtrlAllowM16) == 0u);
    REQUIRE((f_on & kCtrlAllowM16) == kCtrlAllowM16);
    REQUIRE(ds41::dspark_moe_m3_pdl_startup_tag(true, f_off, 0x7u, 0x1234ULL) !=
            ds41::dspark_moe_m3_pdl_startup_tag(true, f_on,  0x7u, 0x1234ULL));

    std::puts("[PASS] test_dspark_m3_allow_m16_guards_and_ctrl_flags");
}

void test_cert_int8_m96_mask_and_buffer_invariants() {
    // Verify 128-bit survivor mask layout fits inside existing [16 * V_local] int32 buffer
    // for V_local = 32320 (TP4 1214 shard) and arbitrary odd V_local!
    for (int V_local : {1024, 4096, 4097, 32320}) {
        const size_t mask_off_i32 = (static_cast<size_t>(V_local) + 1u) & ~static_cast<size_t>(1u);
        REQUIRE((mask_off_i32 % 2u) == 0u); // 8-byte aligned for uint64_t*
        const size_t total_i32 = mask_off_i32 + static_cast<size_t>(V_local) * 4u; // 2 u64 per survivor
        REQUIRE(total_i32 <= static_cast<size_t>(16) * static_cast<size_t>(V_local));
    }

    // Verify 128-bit bitmask indexing across M = 65..96 matches mg = 0..5 sub_mask extraction
    for (int M : {65, 72, 80, 95, 96}) {
        const uint64_t full_lo = (M >= 64) ? ~0ULL : ((1ULL << M) - 1ULL);
        const uint64_t full_hi = (M <= 64) ? 0ULL : ((M >= 128) ? ~0ULL : ((1ULL << (M - 64)) - 1ULL));
        const int n_g16 = (M + 15) >> 4;
        REQUIRE(n_g16 >= 5 && n_g16 <= 6);
        int bit_count = 0;
        for (int mg = 0; mg < n_g16; ++mg) {
            const uint64_t mword = (mg < 4) ? full_lo : full_hi;
            const uint32_t sub_mask = static_cast<uint32_t>((mword >> ((mg & 3) * 16)) & 0xFFFFu);
            for (int r = 0; r < 16; ++r) {
                const int row = mg * 16 + r;
                const bool bit = (sub_mask & (1u << r)) != 0u;
                REQUIRE(bit == (row < M));
                if (bit) ++bit_count;
            }
        }
        REQUIRE(bit_count == M);
    }

    std::puts("[PASS] test_cert_int8_m96_mask_and_buffer_invariants");
}

// DS41_C64_COPY_ONLY: who drafts at the K=0 crossover, and how many rows.
void test_copy_only_plan() {
    using RowBudget = ds41::GlobalScoredPrefixBudget;
    REQUIRE(parse_c64_copy_only_env(nullptr) && parse_c64_copy_only_env("") && parse_c64_copy_only_env("1"));
    for (const char* off : {"0", "2", "off", "10"}) REQUIRE(!parse_c64_copy_only_env(off));

    // Exact Block/Token requests never reach the crossover, so they never get here either.
    REQUIRE(!allow_k0_target_only_crossover(true, true));
    REQUIRE(allow_k0_target_only_crossover(true, false) && allow_k0_target_only_crossover(false, true));

    // DS41_C64_K0_MIN_SLOTS decides whether copy-only steps exist at all. Unset (0): never, neural and
    // copy drafts run at every concurrency. Explicit 48: from 48 streams, whatever DS41_CONC_UNIFY says.
    for (const bool unify : {true, false}) {
        for (int slots = 1; slots <= ds41::kMaxSlots; ++slots) {
            REQUIRE(!RowBudget::target_only(slots, resolve_c64_k0_min_slots(unify, nullptr)));
            REQUIRE(!RowBudget::target_only(slots, resolve_c64_k0_min_slots(unify, "0")));
            REQUIRE(RowBudget::target_only(slots, resolve_c64_k0_min_slots(unify, "48")) == (slots >= 48));
        }
    }

    int k[ds41::kMaxSlots];
    std::mt19937 rng(64u);
    int full = 0;
    for (int it = 0; it < 20000; ++it) {
        const int slots = 48 + static_cast<int>(rng() % 17u);
        REQUIRE(RowBudget::target_only(slots, 48));
        CopyOnlySlot in[ds41::kMaxSlots]{};
        const uint32_t density = rng() % 100u;
        int want = 0;
        for (int i = 0; i < slots; ++i) {
            if (rng() % 100u < density) in[i] = {static_cast<int>(rng() % 65u), static_cast<int>(rng() % 9u)};
            if (in[i].match_len >= kCopyOnlyMinMatch) want += in[i].available;
        }
        // Every DS41_DECODE_MAX_M value, and smaller caps from DS41_ADAPTIVE_MAX_ROWS.
        const char* limits[] = {"96", "128", "160", "192"};
        const int cap = (it % 5) ? decode_max_m(limits[it % 5 - 1]) : 40 + static_cast<int>(rng() % 57u);
        const int used = plan_copy_only_drafts(in, slots, cap, k);
        // Uses every free row that a match can fill, and never one more.
        REQUIRE(used == std::min(want, std::max(0, cap - slots)));
        REQUIRE(used == std::accumulate(k, k + slots, 0) && (used == 0 || slots + used <= cap));
        // The verify batch pads to a decode graph bucket.
        REQUIRE(RowBudget::is_canonical_snap_bucket(RowBudget::ceil_canonical_snap_bucket(slots + used)));
        full += used > 0 && used == cap - slots;
        for (int i = 0; i < slots; ++i) {
            REQUIRE(k[i] >= 0 && k[i] <= in[i].available && (k[i] == 0 || in[i].match_len >= kCopyOnlyMinMatch));
            for (int j = 0; j < slots; ++j) { // breadth first, longest match first, then lower index
                const bool j_open = in[j].match_len >= kCopyOnlyMinMatch && k[j] < in[j].available;
                if (j_open) REQUIRE(k[i] <= k[j] + 1);
                const bool j_first = in[j].match_len > in[i].match_len || (in[j].match_len == in[i].match_len && j < i);
                if (j_open && j_first) REQUIRE(k[i] <= k[j]);
            }
        }
    }
    REQUIRE(full > 1000);

    CopyOnlySlot one[ds41::kMaxSlots]{};
    one[5] = {15, 8};
    REQUIRE(plan_copy_only_drafts(one, 48, 96, k) == 0); // one token short of a match
    one[5] = {16, 8};
    REQUIRE(plan_copy_only_drafts(one, 48, 96, k) == 8 && k[5] == 8 && k[4] == 0);
    REQUIRE(plan_copy_only_drafts(one, 48, 48, k) == 0 && k[5] == 0); // no free row
    REQUIRE(plan_copy_only_drafts(one, 48, 40, k) == 0);
    REQUIRE(plan_copy_only_drafts(nullptr, 48, 96, k) == 0 && plan_copy_only_drafts(one, 0, 96, k) == 0);
    for (auto& s : one) s = {64, 8};
    REQUIRE(plan_copy_only_drafts(one, 64, 96, k) == 32 && k[0] == 1 && k[31] == 1 && k[32] == 0);
    REQUIRE(plan_copy_only_drafts(one, 48, 96, k) == 48 && k[0] == 1 && k[47] == 1);
    std::puts("[PASS] test_copy_only_plan");
}

// Token streams of C = 48..64 requests with and without copy-only drafts. The model of the engine
// step: every verify row yields the target's own sample for its prefix (greedy or Shared-Gumbel, so a
// function of request, position and preceding tokens only), and a draft counts only if it equals it.
void test_copy_only_same_tokens() {
    constexpr int kGen = 160;
    for (const auto& [slots, row_cap] : {std::pair<int, int>{48, 96}, {57, 96}, {64, 96}, {48, 192}, {64, 192}}) {
        std::vector<std::vector<int32_t>> plain(static_cast<size_t>(slots)), drafted(static_cast<size_t>(slots));
        int steps[2] = {0, 0}, drafts = 0, accepted = 0;
        for (const bool copy_only : {false, true}) {
            auto& out = copy_only ? drafted : plain;
            std::vector<std::vector<int32_t>> hist(static_cast<size_t>(slots));
            std::vector<std::unique_ptr<ds41::pld::PromptLookup>> pld;
            for (int i = 0; i < slots; ++i) {
                for (int p = 0; p < 300; ++p) hist[size_t(i)].push_back(static_cast<int32_t>((p * 7919 + i * 31) % 5003));
                for (int p = 40; p < 70; ++p) hist[size_t(i)].push_back(hist[size_t(i)][size_t(p)]); // starts a repeat
                pld.push_back(std::make_unique<ds41::pld::PromptLookup>());
                pld.back()->append_batch(hist[size_t(i)].data(), hist[size_t(i)].size());
            }
            // Two of three requests go on copying text 330 tokens back, with an own token now and then.
            auto target = [&](int i, const std::vector<int32_t>& h) -> int32_t {
                const uint32_t x = (static_cast<uint32_t>(h.size()) * 2654435761u) ^ (static_cast<uint32_t>(h.back()) * 40503u) ^ static_cast<uint32_t>(i * 977);
                if (i % 3 != 2 && (x >> 8) % 23u != 0u) return h[h.size() - 260u];
                return static_cast<int32_t>((x >> 7) % 5003u);
            };
            for (;;) {
                std::vector<int> live;
                for (int i = 0; i < slots; ++i) if (static_cast<int>(out[size_t(i)].size()) < kGen) live.push_back(i);
                if (live.empty()) break;
                ++steps[copy_only];
                const int n = static_cast<int>(live.size());
                int k[ds41::kMaxSlots]{};
                if (copy_only && ds41::GlobalScoredPrefixBudget::target_only(n, 48)) {
                    CopyOnlySlot cand[ds41::kMaxSlots]{};
                    for (int a = 0; a < n; ++a) {
                        const int room = std::min(8, kGen - static_cast<int>(out[size_t(live[size_t(a)])].size()) - 1);
                        const auto hit = pld[size_t(live[size_t(a)])]->propose(room);
                        cand[a] = {hit.match_len, hit.count};
                    }
                    drafts += plan_copy_only_drafts(cand, n, row_cap, k);
                }
                int rows = 0;
                for (int a = 0; a < n; ++a) {
                    const size_t i = static_cast<size_t>(live[size_t(a)]);
                    const auto hit = pld[i]->propose(k[a]);
                    REQUIRE(static_cast<int>(hit.count) == k[a]); // the planned drafts exist
                    rows += 1 + k[a];
                    for (int j = 0; j <= k[a]; ++j) {
                        const int32_t tok = target(static_cast<int>(i), hist[i]);
                        hist[i].push_back(tok);
                        out[i].push_back(tok);
                        pld[i]->append(tok);
                        if (j == k[a] || hit.tokens[j] != tok) break;
                        ++accepted;
                    }
                }
                REQUIRE(rows <= row_cap);
            }
        }
        REQUIRE(plain == drafted);
        REQUIRE(steps[0] == kGen && drafts > 0 && accepted > 0 && steps[1] <= steps[0]);
        std::printf("  C=%d M<=%d: same tokens, %d steps instead of %d, %d of %d drafts accepted\n",
                    slots, row_cap, steps[1], steps[0], accepted, drafts);
    }
    std::puts("[PASS] test_copy_only_same_tokens");
}

} // namespace

int main() {
    test_strict_opt_in_and_v090_defaults();
    test_conc_unify_enabled_and_overrides();
    test_startup_agreement_fail_closed();
    test_profiled_budget_c2_to_c64_and_m96();
    test_dspark_m3_allow_m16_guards_and_ctrl_flags();
    test_cert_int8_m96_mask_and_buffer_invariants();
    test_copy_only_plan();
    test_copy_only_same_tokens();
    std::puts("ALL CONCURRENT UNIFY HOST TESTS PASSED!");
    return 0;
}
