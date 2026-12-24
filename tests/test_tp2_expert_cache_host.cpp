// ============================================================================
// tests/test_tp2_expert_cache_host.cpp — TP=2 Expert Cache Regression Suite
//
// Verifies:
//   1. Boot-seeded instant-eviction regression: a freshly admitted cold expert
//      into a boot-seeded Decaying-LFU layer (boot scores 257..512) receives a
//      median-safe admission score + MRU probation protection and is NOT
//      evicted on the very next cold miss (eliminating Warm Prose ping-pong!).
//   2. Pinned slots [0 .. pin_count - 1] remain strictly protected.
//   3. Probation fallback: when every unpinned slot was touched within
//      `mru_protect_steps`, victim selection still succeeds deterministically.
//   4. GlobalExpertSlotPool also assigns median-safe admission scores and
//      protects freshly admitted cold experts across both ranks.
//   5. 100% 2-rank lockstep determinism (`state_digest_u64()`) and invariants.
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace ds41::tp2;

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (0)

void test_boot_seeded_cold_admission_not_instantly_evicted() {
    std::printf("[Test 1] Boot-seeded cold admission is NOT evicted on the very next miss...\n");

    for (uint32_t pin_pct : {0u, 30u}) {
        Tp2ExpertCacheConfig cfg{};
        cfg.avg_cap          = 256u;
        cfg.nonuniform_caps  = false;
        cfg.explicit_pin     = (pin_pct == 0u) ? 0u : std::numeric_limits<uint32_t>::max();
        cfg.pin_ratio_pct    = pin_pct;
        cfg.policy           = EvictionPolicy::DecayingLfu;
        cfg.backing_mode     = PoolBackingMode::HybridCudaMallocHostNuma;

        Tp2ExpertCacheDir r0, r1;
        CHECK(r0.init(cfg));
        CHECK(r1.init(cfg));
        CHECK(r0.startup_digest_u64() == r1.startup_digest_u64());

        constexpr uint32_t kLayer = 0u;
        const uint32_t cap = r0.layer_cap(kLayer);
        const uint32_t pin = r0.layer_pin(kLayer);
        CHECK(cap == 256u);

        // Verify boot-seeded scores span 257..512 (slot 0 highest = 512, slot 255 lowest = 257).
        CHECK(r0.layer(kLayer).lfu_score_of_slot(0u) == 512u);
        CHECK(r0.layer(kLayer).lfu_score_of_slot(cap - 1u) == 257u);

        // Step 1: Admit cold Prose expert E1 = 300 (not in [0..255]).
        const std::vector<uint16_t> step1 = {300u};
        LayerReservation res1_r0{}, res1_r1{};
        CHECK(r0.reserve_decode_batch(kLayer, step1.data(), step1.size(), res1_r0, true));
        CHECK(r1.reserve_decode_batch(kLayer, step1.data(), step1.size(), res1_r1, true));
        CHECK(res1_r0.admissions.size() == 1u);
        CHECK(res1_r0.admissions[0].ram_slot == static_cast<int32_t>(cap - 1u));
        CHECK(res1_r0.admissions[0].victim_eid == static_cast<int32_t>(cap - 1u));
        CHECK(r0.commit_reservation(res1_r0));
        CHECK(r1.commit_reservation(res1_r1));
        CHECK(r0.is_expert_resident(kLayer, 300u));

        // Freshly admitted score MUST be strictly above untouched lowest boot slot (257)!
        const int32_t slot_e1 = r0.ram_slot_of(kLayer, 300u);
        CHECK(slot_e1 >= static_cast<int32_t>(pin));
        const uint32_t score_e1 = r0.layer(kLayer).lfu_score_of_slot(static_cast<uint32_t>(slot_e1));
        CHECK(score_e1 >= 384u);
        CHECK(score_e1 > 257u);

        // Step 2: Immediately miss on a DIFFERENT cold Prose expert E2 = 301!
        // Previously E1 (score=256) was immediately evicted on step 2 (ping-pong thrash!).
        // Now E1 MUST stay resident and the next coldest untouched boot slot (254) is evicted!
        const std::vector<uint16_t> step2 = {301u};
        LayerReservation res2_r0{}, res2_r1{};
        CHECK(r0.reserve_decode_batch(kLayer, step2.data(), step2.size(), res2_r0, true));
        CHECK(r1.reserve_decode_batch(kLayer, step2.data(), step2.size(), res2_r1, true));
        CHECK(res2_r0.admissions.size() == 1u);
        CHECK(res2_r0.admissions[0].victim_eid != 300);
        CHECK(res2_r0.admissions[0].victim_eid == static_cast<int32_t>(cap - 2u));
        CHECK(r0.commit_reservation(res2_r0));
        CHECK(r1.commit_reservation(res2_r1));

        CHECK(r0.is_expert_resident(kLayer, 300u));
        CHECK(r0.is_expert_resident(kLayer, 301u));

        // Steps 3..10: Stream 8 more distinct cold Prose experts (302..309) without touching E1;
        // E1 MUST remain resident because untouched boot tail slots (253..246) have lower scores!
        for (uint16_t e = 302u; e <= 309u; ++e) {
            LayerReservation a0{}, a1{};
            CHECK(r0.reserve_decode_batch(kLayer, &e, 1u, a0, true));
            CHECK(r1.reserve_decode_batch(kLayer, &e, 1u, a1, true));
            CHECK(r0.commit_reservation(a0));
            CHECK(r1.commit_reservation(a1));
        }
        CHECK(r0.is_expert_resident(kLayer, 300u));
        CHECK(r0.is_expert_resident(kLayer, 301u));
        for (uint16_t e = 302u; e <= 309u; ++e) {
            CHECK(r0.is_expert_resident(kLayer, e));
        }

        // Pinned slots [0..pin-1] MUST remain 100% untouched
        for (uint32_t s = 0u; s < pin; ++s) {
            CHECK(r0.layer(kLayer).eid_of_slot(s) == static_cast<uint16_t>(s));
        }

        CHECK(r0.state_digest_u64() == r1.state_digest_u64());
        CHECK(r0.verify_all_invariants());
        CHECK(r1.verify_all_invariants());
    }
}

void test_mru_probation_window_and_fallback() {
    std::printf("[Test 2] MRU probation protection & full-probation deterministic fallback...\n");

    // Tiny layer: cap=10, pin=2 -> 8 dynamic slots [2..9], mru_protect_steps=4.
    Tp2LayerDirectory dir0, dir1;
    dir0.init(0u, 10u, 2u, EvictionPolicy::DecayingLfu, 256u, 4u);
    dir1.init(0u, 10u, 2u, EvictionPolicy::DecayingLfu, 256u, 4u);

    // Seed all 10 slots with high scores (1000..1009) so without MRU protection a lower-score
    // admission would still lose if scores differed.
    for (uint32_t s = 0u; s < 10u; ++s) {
        const uint32_t sc = 1000u + (10u - s) * 10u;
        CHECK(dir0.assign_initial(s, static_cast<uint16_t>(s), sc));
        CHECK(dir1.assign_initial(s, static_cast<uint16_t>(s), sc));
    }

    // Admit 8 distinct cold experts one per step (filling all 8 dynamic slots within 8 steps).
    // Even after all 8 dynamic slots have been touched within the last 4 steps, Pass-1 fallback
    // MUST still find a deterministic victim and NEVER fail or touch pinned slots [0..1].
    for (uint16_t step = 0u; step < 16u; ++step) {
        const uint16_t cold_e = static_cast<uint16_t>(100u + step);
        LayerReservation r0{}, r1{};
        CHECK(dir0.reserve_decode_batch(&cold_e, 1u, r0, true));
        CHECK(dir1.reserve_decode_batch(&cold_e, 1u, r1, true));
        CHECK(r0.admissions.size() == 1u);
        CHECK(r0.admissions[0].ram_slot >= 2);
        CHECK(r0.admissions[0].ram_slot == r1.admissions[0].ram_slot);
        CHECK(r0.admissions[0].victim_eid == r1.admissions[0].victim_eid);
        CHECK(dir0.commit_reservation(r0));
        CHECK(dir1.commit_reservation(r1));
        CHECK(dir0.is_resident(cold_e));
        // Pinned slots untouched
        CHECK(dir0.eid_of_slot(0u) == 0u);
        CHECK(dir0.eid_of_slot(1u) == 1u);
    }

    CHECK(dir0.state_digest_u64() == dir1.state_digest_u64());
    CHECK(dir0.verify_invariants());
    CHECK(dir1.verify_invariants());
}

void test_global_slot_pool_cold_admission_survives() {
    std::printf("[Test 3] GlobalExpertSlotPool cold admission survives next miss (lockstep)...\n");

    GlobalExpertSlotPoolConfig gcfg{};
    gcfg.total_slots         = 10240u; // 40 * 256
    gcfg.min_layer_guarantee = 192u;
    gcfg.lru_window_frac     = 0.5;
    gcfg.policy              = EvictionPolicy::DecayingLfu;

    GlobalExpertSlotPool p0, p1;
    CHECK(p0.init(gcfg));
    CHECK(p1.init(gcfg));
    CHECK(p0.state_digest_u64() == p1.state_digest_u64());

    // Find two cold experts on layer 0
    std::vector<uint16_t> colds;
    for (uint16_t e = 0u; e < kNumExperts && colds.size() < 4u; ++e) {
        if (!p0.is_resident(0u, e)) colds.push_back(e);
    }
    CHECK(colds.size() == 4u);

    // Admit colds[0], then colds[1..3] on consecutive steps: colds[0] MUST stay resident!
    for (uint16_t ce : colds) {
        GlobalLayerReservation r0{}, r1{};
        CHECK(p0.allocate_dynamic_slots_lba_batch(0u, &ce, 1u, r0, true));
        CHECK(p1.allocate_dynamic_slots_lba_batch(0u, &ce, 1u, r1, true));
        CHECK(p0.commit_reservation(r0));
        CHECK(p1.commit_reservation(r1));
    }
    for (uint16_t ce : colds) {
        CHECK(p0.is_resident(0u, ce));
        CHECK(p1.is_resident(0u, ce));
    }
    CHECK(p0.state_digest_u64() == p1.state_digest_u64());
    CHECK(p0.verify_invariants());
    CHECK(p1.verify_invariants());
}

} // namespace

int main() {
    test_boot_seeded_cold_admission_not_instantly_evicted();
    test_mru_probation_window_and_fallback();
    test_global_slot_pool_cold_admission_survives();

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] test_tp2_expert_cache_host: %d failures out of %d checks\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("[ALL PASS] test_tp2_expert_cache_host (%d checks passed!)\n", g_checks);
    return 0;
}
