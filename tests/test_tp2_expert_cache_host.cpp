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
//   6. DS41_TP2_EVICTION=corouted: integer log2, fewer misses than the LFU when the topic changes, equal state on
//      two ranks that count their steps at different times, no trace of an aborted step, counts that stay in range,
//      prefill seeds, and a startup digest that names the policy.
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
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

// Floor of log2 plus the linear part below the top bit, in Q10, without floating point.
int32_t log2_q10_reference(uint32_t x) {
    int32_t top = 0;
    while ((x >> (top + 1)) != 0u) ++top;
    const uint64_t below = static_cast<uint64_t>(x) - (1ULL << top);
    return (top << 10) + static_cast<int32_t>((below << 10) >> top);
}

void test_co_routed_log2_is_integer_exact() {
    std::printf("[Test 4] log2_q10 equals the integer reference...\n");
    bool same = true;
    for (uint32_t x = 1u; x < (1u << 20); ++x) same = same && log2_q10(x) == log2_q10_reference(x);
    for (uint32_t x = 1u << 20; x < (1u << 24); x += 61u) same = same && log2_q10(x) == log2_q10_reference(x);
    CHECK(same);
    CHECK(log2_q10((1u << 24) - 1u) == log2_q10_reference((1u << 24) - 1u));
}

// Decode traffic with topics: a step takes 10 experts from the 48 of its topic and 3 that every topic uses, and each
// fourth step 1 at random. The topic changes every 12 steps. The generator is an LCG, so every platform sees the same
// traffic.
class TopicTraffic {
public:
    explicit TopicTraffic(uint32_t topics) : topics_(topics) {}

    std::vector<uint16_t> next() {
        const uint32_t step = step_++;
        if (step % 12u == 0u) topic_ = draw(topics_);
        std::vector<uint16_t> eids;
        for (int i = 0; i < 10; ++i) {
            const uint32_t rank = std::min(draw(48u), draw(48u)); // low ranks are used more
            eids.push_back(static_cast<uint16_t>(24u + ((topic_ * 30u + rank) * 7u) % 360u));
        }
        for (int i = 0; i < 3; ++i) eids.push_back(static_cast<uint16_t>(draw(24u)));
        if (step % 4u == 0u) eids.push_back(static_cast<uint16_t>(draw(kNumExperts)));
        return eids;
    }

private:
    uint32_t draw(uint32_t n) {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((state_ >> 33u) % n);
    }
    uint64_t state_ = 42ULL;
    uint32_t topics_, topic_ = 0u, step_ = 0u;
};

uint64_t cold_experts(EvictionPolicy policy, uint32_t cap, uint32_t steps) {
    auto dir = std::make_unique<Tp2LayerDirectory>();
    dir->init(3u, cap, 0u, policy);
    for (uint32_t s = 0u; s < cap; ++s) CHECK(dir->assign_initial(s, static_cast<uint16_t>(s), 257u + cap - s));
    TopicTraffic traffic(12u);
    LayerReservation res{};
    uint64_t cold = 0ULL;
    for (uint32_t t = 0u; t < steps; ++t) {
        const auto eids = traffic.next();
        if (!dir->reserve_decode_batch(eids.data(), eids.size(), res)) return ~0ULL;
        if (t >= steps / 5u) cold += res.cold_eids.size();
        if (!dir->commit_reservation(res)) return ~0ULL;
    }
    CHECK(dir->verify_invariants());
    return cold;
}

void test_co_routed_keeps_the_experts_of_the_topic() {
    std::printf("[Test 5] CoRouted misses less than the LFU when topics change...\n");
    struct Case { uint32_t cap, max_pct; }; // most cold experts allowed, in percent of the LFU's
    for (const auto [cap, max_pct] : {Case{129u, 95u}, Case{274u, 85u}}) {
        const uint64_t lfu = cold_experts(EvictionPolicy::DecayingLfu, cap, 8000u);
        for (const EvictionPolicy policy : {EvictionPolicy::CoRouted, EvictionPolicy::CoRoutedNext}) {
            const uint64_t cor = cold_experts(policy, cap, 8000u);
            std::printf("  cap %u: lfu %llu, %s %llu cold experts\n", cap, static_cast<unsigned long long>(lfu),
                        eviction_policy_name(policy), static_cast<unsigned long long>(cor));
            CHECK(lfu != ~0ULL && cor != ~0ULL && lfu > 1000ULL);
            CHECK(cor * 100ULL < lfu * max_pct);
        }
    }
}

// Expert 100 comes with experts 0..9 only, expert 200 with every step. While 0..9 are active both are certain, so the
// one that belongs to them stays longer. In the other steps it is the first to go.
void test_co_routed_prefers_related_over_popular() {
    std::printf("[Test 6] CoRouted ranks a related expert above a popular one...\n");
    for (const bool next : {false, true}) {
        CoRoutingStats stats;
        stats.reset(next);
        const uint64_t related[kBitmapWords] = {0x3FFULL, 1ULL << 36u, 0ULL, 1ULL << 8u, 0ULL, 0ULL};       // 0..9, 100, 200
        const uint64_t others[kBitmapWords]  = {0x3FFULL << 20u, 0ULL, 0ULL, 1ULL << 8u, 0ULL, 0ULL};       // 20..29, 200
        for (int t = 0; t < 2000; ++t) stats.record_step(t % 100 < 10 ? related : others);
        const uint64_t now_related[kBitmapWords] = {0x3FFULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        const uint64_t now_others[kBitmapWords]  = {0x3FFULL << 20u, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        std::array<int64_t, kNumExperts> keep{};
        stats.keep_scores(now_related, keep);
        CHECK(keep[100] > keep[200] && keep[200] > keep[300]);
        stats.keep_scores(now_others, keep);
        CHECK(keep[200] > keep[100]);
        CHECK(stats.verify_invariants());
    }
}

// Expert 100 was in every step of a long text. A new text uses expert 101 in one step of ten. After 1,000 steps of it
// the new expert counts for more, although it has 20 times fewer uses since boot.
void test_co_routed_forgets_the_last_text() {
    std::printf("[Test 7] CoRouted follows a new text...\n");
    CoRoutingStats stats;
    stats.reset();
    const uint64_t old_text[kBitmapWords] = {0ULL, 1ULL << 36u, 0ULL, 0ULL, 0ULL, 0ULL}; // 100
    const uint64_t new_text[kBitmapWords] = {0ULL, 1ULL << 37u, 0ULL, 0ULL, 0ULL, 0ULL}; // 101
    const uint64_t none[kBitmapWords]     = {};
    std::array<int64_t, kNumExperts> keep{};
    for (int t = 0; t < 2000; ++t) stats.record_step(old_text);
    stats.record_step(new_text);
    stats.keep_scores(none, keep);
    CHECK(keep[100] > keep[101]); // one use is not a new text
    for (int t = 0; t < 1000; ++t) stats.record_step(t % 10 == 0 ? new_text : none);
    stats.keep_scores(none, keep);
    CHECK(keep[101] > keep[100]);

    // Four uses just now count for more than eight uses 60 steps ago.
    stats.reset();
    for (int t = 0; t < 68; ++t) stats.record_step(t < 8 ? old_text : none);
    for (int t = 0; t < 4; ++t) stats.record_step(new_text);
    stats.keep_scores(none, keep);
    CHECK(keep[101] > keep[100]);
}

// Ten experts take turns in a fixed order. While one is active, CoRoutedNext keeps the one that comes next above the one
// that has just been, although that one was used more recently in the last cycle. CoRouted has it the other way around.
void test_co_routed_next_looks_forward() {
    std::printf("[Test 8] CoRoutedNext keeps the expert that comes next...\n");
    for (const bool next : {false, true}) {
        CoRoutingStats stats;
        stats.reset(next);
        const auto step = [](int t) {
            std::array<uint64_t, kBitmapWords> bm{};
            bm[1] = 1ULL << static_cast<uint32_t>(t % 10); // 64..73
            return bm;
        };
        for (int t = 0; t < 1000; ++t) stats.record_step(step(t).data());
        std::array<int64_t, kNumExperts> keep{};
        stats.keep_scores(step(1000).data(), keep); // 64 is active, 73 was before it, 65 comes next
        CHECK((keep[65] > keep[73]) == next);
        CHECK(keep[65] != keep[73]);
        for (int e = 66; e < 73; ++e) CHECK((next ? keep[65] : keep[73]) > keep[static_cast<size_t>(e)]);
        CHECK(stats.verify_invariants());
    }
}

void test_co_routed_lockstep_and_abort(EvictionPolicy policy) {
    std::printf("[Test 9] %s: two ranks, late counting, aborts, seeds, 20,000 steps...\n", eviction_policy_name(policy));
    Tp2ExpertCacheConfig cfg{};
    cfg.avg_cap         = 200u;
    cfg.nonuniform_caps = false;
    cfg.policy          = policy;
    auto r0 = std::make_unique<Tp2ExpertCacheDir>(), r1 = std::make_unique<Tp2ExpertCacheDir>();
    CHECK(r0->init(cfg) && r1->init(cfg));

    Tp2ExpertCacheConfig other_cfg = cfg;
    CHECK(r0->startup_digest_u64() == r1->startup_digest_u64());
    for (const EvictionPolicy peer : {EvictionPolicy::DecayingLfu, EvictionPolicy::CoRouted, EvictionPolicy::CoRoutedNext}) {
        other_cfg.policy = peer;
        auto other = std::make_unique<Tp2ExpertCacheDir>();
        CHECK(other->init(other_cfg));
        CHECK((r0->startup_digest_u64() == other->startup_digest_u64()) == (peer == policy));
    }

    constexpr uint32_t kLayer = 7u;
    TopicTraffic traffic(12u);
    auto hist = std::make_unique<PrefillRoutingHistogram>();
    LayerReservation a{}, b{};
    bool same = true, aborts_clean = true, counts_ok = true;
    uint32_t seeded = 0u;
    for (uint32_t t = 0u; t < 20000u; ++t) { // counts are halved after 8,192 steps
        const auto eids = traffic.next();
        if (t % 97u == 0u) { // rank 0 loses a read and repeats the step
            const uint64_t before = r0->state_digest_u64();
            same = same && r0->reserve_decode_batch(kLayer, eids.data(), eids.size(), a);
            r0->abort_reservation(a);
            aborts_clean = aborts_clean && r0->state_digest_u64() == before;
        }
        same = same && r0->reserve_decode_batch(kLayer, eids.data(), eids.size(), a) &&
               r1->reserve_decode_batch(kLayer, eids.data(), eids.size(), b);
        same = same && a.admissions.size() == b.admissions.size() && a.admissions.size() == a.cold_eids.size();
        for (size_t i = 0u; same && i < a.admissions.size(); ++i) {
            same = a.admissions[i].expert_id == b.admissions[i].expert_id &&
                   a.admissions[i].victim_eid == b.admissions[i].victim_eid &&
                   a.admissions[i].ram_slot == b.admissions[i].ram_slot && a.admissions[i].ram_slot >= 0;
        }
        same = same && r0->commit_reservation(a) && r1->commit_reservation(b);
        if (t % 3u != 0u) r0->settle_step(kLayer); // rank 1 counts only when the next step asks for it
        if (t % 1000u == 999u) {                    // a prompt: 32 seeds, planned by one settled and one unsettled rank
            hist->reset();
            for (int i = 0; i < 400; ++i) {
                for (const uint16_t e : traffic.next()) hist->record(kLayer, e);
            }
            std::vector<PrefillAdmitEntry> s0, s1;
            CHECK(r0->layer(kLayer).plan_post_prefill_admit(*hist, 32u, s0));
            CHECK(r1->layer(kLayer).plan_post_prefill_admit(*hist, 32u, s1));
            same = same && s0.size() == s1.size();
            for (size_t i = 0u; same && i < s0.size(); ++i) {
                same = s0[i].expert_id == s1[i].expert_id && s0[i].ram_slot == s1[i].ram_slot;
            }
            for (const auto& e : s0) same = same && r0->layer_mut(kLayer).apply_post_prefill_entry(e);
            for (const auto& e : s1) same = same && r1->layer_mut(kLayer).apply_post_prefill_entry(e);
            seeded += static_cast<uint32_t>(s0.size());
            for (const auto& e : s0) same = same && r0->is_expert_resident(kLayer, e.expert_id);
        }
        if (t % 251u == 0u) {
            same = same && r0->state_digest_u64() == r1->state_digest_u64();
            counts_ok = counts_ok && r0->layer(kLayer).verify_invariants() && r1->layer(kLayer).verify_invariants();
        }
    }
    CHECK(same);
    CHECK(aborts_clean);
    CHECK(counts_ok);
    CHECK(seeded > 0u);
    CHECK(r0->state_digest_u64() == r1->state_digest_u64());

    // One more step on each rank, with another missing expert that takes no slot. Only the counts differ then, and the
    // digest sees that before and after they are settled.
    std::vector<uint16_t> missing;
    for (uint16_t e = 0u; e < kNumExperts && missing.size() < 2u; ++e) {
        if (!r0->is_expert_resident(kLayer, e)) missing.push_back(e);
    }
    CHECK(missing.size() == 2u);
    CHECK(r0->reserve_decode_batch(kLayer, &missing[0], 1u, a, /*admit_cold=*/false) && r0->commit_reservation(a));
    CHECK(r1->reserve_decode_batch(kLayer, &missing[1], 1u, a, /*admit_cold=*/false) && r1->commit_reservation(a));
    CHECK(r0->state_digest_u64() != r1->state_digest_u64());
    r0->settle_step(kLayer);
    r1->settle_step(kLayer);
    CHECK(r0->state_digest_u64() != r1->state_digest_u64());
}

void test_eviction_switch() {
    std::printf("[Test 10] DS41_TP2_EVICTION names...\n");
    EvictionPolicy p = EvictionPolicy::Lru;
    for (const int world : {3, 4}) CHECK(parse_eviction_policy(nullptr, world, p) && p == EvictionPolicy::DecayingLfu);
    for (const int world : {1, 2}) {
        const EvictionPolicy unset = EvictionPolicy::CoRoutedNext;
        CHECK(parse_eviction_policy(nullptr, world, p) && p == unset);
        CHECK(parse_eviction_policy("", world, p) && p == unset);
        CHECK(parse_eviction_policy("corouted", world, p) && p == EvictionPolicy::CoRouted);
        CHECK(parse_eviction_policy("corouted-next", world, p) && p == EvictionPolicy::CoRoutedNext);
        CHECK(std::string(eviction_policy_name(p)) == "corouted-next");
        CHECK(parse_eviction_policy("lfu", world, p) && p == EvictionPolicy::DecayingLfu);
        CHECK(!parse_eviction_policy("corouted-nex", world, p));
        CHECK(!parse_eviction_policy("lru", world, p));
        CHECK(!parse_eviction_policy("Corouted", world, p));
    }
}

} // namespace

int main() {
    test_boot_seeded_cold_admission_not_instantly_evicted();
    test_mru_probation_window_and_fallback();
    test_global_slot_pool_cold_admission_survives();
    test_co_routed_log2_is_integer_exact();
    test_co_routed_keeps_the_experts_of_the_topic();
    test_co_routed_prefers_related_over_popular();
    test_co_routed_forgets_the_last_text();
    test_co_routed_next_looks_forward();
    for (const auto policy : {EvictionPolicy::CoRouted, EvictionPolicy::CoRoutedNext}) test_co_routed_lockstep_and_abort(policy);
    test_eviction_switch();

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] test_tp2_expert_cache_host: %d failures out of %d checks\n",
                     g_failures, g_checks);
        return 1;
    }
    std::printf("[ALL PASS] test_tp2_expert_cache_host (%d checks passed!)\n", g_checks);
    return 0;
}
