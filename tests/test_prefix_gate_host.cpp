// tests/test_prefix_gate_host.cpp — checkpoint exactness gate (ds41::prefix_resume::checkpoint_gate)
// and the gated checkpoint search (ParkedSlotPrefixManager::find_longest_match_if).
//
// On four nodes, a checkpoint continuation of 42-48 rows diverged from DS41_PREFIX_PARK=0 in
// 20/24 cases (BINV small-M kernels vs the cold run's larger chunk); every continuation > 1,024
// rows matched. A 4,077-row continuation diverged too (cause: the Engram
// dedup bug, test_engram_sp_dedup_host). The gate admits a checkpoint only where the level-2 resume rule
// holds; the cases below are the shapes of those runs plus the class boundaries and a fuzz against
// a row-level chunk-class model.
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace ds41;
namespace pr = ds41::prefix_resume;
using G = pr::CkptGate;

static constexpr int32_t C = 16384;
static constexpr int32_t K = pr::kKernelClassMinRows;

static pr::Provenance cold_prov(int32_t P) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) pv.observe_prefill_chunk(pos, std::min(C, P - pos), P, C);
    return pv;
}

static void test_short_continuation_shapes() {
    // side_request/side: cold-parked main_turn1 (80193 = 4C + 14657), side request +48 rows.
    REQUIRE(cold_prov(80193).relaxed_end == 80193);
    REQUIRE(pr::checkpoint_gate(0, 80193, 80241, C, cold_prov(80193)).verdict == G::kContinuationClass);
    // cow/donor_ckpt_hit: 40074 = 2C + 7306, +47 rows.
    REQUIRE(pr::checkpoint_gate(0, 40074, 40121, C, cold_prov(40074)).verdict == G::kContinuationClass);
    // cancel_mid_prefill/turn2: +45 rows on 100260; cold final chunk 2001 rows (other class) too.
    REQUIRE(pr::checkpoint_gate(0, 100260, 100305, C, cold_prov(100260)).verdict == G::kColdFinalClass);
    // concurrent/diff_b: parked 852-row final chunk + 46 rows vs a cold 898-row final chunk.
    REQUIRE(cold_prov(50004).relaxed_end == 3 * C);       // the 852-row final chunk is small-M
    REQUIRE(pr::checkpoint_gate(0, 50004, 50050, C, cold_prov(50004)).verdict == G::kColdFinalClass);
    // cow/edit_next_turn: cold final chunk 1260 rows (prefill regime but not the full class).
    REQUIRE(pr::checkpoint_gate(0, 50370, 50412, C, cold_prov(50370)).verdict == G::kColdFinalClass);
    // growth_edit turns (+2022 rows): matched on TP4, but below the full class -> resume/cold.
    REQUIRE(pr::checkpoint_gate(0, 24078, 26100, C, cold_prov(24078)).verdict == G::kContinuationClass);
    // Every 42..48-row continuation is refused whatever the context.
    for (int32_t d = 42; d <= 48; ++d) {
        for (int32_t h : {24078, 40074, 60015, 80193, 100260}) {
            REQUIRE(!pr::checkpoint_gate(0, h, h + d, C, cold_prov(h)).allowed());
        }
    }
    // Exact hits: prompt-end ckpt 0 yes, finish-end ckpt 1 no.
    REQUIRE(pr::checkpoint_gate(0, 40061, 40061, C, cold_prov(40061)).allowed());
    REQUIRE(pr::checkpoint_gate(0, 50004, 50004, C, cold_prov(50004)).allowed()); // same cold schedule
    REQUIRE(pr::checkpoint_gate(1, 40061, 40061, C, cold_prov(30000)).verdict == G::kNotPromptEnd);
}

// Growing conversation, four-node shape: cold-parked 22,058 rows, turn 3 +4,108 rows (matched), turn 4 +4,077
// rows on the checkpoint of that resumed slot (diverged at T=0 in both arms).
static void test_growing_conversation_shapes() {
    pr::Provenance pv = cold_prov(22058);
    const auto t3 = pr::checkpoint_gate(0, 22058, 26166, C, pv);
    REQUIRE(t3.allowed() && t3.first_chunk == 4108);
    pv.adopt_checkpoint(22058);
    pv.observe_prefill_chunk(22058, 4108, 26166, C);
    REQUIRE(pv.relaxed_end == 26166); // a resumed donor keeps its provenance
    REQUIRE(pr::checkpoint_gate(0, 26166, 30243, C, pv).verdict == G::kContinuationClass);
    // The boundary does not depend on whether the donor was cold or resumed.
    for (const pr::Provenance& d : {pv, cold_prov(26166)}) {
        for (int32_t r : {3584, 3600, 4077, K - 1}) REQUIRE(!pr::checkpoint_gate(0, 26166, 26166 + r, C, d).allowed());
        for (int32_t r : {K, 4200, 5000, 6146}) REQUIRE(pr::checkpoint_gate(0, 26166, 26166 + r, C, d).allowed());
    }
}

static void test_class_boundaries() {
    // Parked prompt 3C (all full chunks), continuation of d rows: cold final chunk = d.
    const pr::Provenance pv = cold_prov(3 * C);
    REQUIRE(pr::checkpoint_gate(0, 3 * C, 3 * C + 1024, C, pv).verdict == G::kColdFinalClass); // small-M
    REQUIRE(pr::checkpoint_gate(0, 3 * C, 3 * C + 1025, C, pv).verdict == G::kColdFinalClass); // SP, no ping-pong
    REQUIRE(pr::checkpoint_gate(0, 3 * C, 3 * C + K - 1, C, pv).verdict == G::kColdFinalClass);
    const auto ok = pr::checkpoint_gate(0, 3 * C, 3 * C + K, C, pv);
    REQUIRE(ok.allowed() && ok.first_chunk == K);
    // Cold final chunk in class but the continuation itself small: parked 3C + 8000, +1024 / +K.
    const pr::Provenance pv2 = cold_prov(3 * C + 8000);
    REQUIRE(pr::checkpoint_gate(0, 3 * C + 8000, 3 * C + 9024, C, pv2).verdict == G::kContinuationClass);
    REQUIRE(pr::checkpoint_gate(0, 3 * C + 8000, 3 * C + 9025, C, pv2).verdict == G::kContinuationClass);
    REQUIRE(pr::checkpoint_gate(0, 3 * C + 8000, 3 * C + 8000 + K - 1, C, pv2).verdict == G::kContinuationClass);
    REQUIRE(pr::checkpoint_gate(0, 3 * C + 8000, 3 * C + 8000 + K, C, pv2).allowed());
    // Continuation of C + 500 rows: the natural 500-row remainder first would be small; the gate
    // balances the first chunk instead (8442 + 8442).
    const pr::Provenance pv3 = cold_prov(2 * C + 4500);
    const auto bal = pr::checkpoint_gate(0, 2 * C + 4500, 3 * C + 5000, C, pv3);
    REQUIRE(bal.allowed() && bal.first_chunk == 8442);
    REQUIRE(pr::continuation_chunks_in_class(C + 500, 8442, C, pr::dispatch_class(C, {}), {}));
    REQUIRE(!pr::continuation_chunks_in_class(C + 500, 500, C, pr::dispatch_class(C, {}), {}));
    // Provenance below the hit (frozen lineage): refused.
    pr::Provenance frozen = cold_prov(3 * C + 8000);
    frozen.adopt_checkpoint(2 * C);
    REQUIRE(pr::checkpoint_gate(0, 3 * C + 8000, 4 * C + 8000, C, frozen).verdict == G::kProvenance);
    // Bad inputs never allow.
    REQUIRE(!pr::checkpoint_gate(0, 0, 100, C, pv).allowed());
    REQUIRE(!pr::checkpoint_gate(0, 200, 100, C, pv).allowed());
    REQUIRE(!pr::checkpoint_gate(0, 100, 200, 1024, pv).allowed());
    REQUIRE(std::string(pr::ckpt_gate_reason(G::kContinuationClass)) == "small_continuation");
}

// Row model: for an allowed continuation, every recomputed row and every parked row of the cold
// chunks the continuation touches must come from a chunk in the full-chunk class, as must the
// cold chunks themselves (level-2 class equivalence; small-M or other classes never mix).
static bool rows_class_consistent(int32_t hit, int32_t P, int32_t first, const pr::Provenance& pv) {
    const uint32_t cls = pr::dispatch_class(C, {});
    if (pv.relaxed_end < hit) return false;
    // Continuation chunks.
    int32_t pos = hit, m = first;
    while (pos < P) {
        if (pr::dispatch_class(m, {}) != cls) return false;
        pos += m;
        m = std::min(C, P - pos);
    }
    // Cold chunks covering [floor(hit/C)*C, P).
    for (int32_t cs = (hit / C) * C; cs < P; cs += C) {
        if (pr::dispatch_class(std::min(C, P - cs), {}) != cls) return false;
    }
    return true;
}

static void test_gate_fuzz() {
    std::mt19937 rng(42424u);
    int allowed = 0, refused = 0;
    for (int it = 0; it < 20000; ++it) {
        const int32_t P0 = 2000 + static_cast<int32_t>(rng() % 300000);
        pr::Provenance pv = cold_prov(P0);
        int32_t hit = P0;
        // Random history: 0..4 continuation turns, some gated-in (>= K), some small.
        const int turns = static_cast<int>(rng() % 5);
        for (int t = 0; t < turns; ++t) {
            const int32_t d = (rng() % 2) ? 50 + static_cast<int32_t>(rng() % 3000)
                                          : K + static_cast<int32_t>(rng() % 40000);
            pv.adopt_checkpoint(hit);
            for (int32_t pos = hit; pos < hit + d; pos += C) pv.observe_prefill_chunk(pos, std::min(C, hit + d - pos), hit + d, C);
            hit += d;
        }
        const int32_t P = hit + static_cast<int32_t>(rng() % 60000);
        pr::Provenance pv_at = pv;
        pv_at.adopt_checkpoint(hit);
        const auto g = pr::checkpoint_gate(0, hit, P, C, pv_at);
        if (g.allowed()) {
            ++allowed;
            if (P > hit) REQUIRE(rows_class_consistent(hit, P, g.first_chunk, pv_at));
        } else {
            ++refused;
        }
    }
    REQUIRE(allowed > 1000 && refused > 1000);
    std::printf("  gate fuzz: %d allowed (all class-consistent), %d redirected\n", allowed, refused);
}

// The gated search falls back to a shorter checkpoint that passes, and reports the rejected one.
static void test_gated_search() {
    ParkedSlotPrefixManager m;
    std::vector<int32_t> conv(200000);
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = static_cast<int32_t>(i % 9973);
    // Slot 1: prompt end 60000, finish end 60300. Slot 2: prompt end 30000.
    REQUIRE(m.park_slot(1, std::vector<int32_t>(conv.begin(), conv.begin() + 60300), {{0, 60000}, {1, 60300}}));
    REQUIRE(m.park_slot(2, std::vector<int32_t>(conv.begin(), conv.begin() + 30000), {{0, 30000}}));
    const std::vector<int32_t> prompt(conv.begin(), conv.begin() + 60340);
    std::vector<pr::Provenance> prov(4);
    prov[1] = cold_prov(60000);
    prov[2] = cold_prov(30000);
    ParkedSlotPrefixManager::MatchResult rejected;
    auto gate = [&](const ParkedSlotPrefixManager::MatchResult& c) {
        pr::Provenance p = prov[static_cast<size_t>(c.slot_id)];
        return pr::checkpoint_gate(c.ckpt_id, c.hit_len, static_cast<int32_t>(prompt.size()), C, p).allowed();
    };
    const auto ungated = m.find_longest_match(prompt.data(), prompt.size());
    REQUIRE(ungated.found && ungated.slot_id == 1 && ungated.ckpt_id == 1 && ungated.hit_len == 60300);
    // ckpt 1 (+40, decode rows) and ckpt 0 (+340) fail; slot 2's 30000 (+30340) passes.
    const auto g = m.find_longest_match_if(prompt.data(), prompt.size(), gate, &rejected);
    REQUIRE(g.found && g.slot_id == 2 && g.hit_len == 30000);
    REQUIRE(rejected.found && rejected.slot_id == 1 && rejected.hit_len == 60300);
    // Nothing passes: no match, rejected = the longest.
    const auto none = m.find_longest_match_if(prompt.data(), prompt.size(),
        [](const ParkedSlotPrefixManager::MatchResult&) { return false; }, &rejected);
    REQUIRE(!none.found && rejected.hit_len == 60300);
}

// What the redirected short continuations do instead: a level-2 resume from the same parked slot (lcp at
// the old prompt end), or a cold prefill when no plan exists.
static void test_short_continuation_redirects() {
    struct Case { const char* name; int32_t hit; int32_t P; bool expect_resume; };
    const Case cases[] = {
        {"side_request/side", 80193, 80241, true},
        {"cow/donor_ckpt_hit", 40074, 40121, true},
        {"cancel_mid_prefill/turn2", 100260, 100305, true},
        {"concurrent/diff_b", 50004, 50050, true},
        {"cow/edit_next_turn", 50370, 50412, true},
        {"growth_edit/turn2", 24078, 26100, true},
        {"small doc +40", 3000, 3040, false},  // P < 5,100 rows: no plan -> cold
    };
    for (const auto& c : cases) {
        REQUIRE(!pr::checkpoint_gate(0, c.hit, c.P, C, cold_prov(c.hit)).allowed());
        pr::Inputs in{};
        in.lcp = c.hit;
        in.prompt_len = c.P;
        in.donor_len = c.hit + 160;
        in.chunk = C;
        in.prov = cold_prov(c.hit);
        const pr::Plan p = pr::plan_best(pr::kLevelCone, in);
        REQUIRE(p.found == c.expect_resume);
        if (p.found) {
            REQUIRE(pr::plan_invariants_hold(p, in));
            std::printf("  %-26s -> RESUME replay %5d rows (first chunk %d)\n", c.name, p.replay_rows(), p.first_chunk);
        } else {
            std::printf("  %-26s -> COLD\n", c.name);
        }
    }
}

static void test_prefill_tail_balance() {
    // Env parser defaults OFF (opt-in until TP4 qualification).
    REQUIRE(!ds41::parse_prefill_tail_balance_env(nullptr));
    REQUIRE(!ds41::parse_prefill_tail_balance_env(""));
    REQUIRE(!ds41::parse_prefill_tail_balance_env("0"));
    REQUIRE(ds41::parse_prefill_tail_balance_env("1"));

    // Real-prompt cliff cases at C = 16384:
    //   17671 -> [8832, 8839] (both >= 8193 Mode 4, boundary 128-aligned)
    //   18085 -> [8960, 9125] (both >= 8193 Mode 4, boundary 128-aligned)
    //   16385 -> [8192, 8193] (both >= 8192 >= 4096)
    //   20479 -> [10240, 10239] (both >= 10239 >= 8193)
    //   20480 -> [16384, 4096] (untouched: natural tail already >= 4096)
    REQUIRE(ds41::balanced_long_prefill_chunk(17671, 16384, false) == 16384);
    REQUIRE(ds41::balanced_long_prefill_chunk(17671, 16384, true)  == 8832);
    REQUIRE(ds41::balanced_long_prefill_chunk(18085, 16384, true)  == 8960);
    REQUIRE(ds41::balanced_long_prefill_chunk(16385, 16384, true)  == 8192);
    REQUIRE(ds41::balanced_long_prefill_chunk(20479, 16384, true)  == 10240);
    REQUIRE(ds41::balanced_long_prefill_chunk(20480, 16384, true)  == 16384);
    REQUIRE(ds41::balanced_long_prefill_chunk(34000, 16384, true)  == 16384);
    REQUIRE(ds41::balanced_long_prefill_chunk(34000 - 16384, 16384, true) == 8704);

    // Exhaustive sweep across P = 1..65536 for C in {2048, 4096, 8192, 16384}:
    for (int32_t max_c : {2048, 4096, 8192, 16384}) {
        for (int32_t P = 1; P <= 65536; P += (P < 24576 ? 1 : 97)) {
            int32_t rem = P;
            int32_t pos = 0;
            int32_t last_m = 0;
            while (rem > 0) {
                const auto pl = ds41::plan_interleaved_prefill({{1u, rem, P, 0u}}, max_c, 0, 0, nullptr, true);
                REQUIRE(pl.size() == 1u);
                const int32_t m = pl[0].chunk_tokens;
                REQUIRE(m > 0 && m <= max_c && m <= rem);
                REQUIRE(m == pr::cold_chunk_take(rem, max_c, true, pr::kKernelClassMinRows));
                if (rem > m) {
                    // Every non-final chunk boundary stays even and 128-aligned when balanced.
                    REQUIRE((m % 2) == 0);
                    if (max_c >= 2 * pr::kKernelClassMinRows) {
                        REQUIRE(((pos + m) % pr::kGranule) == 0);
                    }
                }
                if (P >= pr::kKernelClassMinRows && max_c >= 2 * pr::kKernelClassMinRows) {
                    REQUIRE(m >= pr::kKernelClassMinRows);
                }
                int32_t cs = 0, ce = 0;
                pr::cold_chunk_covering(pos, P, max_c, true, pr::kKernelClassMinRows, cs, ce);
                REQUIRE(cs == pos && ce == pos + m);
                pos += m;
                rem -= m;
                last_m = m;
            }
            REQUIRE(pos == P);
            REQUIRE(last_m == pr::cold_final_chunk_rows(P, max_c, true, pr::kKernelClassMinRows));
        }
    }

    // Prefix checkpoint gate + cone resume synergy on cliff prompt P = 17671:
    //   Stock (tail_balance=false): cold final is 1287 < 4096 -> rejected with kColdFinalClass.
    //   Balanced (tail_balance=true): cold final is 8839 >= 4096 -> allowed for hit=8192 (+9479 >= 4096)!
    {
        const int32_t hit = 8192;
        const int32_t P   = 17671;
        pr::Provenance pv{};
        pv.observe_prefill_chunk(0, hit, hit, C);
        const auto g_off = pr::checkpoint_gate(0, hit, P, C, pv, {}, false);
        REQUIRE(!g_off.allowed() && g_off.verdict == pr::CkptGate::kColdFinalClass);
        const auto g_on = pr::checkpoint_gate(0, hit, P, C, pv, {}, true);
        REQUIRE(g_on.allowed() && g_on.first_chunk == P - hit);

        // Cone resume on P = 17671 with balanced donor [8832, 8839]:
        pr::Provenance pv_bal{};
        pv_bal.observe_prefill_chunk(0, 8832, P, C);
        pv_bal.observe_prefill_chunk(8832, 8839, P, C);
        REQUIRE(pv_bal.relaxed_end == P);
        pr::Inputs in{};
        in.lcp = 14000;
        in.prompt_len = P;
        in.donor_len = P;
        in.chunk = C;
        in.prov = pv_bal;
        in.tail_balance = true;
        const pr::Plan rp = pr::plan_best(pr::kLevelCone, in);
        REQUIRE(rp.found && pr::plan_invariants_hold(rp, in));
        REQUIRE(rp.replay_start + rp.first_chunk == P);
        REQUIRE(rp.first_chunk >= pr::kKernelClassMinRows);

        // Regression: DS41_PREFIX_CLASS_MIN_M override must NOT alter the modeled
        // cold chunk schedule (scheduler always balances at kPrefillTailBalanceMinRows = 4096).
        // At C=16384, P=21000, th.kernel_min_m=5000: actual cold chunks are [16384, 4616]
        // (4616 >= 4096 so scheduler does NOT split), and 4616 < 5000 MUST fail kColdFinalClass!
        static_assert(ds41::kPrefillTailBalanceMinRows == pr::kKernelClassMinRows,
                      "scheduler and prefix planner must share exact balance threshold");
        pr::DispatchThresholds th5k{};
        th5k.kernel_min_m = 5000;
        const auto g_5k = pr::checkpoint_gate(0, hit, 21000, C, pv, th5k, true);
        REQUIRE(!g_5k.allowed() && g_5k.verdict == pr::CkptGate::kColdFinalClass);

        // Regression: per-request persistent vision flag isolates vision prompts
        // without perturbing concurrent text requests in the same prefill queue.
        const std::vector<ds41::PrefillQueueItem> mixed_q = {
            {10u, 17671, 17671, 2u, true},   // text request (selected by wait_turns)
            {20u, 17671, 17671, 0u, false},  // unrelated queued vision request
        };
        const auto pl_txt = ds41::plan_interleaved_prefill(mixed_q, C, 512, 16, nullptr, true);
        REQUIRE(pl_txt.size() == 1u && pl_txt[0].request_id == 10u && pl_txt[0].chunk_tokens == 8832);
        const std::vector<ds41::PrefillQueueItem> vis_q = {
            {20u, 17671, 17671, 1u, false},  // vision request stays fixed-C even after image rows pass
        };
        const auto pl_vis = ds41::plan_interleaved_prefill(vis_q, C, 512, 16, nullptr, true);
        REQUIRE(pl_vis.size() == 1u && pl_vis[0].request_id == 20u && pl_vis[0].chunk_tokens == 16384);
    }
    std::printf("  prefill tail balance: OK (16385..20479 balanced >= 4096, 128-aligned, gate/resume exact)\n");
}

int main() {
    test_short_continuation_shapes();
    test_growing_conversation_shapes();
    test_class_boundaries();
    test_gate_fuzz();
    test_gated_search();
    test_short_continuation_redirects();
    test_prefill_tail_balance();
    std::printf("test_prefix_gate_host: OK\n");
    return 0;
}
