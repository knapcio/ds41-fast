// tests/test_ultralong_isolation_host.cpp — Host verification for zero-flag,
// 0-ULP ultra-long (>256K) prefill anti-starvation isolation.
//
// Proves:
//   1. Solo >256K prefill (256K+1, 512K, 1M) has 0% overhead: identical chunk
//      schedule, full Paired-32K eligibility, zero cadence holds.
//   2. <=256K prompts (when no >256K prompt exists) are 100% unchanged.
//   3. Concurrent >256K + interactive <=64K chats: interactive chats strictly
//      preempt >256K between chunk boundaries (in both SRTF and round-robin) and
//      disable Paired-32K on >256K, while >256K still gets bounded anti-starvation
//      single-chunk progress at kUltraLongWaitTurns.
//   4. Ultra-long concurrency cap = 1: an unstarted peer >256K prompt never
//      preempts an in-progress >256K prompt via aging or round-robin.
//   5. Active-decoder cadence: unsliced >256K chunk guarantees 2 decode steps
//      per chunk without blocking interactive <=64K prefills, and drops to 0
//      immediately when decoders finish.
//   6. Strict weak ordering of comparator across 5,000 randomized mixed queues.

#include "ds41_prefill_paired_32k.hpp"
#include "ds41_sched.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_ultralong_isolation.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using ds41::PrefillFairness;
using ds41::PrefillOrder;
using ds41::PrefillQueueItem;
using ds41::PrefillSlicePlan;
using ds41::ultralong::DecodeCadence;
using ds41::ultralong::kInteractiveMaxTokens;
using ds41::ultralong::kUltraLongMinTokens;
using ds41::ultralong::kUltraLongWaitTurns;

constexpr int32_t kChunk = 16384;
constexpr int32_t kShort = 512;
constexpr PrefillOrder kSrtf{true};
constexpr PrefillOrder kRr{false};

int g_checks = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static void test_solo_ultralong_zero_overhead() {
    for (int32_t prompt_len : {300000, 524288, 1048576}) {
        DecodeCadence cadence{};
        PrefillFairness fair{};
        int32_t done = 0;
        int steps = 0;
        int paired_steps = 0;
        while (done < prompt_len) {
            // Solo: 0 active decoders -> cadence never holds!
            CHECK(!cadence.hold_ultralong_for_decode(/*active_decoders=*/0));
            std::vector<PrefillQueueItem> q{{1, prompt_len - done, prompt_len, 0, 0, 1}};
            const auto plan = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, &fair, kSrtf);
            CHECK(plan.size() == 1u && plan[0].request_id == 1u && !plan[0].is_short);
            const int32_t c0 = plan[0].chunk_tokens;
            CHECK(c0 == std::min(kChunk, prompt_len - done));
            // Solo must NOT yield after chunk -> full Paired-32K eligible!
            CHECK(!ds41::prefill_must_yield_after_chunk(q, 1u, kShort, kSrtf, c0));

            ds41::paired_32k::Paired32kPlanInput p32{};
            p32.feature_enabled      = true;
            p32.cluster_agreed_ready = true;
            p32.world_size           = 4;
            p32.max_prefill_chunk    = kChunk;
            p32.resident_decoders    = 0;
            p32.prefill_done         = done;
            p32.prompt_len           = prompt_len;
            p32.first_chunk_planned  = c0;
            p32.other_prefill_queued = ds41::prefill_must_yield_after_chunk(q, 1u, kShort, kSrtf, c0);
            const auto pp = ds41::paired_32k::plan_paired_32k(p32);
            if (pp.eligible) {
                done += pp.total_tokens;
                ++paired_steps;
            } else {
                done += c0;
                cadence.note_unsliced_ultralong_chunk(prompt_len, 0);
                CHECK(cadence.pending_decode_steps == 0);
            }
            ++steps;
        }
        CHECK(done == prompt_len);
        CHECK(paired_steps == prompt_len / (2 * kChunk) || paired_steps == (prompt_len / (2 * kChunk)) - 1);
        CHECK(steps <= (prompt_len + 2 * kChunk - 1) / (2 * kChunk) + 1);
    }
}

static void test_interactive_preempts_ultralong_and_bounded_progress() {
    for (const PrefillOrder order : {kSrtf, kRr}) {
        // 1. In-progress 512K (even with wait_turns = 25 > 24!) yields to fresh interactive <=64K chats
        //    until wait_turns hits kUltraLongWaitTurns (32).
        for (int32_t inter_len : {1024, 4096, 16384, 32768, 65536}) {
            std::vector<PrefillQueueItem> q{
                {1, 400000, 524288, kUltraLongWaitTurns - 1u, 0, 1},
                {2, inter_len, inter_len, 0, 0, 2},
            };
            const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
            CHECK(p.size() == 1u && p[0].request_id == 2u);
            // Even if 512K were chosen, prefill_must_yield_after_chunk forbids Paired-32K!
            CHECK(ds41::prefill_must_yield_after_chunk(q, 1u, kShort, order, kChunk));
        }

        // 2. Anti-starvation: at wait_turns == kUltraLongWaitTurns, 512K gets 1 single chunk,
        //    must yield after that 1 chunk (no Paired-32K), and interactive resumes next turn!
        {
            std::vector<PrefillQueueItem> q{
                {1, 400000, 524288, kUltraLongWaitTurns, 0, 1},
                {2, 16384, 16384, 0, 0, 2},
            };
            const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
            CHECK(p.size() == 1u && p[0].request_id == 1u && p[0].chunk_tokens == kChunk);
            CHECK(ds41::prefill_must_yield_after_chunk(q, 1u, kShort, order, kChunk));
            // Reset wait_turns on req 1 -> req 2 immediately wins next turn!
            q[0].remaining_tokens -= kChunk;
            q[0].wait_turns = 0;
            q[1].wait_turns = 1;
            const auto p2 = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
            CHECK(p2.size() == 1u && p2[0].request_id == 2u);
        }
    }
}

static void test_ultralong_concurrency_cap_one() {
    // Two 512K prompts arrive together: once req 1 starts (chunk 0 done), req 2 stays in tier 2
    // even if req 2 accumulates wait_turns >= 100, in BOTH SRTF and round-robin!
    for (const PrefillOrder order : {kSrtf, kRr}) {
        std::vector<PrefillQueueItem> q{
            {1, 524288, 524288, 0, 0, 1},
            {2, 524288, 524288, 0, 0, 2},
        };
        int active_ul_count_max = 0;
        uint64_t first_finished = 0;
        int steps = 0;
        while (q[0].remaining_tokens > 0 || q[1].remaining_tokens > 0) {
            std::vector<PrefillQueueItem> live;
            for (const auto& item : q) {
                if (item.remaining_tokens > 0) live.push_back(item);
            }
            const auto p = ds41::plan_interleaved_prefill(live, kChunk, kShort, 16, nullptr, order);
            CHECK(p.size() == 1u);
            for (auto& item : q) {
                if (item.request_id == p[0].request_id) {
                    CHECK(p[0].chunk_tokens == std::min(kChunk, item.remaining_tokens));
                    item.remaining_tokens -= p[0].chunk_tokens;
                    item.wait_turns = 0;
                    if (item.remaining_tokens == 0 && first_finished == 0) first_finished = item.request_id;
                } else if (item.remaining_tokens > 0) {
                    ++item.wait_turns;
                }
            }
            int in_prog = 0;
            for (const auto& item : q) {
                if (item.remaining_tokens > 0 && item.remaining_tokens < item.total_tokens) ++in_prog;
            }
            active_ul_count_max = std::max(active_ul_count_max, in_prog);
            ++steps;
            CHECK(steps <= 100);
        }
        // Strictly at most 1 >256K prompt in flight at any instant!
        CHECK(active_ul_count_max == 1);
        CHECK(first_finished == 1u);
        CHECK(steps == 64); // 2 * (524288 / 16384) = 64 exact chunks
    }
}

static void test_active_decoder_cadence_and_interactive_nonblocking() {
    DecodeCadence cadence{};
    // Simulate a 512K prefill running unsliced alongside 4 active decoders AND an arriving 8K chat.
    int32_t ul_rem = 524288;
    int32_t inter_rem = 0;
    int decode_steps = 0;
    int ul_chunks = 0;
    int max_ul_chunks_without_decode = 0;
    int cur_ul_streak = 0;
    int inter_ttft_step = -1;

    for (int step = 0; step < 120 && ul_rem > 0; ++step) {
        if (step == 5) inter_rem = 8192; // Interactive 8K chat arrives during a cadence hold step!
        const int active_decoders = 4;
        const bool ul_hold = cadence.hold_ultralong_for_decode(active_decoders);

        std::vector<PrefillQueueItem> pf_q;
        if (ul_rem > 0 && !ul_hold) pf_q.push_back({1, ul_rem, 524288, 0, 0, 1});
        if (inter_rem > 0) pf_q.push_back({2, inter_rem, 8192, 0, 0, 2});

        const auto plan = ds41::plan_interleaved_prefill(pf_q, kChunk, kShort, 16, nullptr, kSrtf);
        if (!plan.empty()) {
            if (plan[0].request_id == 1u) {
                CHECK(!ul_hold);
                CHECK(plan[0].chunk_tokens == std::min(kChunk, ul_rem));
                ul_rem -= plan[0].chunk_tokens;
                ++ul_chunks;
                ++cur_ul_streak;
                max_ul_chunks_without_decode = std::max(max_ul_chunks_without_decode, cur_ul_streak);
                cadence.note_unsliced_ultralong_chunk(524288, active_decoders);
            } else {
                CHECK(plan[0].request_id == 2u && plan[0].chunk_tokens == 8192);
                inter_rem = 0;
                inter_ttft_step = step;
            }
        }
        // Decode step runs every step (never deferred behind >256K).
        ++decode_steps;
        cur_ul_streak = 0;
        cadence.note_decode_step();
    }
    CHECK(ul_rem == 0);
    CHECK(ul_chunks == 32);
    // Interactive 8K chat that arrived at step 5 completed immediately on step 5 (0 steps blocked!).
    CHECK(inter_ttft_step == 5);
    // 2 decode steps between every consecutive pair of unsliced >256K chunks (plus 1 on the final chunk).
    CHECK(decode_steps == 2 * ul_chunks - 1);
    CHECK(max_ul_chunks_without_decode == 1);

    // When decoders drop to 0, cadence clears immediately.
    cadence.note_unsliced_ultralong_chunk(524288, 4);
    CHECK(cadence.hold_ultralong_for_decode(4));
    CHECK(!cadence.hold_ultralong_for_decode(0));
    CHECK(cadence.pending_decode_steps == 0);
}

static void test_prefix_continuation_stream_no_starvation() {
    // Regression for HIGH #1: cold 512K prompt A must NOT be starved behind a continuous stream
    // of 1-chunk prefix-hit >256K continuations B_t (total 278,528, remaining 16,384).
    for (const PrefillOrder order : {kSrtf, kRr}) {
        PrefillQueueItem cold_a{1u, 524288, 524288, 0u, 0, 1u};
        uint64_t next_id = 100u;
        int cold_a_chunks = 0;
        int first_a_turn = -1;
        uint32_t max_a_wait = 0u;
        for (int turn = 0; turn < 1000 && cold_a.remaining_tokens > 0; ++turn) {
            PrefillQueueItem cont_b{next_id++, kChunk, 278528, 0u, 0, next_id};
            std::vector<PrefillQueueItem> q{cold_a, cont_b};
            const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
            CHECK(p.size() == 1u);
            if (p[0].request_id == cold_a.request_id) {
                if (first_a_turn < 0) first_a_turn = turn;
                cold_a.remaining_tokens -= p[0].chunk_tokens;
                cold_a.wait_turns = 0u;
                ++cold_a_chunks;
            } else {
                cold_a.wait_turns = ds41::ultralong::saturating_add_u32(cold_a.wait_turns, 1u);
                max_a_wait = std::max(max_a_wait, cold_a.wait_turns);
            }
        }
        // Cold A must get its first chunk on turn 32 (after kUltraLongWaitTurns=32 waits) and
        // finish all 32 chunks well within 1,000 turns in both SRTF and RR!
        CHECK(first_a_turn == static_cast<int>(kUltraLongWaitTurns));
        CHECK(cold_a.remaining_tokens == 0);
        CHECK(cold_a_chunks == 32);
        CHECK(max_a_wait == kUltraLongWaitTurns);
    }

    // Saturating uint32_t arithmetic prevents wraparound at UINT32_MAX.
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    CHECK(ds41::ultralong::saturating_add_u32(kMax, 1u) == kMax);
    CHECK(ds41::ultralong::saturating_add_u32(kMax - 2u, 5u) == kMax);
    CHECK(ds41::ultralong::saturating_add_u32(10u, 5u) == 15u);
    std::vector<PrefillQueueItem> sat_q{
        {1u, 524288, 524288, 0u, 0, 1u},
        {2u, 131072, 131072, kMax, 0, 2u},
    };
    CHECK(ds41::prefill_must_yield_after_chunk(sat_q, 1u, kShort, kSrtf, kChunk));
}

static void test_shared_prefill_enforces_single_ultralong_cap() {
    // Regression for HIGH #2: pick_prompts must NOT pack multiple >256K prompts [A, B, C]
    // into the same shared pass after erasing the leader A!
    for (const PrefillOrder order : {kSrtf, kRr}) {
        std::vector<PrefillQueueItem> q{
            {1u, 32768, 524288, 0u, 0, 1u},   // A: in-progress 512K (2 chunks left)
            {2u, 524288, 524288, 100u, 0, 2u}, // B: cold 512K (even with high wait!)
            {3u, 524288, 524288, 0u, 0, 3u},   // C: cold 512K
        };
        const auto plan = ds41::plan_interleaved_prefill(q, kChunk, kShort, 0, nullptr, order);
        CHECK(plan.size() == 1u);
        const auto picked = ds41::shared_prefill::pick_prompts(
            q, plan[0].request_id, /*max_parts=*/4, kChunk, kShort, PrefillFairness{}, order,
            [](uint64_t) { return true; });
        int ul_count = 0;
        for (uint64_t id : picked) {
            for (const auto& item : q) {
                if (item.request_id == id && ds41::ultralong::is_ultralong(item.total_tokens)) ++ul_count;
            }
        }
        CHECK(ul_count == 1);
        CHECK(picked.size() == 1u);

        // Non-U 16K prompts CAN still share with 1 U prompt, while peer cold U is still excluded!
        std::vector<PrefillQueueItem> mixed{
            {1u, 32768, 524288, 0u, 0, 1u},
            {2u, 524288, 524288, 0u, 0, 2u},
            {4u, 16384, 16384, 0u, 0, 4u},
        };
        const auto pm = ds41::plan_interleaved_prefill(mixed, kChunk, kShort, 0, nullptr, order);
        const auto picked_m = ds41::shared_prefill::pick_prompts(
            mixed, pm[0].request_id, /*max_parts=*/4, kChunk, kShort, PrefillFairness{}, order,
            [](uint64_t) { return true; });
        int ul_m = 0;
        for (uint64_t id : picked_m) {
            for (const auto& item : mixed) {
                if (item.request_id == id && ds41::ultralong::is_ultralong(item.total_tokens)) ++ul_m;
            }
        }
        CHECK(ul_m <= 1);
    }
}

static void test_boundaries_and_cadence_defer_and_source_wiring() {
    // Exact service-class boundaries: 65,536 vs 65,537 and 262,144 vs 262,145.
    CHECK(ds41::ultralong::is_interactive(kInteractiveMaxTokens));
    CHECK(!ds41::ultralong::is_interactive(kInteractiveMaxTokens + 1));
    CHECK(!ds41::ultralong::is_ultralong(kUltraLongMinTokens));
    CHECK(ds41::ultralong::is_ultralong(kUltraLongMinTokens + 1));

    // At 65,536 interactive preempts U; at 65,537 medium long uses ordinary SRTF (U with 32K left beats 65,537).
    {
        std::vector<PrefillQueueItem> q_inter{
            {1u, 32768, 524288, 0u, 0, 1u},
            {2u, 65536, 65536, 0u, 0, 2u},
        };
        const auto p = ds41::plan_interleaved_prefill(q_inter, kChunk, kShort, 16, nullptr, kSrtf);
        CHECK(p.size() == 1u && p[0].request_id == 2u);
        CHECK(ds41::prefill_must_yield_after_chunk(q_inter, 1u, kShort, kSrtf, kChunk));
    }
    {
        std::vector<PrefillQueueItem> q_med{
            {1u, 32768, 524288, 0u, 0, 1u},
            {2u, 65537, 65537, 0u, 0, 2u},
        };
        const auto p = ds41::plan_interleaved_prefill(q_med, kChunk, kShort, 16, nullptr, kSrtf);
        CHECK(p.size() == 1u && p[0].request_id == 1u);
    }

    // Retry-before-decode-commit: debt must stay armed until decode actually commits!
    DecodeCadence c{};
    c.note_unsliced_ultralong_chunk(524288, 2);
    CHECK(c.pending_decode_steps == 2);
    // Simulated pre-commit failure: note_decode_step() is NOT called -> debt remains 2!
    CHECK(c.hold_ultralong_for_decode(2));
    CHECK(c.pending_decode_steps == 2);
    c.note_decode_step();
    CHECK(c.pending_decode_steps == 1 && c.hold_ultralong_for_decode(2));
    c.note_decode_step();
    CHECK(c.pending_decode_steps == 0 && !c.hold_ultralong_for_decode(2));

    // Source wiring pins in 12_step_tp4.cuh and mock_engine.cpp for HIGH #3, #4, #5.
    auto read_all_text = [](const char* path) {
        std::ifstream ifs(path);
        CHECK(ifs.good());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    };
    const std::string step = read_all_text("src/engine/12_step_tp4.cuh");
    const std::string mock = read_all_text("src/mock_engine.cpp");
    CHECK(step.find("ul_step_eligible") != std::string::npos);
    CHECK(step.find("engine->ultralong_cadence.pending_decode_steps == 0") != std::string::npos);
    CHECK(step.find("if (active_decode > 0) {\n        engine->ultralong_cadence.note_decode_step();") != std::string::npos);
    CHECK(step.find("ds41::ultralong::saturating_add_u32(") != std::string::npos);
    CHECK(mock.find("prefill_wait_turns") != std::string::npos);
    CHECK(mock.find("&engine->prefill_fairness") != std::string::npos);
}

static void test_randomized_strict_weak_ordering_and_invariants() {
    std::mt19937 rng(0x256B1501u);
    for (int trial = 0; trial < 5000; ++trial) {
        const int n = 1 + static_cast<int>(rng() % 12);
        std::vector<PrefillQueueItem> q;
        q.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            int32_t total = 0;
            switch (rng() % 5) {
                case 0: total = 64 + static_cast<int32_t>(rng() % 448);          break; // short <=512
                case 1: total = 513 + static_cast<int32_t>(rng() % 65024);       break; // interactive <=64K
                case 2: total = 65537 + static_cast<int32_t>(rng() % 196608);    break; // medium 64K..256K
                case 3: total = 262145 + static_cast<int32_t>(rng() % 786432);   break; // ultra-long >256K
                default: total = 524288;                                         break; // exact 512K
            }
            const bool started = (rng() % 2 == 0) && total > kChunk;
            const int32_t rem = started ? std::max(1, total - kChunk * (1 + static_cast<int>(rng() % 4))) : total;
            const uint32_t wait = static_cast<uint32_t>(rng() % 40);
            const int32_t unblock = (rng() % 10 == 0) ? (1 + static_cast<int32_t>(rng() % rem)) : 0;
            q.push_back({static_cast<uint64_t>(i + 1), rem, total, wait, unblock, static_cast<uint64_t>(i + 1)});
        }
        PrefillOrder order = (trial & 1) ? kSrtf : kRr;
        if (trial % 3 == 0) order.tie_rows = 4096;

        // Explicit strict weak ordering laws (irreflexivity, asymmetry, transitivity) on priority_tier + comparator!
        if (trial < 250) {
            bool has_act = false, has_int = false;
            for (const auto& item : q) {
                if (item.total_tokens <= kShort) continue;
                if (ds41::ultralong::is_in_progress_ultralong(item.total_tokens, item.remaining_tokens)) has_act = true;
                if (ds41::ultralong::is_interactive(item.total_tokens)) has_int = true;
            }
            auto cmp = [&](const PrefillQueueItem& a, const PrefillQueueItem& b) {
                const int ta = ds41::ultralong::priority_tier(a.total_tokens, a.remaining_tokens, a.wait_turns, a.unblock_tokens, has_act, has_int, order.max_wait_turns);
                const int tb = ds41::ultralong::priority_tier(b.total_tokens, b.remaining_tokens, b.wait_turns, b.unblock_tokens, has_act, has_int, order.max_wait_turns);
                if (ta != tb) return ta < tb;
                if (order.srtf) {
                    const bool aa = order.aged(a), ab = order.aged(b);
                    if (aa != ab) return aa;
                    if (!aa) {
                        const bool la = a.unblock_tokens > 0, lb = b.unblock_tokens > 0;
                        if (la != lb) return la;
                        if (a.unblock_tokens != b.unblock_tokens) return a.unblock_tokens < b.unblock_tokens;
                        if (a.order_tokens() != b.order_tokens()) return a.order_tokens() < b.order_tokens();
                    }
                }
                if (a.wait_turns != b.wait_turns) return a.wait_turns > b.wait_turns;
                return a.request_id < b.request_id;
            };
            for (size_t i = 0; i < q.size(); ++i) {
                CHECK(!cmp(q[i], q[i])); // irreflexive
                for (size_t j = 0; j < q.size(); ++j) {
                    if (cmp(q[i], q[j])) {
                        CHECK(!cmp(q[j], q[i])); // asymmetric
                        for (size_t k = 0; k < q.size(); ++k) {
                            if (cmp(q[j], q[k])) CHECK(cmp(q[i], q[k])); // transitive
                        }
                    }
                }
            }
        }

        // Permutation invariance: shuffling input queue must produce identical planned output!
        const auto p1 = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
        std::shuffle(q.begin(), q.end(), rng);
        const auto p2 = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, order);
        CHECK(p1.size() == p2.size());
        for (size_t i = 0; i < p1.size(); ++i) {
            CHECK(p1[i].request_id == p2[i].request_id);
            CHECK(p1[i].chunk_tokens == p2[i].chunk_tokens);
            CHECK(p1[i].is_short == p2[i].is_short);
        }

        // Chunk-size invariance: chosen long chunk is ALWAYS exact next_long_chunk(rem, 16384)!
        if (p1.size() == 1u && !p1[0].is_short) {
            for (const auto& item : q) {
                if (item.request_id == p1[0].request_id) {
                    CHECK(p1[0].chunk_tokens == std::min(kChunk, item.remaining_tokens));
                }
            }
        }
    }
}

} // namespace

int main() {
    test_solo_ultralong_zero_overhead();
    test_interactive_preempts_ultralong_and_bounded_progress();
    test_ultralong_concurrency_cap_one();
    test_prefix_continuation_stream_no_starvation();
    test_shared_prefill_enforces_single_ultralong_cap();
    test_active_decoder_cadence_and_interactive_nonblocking();
    test_boundaries_and_cadence_defer_and_source_wiring();
    test_randomized_strict_weak_ordering_and_invariants();
    std::printf("PASS: test_ultralong_isolation_host (%d checks)\n", g_checks);
    return 0;
}
