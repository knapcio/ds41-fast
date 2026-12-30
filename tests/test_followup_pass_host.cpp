// tests/test_followup_pass_host.cpp: which follow-ups share a prefill pass (DS41_FOLLOWUP_SHARED), and the record that
// lets the first follow-up of a batched chat continue. Host only.
#include "ds41_dual_glp.hpp"
#include "ds41_followup_pass.hpp"
#include "ds41_prefix_resume.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>

namespace fp = ds41::followup_pass;
namespace pr = ds41::prefix_resume;
using ds41::PrefillQueueItem;

static int g_checks = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); std::exit(1); } \
    } while (0)

constexpr int kChunk = 16384, kShort = 512;

struct Chat {
    uint64_t id;
    int total, left;
    bool follow_up = true;
    bool glp = false;
    uint32_t waits = 0;
};
using Groups = std::vector<ds41::PrefillBatchGroup>;
struct Step {
    std::vector<ds41::PrefillSlicePlan> plan;
    Groups groups;
};

// The planning of one engine step, in the order of 12_step_tp4.cuh.
Step plan_step(std::vector<Chat>& chats, bool on, int cap, ds41::PrefillFairness& fair, const ds41::PrefillOrder& order,
               int short_rows = kShort) {
    std::vector<PrefillQueueItem> q;
    std::map<uint64_t, Chat*> by;
    for (auto& c : chats) {
        by[c.id] = &c;
        if (c.left > 0) q.push_back({c.id, c.left, c.total, c.waits++, 0, c.id, {}});
    }
    const auto rows_of = [&](uint64_t id) {
        const Chat& c = *by.at(id);
        return fp::rows_to_share(c.follow_up, true, false, c.left, c.follow_up ? c.left : 0);
    };
    const auto same = [&](uint64_t a, uint64_t b) { return by.at(a)->glp == by.at(b)->glp; };
    Step s;
    s.plan = ds41::plan_interleaved_prefill(q, kChunk, short_rows, 16, &fair, order);
    if (on && !s.plan.empty()) {
        const uint64_t leader = s.plan[0].request_id;
        fp::add_chats(s.plan, q, kChunk, short_rows, fair, order, cap,
                      [&](uint64_t id) { return same(leader, id) ? rows_of(id) : 0; });
    }
    std::vector<uint8_t> solo, cls;
    ds41::dual_glp::partition_prefill_plan_by_glp(s.plan, [&](uint64_t id) noexcept { return by.at(id)->glp; }, cls);
    for (const auto& p : s.plan) {
        by.at(p.request_id)->waits = 0;
        solo.push_back(by.at(p.request_id)->follow_up);
    }
    s.groups = ds41::group_prefill_slices(s.plan, kChunk, true, cap, 512, &solo, true, &cls);
    if (on) fp::join_groups(s.groups, s.plan, cap, rows_of, same);
    for (const auto& g : s.groups) // the engine runs them all
        for (size_t k = 0; k < g.count; ++k) by.at(s.plan[g.start_idx + k].request_id)->left -= s.plan[g.start_idx + k].chunk_tokens;
    return s;
}

std::vector<int> rows_per_pass(std::vector<Chat> chats, bool on, int cap = 2048, int short_rows = kShort) {
    ds41::PrefillFairness fair;
    const auto order = ds41::PrefillOrder::from_env();
    std::vector<int> out;
    for (int n = 0; n < 64; ++n) {
        const Step s = plan_step(chats, on, cap, fair, order, short_rows);
        if (s.groups.empty()) break;
        for (const auto& g : s.groups) out.push_back(g.total_tokens);
    }
    return out;
}

void test_cases() {
    using V = std::vector<int>;
    auto four = [](int rows, int total = 15200) {
        std::vector<Chat> c;
        for (uint64_t i = 1; i <= 4; ++i) c.push_back({i, total, rows});
        return c;
    };
    CHECK((rows_per_pass(four(250), false) == V{250, 250, 250, 250})); // off: as before
    CHECK((rows_per_pass(four(250), true) == V{1000}));
    CHECK((rows_per_pass(four(256), true) == V{1024}));
    CHECK((rows_per_pass(four(300), true) == (fp::kMaxRows >= 1200 ? V{1200} : V{900, 300})));
    CHECK((rows_per_pass(four(900), true) == (fp::kMaxRows >= 1800 ? V{1800, 1800} : V{900, 900, 900, 900})));
    CHECK((rows_per_pass(four(1), true) == V{1, 1, 1, 1}));      // one row each: alone
    CHECK((rows_per_pass(four(300), true, 512) == V{300, 300, 300, 300})); // next to an answer on one node
    CHECK((rows_per_pass(four(200), true, 512) == V{400, 400}));
    CHECK((rows_per_pass(four(250, 1900), true, 2048, 2048) == V{1000}));  // short chats come as one plan
    CHECK((rows_per_pass(four(250, 1900), false, 2048, 2048) == V{250, 250, 250, 250}));
    auto six = four(100);
    six.push_back({5, 9000, 100});
    six.push_back({6, 9000, 100});
    CHECK((rows_per_pass(six, true) == V{600})); // up to kMaxChats (64) chats share one pass

    // 64 concurrent cached follow-ups: 64x32 packs into ONE 2,048-row pass; 64x64 into TWO passes (vs 64 serial off).
    {
        std::vector<Chat> c64_32, c64_64;
        for (uint64_t i = 1; i <= 64; ++i) {
            c64_32.push_back({i, 8192, 32});
            c64_64.push_back({i, 8192, 64});
        }
        CHECK((rows_per_pass(c64_32, true) == V{2048}));
        CHECK((rows_per_pass(c64_64, true) == V{2048, 2048}));
        CHECK(rows_per_pass(c64_32, false).size() == 64u);
    }

    auto cut = four(200);
    cut[1].follow_up = false; // a request that is no short continuation, third in the shortest-first order
    cut[1].left = 200;
    CHECK((rows_per_pass(cut, true) == V{200, 200, 400})); // 1 alone, 2 alone, then 3 and 4
    auto glp = four(200);
    glp[2].glp = glp[3].glp = true;
    CHECK((rows_per_pass(glp, true) == V{400, 400}));
    glp = four(200, 1900);
    glp[1].glp = true;
    CHECK((rows_per_pass(glp, true, 2048, 2048) == V{600, 200}));

    CHECK(fp::rows_to_share(true, true, false, 300, 300) == 300);
    CHECK(fp::rows_to_share(false, true, false, 300, 300) == 0);
    CHECK(fp::rows_to_share(true, false, false, 300, 300) == 0); // images
    CHECK(fp::rows_to_share(true, true, true, 300, 300) == 0);   // an internal request (DS41_PREFIX_SPLIT)
    CHECK(fp::rows_to_share(true, true, false, 300, 100) == 0);  // crosses a cold chunk boundary
    CHECK(fp::rows_to_share(true, true, false, 1, 1) == 0);
    unsetenv("DS41_FOLLOWUP_SHARED");
    CHECK(!fp::enabled_from_env());
    for (const char* v : {"0", "", "2", "on"}) { setenv("DS41_FOLLOWUP_SHARED", v, 1); CHECK(!fp::enabled_from_env()); }
    setenv("DS41_FOLLOWUP_SHARED", "1", 1);
    CHECK(fp::enabled_from_env());
    unsetenv("DS41_FOLLOWUP_SHARED");
    unsetenv("DS41_FOLLOWUP_SHARED_ROWS");
    CHECK(fp::max_rows_from_env() == fp::kMaxRows);
    for (const char* v : {"", "0", "3", "-5", "x", "2048", "99999"}) { setenv("DS41_FOLLOWUP_SHARED_ROWS", v, 1); CHECK(fp::max_rows_from_env() == fp::kMaxRows); }
    for (int v : {4, 639, 640, 1023, 1024, 2047}) { setenv("DS41_FOLLOWUP_SHARED_ROWS", std::to_string(v).c_str(), 1); CHECK(fp::max_rows_from_env() == v); }
    unsetenv("DS41_FOLLOWUP_SHARED_ROWS");
    CHECK((rows_per_pass(four(250), true, 639) == V{500, 500})); // the limit of a test
    CHECK(fp::startup_tag(false) == 0u && fp::startup_tag(true) != 0u);
}

// Random queues, simulated to the end. With the switch nobody starts later (in passes) than without it, a follow-up is
// never cut, and the passes keep their limits.
void test_random() {
    std::mt19937 rng(11);
    int shared = 0;
    for (int round = 0; round < 3000; ++round) {
        std::vector<Chat> base;
        const int n = 1 + int(rng() % 8);
        for (int i = 0; i < n; ++i) {
            const bool f = rng() % 4 != 0;
            const int total = f ? 600 + int(rng() % 60000) : 1 + int(rng() % 40000);
            const int left = f ? 1 + int(rng() % std::min(1024, total - 1)) : total;
            base.push_back({uint64_t(i + 1), total, left, f, rng() % 5 == 0});
        }
        const int cap = rng() % 3 ? 2048 : 512;
        std::map<uint64_t, int> done[2];
        for (int on = 0; on < 2; ++on) {
            auto chats = base;
            ds41::PrefillFairness fair;
            const auto order = ds41::PrefillOrder::from_env();
            int passes = 0;
            for (int guard = 0; guard < 400; ++guard) {
                const Step s = plan_step(chats, on != 0, cap, fair, order);
                if (s.groups.empty()) break;
                size_t covered = 0;
                for (const auto& g : s.groups) {
                    ++passes;
                    CHECK(g.start_idx == covered);
                    covered += g.count;
                    int sum = 0;
                    bool follow = false, plain = false, stock = false, steered = false;
                    for (size_t k = 0; k < g.count; ++k) {
                        const auto& p = s.plan[g.start_idx + k];
                        const Chat& b = base[p.request_id - 1];
                        sum += p.chunk_tokens;
                        (b.follow_up ? follow : plain) = true;
                        (b.glp ? steered : stock) = true;
                        if (b.follow_up) CHECK(p.chunk_tokens == b.left); // one piece, as alone
                        done[on][p.request_id] = passes;
                    }
                    CHECK(sum == g.total_tokens);
                    CHECK(g.is_batched == (g.count > 1u));
                    if (g.count > 1u) {
                        CHECK(!(follow && plain) && !(stock && steered) && sum <= cap);
                        if (follow) { CHECK(on && sum <= fp::kMaxRows && g.count <= size_t(fp::kMaxChats)); ++shared; }
                    }
                }
                CHECK(covered == s.plan.size());
            }
            for (const auto& c : chats) CHECK(c.left == 0);
        }
        bool plain_wait = false; // new prompts take turns with the long queue, which moves them by a turn
        for (const auto& c : base) plain_wait |= !c.follow_up;
        if (!plain_wait) for (const auto& [id, at] : done[1]) CHECK(at <= done[0][id]);
    }
    CHECK(shared > 1000);
}

// A batch of new prompts leaves the record of its slices: the first follow-up behind each of them continues.
void test_record() {
    const auto th = pr::with_class_min({}, pr::class_min_override_from_env()); // as prefix_dispatch_thresholds()
    for (const int P : {600, 700, 1000}) {
        for (const bool pre_think : {false, true}) {
            const int hit = pre_think ? P - 1 : P, next = P + 300;
            pr::Provenance prov;
            const auto gate = [&] { return pr::checkpoint_gate(pre_think ? pr::kCkptPreThink : 0, hit, next, kChunk, prov, th, true); };
            CHECK(gate().verdict == pr::CkptGate::kProvenance); // today
            prov.observe_prefill_chunk(0, P, P, kChunk, th, /*small_prefill_class=*/true);
            const auto g = gate();
            CHECK(g.allowed() && g.micro && g.force_prefill_class && g.first_chunk == next - hit);
            // The shared pass records the continuation too, and the turn behind it continues as well.
            prov.adopt_checkpoint(hit);
            prov.observe_prefill_chunk(hit, next - hit, next, kChunk, th, true);
            CHECK(pr::checkpoint_gate(0, next, next + 200, kChunk, prov, th, true).allowed());
        }
    }
    CHECK(fp::kRecordRows <= fp::kMaxRows); // no record for batches that the GPU test has not cleared
}

void test_adaptive_beside_answer_cap(const char* argv0) {
    using V = std::vector<int>;
    // 1. Per-world beside-answer row budgets vs idle full-burst 2,048 cap
    CHECK(fp::beside_answer_max_rows(1) == 512);
    CHECK(fp::beside_answer_max_rows(2) == 639);
    CHECK(fp::beside_answer_max_rows(3) == 1024);
    CHECK(fp::beside_answer_max_rows(4) == 1024);

    for (int w : {1, 2, 3, 4}) {
        // No active decode: full configured cap up to 2,048
        CHECK(fp::effective_max_rows(2048, w, /*has_active_decoders=*/false) == 2048);
        CHECK(fp::effective_max_rows(4096, w, /*has_active_decoders=*/false) == 2048);
        CHECK(fp::effective_max_rows(500, w, /*has_active_decoders=*/false) == 500);
        // Active decode: bounded by beside_answer_max_rows(w) AND respects lower explicit cap
        CHECK(fp::effective_max_rows(2048, w, /*has_active_decoders=*/true) == fp::beside_answer_max_rows(w));
        CHECK(fp::effective_max_rows(400, w, /*has_active_decoders=*/true) == 400);
    }

    auto make_chats = [](int count, int rows, int total = 15200) {
        std::vector<Chat> c;
        for (int i = 1; i <= count; ++i) c.push_back({static_cast<uint64_t>(i), total, rows});
        return c;
    };

    // 2. Two-node (W=2):
    //   - Idle (no active decode): 4x250 = 1,000 in 1 pass, 4x300 = 1,200 in 1 pass, 64x32 = 2,048 in 1 pass!
    //   - Active decode: capped to 639 (< 640 SP & workspace-loan cliff) -> 4x250 = [500, 500], 4x300 = [600, 600]!
    //   - Single 800-row follow-up beside active decode still runs cleanly solo without dropping!
    CHECK((rows_per_pass(make_chats(4, 250), true, fp::effective_max_rows(2048, 2, false)) == V{1000}));
    CHECK((rows_per_pass(make_chats(4, 300), true, fp::effective_max_rows(2048, 2, false)) == V{1200}));
    CHECK((rows_per_pass(make_chats(64, 32), true, fp::effective_max_rows(2048, 2, false)) == V{2048}));

    CHECK((rows_per_pass(make_chats(4, 250), true, fp::effective_max_rows(2048, 2, true)) == V{500, 500}));
    CHECK((rows_per_pass(make_chats(4, 300), true, fp::effective_max_rows(2048, 2, true)) == V{600, 600}));
    CHECK((rows_per_pass(make_chats(1, 800), true, fp::effective_max_rows(2048, 2, true)) == V{800}));
    CHECK((rows_per_pass(make_chats(2, 800), true, fp::effective_max_rows(2048, 2, true)) == V{800, 800}));

    // 3. One-node (W=1): active decode capped to 512; idle gets full 2,048
    CHECK((rows_per_pass(make_chats(4, 250), true, fp::effective_max_rows(2048, 1, true)) == V{500, 500}));
    CHECK((rows_per_pass(make_chats(4, 300), true, fp::effective_max_rows(2048, 1, true)) == V{300, 300, 300, 300}));
    CHECK((rows_per_pass(make_chats(4, 300), true, fp::effective_max_rows(2048, 1, false)) == V{1200}));

    // 4. Four-node (W=4): active decode capped to 1,024 (4x250 in 1 pass, 8x250 in 2 passes, 64x32 in 2 passes);
    //    idle gets full 2,048 (64x32 in 1 pass)!
    CHECK((rows_per_pass(make_chats(4, 250), true, fp::effective_max_rows(2048, 4, true)) == V{1000}));
    CHECK((rows_per_pass(make_chats(8, 250), true, fp::effective_max_rows(2048, 4, true)) == V{1000, 1000}));
    CHECK((rows_per_pass(make_chats(64, 32), true, fp::effective_max_rows(2048, 4, true)) == V{1024, 1024}));
    CHECK((rows_per_pass(make_chats(64, 32), true, fp::effective_max_rows(2048, 4, false)) == V{2048}));

    // 5. Pure group-boundary yield helper & P1 scheduler counterexamples
    //   5a. Default DS41_FOLLOWUP_SHARED=0 preserves exact legacy share_on behavior.
    CHECK(!fp::should_yield_before_group(false, false, false, true,  true,  false, false, 1920, 639));
    CHECK( fp::should_yield_before_group(true,  false, false, true,  true,  false, false, 1920, 639));
    CHECK(!fp::should_yield_before_group(true,  false, true,  true,  true,  false, false, 1920, 639));
    CHECK(!fp::should_yield_before_group(true,  false, false, true,  false, false, false, 1920, 639));

    //   5b. P1 #2: Step starts idle (planned_for_active_decoders=false) with two 1,920-row follow-up
    //       groups planned; group 0 runs in full. If group 0 leaves live decoders, group 1 MUST yield
    //       and be replanned under beside_answer_max_rows(W) on the next turn. Conversely, if all first
    //       tokens hit EOS (has_live_decoders_now=false), group 1 STILL runs in the same idle step.
    for (const bool all_hit_eos : {false, true}) {
        // 8 short follow-ups of 480 rows -> two 1,920-row idle groups under W=2 (beside_cap=639).
        std::vector<Chat> burst;
        for (uint64_t i = 1; i <= 8; ++i) burst.push_back({i, 480, 480, true, false, 0});
        ds41::PrefillFairness fair;
        auto order = ds41::PrefillOrder::from_env();
        order.one_group = true;
        const int beside_cap = fp::effective_max_rows(2048, 2, /*has_active_decoders=*/true); // 639
        const int idle_cap   = fp::effective_max_rows(2048, 2, /*has_active_decoders=*/false); // 2048

        std::vector<PrefillQueueItem> q;
        std::map<uint64_t, Chat*> by;
        for (auto& c : burst) {
            by[c.id] = &c;
            q.push_back({c.id, c.left, c.total, c.waits++, 0, c.id, {}});
        }
        const auto rows_of = [&](uint64_t id) {
            const Chat& c = *by.at(id);
            return fp::rows_to_share(c.follow_up, true, false, c.left, c.follow_up ? c.left : 0);
        };
        const auto same = [&](uint64_t a, uint64_t b) { return by.at(a)->glp == by.at(b)->glp; };
        auto plan = ds41::plan_interleaved_prefill(q, kChunk, 512, 16, &fair, order);
        std::vector<uint8_t> solo(plan.size(), 1u), cls(plan.size(), 0u);
        auto groups = ds41::group_prefill_slices(plan, kChunk, true, idle_cap, 512, &solo, true, &cls);
        fp::join_groups(groups, plan, idle_cap, rows_of, same);
        CHECK(groups.size() == 2u && groups[0].total_tokens == 1920 && groups[1].total_tokens == 1920);

        std::vector<int> step1_runs;
        bool ran_fu = false;
        int live_decoders = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto& g = groups[gi];
            const bool next_fu = rows_of(plan[g.start_idx].request_id) > 0;
            if (fp::should_yield_before_group(
                    /*share_on=*/false, /*followup_shared=*/true, gi == 0,
                    /*planned_for_active_decoders=*/false, live_decoders > 0,
                    ran_fu, next_fu, g.total_tokens, beside_cap)) {
                break;
            }
            step1_runs.push_back(g.total_tokens);
            for (size_t k = 0; k < g.count; ++k) {
                Chat& ch = *by.at(plan[g.start_idx + k].request_id);
                ch.left -= plan[g.start_idx + k].chunk_tokens;
                ch.waits = 0;
            }
            if (next_fu) ran_fu = true;
            if (!all_hit_eos) live_decoders += static_cast<int>(g.count);
        }
        if (!all_hit_eos) {
            // Only the first 1,920-row idle group ran; untouched suffix retained wait_turns > 0
            // and replans under beside_cap (639 -> 480 solo groups) on the next step!
            CHECK((step1_runs == V{1920}));
            for (uint64_t i = 5; i <= 8; ++i) CHECK(by.at(i)->left == 480 && by.at(i)->waits == 1u);
            std::vector<int> next_runs = rows_per_pass(
                std::vector<Chat>(burst.begin() + 4, burst.end()), true, beside_cap, 512);
            CHECK((next_runs == V{480, 480, 480, 480}));
        } else {
            // All first tokens hit EOS -> still idle -> second 1,920-row group ran in step 1.
            CHECK((step1_runs == V{1920, 1920}));
            for (uint64_t i = 1; i <= 8; ++i) CHECK(by.at(i)->left == 0 && by.at(i)->waits == 0u);
        }
    }

    //   5c. P1 #3: With a live decoder on W=2 (share_on=false), two 300-row follow-ups followed by
    //       two 1,800-row ordinary prompts must run ONLY the 600-row follow-up group in step 1 and
    //       yield before the trailing 1,800-row ordinary groups so live decoders get a decode turn.
    {
        std::vector<Chat> mix = {
            {1, 1800, 300, true,  false, 0},
            {2, 1800, 300, true,  false, 0},
            {3, 1800, 1800, false, false, 0},
            {4, 1800, 1800, false, false, 0},
        };
        ds41::PrefillFairness fair;
        auto order = ds41::PrefillOrder::from_env();
        order.one_group = true;
        const int beside_cap = fp::effective_max_rows(2048, 2, /*has_active_decoders=*/true); // 639
        std::vector<PrefillQueueItem> q;
        std::map<uint64_t, Chat*> by;
        for (auto& c : mix) {
            by[c.id] = &c;
            q.push_back({c.id, c.left, c.total, c.waits++, 0, c.id, {}});
        }
        const auto rows_of = [&](uint64_t id) {
            const Chat& c = *by.at(id);
            return fp::rows_to_share(c.follow_up, true, false, c.left, c.follow_up ? c.left : 0);
        };
        const auto same = [&](uint64_t a, uint64_t b) { return by.at(a)->glp == by.at(b)->glp; };
        auto plan = ds41::plan_interleaved_prefill(q, kChunk, 2048, 16, &fair, order);
        std::vector<uint8_t> solo, cls(plan.size(), 0u);
        for (const auto& p : plan) solo.push_back(by.at(p.request_id)->follow_up ? 1u : 0u);
        auto groups = ds41::group_prefill_slices(plan, kChunk, true, 2048, 512, &solo, true, &cls);
        fp::join_groups(groups, plan, beside_cap, rows_of, same);
        CHECK(groups.size() == 3u && groups[0].total_tokens == 600 &&
              groups[1].total_tokens == 1800 && groups[2].total_tokens == 1800);

        std::vector<int> step1_runs;
        bool ran_fu = false;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto& g = groups[gi];
            const bool next_fu = rows_of(plan[g.start_idx].request_id) > 0;
            if (fp::should_yield_before_group(
                    /*share_on=*/false, /*followup_shared=*/true, gi == 0,
                    /*planned_for_active_decoders=*/true, /*has_live_decoders_now=*/true,
                    ran_fu, next_fu, g.total_tokens, beside_cap)) {
                break;
            }
            step1_runs.push_back(g.total_tokens);
            for (size_t k = 0; k < g.count; ++k) by.at(plan[g.start_idx + k].request_id)->waits = 0;
            if (next_fu) ran_fu = true;
        }
        CHECK((step1_runs == V{600}));
        // Trailing ordinary prompts were skipped, so they kept their wait credit.
        CHECK(mix[0].waits == 0u && mix[1].waits == 0u && mix[2].waits == 1u && mix[3].waits == 1u);
    }

    //   5d. P1 #1: Resident W=3/4 with decode sharing off (share_on=false), followup_shared=true
    //       (so prefill_order_of sets order.one_group=true), an older short follow-up with a larger
    //       request_id must NOT be starved by continuous smaller-ID arrivals, and skipped suffix
    //       requests must retain wait credit.
    {
        struct TimedChat {
            uint64_t id;
            uint64_t arrival;
            int total, left;
            bool follow_up;
            uint32_t waits;
        };
        // Older short follow-up (id=100, arrival=1) behind an earlier cold short prompt (id=90, arrival=0),
        // then newer cold short prompts arrive with smaller IDs (id=10, 9, 8, ...).
        std::vector<TimedChat> pool = {
            {90,  0, 512, 512, false, 0},
            {100, 1, 512, 300, true,  0},
        };
        ds41::PrefillFairness fair;
        auto order = ds41::PrefillOrder::from_env();
        order.one_group = true; // matches prefill_order_of() when followup_shared is on
        const int beside_cap = fp::effective_max_rows(2048, 4, /*has_active_decoders=*/true); // 1024

        int older_ran_at_step = -1;
        uint64_t next_arrival = 2;
        for (int step = 0; step < 6; ++step) {
            // Every step injects a brand-new cold short prompt with a strictly smaller request_id.
            pool.push_back({uint64_t(10 - step), next_arrival++, 512, 512, false, 0});
            std::vector<PrefillQueueItem> q;
            std::map<uint64_t, TimedChat*> by;
            for (auto& c : pool) {
                by[c.id] = &c;
                if (c.left > 0) q.push_back({c.id, c.left, c.total, c.waits++, 0, c.arrival, {}});
            }
            const auto rows_of = [&](uint64_t id) {
                const TimedChat& c = *by.at(id);
                return fp::rows_to_share(c.follow_up, true, false, c.left, c.follow_up ? c.left : 0);
            };
            const auto same = [](uint64_t, uint64_t) { return true; };
            auto plan = ds41::plan_interleaved_prefill(q, kChunk, 512, 16, &fair, order);
            std::vector<uint8_t> solo, cls(plan.size(), 0u);
            for (const auto& p : plan) solo.push_back(by.at(p.request_id)->follow_up ? 1u : 0u);
            auto groups = ds41::group_prefill_slices(plan, kChunk, true, 512, 512, &solo, true, &cls);
            fp::join_groups(groups, plan, beside_cap, rows_of, same);

            bool ran_fu = false;
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                const auto& g = groups[gi];
                const bool next_fu = rows_of(plan[g.start_idx].request_id) > 0;
                if (fp::should_yield_before_group(
                        /*share_on=*/false, /*followup_shared=*/true, gi == 0,
                        /*planned_for_active_decoders=*/true, /*has_live_decoders_now=*/true,
                        ran_fu, next_fu, g.total_tokens, beside_cap)) {
                    break;
                }
                for (size_t k = 0; k < g.count; ++k) {
                    TimedChat& ch = *by.at(plan[g.start_idx + k].request_id);
                    ch.left -= plan[g.start_idx + k].chunk_tokens;
                    ch.waits = 0;
                    if (ch.id == 100 && ch.left == 0) older_ran_at_step = step;
                }
                if (next_fu) ran_fu = true;
            }
            if (step == 0) {
                // On step 0, id=90 (arrival=0) ran; id=100 (arrival=1) was in group 1 and skipped -> kept waits==1!
                CHECK(by.at(90)->left == 0 && by.at(90)->waits == 0u);
                CHECK(by.at(100)->left == 300 && by.at(100)->waits == 1u);
            }
        }
        // Older short follow-up (id=100, arrival=1) ran immediately on step 1 despite smaller-ID arrivals!
        CHECK(older_ran_at_step == 1);
    }

    // 6. CWD-independent source-level pins verifying 10_step_common.cuh and 12_step_tp4.cuh wiring
    namespace fs = std::filesystem;
    auto find_repo_root = [&]() -> fs::path {
        const std::vector<fs::path> seeds = {
            fs::path(argv0 ? argv0 : "").parent_path(),
            fs::current_path(),
            fs::path(__FILE__).parent_path(),
        };
        for (const auto& seed : seeds) {
            if (seed.empty()) continue;
            std::error_code ec;
            fs::path cur = fs::weakly_canonical(seed, ec);
            if (ec) cur = seed;
            for (int up = 0; up < 6 && !cur.empty(); ++up) {
                if (fs::is_regular_file(cur / "src/engine/12_step_tp4.cuh", ec)) return cur;
                fs::path parent = cur.parent_path();
                if (parent == cur) break;
                cur = parent;
            }
        }
        return {};
    };
    const fs::path root = find_repo_root();
    CHECK(!root.empty());
    auto read_all = [&](const char* rel) {
        std::ifstream in(root / rel);
        CHECK(in.good());
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const std::string step = read_all("src/engine/12_step_tp4.cuh");
    CHECK(step.find("ds41::followup_pass::effective_max_rows(") != std::string::npos);
    CHECK(step.find("ds41::followup_pass::should_yield_before_group(") != std::string::npos);
    CHECK(step.find("followup_beside_cap") != std::string::npos);
    CHECK(step.find("for (const auto& sl : pf_plan) engine->reqs.at(sl.request_id).prefill_wait_turns = 0;") == std::string::npos);
    const std::string common = read_all("src/engine/10_step_common.cuh");
    CHECK(common.find("|| engine->followup_shared;") != std::string::npos);
    const std::string capi = read_all("src/engine/14_c_api.cuh");
    CHECK(capi.find("!eng->l20_ckpt_enabled") == std::string::npos);
    CHECK(capi.find("and DS41_L20_CKPT=0") == std::string::npos);
}

int main(int argc, char** argv) {
    (void)argc;
    test_cases();
    test_random();
    test_record();
    test_adaptive_beside_answer_cap(argv ? argv[0] : nullptr);
    std::printf("test_followup_pass_host: PASS (%d checks)\n", g_checks);
    return 0;
}
