// tests/test_reuse_cost_host.cpp: DS41_PREFIX_PASS_COST, when a partly cached prompt is slower than a cold one
// (include/ds41_reuse_cost.hpp).
//   - the measured cases of one node with the experts on the SSD;
//   - the plans come from the planner of the engine (plan_best);
//   - nothing changes where chunks share no pass: three and four nodes, two nodes by default.
#include "ds41_prefix_resume.hpp"
#include "ds41_reuse_cost.hpp"
#include "ds41_shared_prefill.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace rc = ds41::reuse_cost;
namespace pr = ds41::prefix_resume;
static constexpr int32_t C = 16384;

// One node: up to three full chunks of a prompt in one pass and a short last one, or chunks of four prompts. Prompts up to
// 2,048 tokens go in a batch of their own. `groups`: do the chunks of one prompt go together?
static rc::Passes one_node(int waiting = 0, bool groups = true) { return {C, groups ? 3 : 0, true, 4, 2048, waiting}; }

// The resume of a prompt of P tokens that shares `lcp` with a parked one of `donor` tokens.
static pr::Plan plan(int32_t P, int32_t lcp, int32_t donor) {
    pr::Inputs in{};
    in.lcp = lcp;
    in.prompt_len = P;
    in.donor_len = donor;
    in.chunk = C;
    in.disp = pr::with_class_min({}, pr::kDefaultClassMinRows);
    for (int32_t p = 0; p < donor; p += C) in.prov.observe_prefill_chunk(p, std::min(C, donor - p), donor, C, in.disp, true);
    return pr::plan_best(pr::kLevelCone, in);
}
static bool pays(const pr::Plan& p, const rc::Passes& m) { return rc::pays(p.prompt_len, p.replay_start, p.first_chunk, m); }

static void test_measured_cases() {
    // 16.9 s with the reuse, 13.4 s cold: the replay stops at 16,384, so it needs a second pass.
    const auto a = plan(20886, 20866, 20886);
    REQUIRE(a.found && a.replay_start == 13824 && a.first_chunk == 2560);
    REQUIRE(!pays(a, one_node()));
    // Four prompts at once: 46 s with the reuse, 14.6 s cold in one pass. None waits yet when the first one arrives.
    const auto b = plan(6020, 6000, 6000);
    REQUIRE(b.found && b.replay_start == 896 && b.first_chunk == 5124);
    for (int waiting = 0; waiting < 4; ++waiting) REQUIRE(!pays(b, one_node(waiting)));
    // The model orders the measured first tokens: 600 to 20,000 cold tokens, and the two reuses above.
    REQUIRE(rc::cold_cost(20886, one_node()) < rc::cost(7062, 2560, one_node()));
    REQUIRE(rc::cold_cost(6020, one_node()) > rc::cost(5124, 5124, one_node()));
    REQUIRE(rc::cold_cost(6020, one_node(1)) < rc::cost(5124, 5124, one_node()));
}

// The next turn of a chat with a pasted file or a tool result. Alone, its checkpoint always pays: the prompt needs one pass
// either way, and with the cache it has fewer rows.
static void test_next_turn() {
    for (const auto& [P, hit] : {std::pair<int, int>{3405, 1762}, {3319, 1688}, {3697, 2077}, {2800, 1700}, {7600, 6000}, {15000, 12000}}) {
        REQUIRE(rc::pays(P, hit, 0, one_node(), 0) && rc::pays(P, hit, 0, one_node(0, false), 0));
    }
    std::mt19937 rng(4);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 2 + static_cast<int32_t>(rng() % static_cast<uint32_t>(C - 1)), hit = 1 + static_cast<int32_t>(rng() % static_cast<uint32_t>(P - 1));
        REQUIRE(rc::pays(P, hit, 0, one_node(0, rng() % 2u != 0u), 0));
    }
    // Next to another cold prompt that waits, the cold one goes along with it. With a checkpoint it would have to wait for it.
    REQUIRE(!rc::pays(3405, 1762, 0, one_node(1), 0));
}

static void test_reuse_that_pays() {
    // Most of a long prompt is cached.
    for (int32_t P : {40000, 60000, 131072, 250000}) REQUIRE(pays(plan(P, P - 100, P), one_node()));
    REQUIRE(pays(plan(131072, 131000, 131072), one_node(3)));
    // One pass either way, but far fewer rows.
    REQUIRE(pays(plan(15000, 14900, 15000), one_node()));
    REQUIRE(!pays(plan(15000, 14900, 15000), one_node(1))); // a cold one would join the prompt that waits
    // Where the chunks of a cold prompt go one by one as well.
    REQUIRE(pays(plan(20886, 20866, 20886), one_node(0, false)));
    // A follow-up turn of 4,000 tokens from its checkpoint at 15,000: two passes instead of one.
    REQUIRE(!rc::pays(19000, 15000, 1384, one_node()));
    REQUIRE(rc::pays(60000, 56000, 1344, one_node()));
}

// Cases of a review of the first version.
static void test_review_cases() {
    // Two unrelated prompts of 6K wait. Of a prompt of 30K only the first chunk can go along with them, the other one needs
    // a pass of its own. So the checkpoint at 20K pays.
    REQUIRE(rc::cold_cost(30000, one_node(2)) == 30000 + rc::kDecoderPass + rc::kEncoderPass);
    REQUIRE(rc::pays(30000, 20000, 0, one_node(2)));
    REQUIRE(rc::cold_cost(16000, one_node(2)) == 16000 && !rc::pays(16000, 6000, 0, one_node(2))); // all of it goes along
    // A prompt of 40K shares 12K with a cached one. The engine asks this at admission and again when a held request loses
    // its leader.
    const auto held = plan(40000, 12000, 12000);
    REQUIRE(held.found && held.replay_start < 12000 && !pays(held, one_node()));
    // A prompt of 1,500 tokens waits in the queue of the short ones and shares no pass, and neither does one with its last
    // 1,024 rows left or one behind a full pass.
    auto m = one_node();
    m.note_waiting(1500, 1500, true);
    m.note_waiting(2048, 2048, true);
    m.note_waiting(20000, 1024, true);
    REQUIRE(m.waiting == 0 && rc::pays(15000, 10000, 0, m));
    m.note_waiting(3000, 3000, true);
    REQUIRE(m.waiting == 1 && !rc::pays(15000, 10000, 0, m));
    REQUIRE(!rc::pays(15000, 10000, 0, one_node(3)) && rc::pays(15000, 10000, 0, one_node(4)));
    REQUIRE(rc::cold_cost(2048, one_node(1)) == rc::cold_cost(2048, one_node()));
    // Nearly all of 33,280 tokens are cached. The replay leaves 512 rows for a last chunk, so both chunks compute most of
    // the decoder layers, and the cold prompt needs one pass for all.
    REQUIRE(rc::cost(5120, 4608, one_node()) > 5120 + 2 * rc::kEncoderPass + rc::kDecoderPass);
    REQUIRE(!rc::pays(33280, 28160, 4608, one_node()));

    // A text of 6,000 tokens waits and then a picture prompt of 9,000: the scheduler stops collecting at the picture, so
    // the checkpoint at 10,000 of 15,000 tokens pays. The last 6,000 rows of a picture prompt can be text, and those share.
    auto pic = one_node();
    pic.note_waiting(6000, 6000, true);
    REQUIRE(!rc::pays(15000, 10000, 0, pic));
    pic.note_waiting(9000, 9000, false);
    REQUIRE(pic.waiting == 1 && pic.blocked && rc::pays(15000, 10000, 0, pic));
    pic = one_node();
    pic.note_waiting(22384, 6000, true);
    REQUIRE(pic.waiting == 1 && !rc::pays(15000, 10000, 0, pic));
    pic.note_waiting(9000, 1000, false); // too few rows for a shared pass: no matter
    REQUIRE(!pic.blocked);

    // Two nodes with DS41_TP2_LAYER_MAJOR=1. The scheduler cuts 20,886 tokens into 10,496 and 10,390, and such chunks do not
    // go together. So the cold prompt needs two passes as well, and the replay of 7,062 rows pays.
    rc::Passes two{C, 4, false, 0, 2048};
    const auto a = plan(20886, 20866, 20886);
    REQUIRE(!pays(a, two));
    two.even_rows = ds41::prefill_even_rows(nullptr, 2);
    REQUIRE(ds41::next_long_chunk(20886, C, two.even_rows) == 10496);
    REQUIRE(rc::encoder_passes(20886, two) == 2 && pays(a, two));
    REQUIRE(rc::encoder_passes(2 * C, two) == 1 && rc::encoder_passes(30000, two) == 1); // the rest is long enough
    REQUIRE(ds41::prefill_even_rows(nullptr, 1) == 0);
}

// What a request itself can share (for_request): the review case of a prompt with a JSON schema.
static void test_grammar_and_internal_requests() {
    // 20,886 tokens with 13,824 cached: with a grammar the chunks of the cold prompt run one by one, so it needs two passes as
    // well and the reuse is faster. The submit says so with DS41_REQ_FLAG_GRAMMAR.
    const auto a = plan(20886, 20866, 20886);
    REQUIRE(!pays(a, rc::for_request(one_node(), false, false)) && pays(a, rc::for_request(one_node(), true, false)));
    const auto b = plan(6020, 6000, 6000);
    for (int waiting = 0; waiting < 4; ++waiting) REQUIRE(pays(b, rc::for_request(one_node(waiting), true, false)));
    // The cost of the chunks one by one says the same.
    REQUIRE(rc::cost(7062, 2560, one_node(0, false)) < rc::cost(20886, 0, one_node(0, false)));

    // An internal request still puts its own chunks into one pass, but joins no other prompt.
    const auto in = rc::for_request(one_node(2), false, true);
    REQUIRE(in.shared() && in.own == 3 && rc::encoder_passes(20886, in) == 1);
    REQUIRE(rc::cold_cost(6000, in) == rc::cost(6000, 0, in) && rc::cold_cost(6000, one_node(2)) == 6000);
    std::mt19937 rng(3);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 2 + static_cast<int32_t>(rng() % 100000u), s = static_cast<int32_t>(rng() % static_cast<uint32_t>(P));
        const auto p = one_node(static_cast<int>(rng() % 5u), rng() % 2u != 0u);
        REQUIRE(rc::pays(P, s, 0, rc::for_request(p, true, false)));                            // never away with a grammar
        if (rc::pays(P, s, 0, p)) REQUIRE(rc::pays(P, s, 0, rc::for_request(p, false, true))); // less to share, less to lose
    }
}

static void test_no_shared_passes() {
    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 2 + static_cast<int32_t>(rng() % 300000u), s = static_cast<int32_t>(rng() % static_cast<uint32_t>(P));
        const int32_t first = static_cast<int32_t>(rng() % static_cast<uint32_t>(P - s + 1));
        const int w = static_cast<int>(rng() % 8u);
        REQUIRE(rc::pays(P, s, first, rc::Passes{}));
        REQUIRE(rc::pays(P, s, first, {C, 0, true, 0, 2048, w}) && rc::pays(P, s, first, {C, 1, false, 1, 2048, w}));
        // Fewer rows with the same next chunk cost no more, unless the last chunk leaves decoder rows to it.
        const auto m = one_node(w);
        if (first == 0 || P - s - first > ds41::tp1_lm::kDecoderTailRows) {
            REQUIRE(rc::cost(P - s, first, m) >= rc::cost(std::max(first, P - s - 1), first, m));
        }
        REQUIRE(rc::pays(P, 0, 0, m)); // nothing cached: no question
    }
    // The defaults: no shared pass with two, three and four nodes.
    for (int w = 2; w <= 4; ++w) {
        REQUIRE(ds41::shared_prefill::max_parts(w, nullptr) == 0 && ds41::tp1_lm::max_subchunks(w, nullptr, nullptr) == 0);
    }
    REQUIRE(ds41::shared_prefill::max_parts(1, nullptr) == 4 && ds41::tp1_lm::max_subchunks(1, nullptr, nullptr) >= 2);
}

static void test_passes() {
    const auto m = one_node();
    REQUIRE(rc::encoder_passes(0, m) == 0 && rc::encoder_passes(1, m) == 1 && rc::encoder_passes(C, m) == 1);
    REQUIRE(rc::encoder_passes(20886, m) == 1 && rc::encoder_passes(3 * C, m) == 1 && rc::encoder_passes(6 * C, m) == 2);
    REQUIRE(rc::encoder_passes(20886, one_node(0, false)) == 2);
    REQUIRE(rc::enabled(nullptr) && rc::enabled("") && rc::enabled("1") && !rc::enabled("0"));
}

int main() {
    test_measured_cases();
    test_next_turn();
    test_reuse_that_pays();
    test_review_cases();
    test_grammar_and_internal_requests();
    test_no_shared_passes();
    test_passes();
    std::printf("test_reuse_cost_host: PASS\n");
    return 0;
}
