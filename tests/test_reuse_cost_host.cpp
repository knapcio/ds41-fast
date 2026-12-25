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

static rc::Passes one_node(int waiting = 0, bool answer_runs = false) { return {C, answer_runs ? 0 : 3, true, 4, waiting}; }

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

static void test_reuse_that_pays() {
    // Most of a long prompt is cached.
    for (int32_t P : {40000, 60000, 131072, 250000}) REQUIRE(pays(plan(P, P - 100, P), one_node()));
    REQUIRE(pays(plan(131072, 131000, 131072), one_node(3)));
    // One pass either way, but far fewer rows.
    REQUIRE(pays(plan(15000, 14900, 15000), one_node()));
    REQUIRE(!pays(plan(15000, 14900, 15000), one_node(1))); // a cold one would join the prompt that waits
    // While an answer runs, the chunks of a cold prompt go one by one as well.
    REQUIRE(pays(plan(20886, 20866, 20886), one_node(0, true)));
    // A follow-up turn of 4,000 tokens from its checkpoint at 15,000: two passes instead of one.
    REQUIRE(!rc::pays(19000, 15000, 1384, one_node()));
    REQUIRE(rc::pays(60000, 56000, 1344, one_node()));
}

static void test_no_shared_passes() {
    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 2 + static_cast<int32_t>(rng() % 300000u), s = static_cast<int32_t>(rng() % static_cast<uint32_t>(P));
        const int32_t first = static_cast<int32_t>(rng() % static_cast<uint32_t>(P - s + 1));
        const int w = static_cast<int>(rng() % 8u);
        REQUIRE(rc::pays(P, s, first, rc::Passes{}));
        REQUIRE(rc::pays(P, s, first, {C, 0, true, 0, w}) && rc::pays(P, s, first, {C, 1, false, 1, w}));
        // Never against the obvious: a longer cached part with the same next chunk costs no more.
        const auto m = one_node(w);
        REQUIRE(rc::cost(P - s, first, m) >= rc::cost(std::max(first, P - s - 1), first, m));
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
    REQUIRE(rc::encoder_passes(20886, one_node(0, true)) == 2);
    REQUIRE(rc::enabled(nullptr) && rc::enabled("") && rc::enabled("1") && !rc::enabled("0"));
}

int main() {
    test_measured_cases();
    test_reuse_that_pays();
    test_no_shared_passes();
    test_passes();
    std::printf("test_reuse_cost_host: PASS\n");
    return 0;
}
