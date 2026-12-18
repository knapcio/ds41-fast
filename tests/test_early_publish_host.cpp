// DS41_EARLY_PUBLISH host test: parser, split rules, and randomized steps showing that early +
// returned tokens equal the plain step's tokens, per request and in order.
#include "ds41_early_publish.hpp"
#include "ds41_fast.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace ep = ds41::early_publish;
using Tok = ds41_step_token_t;

static Tok tok(uint64_t id, int32_t t, bool fin = false) {
    return Tok{id, t, static_cast<uint8_t>(fin ? 1 : 0), static_cast<uint8_t>(fin ? 2 : 0), 0, 0};
}

static void test_env() {
    REQUIRE(ep::parse_env(nullptr));
    REQUIRE(ep::parse_env(""));
    REQUIRE(ep::parse_env("1"));
    REQUIRE(!ep::parse_env("0"));
    REQUIRE(!ep::parse_env("off"));
}

static void test_split() {
    std::vector<Tok> produced, early{tok(9, 9)};
    REQUIRE(ep::take_publishable(produced, early) == 0u && early.empty());

    // Terminal tokens stay; everything else moves, in order.
    produced = {tok(1, 10, true), tok(2, 20), tok(3, 30, true), tok(4, 40)};
    REQUIRE(ep::take_publishable(produced, early) == 2u);
    REQUIRE(early[0].request_id == 2 && early[0].token_id == 20 && early[1].request_id == 4);
    REQUIRE(produced.size() == 2u && produced[0].request_id == 1 && produced[1].request_id == 3);
    REQUIRE(ep::take_publishable(produced, early) == 0u && produced.size() == 2u);

    // A token behind a kept token of the same request stays too.
    produced = {tok(5, 50), tok(6, 60, true), tok(6, 61), tok(5, 51)};
    REQUIRE(ep::take_publishable(produced, early) == 2u);
    REQUIRE(early[0].token_id == 50 && early[1].token_id == 51);
    REQUIRE(produced.size() == 2u && produced[0].token_id == 60 && produced[1].token_id == 61);
}

// Phases append tokens to `produced` exactly as step_locked_tp4 does: exact hits, prefill groups,
// then the decode pass; tokens are published before each further phase.
static void test_random_steps() {
    std::mt19937 rng(1218);
    for (int iter = 0; iter < 20000; ++iter) {
        const int phases = 1 + static_cast<int>(rng() % 6u);
        std::vector<Tok> plain, produced, early;
        std::map<uint64_t, std::vector<int32_t>> got, want;
        std::map<uint64_t, bool> finished;
        for (int p = 0; p < phases; ++p) {
            for (const Tok& t : (ep::take_publishable(produced, early), early)) {
                REQUIRE(!t.is_finished);
                got[t.request_id].push_back(t.token_id);
            }
            for (uint32_t k = rng() % 5u; k > 0u; --k) {
                const uint64_t id = rng() % 8u;
                if (finished[id]) continue;
                const Tok t = tok(id, static_cast<int32_t>(rng() % 1000u), rng() % 4u == 0u);
                finished[id] = t.is_finished != 0u;
                plain.push_back(t);
                produced.push_back(t);
            }
        }
        for (const Tok& t : produced) got[t.request_id].push_back(t.token_id);
        for (const Tok& t : plain) want[t.request_id].push_back(t.token_id);
        REQUIRE(got == want);
    }
}

int main() {
    test_env();
    test_split();
    test_random_steps();
    std::printf("[PASS] test_early_publish_host\n");
    return 0;
}
