// Host tests for layer-sliced prefill scheduling (include/ds41_prefill_slice.hpp).
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_slice.hpp"
#include "ds41_sched.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace ps = ds41::prefill_slice;


static void test_masks() {
    CHECK(ps::valid_mask(0u) && ps::valid_mask(ps::kCutMaskAll));
    CHECK(!ps::valid_mask(1u) && !ps::valid_mask(2u) && !ps::valid_mask(1u << 21));
    for (int l = -1; l <= 40; ++l) CHECK(ps::cut_before(ps::kCutMaskAll, l) == (l >= 2 && l <= 20));
    for (int at = 0; at <= 20; ++at) {
        const uint32_t rest = ps::cuts_after(ps::kCutMaskAll, at);
        CHECK(ps::valid_mask(rest));
        for (int l = 2; l <= 20; ++l) CHECK(ps::cut_before(rest, l) == (l > at));
    }
}

static void test_parking() {
    CHECK(ps::parking_fits(16384, 16384));
    CHECK(ps::parking_fits(8192, 8192));
    CHECK(ps::parking_fits(2048, 16384));
    CHECK(!ps::parking_fits(4096, 4096)); // falls back to an unsliced chunk
    CHECK(!ps::parking_fits(1024, 1024) && !ps::parking_fits(0, 16384) && !ps::parking_fits(16385, 16384));
}

static void test_overlap() {
    const size_t row = ps::kH4RowBytes, f = ps::kForeignRows;
    CHECK(ps::overlap_bytes(0, 4096 * row, row) == f * row);                 // rank 0, 16K chunk
    for (size_t r = 1; r < 4; ++r) CHECK(ps::overlap_bytes(r * 4096 * row, 4096 * row, row) == 0); // disjoint
    CHECK(ps::overlap_bytes(512 * row, 512 * row, row) == 128 * row);        // rank 1, 2K chunk: partial
    CHECK(ps::overlap_bytes(0, 100, row) == 100);
    CHECK(ps::overlap_bytes(0, 4096 * row, 0) == 0);                         // prefill-only buffer
}

static void test_policy() {
    ps::Config cfg{};
    ps::CostModel cost{};
    CHECK(!cfg.enabled && ps::plan_cut(cfg, cost, 0, {16384, true, true, 0}, 4, 0.0) == 0u); // default off
    cfg.enabled = true;
    const ps::Chunk big{16384, false, false, 50000};
    // Nobody decoding, a short chunk, or enough reserve: no cut.
    CHECK(ps::plan_cut(cfg, cost, 0, big, 0, 0.0) == 0u);
    CHECK(ps::plan_cut(cfg, cost, 0, {2047, true, true, 0}, 4, 0.0) == 0u);
    CHECK(ps::plan_cut(cfg, cost, 0, big, 1, 1400.0) == 0u);
    CHECK(ps::defer_decode(cost, 0, big, 1400.0) && !ps::hold_for_decode(cost, 0, big, 1400.0, 0));
    // No reserve: decode first, twice at most, then prefill advances by one piece.
    CHECK(ps::hold_for_decode(cost, 5, big, 20.0, 0) && ps::hold_for_decode(cost, 5, big, 20.0, 1));
    CHECK(!ps::hold_for_decode(cost, 5, big, 20.0, 2) && !ps::defer_decode(cost, 5, big, 20.0));
    CHECK(ps::plan_cut(cfg, cost, 5, big, 1, 0.0) == 1u << 6);
    CHECK(ps::plan_cut(cfg, cost, 0, big, 1, -100.0) == 1u << ps::kMinCutLayer);

    for (double layer : {20.0, 55.0, 70.0, 120.0}) for (int rows : {2048, 4096, 8192, 16384})
    for (bool first : {false, true}) for (bool last : {false, true}) {
        cost.layer_ms_16k = layer;
        const ps::Chunk k{rows, first, last, last ? 0 : 30000};
        for (int at = 0; at <= 20; at = at ? at + 1 : 2) {
            int prev = 0;
            for (double slack = 0; slack <= 4000; slack += 50) {
                const uint32_t m = ps::plan_cut(cfg, cost, at, k, 1, slack);
                CHECK(ps::valid_mask(m) && (m & (m - 1)) == 0u && m == ps::cuts_after(m, at));
                int to = 21;
                double ms = ps::piece_ms(cost, at, k);
                if (m) { to = 0; while (!((m >> to) & 1u)) ++to; }
                for (int l = at ? at + 1 : 2; l < to && l <= 20; ++l) ms += ps::piece_ms(cost, l, k);
                // The slice fits the budget unless it is the single smallest piece, and more reserve
                // never shortens it.
                CHECK(ms <= ps::prefill_budget_ms(cost, slack) + 1e-6 || to == (at ? at + 1 : 2) || at == 20);
                CHECK(to >= prev);
                prev = to;
            }
            CHECK(prev == 21);
        }
    }
    cost = {};
    // Grace: a prompt that is over soon enough is left alone; a long one never qualifies.
    const ps::Chunk small{4117, true, true, 0};
    CHECK(cfg.grace_ms == 600);
    cfg.grace_ms = 0;
    CHECK(!ps::in_grace(cfg, cost, 0, small, 0.0));
    cfg.grace_ms = 600;
    CHECK(ps::in_grace(cfg, cost, 0, small, 0.0) && !ps::in_grace(cfg, cost, 0, small, 400.0));
    CHECK(!ps::in_grace(cfg, cost, 0, big, 0.0) && !ps::in_grace(cfg, cost, 0, {8192, true, true, 0}, 0.0));

    cfg.force_mask = ps::kCutMaskAll;
    CHECK(ps::plan_cut(cfg, cost, 0, small, 0, 1e9) == ps::kCutMaskAll);
    CHECK(ps::plan_cut(cfg, cost, 7, small, 0, 1e9) == ps::cuts_after(ps::kCutMaskAll, 7));
}

static void test_cost() {
    ps::CostModel c{};
    for (int i = 0; i < 50; ++i) c.note_slice(8192, 4, 4 * 20.0);
    CHECK(std::abs(c.layer_ms(8192) - 20.0) < 0.1);
    const double before = c.layer_ms_16k;
    c.note_slice(8192, 4, 1e6); // one stall
    CHECK(c.layer_ms_16k <= before * 1.61);
    c.note_slice(0, 4, 10);
    c.note_slice(8192, 0, 10);
    c.note_slice(8192, 4, -1);
    CHECK(c.layer_ms_16k <= before * 1.61);
}

struct Guard { int& n; ~Guard() { ++n; } };

static void test_coroutine() {
    ps::Coroutine co;
    std::string order;
    int guards = 0;
    for (int round = 0; round < 3; ++round) { // the stack is reused
        order.clear();
        std::vector<int> local_seen;
        auto st = co.start([&] {
            Guard g{guards};
            std::vector<int> local(1000, 7);
            for (int i = 0; i < 3; ++i) {
                order += char('a' + i);
                local[size_t(i)] = i;
                if (!co.yield()) return false;
            }
            local_seen = local;
            return true;
        });
        int decodes = 0;
        while (st == ps::Coroutine::State::Suspended) {
            CHECK(co.suspended());
            order += '.';
            ++decodes;
            st = co.resume();
        }
        CHECK(st == ps::Coroutine::State::Done && co.result() && decodes == 3 && order == "a.b.c.");
        CHECK(local_seen.size() == 1000 && local_seen[2] == 2 && local_seen[999] == 7);
        CHECK(guards == round + 1);
    }
    // A body that never yields is a plain call; a failing one reports false.
    CHECK(co.start([] { return false; }) == ps::Coroutine::State::Done && !co.result());
    // Abort unwinds the body through its guards.
    guards = 0;
    bool after = false;
    CHECK(co.start([&] { Guard g{guards}; if (!co.yield()) return false; after = true; return true; }) ==
          ps::Coroutine::State::Suspended);
    co.abort();
    CHECK(!co.suspended() && !co.result() && guards == 1 && !after);
    co.abort();
    // Exceptions reach the caller, also after a suspension.
    bool caught = false;
    CHECK(co.start([&]() -> bool { (void)co.yield(); throw std::runtime_error("x"); }) ==
          ps::Coroutine::State::Suspended);
    try { (void)co.resume(); } catch (const std::runtime_error&) { caught = true; }
    CHECK(caught && !co.suspended() && !co.result());
    {
        ps::Coroutine dropped; // destruction while suspended
        (void)dropped.start([&] { Guard g{guards}; return dropped.yield(); });
        CHECK(dropped.suspended());
    }
    CHECK(guards == 2);
}

// Lockstep model: rank 0 plans with noisy timings and changing decoder counts, three workers only
// follow the masks on the wire. Every rank must stop at the same layers, run each layer once and
// in order, and the chunk boundaries must equal those of an unsliced run.
struct Rank {
    ps::Coroutine co;
    uint32_t cuts = 0;
    int at = 0;
    std::vector<int> layers;
    ps::Coroutine::State forward(uint32_t c) {
        cuts = c;
        layers.clear();
        return co.start([this] {
            for (int l = 0; l < 40; ++l) {
                if (ps::cut_before(cuts, l)) {
                    at = l;
                    if (!co.yield()) return false;
                }
                layers.push_back(l);
            }
            return true;
        });
    }
    ps::Coroutine::State resume(uint32_t c) { cuts = c; return co.resume(); }
};

static uint32_t rng_state = 12345;
static uint32_t rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

static void test_lockstep() {
    ps::Config cfg{};
    cfg.enabled = true;
    int suspensions = 0;
    for (int trial = 0; trial < 400; ++trial) {
        ps::CostModel cost{};
        const int prompt = 2000 + int(rnd() % 200000);
        std::vector<int> reference, sliced;
        for (int done = 0; done < prompt;) {
            const auto p = ds41::plan_interleaved_prefill({{1, prompt - done, prompt, 0}}, 16384, 512, 16);
            reference.push_back(p[0].chunk_tokens);
            done += p[0].chunk_tokens;
        }
        Rank ranks[4];
        for (int done = 0; done < prompt;) {
            const int rows = ds41::plan_interleaved_prefill({{1, prompt - done, prompt, 0}}, 16384, 512, 16)[0].chunk_tokens;
            const ps::Chunk k{rows, done == 0, done + rows == prompt, prompt - done - rows};
            int decoders = int(rnd() % 5);
            uint32_t cuts = ps::plan_cut(cfg, cost, 0, k, decoders, double(rnd() % 1500));
            ps::Coroutine::State st[4];
            for (int r = 0; r < 4; ++r) st[r] = ranks[r].forward(cuts);
            int last = 0;
            while (st[0] == ps::Coroutine::State::Suspended) {
                ++suspensions;
                for (int r = 1; r < 4; ++r) CHECK(st[r] == st[0] && ranks[r].at == ranks[0].at);
                CHECK(ranks[0].at > last);
                cost.note_slice(rows, ranks[0].at - last, 10.0 + double(rnd() % 400));
                last = ranks[0].at;
                decoders = int(rnd() % 5);
                cuts = ps::plan_cut(cfg, cost, last, k, decoders, double(rnd() % 1500));
                for (int r = 0; r < 4; ++r) st[r] = ranks[r].resume(cuts);
            }
            for (auto& r : ranks) {
                CHECK(r.co.result() && r.layers.size() == 40);
                for (int l = 0; l < 40; ++l) CHECK(r.layers[size_t(l)] == l);
            }
            sliced.push_back(rows);
            done += rows;
        }
        CHECK(sliced == reference);
    }
    CHECK(suspensions > 1000);
    std::printf("lockstep: %d suspensions, 4 ranks identical\n", suspensions);
}

int main() {
    test_masks();
    test_parking();
    test_overlap();
    test_policy();
    test_cost();
    test_coroutine();
    test_lockstep();
    std::puts("PASS prefill slice host");
    return 0;
}
