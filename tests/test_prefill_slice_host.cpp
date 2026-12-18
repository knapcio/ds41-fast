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

static int popcount(uint32_t v) { int n = 0; for (; v; v &= v - 1) ++n; return n; }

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

// Largest pause seen by a resident stream if the model is right.
static double worst_gap(const ps::CostModel& c, uint32_t cuts, int rows, bool fin) {
    double acc = 0, worst = 0;
    for (int l = 0; l <= 20; ++l) {
        if (ps::cut_before(cuts, l)) { worst = std::max(worst, acc); acc = 0; }
        acc += l < 20 ? c.layer_ms(rows) : (fin ? c.tail_ms : 0.1 * c.layer_ms(rows));
    }
    return std::max(worst, acc) + c.overhead_ms + c.decode_ms;
}

static void test_policy() {
    ps::Config cfg{};
    CHECK(!cfg.enabled && ps::plan_cuts(cfg, {}, 0, 16384, true, 4) == 0u); // default off
    cfg.enabled = true;
    ps::CostModel cost{};
    // Solo prefill and short chunks are never sliced.
    for (int rows : {2048, 4096, 8192, 16384}) CHECK(ps::plan_cuts(cfg, cost, 0, rows, true, 0) == 0u);
    CHECK(ps::plan_cuts(cfg, cost, 0, 2047, true, 4) == 0u);
    CHECK(ps::plan_cuts(cfg, cost, 0, 2048, false, 4) == 0u); // 7 ms per layer: already under the target
    ps::Config off = cfg;
    off.enabled = false;
    CHECK(ps::plan_cuts(off, cost, 0, 16384, true, 4) == 0u);

    for (double layer : {20.0, 40.0, 55.0, 70.0, 120.0, 300.0}) {
        for (int gap : {120, 200, 250, 300, 600}) {
            for (int rows : {4096, 8192, 16384}) {
                for (bool fin : {false, true}) {
                    cost.layer_ms_16k = layer;
                    cfg.gap_ms = gap;
                    const uint32_t cuts = ps::plan_cuts(cfg, cost, 0, rows, fin, 1);
                    CHECK(ps::valid_mask(cuts));
                    // The gap meets the target unless one indivisible piece is already longer.
                    const double piece = std::max(2 * cost.layer_ms(rows), fin ? cost.tail_ms : 0.0);
                    const double floor = piece + cost.overhead_ms + cost.decode_ms;
                    CHECK(worst_gap(cost, cuts, rows, fin) <= std::max(double(gap), floor) + 1e-6);
                    // Re-planning at every suspension keeps the property and only looks ahead.
                    for (int l = 2; l <= 20; ++l) {
                        if (!ps::cut_before(cuts, l)) continue;
                        const uint32_t rest = ps::plan_cuts(cfg, cost, l, rows, fin, 1);
                        CHECK(rest == ps::cuts_after(rest, l));
                        CHECK(ps::plan_cuts(cfg, cost, l, rows, fin, 0) == 0u); // decoders gone: run on
                    }
                }
            }
        }
    }
    cost = {};
    cfg = {};
    cfg.enabled = true;
    const uint32_t def = ps::plan_cuts(cfg, cost, 0, 16384, false, 1);
    std::printf("default 16K plan: mask=0x%x slices=%d worst_gap=%.0f ms\n", def, popcount(def) + 1,
                worst_gap(cost, def, 16384, false));
    CHECK(popcount(def) >= 4 && worst_gap(cost, def, 16384, false) <= 250.0);

    cfg.force_mask = ps::kCutMaskAll;
    CHECK(ps::plan_cuts(cfg, cost, 0, 4096, true, 0) == ps::kCutMaskAll);
    CHECK(ps::plan_cuts(cfg, cost, 7, 4096, true, 0) == ps::cuts_after(ps::kCutMaskAll, 7));
}

static void test_turns() {
    ps::Config cfg{};
    ps::CostModel cost{};
    CHECK(ps::decode_turns(cfg, cost, 200, 0, false) == 0);
    CHECK(ps::decode_turns(cfg, cost, 0, 1, false) == 1);
    CHECK(ps::decode_turns(cfg, cost, 5000, 8, true) == 1);
    int prev = 0;
    for (int d = 1; d <= 32; ++d) {
        const int n = ps::decode_turns(cfg, cost, 220, d, false);
        CHECK(n >= 1 && n <= cfg.max_turns && n >= prev);
        prev = n;
    }
    prev = 0;
    for (int ms = 0; ms <= 1000; ms += 50) {
        const int n = ps::decode_turns(cfg, cost, ms, 1, false);
        CHECK(n >= prev);
        prev = n;
    }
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
            const bool fin = done + rows == prompt;
            int decoders = int(rnd() % 5);
            uint32_t cuts = ps::plan_cuts(cfg, cost, 0, rows, fin, decoders);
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
                cuts = ps::plan_cuts(cfg, cost, last, rows, fin, decoders);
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
    test_policy();
    test_turns();
    test_cost();
    test_coroutine();
    test_lockstep();
    std::puts("PASS prefill slice host");
    return 0;
}
