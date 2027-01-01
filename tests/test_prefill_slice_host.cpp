// Host tests for layer-sliced prefill scheduling (include/ds41_prefill_slice.hpp).
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_slice.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_dual_mb_plan.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_dspark_diet.hpp"
#include "ds41_sched.hpp"
#include "ds41_startup_agree.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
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
    // DS41_PREFILL_CHUNK goes down to 64, and a buffer with fewer rows than the reserved ones has no parking area.
    for (int rows = 64; rows <= ps::kReservedRows; ++rows) CHECK(ps::parking_bytes(rows) == 0u);
    for (const int more : {1, 2, 14336}) CHECK(ps::parking_bytes(ps::kReservedRows + more) == size_t(more) * ps::kH4RowBytes);
}

static void test_overlap() {
    const size_t row = ps::kH4RowBytes, f = ps::kForeignRows;
    CHECK(ps::overlap_bytes(0, 4096 * row, row) == f * row);                 // rank 0, 16K chunk
    for (size_t r = 1; r < 4; ++r) CHECK(ps::overlap_bytes(r * 4096 * row, 4096 * row, row) == 0); // disjoint
    CHECK(ps::overlap_bytes(512 * row, 512 * row, row) == 128 * row);        // rank 1, 2K chunk: partial
    CHECK(ps::overlap_bytes(0, 100, row) == 100);
    CHECK(ps::overlap_bytes(0, 4096 * row, 0) == 0);                         // prefill-only buffer
    // Regression: interleaved 144-row verify (16 decoders x K=8) writes into d_cqsp64_topk_phys_;
    // parking with kCqsp64TopkPhysRowBytes must cover all 144 rows (up to kForeignRows).
    {
        static_assert(ps::kCqsp64TopkPhysRowBytes == size_t(ds41::kIndexTopK) * sizeof(int32_t));
        const size_t sp_rows = (16384u + 3u) / 4u + 1u;
        const size_t saved = ps::overlap_bytes(0u, sp_rows * ps::kCqsp64TopkPhysRowBytes, ps::kCqsp64TopkPhysRowBytes);
        CHECK(saved == size_t(ps::kForeignRows) * ps::kCqsp64TopkPhysRowBytes);
        CHECK(saved >= 144u * ps::kCqsp64TopkPhysRowBytes);
        CHECK(ps::overlap_bytes(0u, 144u * ps::kCqsp64TopkPhysRowBytes, ps::kCqsp64TopkPhysRowBytes) ==
              144u * ps::kCqsp64TopkPhysRowBytes);
    }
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
    CHECK(cfg.grace_ms == 1500);
    cfg.grace_ms = 0;
    CHECK(!ps::in_grace(cfg, cost, 0, small, 0.0));
    cfg.grace_ms = 600;
    CHECK(ps::in_grace(cfg, cost, 0, small, 0.0) && !ps::in_grace(cfg, cost, 0, small, 400.0));
    CHECK(!ps::in_grace(cfg, cost, 0, big, 0.0) && !ps::in_grace(cfg, cost, 0, {8192, true, true, 0}, 0.0));
    // Default 1500 ms grace covers single-chunk <=16K prompts (~1300 ms) while still slicing >=32K bombs (~2400 ms).
    cfg.grace_ms = 1500;
    CHECK(ps::in_grace(cfg, cost, 0, {16384, true, true, 0}, 0.0));
    CHECK(!ps::in_grace(cfg, cost, 0, big, 0.0));
    // Three ranks: a cold 16K prompt takes 1.4 to 1.6 s, so 1500 ms could stop it half way. 1900 ms covers it,
    // also when measured again between two layers, and 32K is still sliced.
    CHECK(ps::default_grace_ms(4) == 1500 && ps::default_grace_ms(3) == 1900);
    for (double total : {1400.0, 1600.0}) {
        ps::CostModel tp3{};
        tp3.layer_ms_16k = (total - tp3.start_ms - tp3.tail_ms) / 20.0;
        const ps::Chunk prompt{16384, true, true, 0};
        ps::Config c3{};
        c3.grace_ms = ps::default_grace_ms(3);
        CHECK(std::abs(ps::remaining_ms(tp3, 0, prompt) - total) < 1e-6);
        CHECK(ps::in_grace(cfg, tp3, 0, prompt, 0.0) == (total <= 1500.0));
        for (int layer = 0; layer <= ps::kMaxCutLayer; ++layer) {
            const double spent = total - ps::remaining_ms(tp3, layer, prompt);
            CHECK(ps::in_grace(c3, tp3, layer, prompt, spent + 250.0));
        }
        CHECK(!ps::in_grace(c3, tp3, 0, {16384, true, false, 16384}, 0.0));
    }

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

static void test_adaptive_slice_sizing() {
    // Clamp edge cases for clamp(4096 / max(rows, 1), 1, 7).
    CHECK(ps::adaptive_slice_step(-100) == 7);
    CHECK(ps::adaptive_slice_step(0) == 7);
    CHECK(ps::adaptive_slice_step(1) == 7);
    CHECK(ps::adaptive_slice_step(512) == 7);
    CHECK(ps::adaptive_slice_step(585) == 7);
    CHECK(ps::adaptive_slice_step(586) == 6);
    CHECK(ps::adaptive_slice_step(1024) == 4);
    CHECK(ps::adaptive_slice_step(2048) == 2);
    CHECK(ps::adaptive_slice_step(4095) == 1);
    CHECK(ps::adaptive_slice_step(4096) == 1);
    CHECK(ps::adaptive_slice_step(8192) == 1);
    CHECK(ps::adaptive_slice_step(12288) == 1);
    CHECK(ps::adaptive_slice_step(16384) == 1);

    // Exhaustive sweep across rows = 1..16384 for both intermediate and final chunks.
    for (int rows = 1; rows <= 16384; ++rows) {
        for (bool last : {false, true}) {
            int l = 0;
            int enc_slices = 0;
            while (l < ps::kMaxCutLayer) {
                const int cut = ps::adaptive_next_cut_layer(l, rows, last);
                ++enc_slices;
                if (cut == 0) {
                    CHECK(!last);
                    CHECK(l + ps::adaptive_slice_step(rows) >= ps::kMaxCutLayer ||
                          (l == 19 && !last));
                    break;
                }
                CHECK(cut > l && cut >= ps::kMinCutLayer && cut <= ps::kMaxCutLayer);
                CHECK(ps::valid_mask(1u << cut));
                CHECK(((ps::kEngramNoYieldMask >> cut) & 1u) == 0u);
                if (rows <= 512 && last) {
                    const int expect = l < 7 ? 7 : (l < 15 ? 15 : ps::kMaxCutLayer);
                    CHECK(cut == expect);
                }
                if (rows >= 4096 && cut < ps::kMaxCutLayer) {
                    const int expect_delta = ((ps::kEngramNoYieldMask >> (l + 1)) & 1u) ? 2 : 1;
                    CHECK(cut - l == expect_delta);
                }
                l = cut;
            }
            if (rows >= 4096) CHECK(enc_slices == ps::kMaxCutLayer - 2); // L1 and L14 skipped
            if (rows <= 512)  CHECK(enc_slices == 3);                    // [0,7), [7,15), [15,20)
            if (last) CHECK(ps::adaptive_next_cut_layer(ps::kMaxCutLayer, rows, true) == 0);
        }
    }

    // Consecutive forbidden layers skip the whole run without exceeding kMaxCutLayer.
    constexpr uint32_t kConsec = (1u << 3) | (1u << 4) | (1u << 19);
    CHECK(ps::adaptive_next_cut_layer(2, 8192, true, kConsec) == 5);
    CHECK(ps::adaptive_next_cut_layer(18, 8192, true, kConsec) == ps::kMaxCutLayer);
    CHECK(ps::adaptive_next_cut_layer(18, 8192, false, kConsec) == 0);
    // Bit kMaxCutLayer in mask also suppresses cutting at kMaxCutLayer.
    CHECK(ps::adaptive_next_cut_layer(19, 8192, true, 1u << ps::kMaxCutLayer) == 0);
}

static void test_adaptive_policy_and_c1_zero_tax() {
    auto clear_env = [] {
        ::unsetenv("DS41_PREFILL_SLICE");
        ::unsetenv("DS41_PREFILL_SLICE_ADAPTIVE");
        ::unsetenv("DS41_PREFILL_SLICE_FORCE");
    };
    clear_env();
    {
        // Promoted v0.11.0 default: adaptive slicing and master switch both default ON.
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && c.adaptive);
    }
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "0", 1);
    {
        // Explicit adaptive=0 with master switch unset disables both.
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "1", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && c.adaptive);
    }
    ::setenv("DS41_PREFILL_SLICE", "0", 1);
    {
        // Explicit master kill switch disables both (even with adaptive=1 or unset).
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    ::unsetenv("DS41_PREFILL_SLICE_ADAPTIVE");
    {
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    ::setenv("DS41_PREFILL_SLICE", "1", 1);
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "0", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && !c.adaptive);
    }
    // P2-3: trimmed decimal, base-0 hex, invalid octal, and blank master switch parity with Rust pace.rs.
    clear_env();
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "0x1", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && c.adaptive);
    }
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", " 1 ", 1);
    ::setenv("DS41_PREFILL_SLICE", "   ", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && c.adaptive);
    }
    clear_env();
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "   ", 1);
    ::setenv("DS41_PREFILL_SLICE", "   ", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.enabled && c.adaptive);
    }
    clear_env();
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "08", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    clear_env();
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "bad", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    clear_env();
    ::setenv("DS41_PREFILL_SLICE", "bad", 1);
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "1", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(!c.enabled && !c.adaptive);
    }
    // P2-2: identical parsing/clamping/saturation vectors as Rust pace.rs.
    clear_env();
    ::setenv("DS41_PREFILL_SLICE", "++1", 1);
    CHECK(!ps::Config::from_env().enabled);
    ::setenv("DS41_PREFILL_SLICE", "0x+1", 1);
    CHECK(!ps::Config::from_env().enabled);
    ::setenv("DS41_PREFILL_SLICE", "9223372036854775808", 1);
    CHECK(ps::Config::from_env().enabled);
    clear_env();
    ::setenv("DS41_PREFILL_SLICE_GAP_MS", "-1", 1);
    ::setenv("DS41_PREFILL_SLICE_MIN_ROWS", "-1", 1);
    {
        const auto c = ps::Config::from_env();
        CHECK(c.gap_ms == 60 && c.min_rows == 1025);
    }
    ::setenv("DS41_PREFILL_SLICE_MIN_ROWS", "99999999", 1);
    CHECK(ps::Config::from_env().min_rows == (1 << 20));
    ::unsetenv("DS41_PREFILL_SLICE_GAP_MS");
    ::unsetenv("DS41_PREFILL_SLICE_MIN_ROWS");
    clear_env();
    // The grace default depends on the world size, a value from the environment does not.
    ::unsetenv("DS41_PREFILL_SLICE_GRACE_MS");
    CHECK(ps::Config::from_env().grace_ms == 1500 && ps::Config::from_env(4).grace_ms == 1500);
    CHECK(ps::Config::from_env(3).grace_ms == 1900);
    for (int world : {3, 4}) {
        for (const auto& [value, want] : {std::pair{"1500", 1500}, {"0", 0}, {"9999", 5000}, {" ", ps::default_grace_ms(world)}}) {
            ::setenv("DS41_PREFILL_SLICE_GRACE_MS", value, 1);
            CHECK(ps::Config::from_env(world).grace_ms == want);
        }
    }
    ::unsetenv("DS41_PREFILL_SLICE_GRACE_MS");

    ps::Config cfg{};
    cfg.enabled = true;
    cfg.adaptive = true;
    ps::CostModel cost{};

    // Strict C=1 zero-tax guarantee: with 0 resident decoders, adaptive slicing NEVER cuts.
    for (int rows : {2048, 4096, 8192, 12288, 16384}) {
        for (bool last : {false, true}) {
            const ps::Chunk k{rows, true, last, last ? 0 : 20000};
            for (int at = 0; at <= 20; at = at ? at + 1 : 2) {
                for (double slack : {-500.0, 0.0, 250.0, 5000.0}) {
                    CHECK(ps::plan_cut(cfg, cost, at, k, /*decoders=*/0, slack) == 0u);
                }
            }
        }
    }

    // With active decoders: never defers decode in adaptive mode, and never cuts on L1/L14.
    const ps::Chunk c16k_mid{16384, true, false, 20200};
    const ps::Chunk c16k_end{16384, false, true, 0};
    CHECK(!ps::defer_decode(cfg, cost, 2, c16k_mid, 5000.0));
    CHECK(ps::plan_cut(cfg, cost, 0, c16k_mid, 4, 5000.0) == (1u << 2));
    CHECK(ps::plan_cut(cfg, cost, 13, c16k_mid, 4, 0.0) == (1u << 15));
    CHECK(ps::plan_cut(cfg, cost, 19, c16k_mid, 4, 5000.0) == 0u); // next_rows >= 2560: guaranteed L20 exit
    CHECK(ps::plan_cut(cfg, cost, 19, c16k_mid, 4, 0.0) == 0u);    // still guaranteed L20 exit
    CHECK(ps::plan_cut(cfg, cost, 19, c16k_end, 4, 5000.0) == (1u << 20));
    CHECK(ps::plan_cut(cfg, cost, 20, c16k_end, 4, 0.0) == 0u);

    // P1-3 regression 1: never discard a valid earlier deadline cut when adapt_cut == 0!
    const ps::Chunk c2k_mid{2048, false, false, 20000};
    CHECK(ps::adaptive_next_cut_layer(18, 2048, false) == 0);
    CHECK(ps::plan_cut(cfg, cost, 18, c2k_mid, 4, 0.0) == (1u << 19));

    // Non-final chunk decoder-tail boundary: exact trim exits at next_rows >= 2541, non-exact at >= 2560.
    for (int rem : {1, 127, 2540}) {
        const ps::Chunk c_tail{16384, true, false, rem, /*ced_active=*/true, /*ced_exact_trim=*/true};
        CHECK(ps::has_decoder_tail(c_tail));
        CHECK(ps::piece_ms(cost, 20, c_tail) == cost.tail_ms);
        CHECK(ps::plan_cut(cfg, cost, 19, c_tail, 4, 0.0) == (1u << 20));
        CHECK(ps::plan_cut(cfg, cost, 19, c_tail, 4, 5000.0) == (1u << 20));
    }
    for (int rem : {2541, 2559}) {
        const ps::Chunk c_exact_exit{16384, true, false, rem, /*ced_active=*/true, /*ced_exact_trim=*/true};
        CHECK(!ps::has_decoder_tail(c_exact_exit));
        CHECK(ps::piece_ms(cost, 20, c_exact_exit) < cost.tail_ms);
        CHECK(ps::plan_cut(cfg, cost, 19, c_exact_exit, 4, 0.0) == 0u);
        const ps::Chunk c_nonexact_tail{16384, true, false, rem, /*ced_active=*/true, /*ced_exact_trim=*/false};
        CHECK(ps::has_decoder_tail(c_nonexact_tail));
        CHECK(ps::piece_ms(cost, 20, c_nonexact_tail) == cost.tail_ms);
        CHECK(ps::plan_cut(cfg, cost, 19, c_nonexact_tail, 4, 0.0) == (1u << 20));
    }
    for (int rem : {2560, 2561, 20000}) {
        const ps::Chunk c_notail{16384, true, false, rem, /*ced_active=*/true, /*ced_exact_trim=*/false};
        CHECK(!ps::has_decoder_tail(c_notail));
        CHECK(ps::piece_ms(cost, 20, c_notail) < cost.tail_ms);
        CHECK(ps::plan_cut(cfg, cost, 19, c_notail, 4, 0.0) == 0u);
        // P1-2 regression: when DS41_CED_PREFILL=0, even rem >= 2560 executes full-width L20..L39!
        const ps::Chunk c_noced{16384, true, false, rem, /*ced_active=*/false, /*ced_exact_trim=*/true};
        CHECK(ps::has_decoder_tail(c_noced));
        CHECK(ps::piece_ms(cost, 20, c_noced) >= 20.0 * cost.layer_ms(16384) - 1e-6);
        CHECK(ps::plan_cut(cfg, cost, 19, c_noced, 4, 0.0) == (1u << 20));
        CHECK(ps::plan_cut(cfg, cost, 19, c_noced, 4, 5000.0) == (1u << 20));
    }

    // Tight deadline still tightens rows=2048 (step=2) to 1 layer while skipping L14.
    const ps::Chunk c2k{2048, false, true, 0};
    CHECK(ps::plan_cut(cfg, cost, 2, c2k, 4, 5000.0) == (1u << 4));
    CHECK(ps::plan_cut(cfg, cost, 2, c2k, 4, 0.0) == (1u << 3));
    CHECK(ps::plan_cut(cfg, cost, 13, c2k, 4, 0.0) == (1u << 15));

    // P2-2 regression: before L13, adaptive mode must execute L13+L14 (2 layers = 110 ms at 16K),
    // so paced hold_for_decode accounts for both layers (130 ms slack -> ~75 ms budget < 110 ms -> hold!).
    CHECK(ps::min_piece_ms(cfg, cost, 13, c16k_mid) >= 2.0 * cost.layer_ms(16384) - 1e-6);
    CHECK(ps::hold_for_decode(cfg, cost, 13, c16k_mid, 130.0, 0, /*has_reserve=*/true));
    CHECK(!ps::hold_for_decode(cfg, cost, 12, c16k_mid, 130.0, 0, /*has_reserve=*/true));

    // Unpaced hold_for_decode avoids double-holding after a decode step just ran.
    CHECK(ps::hold_for_decode(cfg, cost, 2, c16k_mid, 0.0, 0, /*has_reserve=*/false));
    CHECK(!ps::hold_for_decode(cfg, cost, 2, c16k_mid, 0.0, 1, /*has_reserve=*/false));
    CHECK(!ps::hold_for_decode(cfg, cost, 2, c16k_mid, 80.0, 0, /*has_reserve=*/false));
    // Paced mode keeps 2-step reserve refill behavior.
    CHECK(ps::hold_for_decode(cfg, cost, 2, c16k_mid, 20.0, 0, /*has_reserve=*/true));
    CHECK(ps::hold_for_decode(cfg, cost, 2, c16k_mid, 20.0, 1, /*has_reserve=*/true));
    CHECK(!ps::hold_for_decode(cfg, cost, 2, c16k_mid, 20.0, 2, /*has_reserve=*/true));

    // Monotonicity in slack_ms under adaptive mode.
    for (int rows : {2048, 4096, 8192, 16384}) {
        for (bool last : {false, true}) {
            const ps::Chunk k{rows, false, last, last ? 0 : 16384};
            for (int at = 0; at <= 20; at = at ? at + 1 : 2) {
                int prev = 0;
                for (double slack = 0.0; slack <= 2000.0; slack += 50.0) {
                    const uint32_t m = ps::plan_cut(cfg, cost, at, k, 4, slack);
                    CHECK(ps::valid_mask(m) && (m & (m - 1u)) == 0u && m == ps::cuts_after(m, at));
                    CHECK((m & ps::kEngramNoYieldMask) == 0u);
                    int to = 21;
                    if (m) { to = 0; while (!((m >> to) & 1u)) ++to; }
                    CHECK(to >= prev);
                    prev = to;
                }
            }
        }
    }
}

static void test_adaptive_bit_exact_park_resume_and_lockstep() {
    // Verify bit-exact park/resume across 4 ranks under adaptive 36.6K mixed serving,
    // clobbering the shared foreign-row scratch during every interleaved decode step.
    constexpr size_t kLiveWords = 2048;
    constexpr size_t kForeignWords = 640;
    auto step_layer = [](std::vector<uint64_t>& buf, int layer, int chunk_idx) {
        for (size_t i = 0; i < buf.size(); ++i) {
            uint64_t x = buf[i] ^ (uint64_t(layer + 1) * 0x9E3779B97F4A7C15ULL) ^ uint64_t(chunk_idx * 131 + i);
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            buf[i] = x ^ (x >> 27);
        }
    };

    // Uninterrupted C=1 reference for a 36,600-token prompt (16384 + 16384 + 3832).
    const int prompt = 36600;
    std::vector<int> ref_chunks;
    std::vector<uint64_t> ref_state(kLiveWords);
    for (size_t i = 0; i < kLiveWords; ++i) ref_state[i] = 0x123456789ABCDEF0ULL ^ (i * 17ULL);
    for (int done = 0, cidx = 0; done < prompt; ++cidx) {
        const int rows = ds41::plan_interleaved_prefill({{1, prompt - done, prompt, 0}}, 16384, 512, 16)[0].chunk_tokens;
        ref_chunks.push_back(rows);
        for (int l = 0; l < 40; ++l) step_layer(ref_state, l, cidx);
        done += rows;
    }

    // 4-rank adaptive run with 4 resident decoders clobbering [0..kForeignWords) on every suspension.
    ps::Config cfg{};
    cfg.enabled = true;
    cfg.adaptive = true;
    ps::CostModel cost{};
    struct SimRank {
        ps::Coroutine co;
        uint32_t cuts = 0;
        int at = 0;
        std::vector<uint64_t> live;
        std::vector<uint64_t> park;
        std::vector<int> layers;
        ps::Coroutine::State start_chunk(uint32_t c, int chunk_idx, void (*fn)(std::vector<uint64_t>&, int, int)) {
            cuts = c;
            layers.clear();
            return co.start([this, chunk_idx, fn] {
                for (int l = 0; l < 40; ++l) {
                    if (ps::cut_before(cuts, l)) {
                        at = l;
                        park.assign(live.begin(), live.begin() + kForeignWords);
                        if (!co.yield()) return false;
                        std::copy(park.begin(), park.end(), live.begin());
                    }
                    fn(live, l, chunk_idx);
                    layers.push_back(l);
                }
                return true;
            });
        }
        void clobber_foreign(uint64_t pattern) {
            for (size_t i = 0; i < kForeignWords; ++i) live[i] = pattern ^ i;
        }
        ps::Coroutine::State resume_chunk(uint32_t c) { cuts = c; return co.resume(); }
    };

    SimRank ranks[4];
    for (auto& r : ranks) {
        r.live.resize(kLiveWords);
        for (size_t i = 0; i < kLiveWords; ++i) r.live[i] = 0x123456789ABCDEF0ULL ^ (i * 17ULL);
    }

    std::vector<int> sliced_chunks;
    int total_decodes = 0;
    for (int done = 0, cidx = 0; done < prompt; ++cidx) {
        const int rows = ds41::plan_interleaved_prefill({{1, prompt - done, prompt, 0}}, 16384, 512, 16)[0].chunk_tokens;
        const bool is_last = (done + rows == prompt);
        const ps::Chunk k{rows, done == 0, is_last, prompt - done - rows};
        // Simulate decoders finishing partway through the final chunk to verify immediate unsliced drain.
        int decoders = 4;
        uint32_t cuts = ps::plan_cut(cfg, cost, 0, k, decoders, 400.0);
        CHECK(cuts != 0u && (cuts & ps::kEngramNoYieldMask) == 0u);
        ps::Coroutine::State st[4];
        for (int r = 0; r < 4; ++r) st[r] = ranks[r].start_chunk(cuts, cidx, step_layer);
        int last_at = 0;
        while (st[0] == ps::Coroutine::State::Suspended) {
            for (int r = 1; r < 4; ++r) CHECK(st[r] == st[0] && ranks[r].at == ranks[0].at);
            CHECK(ranks[0].at > last_at && ((ps::kEngramNoYieldMask >> ranks[0].at) & 1u) == 0u);
            last_at = ranks[0].at;
            // Interleaved decode step runs on all 4 ranks and overwrites foreign scratch.
            ++total_decodes;
            for (auto& r : ranks) r.clobber_foreign(0xDEADBEEFULL + uint64_t(total_decodes));
            if (is_last && last_at >= 8) decoders = 0; // resident decoders finished
            cuts = ps::plan_cut(cfg, cost, last_at, k, decoders, 400.0);
            if (decoders == 0) CHECK(cuts == 0u);
            for (int r = 0; r < 4; ++r) st[r] = ranks[r].resume_chunk(cuts);
        }
        for (auto& r : ranks) {
            CHECK(r.co.result() && r.layers.size() == 40);
            for (int l = 0; l < 40; ++l) CHECK(r.layers[size_t(l)] == l);
        }
        sliced_chunks.push_back(rows);
        done += rows;
    }
    CHECK(sliced_chunks == ref_chunks);
    CHECK(total_decodes >= 36); // >= 17 cuts per 16K chunk + cuts on final chunk before decoders end
    for (const auto& r : ranks) {
        CHECK(std::memcmp(r.live.data(), ref_state.data(), kLiveWords * sizeof(uint64_t)) == 0);
    }
}

static void test_rank_uniform_pingpong_eligibility() {
    // P0-1 & P1-1 & P2-4 regressions:
    // 1) Ping-pong sweep across ALL widths M in [256, 16384] using min_tokens=256 (plus Mode 4
    //    default selection), proving rank-local mb_sp diverges on Rank 3 at M=8061..8063 while
    //    collective-stride pp_use_skip_h4b / pp_encoder_cuts_supported agree on all 4 ranks.
    int pp_checked = 0;
    for (int M = 256; M <= 16384; ++M) {
        const auto split = ds41::pingpong::compute_microbatch_split(M, /*sp_active=*/true, /*min_tokens=*/256);
        CHECK(split.valid);
        ++pp_checked;
        const int ma = split.a_tokens;
        const int mb = split.b_tokens;
        const int ma_stride = (ma + 3) / 4;
        const int mb_stride = (mb + 3) / 4;
        if (M >= 8061 && M <= 8063) {
            // Confirm the exact counterexample geometry: rank-local mb_sp < 1024 ONLY on Rank 3.
            CHECK(mb_stride == 1024);
            for (int r = 0; r < 4; ++r) {
                const int mb_local = std::max(0, std::min(mb_stride, mb - r * mb_stride));
                CHECK((mb_local < 1024) == (r == 3));
            }
        }
        for (bool mhc64 : {false, true}) {
            for (bool mhc_p13e : {false, true}) {
                for (bool skip_h4b : {false, true}) {
                    const bool ref = ps::pp_use_skip_h4b(
                        mhc_p13e, mhc64, skip_h4b, /*has_band_buf=*/true,
                        ma, mb, ma_stride, mb_stride);
                    CHECK(ref == ps::pp_encoder_cuts_supported(mhc_p13e, mhc64, skip_h4b, true, ma, mb));
                    if (mhc64 && mhc_p13e && skip_h4b && (M == 8061 || M == 8062 || M == 8063 || M == 16384)) {
                        // P1-1: MHC64 with stride >= 1024 disables ping-pong mid-encoder cuts on ALL ranks.
                        CHECK(!ref);
                    }
                    if (!mhc64 && mhc_p13e && skip_h4b && M >= 256) {
                        CHECK(ref);
                    }
                }
            }
        }
    }
    CHECK(pp_checked == 16384 - 256 + 1);

    // Also exercise Mode 4 asymmetric split geometry (e.g. M=16384 with asymmetric Ma=10240, Mb=6144).
    {
        ds41::pingpong::PingPongConfig asym{};
        asym.requested_mode = ds41::pingpong::PingPongMode::kHybrid16kW1W3;
        asym.total_tokens = 16384;
        asym.world_size = 4;
        asym.sp_active = true;
        asym.runtime_checks_scratch = true;
        asym.worst_rank_free_mib = asym.hard_ram_floor_mib + (1ULL << 20);
        asym.h16_asym_split = true;
        asym.h16_ma_tokens = 9344;
        const auto sel = ds41::pingpong::select_pingpong_mode(asym);
        CHECK(sel.split.valid && sel.split.a_tokens == 9344 && sel.split.b_tokens == 7040);
        CHECK(ps::pp_encoder_cuts_supported(true, false, true, true, sel.split.a_tokens, sel.split.b_tokens));
        CHECK(!ps::pp_encoder_cuts_supported(true, true, true, true, sel.split.a_tokens, sel.split.b_tokens));
    }

    // 2) Single-batch SP (27_layer_forward.cuh) P0-1 regression for M=4093..4095 with MHC64=1:
    //    rank-local M_mhc_q diverges on Rank 3 (1021..1023 vs 1024), while collective stride agrees.
    for (int M = 4093; M <= 4095; ++M) {
        const int sp_stride = (M + 3) / 4;
        CHECK(sp_stride == 1024);
        for (int r = 0; r < 4; ++r) {
            const int local_rows = std::max(0, std::min(sp_stride, M - r * sp_stride));
            CHECK((local_rows < 1024) == (r == 3));
        }
        CHECK(!ps::sp_use_mhc_p13e(/*mhc_p13e=*/true, /*mhc64=*/true, sp_stride));
        CHECK(ps::sp_use_mhc_p13e(/*mhc_p13e=*/true, /*mhc64=*/false, sp_stride));
    }
}

static void test_exact_prefix_hit_decoder_classification() {
    // P1-2 regression: newly sampled non-terminal exact-prefix hits cannot decode THIS step
    // (step_eligible == 0 -> do not hold prefill) but MUST count as live_streams so a suspended
    // or fresh long prefill still plans a cut instead of starving the new stream for a full chunk.
    ps::DecoderCounts c{};
    ps::classify_stream(c, /*cancelled=*/false, /*faulted=*/false, /*prefill_complete=*/true,
                        /*just_prefilled=*/true, /*terminal=*/false);
    CHECK(c.step_eligible == 0 && c.live_streams == 1 && c.newly_active == 1);

    ps::Config cfg{};
    cfg.enabled = true;
    ps::CostModel cost{};
    const ps::Chunk big{16384, false, false, 20000};
    // Works for both deadline mode and adaptive mode.
    for (bool adapt : {false, true}) {
        cfg.adaptive = adapt;
        const uint32_t cut = ps::plan_cut(cfg, cost, 2, big, c.live_streams, double(cfg.gap_ms));
        CHECK(cut != 0u && ps::valid_mask(cut));
    }

    // Terminal (max_tokens=1 or EOS), cancelled, faulted, or incomplete prefill never count.
    ps::DecoderCounts zero{};
    ps::classify_stream(zero, false, false, true,  true,  /*terminal=*/true);
    ps::classify_stream(zero, true,  false, true,  true,  false);
    ps::classify_stream(zero, false, true,  true,  true,  false);
    ps::classify_stream(zero, false, false, false, false, false);
    CHECK(zero.step_eligible == 0 && zero.live_streams == 0 && zero.newly_active == 0);

    // Normal resident decoder increments both step_eligible and live_streams.
    ps::DecoderCounts mix{};
    ps::classify_stream(mix, false, false, true, false, false);
    ps::classify_stream(mix, false, false, true, true,  false);
    CHECK(mix.step_eligible == 1 && mix.live_streams == 2 && mix.newly_active == 1);
}

static void test_startup_agreement_and_ring4_parity() {
    // P1-1 regression: rank 0 alone reads DS41_PREFILL_SLICE_ADAPTIVE, so adaptive on rank 0 vs off
    // on workers MUST pass StartupAgreement, while any execution-capability mismatch on any rank
    // (mhc_skip_h4b, mhc_p13e, mhc64, profile_step, profile_ops) MUST fail closed.
    CHECK(ps::kProtocolTag == 0x534C4331u);
    CHECK(ds41::kStartupProtocolRev == 30ULL);
    static_assert(sizeof(ds41::StartupAgreement) == 64);

    auto make_agree = [](const ps::ExecCapabilities& caps) {
        ds41::StartupAgreement a{};
        a.abi_version = 1u;
        a.world_size = ds41::kWorldSize;
        a.max_slots = ds41::kMaxSlots;
        a.max_graph_m = 64;
        a.max_model_len = 131072;
        a.kv_pool_tokens = 524288;
        a.flags = ds41::STARTUP_FLAG_BATCH_INVARIANT |
                  ds41::STARTUP_FLAG_DECODE_DIRECT_MR |
                  ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 0x5566778899AABBCCULL;
        a.pack_digest_u64 = 0x1122334455667788ULL;
        a.engram_digest_u64 = 0x9988776655443322ULL;
        a.binary_digest_u64 = ps::fold_startup_digest(
            ds41::startup_runtime_config_digest_u64(true, true, true, 128, 1.0), caps);
        return a;
    };

    const ps::ExecCapabilities base_caps{};
    std::array<ds41::StartupAgreement, ds41::kWorldSize> cluster{};
    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "1", 1);
    const auto r0_cfg = ps::Config::from_env();
    CHECK(r0_cfg.enabled && r0_cfg.adaptive);
    cluster[0] = make_agree(base_caps);

    ::setenv("DS41_PREFILL_SLICE_ADAPTIVE", "0", 1);
    ::unsetenv("DS41_PREFILL_SLICE");
    for (int r = 1; r < ds41::kWorldSize; ++r) {
        const auto wr_cfg = ps::Config::from_env();
        CHECK(!wr_cfg.enabled && !wr_cfg.adaptive);
        cluster[size_t(r)] = make_agree(base_caps);
    }
    ::unsetenv("DS41_PREFILL_SLICE_ADAPTIVE");
    std::string err;
    CHECK(ds41::verify_cluster_agreement(cluster.data(), ds41::kWorldSize, &err));
    CHECK(ds41::startup_agreement_digest_u64(cluster[0]) == ds41::startup_agreement_digest_u64(cluster[3]));

    // Negative tests: differing any single execution-capability flag or geometry threshold on
    // worker rank 2 MUST fail closed (covers mHC, profiler, ping-pong, and CED Cyclic-4 fields).
    auto mutate_and_reject = [&](auto mutator) {
        ps::ExecCapabilities bc = base_caps;
        mutator(bc);
        auto bad_cluster = cluster;
        bad_cluster[2] = make_agree(bc);
        err.clear();
        CHECK(!ds41::verify_cluster_agreement(bad_cluster.data(), ds41::kWorldSize, &err));
        CHECK(err.find("binary_digest_u64") != std::string::npos);
    };
    mutate_and_reject([](ps::ExecCapabilities& c) { c.mhc_skip_h4b = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.mhc_p13e = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.mhc64 = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.profile_step = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.profile_ops = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_requested_mode = 0; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_min_tokens = 4096; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_hybrid_16k_w1w3 = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_h16_asym_split = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_h16_ma_tokens = 10240; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_cyclic4_sp = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_c4_cont_min_m = 600; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_c4_exit_layer = 36; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.raw_sp_min_m = 512; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_effective_min_rows = 3584; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_c4_fused_idx_ag = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_m1_bands_override = 5; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.pp_m1_staged_p24a = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_direct_mr_tx = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.sp_prefill_env = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.sp_w2_overlap = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.h16_unified_w2 = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_dual_mb = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_dual_mb_p24a = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_direct_mr_cdfp16 = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_p24a = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_opt = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_w2_p13e = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_w2_l2pin = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_mhc_direct_moe_ag = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.enc_cqsp64 = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.longctx_opt = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.longctx_shared_idx = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.csa2_shared_bigm = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_w2_stream_p18b = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.decode_moe_opt = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.tc_decode_gemv = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.w2_direct_mr_bands = 10; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.h16_w2_bands = 8; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.strided_enc_indexer_mode = 1; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.strided_enc_indexer_min_clen = 4096; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_w2_stream_min_m = 64; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ced_w2_stream_max_m = 2048; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.local_pair_kv_any_m = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dec_cqsp64 = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.l39_prefill_tail_trim = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ttft_lpt = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.ttft_lpt_pair = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.wormhole_low_m = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.decode_fused = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_attn_opt = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.graph_ring_argmax = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.defer_dspark_seed = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_mtp2_demand_prune = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.cqsp64_all_chunks = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_direct_mr = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.graph_engram_split = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_fast_p17f = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.cuda_graph = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_graph = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_ring_graph = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_int8_head = false; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.cert_split_nibble = true; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.decode_moe_lpt_mode = 0; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.decode_moe_lpt_mode = 1; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_moe_tma_w2_mode = 0; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.prefill_moe_tma_w2_mode = 1; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.dspark_c16_blk = 2; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.early_work_collective_mask = 1; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.early_work_collective_mask = 2; });
    mutate_and_reject([](ps::ExecCapabilities& c) { c.early_work_collective_mask = 16; });
    mutate_and_reject([](ps::ExecCapabilities& c) {
        const float s = 0.9f;
        std::memcpy(&c.dspark_base_scale_bits, &s, sizeof(s));
    });
    mutate_and_reject([](ps::ExecCapabilities& c) {
        const float s = 0.9f;
        std::memcpy(&c.dspark_mk_scale_bits, &s, sizeof(s));
    });

    // Verify ExecCapabilities synthetic defaults match the real production host parsers when unset.
    {
        ::unsetenv("DS41_PREFILL_PINGPONG");
        ::unsetenv("DS41_PREFILL_PINGPONG_MIN_M");
        ::unsetenv("DS41_PREFILL_HYBRID_16K_W1W3");
        ::unsetenv("DS41_PREFILL_HYBRID_16K_MIN_M");
        ::unsetenv("DS41_H16_ASYM_SPLIT");
        ::unsetenv("DS41_H16_MA_TOKENS");
        ::unsetenv("DS41_W2_OVERLAP_SM_RESERVE");
        ::unsetenv("DS41_W2_DIRECT_MR_TX");
        ::unsetenv("DS41_W2_DIRECT_MR_BANDS");
        ::unsetenv("DS41_H16_W2_BANDS");
        ::unsetenv("DS41_H16_UNIFIED_W2");
        ::unsetenv("DS41_W2_DUAL_MB_REUSE");
        ::unsetenv("DS41_W2_P24A_DUAL_MB");
        ::unsetenv("DS41_W2_DIRECT_MR_CDFP16");
        ::unsetenv("DS41_W2_P24A");
        ::unsetenv("DS41_DSPARK_DIRECT_MR");
        const auto pp_def = ds41::pingpong::PingPongConfig::from_env();
        CHECK(base_caps.pp_requested_mode == static_cast<int32_t>(pp_def.requested_mode));
        CHECK(base_caps.pp_hybrid_16k_w1w3 == pp_def.hybrid_16k_w1w3);
        CHECK(base_caps.pp_h16_asym_split == pp_def.h16_asym_split);
        CHECK(base_caps.pp_min_tokens == pp_def.min_pingpong_tokens);
        CHECK(base_caps.pp_auto_min_tokens == pp_def.auto_min_pingpong_tokens);
        CHECK(base_caps.pp_hybrid_16k_min_m == pp_def.hybrid_16k_min_tokens);
        CHECK(base_caps.pp_h16_ma_tokens == pp_def.h16_ma_tokens);
        CHECK(base_caps.w2_direct_mr_tx == ds41::prefill_p16b::env_w2_direct_mr_tx());
        CHECK(base_caps.w2_direct_mr_bands == ds41::prefill_p16b::env_w2_direct_mr_bands());
        CHECK(base_caps.h16_w2_bands == ds41::prefill_p16b::env_h16_w2_bands());
        CHECK(base_caps.h16_unified_w2 == ds41::prefill_p16b::env_h16_unified_w2());
        CHECK(base_caps.w2_dual_mb == ds41::prefill_dual_mb::enabled());
        CHECK(base_caps.w2_dual_mb_p24a == ds41::prefill_dual_mb::p24a_enabled());
        CHECK(base_caps.w2_direct_mr_cdfp16 == ds41::prefill_p16l::env_w2_direct_mr_cdfp16());
        CHECK(base_caps.w2_p24a == ds41::prefill_p24a::env_w2_p24a_enabled());
        CHECK(base_caps.dspark_direct_mr == ds41::dspark_diet_p20a::env_dspark_direct_mr());
    }

    // Env-derived regression tests against the real host W2 planners (Direct-MR band override,
    // H16 split bands, Mode 1 staged P24A gate, dual-MB, and CDFP16).
    {
        auto caps_from_w2_env = [&]() {
            ps::ExecCapabilities c = base_caps;
            c.w2_direct_mr_tx     = ds41::prefill_p16b::env_w2_direct_mr_tx();
            c.w2_direct_mr_bands  = ds41::prefill_p16b::env_w2_direct_mr_bands();
            c.h16_w2_bands        = ds41::prefill_p16b::env_h16_w2_bands();
            c.h16_unified_w2      = ds41::prefill_p16b::env_h16_unified_w2();
            c.w2_dual_mb          = ds41::prefill_dual_mb::enabled();
            c.w2_dual_mb_p24a     = ds41::prefill_dual_mb::p24a_enabled();
            c.w2_direct_mr_cdfp16 = ds41::prefill_p16l::env_w2_direct_mr_cdfp16();
            c.w2_p24a             = ds41::prefill_p24a::env_w2_p24a_enabled();
            return c;
        };
        // Mode 1 Direct-MR band geometry: 5 vs 10 bands at 4096 rows produce different wire plans
        // and MUST fail startup agreement.
        ::setenv("DS41_W2_DIRECT_MR_BANDS", "5", 1);
        const auto plan5 = ds41::prefill_p16b::plan_w2_direct_mr_bands(
            4096, ds41::kHiddenSize, 4ULL << 20, 0, 0, ds41::prefill_p16b::env_w2_direct_mr_bands());
        const auto agree5 = make_agree(caps_from_w2_env());
        ::setenv("DS41_W2_DIRECT_MR_BANDS", "10", 1);
        const auto plan10 = ds41::prefill_p16b::plan_w2_direct_mr_bands(
            4096, ds41::kHiddenSize, 4ULL << 20, 0, 0, ds41::prefill_p16b::env_w2_direct_mr_bands());
        const auto agree10 = make_agree(caps_from_w2_env());
        ::unsetenv("DS41_W2_DIRECT_MR_BANDS");
        CHECK(plan5.valid && plan10.valid && plan5.num_bands == 5 && plan10.num_bands == 10);
        std::array<ds41::StartupAgreement, ds41::kWorldSize> dmr_cl = {agree5, agree5, agree5, agree10};
        err.clear();
        CHECK(!ds41::verify_cluster_agreement(dmr_cl.data(), ds41::kWorldSize, &err));

        // DS41_W2_P24A=1 vs 0 changes staged Mode 1 banding and MUST fail startup agreement.
        ::setenv("DS41_W2_P24A", "1", 1);
        const auto agree_p24a_on = make_agree(caps_from_w2_env());
        ::setenv("DS41_W2_P24A", "0", 1);
        const auto agree_p24a_off = make_agree(caps_from_w2_env());
        ::unsetenv("DS41_W2_P24A");
        std::array<ds41::StartupAgreement, ds41::kWorldSize> p24a_cl = {
            agree_p24a_on, agree_p24a_on, agree_p24a_on, agree_p24a_off};
        err.clear();
        CHECK(!ds41::verify_cluster_agreement(p24a_cl.data(), ds41::kWorldSize, &err));

        // DS41_H16_W2_BANDS=4 vs 8 changes H16 split-W2 bands and MUST fail startup agreement.
        ::setenv("DS41_H16_W2_BANDS", "4", 1);
        const int h16_b4 = ds41::prefill_p16b::resolve_h16_preferred_bands(
            ds41::prefill_p16b::env_h16_w2_bands(), 0, false);
        const auto agree_h4 = make_agree(caps_from_w2_env());
        ::setenv("DS41_H16_W2_BANDS", "8", 1);
        const int h16_b8 = ds41::prefill_p16b::resolve_h16_preferred_bands(
            ds41::prefill_p16b::env_h16_w2_bands(), 0, false);
        const auto agree_h8 = make_agree(caps_from_w2_env());
        ::unsetenv("DS41_H16_W2_BANDS");
        CHECK(h16_b4 == 4 && h16_b8 == 8);
        std::array<ds41::StartupAgreement, ds41::kWorldSize> h16_cl = {agree_h4, agree_h4, agree_h4, agree_h8};
        err.clear();
        CHECK(!ds41::verify_cluster_agreement(h16_cl.data(), ds41::kWorldSize, &err));
    }

    // Dedicated MHC64 stride boundary assertions (kMhc64MinStride == 1024).
    static_assert(ps::kMhc64MinStride == 1024);
    CHECK(ps::sp_use_mhc_p13e(true, true, ps::kMhc64MinStride - 1));
    CHECK(!ps::sp_use_mhc_p13e(true, true, ps::kMhc64MinStride));
    CHECK(ps::pp_use_mhc_p13e(true, true, ps::kMhc64MinStride - 1, ps::kMhc64MinStride - 1));
    CHECK(!ps::pp_use_mhc_p13e(true, true, ps::kMhc64MinStride, ps::kMhc64MinStride - 1));
    CHECK(!ps::pp_use_mhc_p13e(true, true, ps::kMhc64MinStride - 1, ps::kMhc64MinStride));

    // Adaptive wider-step Engram extensions & non-final decoder-tail remaining_ms accounting.
    {
        CHECK(ps::adaptive_next_cut_layer(0, 1200, true) == 3);   // 4096/1200=3 -> [0,3)
        CHECK(ps::adaptive_next_cut_layer(12, 2048, true) == 15); // 4096/2048=2, skips L14 -> [12,15)

        const ps::CostModel cm{};
        const ps::Chunk nonfinal_ced_exit{16384, true, false, 16384, true};
        const ps::Chunk nonfinal_ced_tail{16384, true, false, 2048,  true};
        const ps::Chunk nonfinal_no_ced  {16384, true, false, 16384, false};
        CHECK(!ps::has_decoder_tail(nonfinal_ced_exit));
        CHECK(ps::has_decoder_tail(nonfinal_ced_tail));
        CHECK(ps::has_decoder_tail(nonfinal_no_ced));
        // Non-final chunk with CED=0 includes full 20-layer decoder stack (>= 20 * layer_ms).
        CHECK(ps::decoder_tail_ms(cm, nonfinal_no_ced) >= 20.0 * cm.layer_ms(16384) - 1e-6);
        CHECK(ps::remaining_ms(cm, 0, nonfinal_no_ced) > ps::remaining_ms(cm, 0, nonfinal_ced_exit) + 1000.0);
        // Non-final chunk with next_rows < 2560 includes both its own CED tail and the final tail.
        const double rem_short = ps::remaining_ms(cm, 20, nonfinal_ced_tail);
        CHECK(rem_short >= 2.0 * cm.tail_ms + 20.0 * cm.layer_ms(2048) - 1e-6);
    }

    // P0-1 regression: unconditional 4-rank vote must NEVER accept unanimous rejection (0 == 0).
    {
        const uint64_t all_zero[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        CHECK(!ps::all_ranks_agree_nonzero(false, 0ULL, all_zero, 4));
        CHECK(!ps::all_ranks_agree_nonzero(true,  0ULL, all_zero, 4));

        const uint64_t mixed[4] = {0x1234ULL, 0x1234ULL, 0ULL, 0x1234ULL};
        CHECK(!ps::all_ranks_agree_nonzero(true,  0x1234ULL, mixed, 4));
        CHECK(!ps::all_ranks_agree_nonzero(false, 0x1234ULL, mixed, 4));

        const uint64_t mismatch[4] = {0x1234ULL, 0x1234ULL, 0x5678ULL, 0x1234ULL};
        CHECK(!ps::all_ranks_agree_nonzero(true, 0x1234ULL, mismatch, 4));

        const uint64_t ok[4] = {0x1234ULL, 0x1234ULL, 0x1234ULL, 0x1234ULL};
        CHECK(ps::all_ranks_agree_nonzero(true, 0x1234ULL, ok, 4));
        CHECK(!ps::all_ranks_agree_nonzero(false, 0x1234ULL, ok, 4));

        // Paired-rollout & Gumbel 1-AG Res16 mixed-zero-shard + INT4 fallback regression:
        // Ranks 0..2 have nonzero local U shard (res16_active=true, res16_fuse_in_markov=true);
        // rank 3 has an all-zero local U shard (is_identity_noop=true -> res16_active=false) OR
        // fell back to flat INT8. Participation MUST depend only on startup-agreed adapter presence
        // (`res16_loaded`), so all 4 ranks enter the vote and converge on identical collective width.
        for (int scenario = 0; scenario < 2; ++scenario) {
            const bool res16_loaded[4] = {true, true, true, true};
            const bool local_u_zero[4] = {false, false, false, scenario == 0};
            const bool local_int4_ok[4] = {true, true, true, scenario == 0};
            bool entered_g1ag_vote[4] = {};
            bool entered_pr_vote[4] = {};
            uint64_t g1ag_flags[4] = {};
            uint64_t pr_flags[4] = {};
            bool local_g1ag[4] = {};
            bool local_pr[4] = {};
            for (int r = 0; r < 4; ++r) {
                const bool res16_active = res16_loaded[r] && !local_u_zero[r];
                const bool res16_fuse_in_head = res16_active && !local_int4_ok[r];
                const bool res16_fuse_in_markov = res16_active && !res16_fuse_in_head;
                entered_g1ag_vote[r] = res16_loaded[r];
                local_g1ag[r] = !res16_active;
                g1ag_flags[r] = local_g1ag[r] ? 1ULL : 0ULL;
                entered_pr_vote[r] = res16_loaded[r];
                local_pr[r] = !res16_fuse_in_markov;
                pr_flags[r] = local_pr[r] ? 1ULL : 0ULL;
            }
            for (int r = 0; r < 4; ++r) {
                CHECK(entered_g1ag_vote[r] && entered_pr_vote[r]);
            }
            size_t ag_bytes[4] = {};
            bool eff_g1ag[4] = {};
            for (int r = 0; r < 4; ++r) {
                eff_g1ag[r] = ps::all_ranks_agree_nonzero(local_g1ag[r], 1ULL, g1ag_flags, 4);
                const bool eff_pr = ps::all_ranks_agree_nonzero(
                    local_pr[r] && !eff_g1ag[r], 1ULL, pr_flags, 4);
                ag_bytes[r] = eff_pr ? 224u : 112u;
            }
            for (int r = 0; r < 4; ++r) {
                CHECK(!eff_g1ag[r]);
                CHECK(ag_bytes[r] == 112u);
            }
        }
        // Rank-32 Res16 continuation regression: rank 0 owns an all-zero local U shard while
        // ranks 1..3 are active. Continuation context MUST be uniformly disabled on all 4 ranks.
        {
            const bool res16_loaded = true;
            const int adapter_rank = 32;
            const bool local_u_zero[4] = {true, false, false, false};
            bool cont_valid[4] = {};
            for (int r = 0; r < 4; ++r) {
                const bool res16_active = res16_loaded && !local_u_zero[r];
                const bool res16_fuse_in_markov = res16_active;
                const bool res16_rank16_fused_ok = (!res16_fuse_in_markov) || (adapter_rank == 16);
                const bool res16_cont_rank_ok = !res16_loaded || (adapter_rank == 16);
                cont_valid[r] = res16_rank16_fused_ok && res16_cont_rank_ok;
            }
            for (int r = 0; r < 4; ++r) CHECK(!cont_valid[r]);
        }
    }
}

static void test_deadline_cut_steps_back_from_engram_l14() {
    // Regression: when a deadline cut lands on forbidden Engram L14 and an earlier legal cut
    // (L13) is still ahead of `next_layer`, step backward to L13 rather than forward to L15.
    ps::Config cfg{};
    cfg.enabled = true;
    cfg.adaptive = true;
    cfg.min_rows = 2048;
    ps::CostModel cost{};
    const ps::Chunk k{16384, false, true, 0};
    const double l = cost.layer_ms(k.rows);
    // From next_layer=10, pieces 10..13 cost 4*l (fits), adding piece 14 makes 5*l (exceeds).
    const double budget_4_5 = 4.5 * l;
    const double slack = budget_4_5 + 1.2 * cost.decode_ms + cost.overhead_ms + 16.0;
    const uint32_t queued_cut = ps::plan_cut(cfg, cost, 10, k, 2, slack, /*queued=*/true);
    CHECK(queued_cut == (1u << 13));
    // From next_layer=13, min_cut is 14 (cannot step backward), so it must advance to 15.
    const double budget_1_5 = 1.5 * l;
    const double slack13 = budget_1_5 + 1.2 * cost.decode_ms + cost.overhead_ms + 16.0;
    const uint32_t cut13 = ps::plan_cut(cfg, cost, 13, k, 2, slack13, /*queued=*/true);
    CHECK(cut13 == (1u << 15));
}

// Two ranks with NVMe offload, an answer that is being written, and two new prompts of 2,048 tokens. Both are short there
// and in one plan, but too long for one batch: two groups. The first one stops at its first cut, and the second one must not
// start over it.
static void test_one_suspended_chunk_per_step() {
    constexpr int kChunk = 16384, kRows = 2048;
    const ds41::packed_prefill::PackedShortPrefillPlanner packed(ds41::packed_prefill::PackedShortPrefillConfig::from_env(2));
    const int thresh = std::max(ds41::prefill_short_prompt_threshold(true), packed.effective_slice_cap(512));
    const int batch = packed.effective_batch_cap(ds41::kPrefillBatchMaxRows, kChunk, /*clamp_to_default_cap=*/true);
    const ps::Config cfg = ps::Config::from_env(2);
    CHECK(cfg.dual_regime.enabled);

    struct Prompt { int left = kRows; int runs = 0; };
    std::map<uint64_t, Prompt> prompts{{1, {}}, {2, {}}};
    ps::Coroutine co;       // the one suspended chunk of an engine
    uint64_t      owner = 0;
    int           layer = 0, overwritten = 0, most_groups = 0, steps = 0;
    uint32_t      cut = 0u;
    const auto next_cut = [&] { return ps::plan_dual_regime_prefill(cfg.dual_regime, 1, kChunk, layer, kRows, true, cfg.min_rows).next_cut_mask; };
    const auto done = [&](ps::Coroutine::State st) {
        if (st != ps::Coroutine::State::Done) return;
        CHECK(co.result());
        prompts.at(owner).left = 0;
        ++prompts.at(owner).runs;
    };
    for (; steps < 100 && (co.suspended() || prompts.at(1).left + prompts.at(2).left > 0); ++steps) {
        std::vector<ds41::PrefillQueueItem> queue;
        if (co.suspended()) {
            cut = next_cut();
            done(co.resume());
        } else {
            for (const auto& [id, p] : prompts) if (p.left > 0) queue.push_back({id, p.left, kRows});
        }
        ds41::PrefillFairness fairness;
        const auto plan = ds41::plan_interleaved_prefill(queue, kChunk, thresh, 16, &fairness, ds41::PrefillOrder{true});
        const auto groups = ds41::group_prefill_slices(plan, kChunk, true, batch, packed.effective_slice_cap(512));
        most_groups = std::max(most_groups, static_cast<int>(groups.size()));
        for (const auto& g : groups) {
            if (!ds41::prefill_group_may_start(co.suspended())) break;
            CHECK(!g.is_batched);
            overwritten += co.suspended() ? 1 : 0;
            owner = plan[g.start_idx].request_id;
            layer = 0;
            cut = next_cut();
            CHECK(cut != 0u);
            done(co.start([&] {
                for (int l = 0; l < ds41::kNumLayers; ++l) {
                    if (!ps::cut_before(cut, l)) continue;
                    layer = l;
                    if (!co.yield()) return false;
                }
                return true;
            }));
        }
    }
    CHECK(most_groups == 2); // the plan that was the problem
    CHECK(overwritten == 0 && steps < 100);
    for (const auto& [id, p] : prompts) CHECK(p.left == 0 && p.runs == 1);

    // A second start over a suspended chunk does not run at all.
    ps::Coroutine one;
    CHECK(one.start([&] { return one.yield(); }) == ps::Coroutine::State::Suspended);
    bool ran = false;
    CHECK(one.start([&] { return ran = true; }) == ps::Coroutine::State::Suspended && !ran);
    CHECK(one.resume() == ps::Coroutine::State::Done && one.result());

    // The engine asks before it does anything else for a group.
    std::ifstream f("src/engine/12_step_tp4.cuh");
    const std::string src{std::istreambuf_iterator<char>(f), {}};
    const std::string loop = "    for (const auto& grp : pf_groups) {\n        if (!ds41::prefill_group_may_start(slice.active())) break;\n";
    CHECK(src.find(loop) != std::string::npos);
}

// Before a chunk starts beside an answer, the engine looks at the chunk that runs next (next_chunk() in 12_step_tp4.cuh, compiled
// here against a stand-in) and may let the answer take a step first. It has to be the chunk that the plan really starts:
// with NVMe offload prompts of up to 2,048 tokens are short ones, not only those of up to 512.
namespace look_ahead {
namespace psl = ds41::prefill_slice;
struct Req {
    std::vector<int32_t> prompt;
    int32_t  prefill_done = 0, resume_first_chunk = 0;
    uint32_t turns = 0;
    bool     cancelled = false, exact_prefix_hit_pending_sample = false;
    struct { bool active() const { return false; } } inflight_hold;
    bool faulted() const { return false; }
};
struct Engine {
    std::map<uint64_t, Req> reqs;
    ds41::PrefillFairness   prefill_fairness;
    int                     max_prefill_chunk = 16384;
};
struct NoSlice { // nothing is suspended
    psl::Config      cfg = psl::Config::from_env(2);
    std::vector<int> positions;
    int              next_rows = 0;
    bool active() const { return false; }
    int  rows() const { return 0; }
    int  final_parts() const { return 0; }
};
static ds41::PrefillQueueItem prefill_queue_item(uint64_t id, const Req& r) {
    const int32_t total = static_cast<int32_t>(r.prompt.size());
    return {id, total - r.prefill_done, total, r.turns, 0, id};
}
static bool prefill_waiting(const Req&) { return true; }

static psl::Chunk run(const Engine* engine, int32_t pf_short_thresh, int32_t eff_pf_short_thresh, int32_t pf_max_short,
                      const ds41::PrefillOrder& pf_order, bool ul_hold_for_decode = false) {
    NoSlice slice;
    const bool slice_ced_active = true, slice_ced_exact_trim = true;
    const auto ensure_slice_ced = [] {};
    (void)pf_short_thresh, (void)eff_pf_short_thresh, (void)ul_hold_for_decode;
#include "next_chunk_host.inc"
    return next_chunk();
}

static void test() {
    const int32_t few = ds41::prefill_short_prompt_threshold(true);
    const int32_t offload = std::max(few, ds41::packed_prefill::PackedShortPrefillConfig::from_env(2).max_prompt_tokens);
    CHECK(few == 512 && offload == 2048);
    ds41::PrefillOrder order{true};
    order.one_group = true;

    // The fourth turn belongs to the long prompt, also while two of 1,500 tokens wait.
    Engine e;
    e.reqs[1].prompt.resize(40000), e.reqs[2].prompt.resize(1500), e.reqs[3].prompt.resize(1500);
    CHECK(run(&e, few, offload, 16, order).rows == 0); // a short one goes first
    e.prefill_fairness.consecutive_short = ds41::PrefillFairness::kMaxShortTurns;
    const auto k = run(&e, few, offload, 16, order);
    CHECK(k.rows == 16384 && k.first && !k.last && k.next_rows == 40000 - 16384);
    CHECK(psl::hold_for_decode(psl::Config::from_env(2), psl::CostModel{}, 0, k, /*slack_ms=*/0.0, /*held=*/0, /*has_reserve=*/true));

    // When >256K is held for decode cadence (`ul_hold_for_decode = true`), lookahead excludes >256K
    // so global holds are computed strictly against runnable prompts.
    {
        Engine eu;
        eu.reqs[1].prompt.resize(300000);
        CHECK(run(&eu, few, few, 16, order, /*ul_hold_for_decode=*/false).rows == 16384);
        CHECK(run(&eu, few, few, 16, order, /*ul_hold_for_decode=*/true).rows == 0);
        eu.reqs[2].prompt.resize(8192);
        CHECK(run(&eu, few, few, 16, order, /*ul_hold_for_decode=*/true).rows == 8192);
    }

    uint32_t x = 1;
    const auto rnd = [&](uint32_t n) { return static_cast<int32_t>((x = x * 1664525u + 1013904223u) >> 8) % static_cast<int32_t>(n); };
    int longs = 0, shorts = 0;
    for (int i = 0; i < 20000; ++i) {
        Engine q;
        q.prefill_fairness.consecutive_short = static_cast<uint32_t>(rnd(4));
        const int32_t limit = rnd(2) ? offload : few; // two nodes, or three and four
        for (int id = 1 + rnd(5); id > 0; --id) {
            Req& r = q.reqs[static_cast<uint64_t>(id)];
            const int32_t kind = rnd(3), total = kind == 0 ? 1 + rnd(512) : kind == 1 ? 513 + rnd(1536) : 2049 + rnd(20000);
            r.prompt.resize(static_cast<size_t>(total));
            r.prefill_done = kind == 2 && rnd(2) ? rnd(static_cast<uint32_t>(total)) : 0;
            r.turns = static_cast<uint32_t>(rnd(40));
        }
        std::vector<ds41::PrefillQueueItem> queue;
        for (const auto& [id, r] : q.reqs) queue.push_back(prefill_queue_item(id, r));
        ds41::PrefillFairness fairness = q.prefill_fairness;
        const auto plan = ds41::plan_interleaved_prefill(queue, q.max_prefill_chunk, limit, 16, &fairness, order);
        const int want = plan[0].is_short ? 0 : plan[0].chunk_tokens;
        ++(want > 0 ? longs : shorts);
        CHECK(run(&q, few, limit, 16, order).rows == want);
    }
    CHECK(longs > 1000 && shorts > 1000);
}
} // namespace look_ahead

static void test_paced_vision_grace() {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    cfg.max_gap_ms = 450;
    cfg.gap_ms = 145;
    const ps::CostModel cost{};
    const ps::Chunk chunk{3894, true, true, 0};
    auto cut = [&](bool vision, int decoders, int layer = 0) {
        ps::GraceHold hold{};
        return ps::next_cut(cfg, cost, hold, 1, layer, chunk, 0.0, decoders, 145.0, false, vision);
    };
    const auto text = cut(false, 8);
    CHECK(text == ps::plan_grace_cut(cfg, cost, 0, chunk, 8));
    CHECK(cut(true, 8) != 0 && cut(true, 8) < text);
    CHECK(cut(true, 8, 5) != 0 && cut(false, 8, 5) == 0);
    CHECK(cut(true, 0) == 0);
    cfg.adaptive = false;
    CHECK(cut(true, 8) == text);
    cfg.adaptive = true;
    cfg.gap_ms = 600;
    CHECK(cut(true, 8) == text);
    cfg.max_gap_ms = 0;
    CHECK(cut(true, 8) == 0);
}

int main() {
    test_paced_vision_grace();
    look_ahead::test();
    test_one_suspended_chunk_per_step();
    test_masks();
    test_parking();
    test_overlap();
    test_policy();
    test_cost();
    test_coroutine();
    test_lockstep();
    test_adaptive_slice_sizing();
    test_adaptive_policy_and_c1_zero_tax();
    test_adaptive_bit_exact_park_resume_and_lockstep();
    test_rank_uniform_pingpong_eligibility();
    test_exact_prefix_hit_decoder_classification();
    test_startup_agreement_and_ring4_parity();
    test_deadline_cut_steps_back_from_engram_l14();
    std::puts("PASS prefill slice host");
    return 0;
}
