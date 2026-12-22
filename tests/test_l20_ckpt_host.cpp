// tests/test_l20_ckpt_host.cpp: planner of the dense Layer-20 checkpoints (DS41_L20_CKPT).
//
// The coverage check walks the dependencies of a resumed prompt: every row a layer computes needs the
// 127 rows before it in that layer's window, and layer 20 needs the frontier. A plan that lacks a row
// fails here. Bit-exactness of the kernels needs a GPU: make test-l20-ckpt-gpu.
#include "ds41_l20_ckpt.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace l20 = ds41::l20_ckpt;
namespace pr = ds41::prefix_resume;

static constexpr int32_t C = 16384;
static const pr::DispatchThresholds kTh = pr::with_class_min({}, 1025);

static pr::Provenance cold_prov(int32_t P) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) pv.observe_prefill_chunk(pos, std::min(C, P - pos), P, C, kTh, true);
    return pv;
}

// What a cold prefill of P tokens leaves for its last chunk.
static l20::Meta captured(int32_t P, int32_t step = l20::kDefaultStep) {
    const int32_t start = (P - 1) / C * C;
    l20::Meta m;
    m.boundaries = l20::capture_boundaries(start, P - start, P, step);
    if (m.boundaries.empty()) return m;
    m.prompt_len = P;
    m.frontier_lo = l20::frontier_start(m.boundaries.back(), start);
    return m;
}

static void test_env() {
    unsetenv("DS41_L20_CKPT"); unsetenv("DS41_L20_CKPT_STEP"); unsetenv("DS41_L20_CKPT_MIB");
    REQUIRE(!l20::enabled_from_env());
    for (const char* v : {"", "0", "2", "true", "01"}) { setenv("DS41_L20_CKPT", v, 1); REQUIRE(!l20::enabled_from_env()); }
    setenv("DS41_L20_CKPT", "1", 1);
    REQUIRE(l20::enabled_from_env());
    REQUIRE(l20::step_from_env() == 2048 && l20::budget_from_env() == (512ull << 20));
    setenv("DS41_L20_CKPT_STEP", "1000", 1); REQUIRE(l20::step_from_env() == 896);
    setenv("DS41_L20_CKPT_STEP", "1", 1);    REQUIRE(l20::step_from_env() == 128);
    setenv("DS41_L20_CKPT_STEP", "99999", 1); REQUIRE(l20::step_from_env() == 8192);
    setenv("DS41_L20_CKPT_STEP", "x", 1);    REQUIRE(l20::step_from_env() == 2048);
    setenv("DS41_L20_CKPT_MIB", "1", 1);     REQUIRE(l20::budget_from_env() == (64ull << 20));
    unsetenv("DS41_L20_CKPT"); unsetenv("DS41_L20_CKPT_STEP"); unsetenv("DS41_L20_CKPT_MIB");

    REQUIRE(l20::startup_tag(false, 2048, 512ull << 20) == 0);
    const std::set<uint64_t> tags{l20::startup_tag(true, 2048, 512ull << 20), l20::startup_tag(true, 4096, 512ull << 20),
                                  l20::startup_tag(true, 2048, 256ull << 20), 0ull};
    REQUIRE(tags.size() == 4);
}

static void test_boundaries() {
    REQUIRE((l20::capture_boundaries(16384, 3616, 20000, 2048) == std::vector<int32_t>{19968, 18432}));
    REQUIRE((l20::capture_boundaries(0, 128, 128, 2048).empty()));             // no whole window below the end
    REQUIRE((l20::capture_boundaries(0, 129, 129, 2048) == std::vector<int32_t>{128}));
    REQUIRE((l20::capture_boundaries(0, 16384, 20000, 2048).empty()));         // not the last chunk
    REQUIRE((l20::capture_boundaries(0, 16384, 16384, 2048) == std::vector<int32_t>{16256, 14336, 12288}));
    REQUIRE((l20::capture_boundaries(0, 16384, 16384, 128).size() == 8));      // capped
    REQUIRE((l20::capture_boundaries(0, 16384, 16384, 2048).front() == 16256)); // below the end, not at it
    REQUIRE(l20::capture_boundaries(0, 1000, 1000, 100).empty());
    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 1 + int32_t(rng() % 100000), start = (P - 1) / C * C;
        const int32_t step = 128 * (1 + int32_t(rng() % 64));
        const auto b = l20::capture_boundaries(start, P - start, P, step);
        REQUIRE(int32_t(b.size()) <= l20::kMaxBoundaries);
        for (size_t k = 0; k < b.size(); ++k) {
            REQUIRE(b[k] % 128 == 0 && b[k] - 128 >= start && b[k] < P && P - b[k] <= l20::kMaxReach && (k == 0 || b[k] < b[k - 1]));
        }
        if (P - start > 256) REQUIRE(!b.empty() && P - b[0] <= 128);
    }
}

static void test_rank_rows() {
    for (int32_t n : {1, 3, 4, 5, 2541, 2542, 4589}) {
        int32_t at = 1000;
        for (int r = 0; r < 4; ++r) {
            const auto q = l20::rank_rows(1000, 1000 + n, r, 4);
            REQUIRE(q.lo == at || q.rows() == 0);
            at += q.rows();
        }
        REQUIRE(at == 1000 + n);
    }
    REQUIRE(l20::rank_rows(5, 5, 0, 4).rows() == 0 && l20::rank_rows(0, 8, 4, 4).rows() == 0);
}

static void check_coverage(const l20::Meta& m, const l20::Plan& p);

static void test_shapes() {
    std::mt19937 rng(3);
    for (int i = 0; i < 20000; ++i) {
        l20::ChunkShape s;
        s.start = 128 * int32_t(rng() % 500);
        s.sharded = rng() % 4 != 0;
        s.a_rows = s.sharded ? 640 + int32_t(rng() % 9000) : 1 + int32_t(rng() % 639);
        s.b_rows = s.sharded && rng() % 2 ? 640 + int32_t(rng() % 7000) : 0;
        const int32_t lo = s.start + int32_t(rng() % (s.end() - s.start)), hi = lo + 1 + int32_t(rng() % (s.end() - lo));
        // Each row of [lo, hi) is kept by exactly one rank.
        std::vector<int> kept(size_t(hi - lo), 0);
        for (int r = 0; r < 4; ++r)
            for (int half = 0; half < 2; ++half) {
                const auto q = l20::shard_rows(s, half, r, lo, hi);
                for (int32_t x = q.lo; x < q.hi; ++x) { REQUIRE(x >= lo && x < hi); ++kept[size_t(x - lo)]; }
            }
        REQUIRE(std::all_of(kept.begin(), kept.end(), [](int k) { return k == 1; }));
        // The owner has every row of the window: own shard, 128 rows before it, or the tail of half A.
        for (int32_t c = (s.start / 128 + 1) * 128; c <= s.end(); c += 128) {
            const int o = l20::window_owner(s, c);
            REQUIRE(o >= 0 && o < 4);
            if (!s.sharded) continue;
            const int half = c - 1 >= s.start + s.a_rows ? 1 : 0;
            const auto own = l20::shard_rows(s, half, o, s.start, s.end());
            for (int32_t x = c - 128; x < c; ++x) {
                const bool before = x >= own.lo - 128 && x < own.hi;
                const bool tail_a = half == 1 && x >= s.start + s.a_rows - 128 && x < s.start + s.a_rows;
                REQUIRE(before || tail_a);
            }
        }
        REQUIRE(l20::window_owner(s, s.start) == -1 && l20::window_owner(s, s.end() + 128) == -1);
    }
}

// Five short turns after a long prompt: each must find a boundary near its end and all frontier rows.
static void test_chain() {
    int32_t P = 20000;
    std::vector<l20::PieceRange> have{{l20::ChunkShape{16384, 3616, 0, true}, 16384, 20000}};
    auto m = captured(P);
    auto pv = cold_prov(P);
    for (int turn = 0; turn < 5; ++turn) {
        const int32_t next = P + 300;
        const auto p = l20::plan(m, P - 1, next, C, pv, kTh);
        REQUIRE(p.found && P - p.boundary <= 128);
        check_coverage(m, p);
        REQUIRE(l20::covered_from(l20::inherited(have, 0, p.boundary), p.boundary) <= p.frontier_from);
        // The turn prefills [boundary, next) and inherits the rest.
        const int32_t c = p.boundary;
        auto b = l20::capture_boundaries(c, next - c, next, l20::kDefaultStep);
        REQUIRE(!b.empty() && next - b[0] <= 128);
        const auto own_only = l20::covered_from({{l20::ChunkShape{c, next - c, 0, false}, c, next}}, next);
        REQUIRE(own_only > next + 300 - l20::kTrapRows); // without inheritance the next turn would fail
        have = l20::inherited(have, l20::frontier_start(b.back(), 0), c);
        have.push_back({l20::ChunkShape{c, next - c, 0, false}, c, next});
        m.boundaries = b;
        m.prompt_len = next;
        m.frontier_lo = l20::covered_from(have, next);
        pv.adopt_checkpoint(c);
        pv.observe_prefill_chunk(c, next - c, next, C, kTh, true);
        P = next;
    }
    REQUIRE(l20::covered_from({{{}, 0, 100}, {{}, 200, 300}}, 300) == 200); // a gap ends the coverage
}

// Every row that the resumed run reads is restored, shared or computed by it.
static void check_coverage(const l20::Meta& m, const l20::Plan& p) {
    const int32_t c = p.boundary, P = p.prompt_len;
    REQUIRE(c % 128 == 0 && c < P && std::count(m.boundaries.begin(), m.boundaries.end(), c) == 1);
    // Encoder layers: rows [c, P) read back to c - 127, which window(c) holds.
    REQUIRE(c - 127 >= c - ds41::kSwaWindow);
    // Decoder layer L of the cold run computes the rows from P - W_in(L) on. Rows below c come from the
    // frontier pass, which starts at frontier_from and loses 127 rows per layer like the trapezoid.
    for (int L = 20; L < ds41::kNumLayers; ++L) {
        const int32_t w = ds41::kSwaWindow + (ds41::kSwaWindow - 1) * (ds41::kNumLayers - 1 - L);
        const int32_t cold_from = std::max(0, P - w);
        if (cold_from < c) REQUIRE(p.frontier_from <= cold_from && p.frontier_from >= m.frontier_lo);
    }
    REQUIRE(p.gate.allowed() && p.gate.first_chunk >= 1 && p.gate.first_chunk <= P - c);
    REQUIRE((p.frontier_rows() == 0) == (P - c >= l20::kTrapRows));
}

static void test_plan() {
    // A thinking chat: the prompts differ in the last token of the old one.
    for (int32_t P0 : {20000, 64000, 128000}) {
        const auto m = captured(P0);
        const auto pv = cold_prov(P0);
        for (int32_t add : {100, 280, 512, 1024}) {
            const int32_t P = P0 + add;
            const auto p = l20::plan(m, P0 - 1, P, C, pv, kTh);
            REQUIRE(p.found && P0 - p.boundary <= 128);
            check_coverage(m, p);
            pr::Inputs in{};
            in.lcp = P0 - 1; in.prompt_len = P; in.donor_len = P0; in.chunk = C; in.prov = pv; in.disp = kTh;
            const auto r = pr::plan_best(pr::kLevelCone, in);
            REQUIRE(r.found && r.replay_rows() >= pr::kExactMinReplay);
            REQUIRE(l20::beats(p, r.replay_rows()) && l20::beats(p, P));
            // The prompt-end checkpoint, where it applies, stays cheaper.
            REQUIRE(!l20::beats(p, add));
        }
    }
    const auto m = captured(20000);
    const auto pv = cold_prov(20000);
    REQUIRE(!l20::plan(m, 18431, 21000, C, pv, kTh).found);               // diverges below every boundary
    REQUIRE(l20::plan(m, 18432, 21000, C, pv, kTh).boundary == 18432);
    // A prompt that ends on a boundary needs at least one row to prefill: it takes the boundary below.
    const auto cut = l20::plan(m, 19968, 19968, C, pv, kTh);
    REQUIRE(cut.boundary == 18432);
    check_coverage(m, cut);
    REQUIRE(l20::plan(m, 19969, 19969, C, pv, kTh).boundary == 19968);    // a truncated prompt
    REQUIRE(!l20::plan(m, 20000, 21000, C, pr::Provenance{}, kTh).found); // rows of unknown class
    REQUIRE(!l20::plan(l20::Meta{}, 20000, 21000, C, pv, kTh).found);
    auto gap = m;
    gap.frontier_lo = 19000; // a frontier that starts too late is refused, not used
    REQUIRE(!l20::plan(gap, 19999, 20100, C, pv, kTh).found);
}

static void test_fuzz() {
    std::mt19937 rng(7);
    int found = 0, with_frontier = 0;
    for (int i = 0; i < 200000; ++i) {
        const int32_t P0 = 300 + int32_t(rng() % 70000);
        const auto m = captured(P0, 128 * (1 + int32_t(rng() % 32)));
        const int32_t P = 1 + int32_t(rng() % (P0 + 6000));
        const int32_t lcp = std::max(1, std::min({P, P0, P0 - int32_t(rng() % 6000)}));
        const auto p = l20::plan(m, lcp, P, C, cold_prov(P0), kTh);
        if (!p.found) continue;
        ++found;
        with_frontier += p.frontier_rows() > 0;
        REQUIRE(p.boundary <= lcp);
        check_coverage(m, p);
    }
    REQUIRE(found > 15000 && with_frontier > 5000);
}

static void test_cost_and_memory() {
    REQUIRE(l20::kWindowBytes == 2621440u && l20::kFrontierRowBytes == 40976u);
    // At least the whole trapezoid in the decoder; equal to a plain prefill once the new rows cover it.
    REQUIRE(l20::cost_rows(40000, 45000) == pr::prefill_cost_rows(5000));
    REQUIRE(l20::cost_rows(40000, 40100) > pr::prefill_cost_rows(100));
    REQUIRE(l20::cost_rows(40000, 40100) < pr::prefill_cost_rows(pr::kExactMinReplay) / 2);
    // 16,384 tokens fill the last chunk: the largest state one slot can have.
    for (int32_t P : {17000, 20000, 32768}) {
        const auto m = captured(P);
        const auto q = l20::rank_rows(m.frontier_lo, m.prompt_len, 0, 4);
        const auto bytes = l20::host_bytes(q.rows(), int32_t(m.boundaries.size()));
        REQUIRE(bytes <= (80ull << 20));
        std::printf("%d tokens: %d boundaries, %d frontier rows, %.1f MiB per rank\n", P, int(m.boundaries.size()),
                    m.prompt_len - m.frontier_lo, double(bytes) / (1 << 20));
    }
}

int main() {
    test_env();
    test_boundaries();
    test_rank_rows();
    test_shapes();
    test_plan();
    test_chain();
    test_fuzz();
    test_cost_and_memory();
    std::printf("PASS l20 ckpt host\n");
    return 0;
}
