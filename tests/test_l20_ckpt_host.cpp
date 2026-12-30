// tests/test_l20_ckpt_host.cpp: planner of the dense Layer-20 checkpoints (DS41_L20_CKPT).
//
// The coverage check walks the dependencies of a resumed prompt: every row a layer computes needs the
// 127 rows before it in that layer's window, and layer 20 needs the frontier. A plan that lacks a row
// fails here. Bit-exactness of the kernels needs a GPU: make test-l20-ckpt-gpu (four ranks).
// Everything runs for four ranks and for three.
#include "ds41_l20_ckpt.hpp"
#include "ds41_prefill_pingpong.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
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
static int W = 4; // ranks
static pr::DispatchThresholds kTh = pr::with_class_min({}, 1025);
static int32_t sp_min() { return pr::sp_min_rows_from_env(/*binv=*/true, W); }

static pr::Provenance cold_prov(int32_t P, int32_t chunk = C) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += chunk) pv.observe_prefill_chunk(pos, std::min(chunk, P - pos), P, chunk, kTh, true);
    return pv;
}

static uint64_t epoch0(int32_t) { return 1; }

// Chunk shape of a cold prefill: SP from 640 rows (256 with three ranks), two halves from 4,096 rows.
static l20::ChunkShape shape_of(int32_t start, int32_t rows) {
    if (rows < sp_min()) return {start, rows, 0, false};
    if (rows < 4096) return {start, rows, 0, true};
    const int32_t align = ds41::pingpong::split_align_rows(rows, true, W);
    const int32_t a = rows * 57 / 100 / align * align;
    return {start, a, rows - a, true};
}
static void capture(l20::Store& st, int32_t slot, int32_t from, int32_t P, uint64_t epoch = 1) {
    for (int32_t at = from; at < P; at += std::min(C, P - at)) {
        st.publish(slot, epoch, st.begin(slot, shape_of(at, std::min(C, P - at)), P, 0, epoch0));
    }
}
// What a cold prefill of P tokens leaves.
static l20::Meta captured(int32_t P, int32_t step = l20::kDefaultStep) {
    l20::Store st;
    st.init(1, 1ull << 30, step, W);
    capture(st, 0, 0, P);
    return st.meta(0, 1);
}
static int32_t lo_of(const l20::Meta& m, int32_t c) {
    for (const auto& b : m) if (b.c == c) return b.frontier_lo;
    return -1;
}

static void test_env() {
    unsetenv("DS41_L20_CKPT"); unsetenv("DS41_L20_CKPT_STEP"); unsetenv("DS41_L20_CKPT_MIB");
    REQUIRE(!l20::enabled_from_env());
    for (const char* v : {"", "0", "2", "true", "01"}) { setenv("DS41_L20_CKPT", v, 1); REQUIRE(!l20::enabled_from_env()); }
    setenv("DS41_L20_CKPT", "1", 1);
    REQUIRE(l20::enabled_from_env());
    REQUIRE(l20::kDefaultStep == l20::kGeometricStep && l20::kGeometricStep == 0);
    REQUIRE(l20::kFormatVersion == 3u);
    REQUIRE(l20::step_from_env() == 0 && l20::budget_from_env() == (512ull << 20));
    setenv("DS41_L20_CKPT_STEP", "0", 1);    REQUIRE(l20::step_from_env() == 0);
    setenv("DS41_L20_CKPT_STEP", "auto", 1); REQUIRE(l20::step_from_env() == 0);
    setenv("DS41_L20_CKPT_STEP", "1000", 1); REQUIRE(l20::step_from_env() == 896);
    setenv("DS41_L20_CKPT_STEP", "1", 1);    REQUIRE(l20::step_from_env() == 128);
    setenv("DS41_L20_CKPT_STEP", "2048", 1); REQUIRE(l20::step_from_env() == 2048);
    setenv("DS41_L20_CKPT_STEP", "99999", 1); REQUIRE(l20::step_from_env() == 8192);
    setenv("DS41_L20_CKPT_STEP", "x", 1);    REQUIRE(l20::step_from_env() == 0);
    setenv("DS41_L20_CKPT_MIB", "1", 1);     REQUIRE(l20::budget_from_env() == (128ull << 20));
    unsetenv("DS41_L20_CKPT"); unsetenv("DS41_L20_CKPT_STEP"); unsetenv("DS41_L20_CKPT_MIB");

    REQUIRE(l20::startup_tag(false, 0, 512ull << 20) == 0);
    REQUIRE(l20::startup_tag(false, 2048, 512ull << 20) == 0);
    const std::set<uint64_t> tags{
        l20::startup_tag(true, 0, 512ull << 20),
        l20::startup_tag(true, 128, 512ull << 20),
        l20::startup_tag(true, 2048, 512ull << 20),
        l20::startup_tag(true, 4096, 512ull << 20),
        l20::startup_tag(true, 0, 256ull << 20),
        l20::startup_tag(true, 2048, 256ull << 20),
        0ull,
    };
    REQUIRE(tags.size() == 7);
}

static void test_requirements() {
    for (const char* v : {"DS41_PREFIX_PARK", "DS41_PREFIX_MICRO_CONT"}) {
        unsetenv(v);
        REQUIRE(l20::requirements_in_env());
        setenv(v, "0", 1);
        REQUIRE(!l20::requirements_in_env());
        setenv(v, "1", 1);
        REQUIRE(l20::requirements_in_env());
        unsetenv(v);
    }
}

static void test_boundaries() {
    using V = std::vector<int32_t>;
    // Geometric tail-dense default schedule (step == 0): 2K, 8K, 32K, 128K + edge cases.
    REQUIRE(l20::prompt_boundaries(128, 0).empty());
    REQUIRE((l20::prompt_boundaries(129, 0) == V{128}));
    REQUIRE((l20::prompt_boundaries(2056, 0) == V{2048, 1920, 1792, 1536, 1024}));
    REQUIRE((l20::prompt_boundaries(2176, 0) == V{2048, 1920, 1792, 1536, 1024}));
    REQUIRE((l20::prompt_boundaries(2177, 0) == V{2176, 2048, 1920, 1664, 1152, 128}));
    REQUIRE((l20::prompt_boundaries(8206, 0) == V{8192, 8064, 7936, 7680, 7168, 6144}));
    REQUIRE((l20::prompt_boundaries(32700, 0) == V{32640, 32512, 32384, 32128, 31616, 30592}));
    REQUIRE((l20::prompt_boundaries(32768, 0) == V{32640, 32512, 32384, 32128, 31616, 30592}));
    REQUIRE((l20::prompt_boundaries(131128, 0) == V{131072, 130944, 130816, 130560, 130048, 129024}));
    REQUIRE(l20::prompt_boundaries(8206, 0, 0).empty());
    REQUIRE((l20::prompt_boundaries(8206, 0, 3) == V{8192, 8064, 7936}));
    // Geometric mode achieves the full kMaxReach (2,176) using at most 6 windows (15 MiB total).
    {
        int32_t geom_reach = 0;
        size_t geom_max_n = 0;
        for (int32_t P = 20000; P < 24096; ++P) {
            const auto b = l20::prompt_boundaries(P, 0);
            geom_reach = std::max(geom_reach, P - b.back());
            geom_max_n = std::max(geom_max_n, b.size());
            REQUIRE(b.size() == 6u && P - b.back() >= 2049 && P - b.back() <= l20::kMaxReach);
        }
        REQUIRE(geom_reach == l20::kMaxReach && geom_max_n == 6u);
        REQUIRE(geom_max_n * l20::kWindowBytes == 15ull * (1ull << 20));
    }

    // Explicit fixed-step schedules remain bit-identical when DS41_L20_CKPT_STEP is set.
    REQUIRE((l20::prompt_boundaries(20000, 2048) == V{19968, 18432}));
    REQUIRE((l20::capture_boundaries(16384, 3616, 20000, 2048) == V{19968, 18432}));
    REQUIRE(l20::capture_boundaries(0, 16384, 20000, 2048).empty());
    REQUIRE((l20::capture_boundaries(0, 16384, 17000, 2048) == V{16384})); // window at the end of the chunk before
    REQUIRE(l20::prompt_boundaries(128, 2048).empty());                    // nothing below the end
    REQUIRE((l20::prompt_boundaries(129, 2048) == V{128}));
    REQUIRE((l20::prompt_boundaries(16384, 2048) == V{16256, 14336}));
    REQUIRE(l20::prompt_boundaries(16384, 128).size() == 8);               // capped
    // The cap shortens the reach of fixed steps 128 and 256 only (docs/tuning.md).
    for (int32_t step = 128; step <= 8192; step += 128) {
        int32_t reach = 0;
        bool capped = false;
        for (int32_t P = 20000; P < 20000 + 2 * step; ++P) {
            const auto b = l20::prompt_boundaries(P, step);
            reach = std::max(reach, P - b.back());
            capped = capped || b.size() < l20::prompt_boundaries(P, step, 1000).size();
        }
        REQUIRE(capped == (step <= 256) && reach == (step == 128 ? 1024 : step == 256 ? 1920 : l20::kMaxReach));
    }
    REQUIRE(l20::prompt_boundaries(1000, 100).empty() && l20::prompt_boundaries(1000, -128).empty() &&
            l20::capture_boundaries(0, 16384, 1000, 128).empty());
    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        const int32_t P = 1 + int32_t(rng() % 100000);
        const int32_t step = (i % 4 == 0) ? 0 : 128 * (1 + int32_t(rng() % 64));
        const auto all = l20::prompt_boundaries(P, step);
        REQUIRE(int32_t(all.size()) <= l20::kMaxBoundaries && (P <= 128) == all.empty());
        for (size_t k = 0; k < all.size(); ++k) {
            REQUIRE(all[k] % 128 == 0 && all[k] >= 128 && all[k] < P && P - all[k] <= l20::kMaxReach && (k == 0 || all[k] < all[k - 1]));
        }
        // Every one is captured by exactly one chunk of a cold prefill.
        V got;
        for (int32_t at = 0; at < P; at += C) {
            for (int32_t c : l20::capture_boundaries(at, std::min(C, P - at), P, step)) got.push_back(c);
        }
        std::sort(got.rbegin(), got.rend());
        REQUIRE(got == all);
    }
}

static void test_rank_rows() {
    for (int32_t n : {1, 3, 4, 5, 2541, 2542, 4589}) {
        int32_t at = 1000;
        for (int r = 0; r < W; ++r) {
            const auto q = l20::rank_rows(1000, 1000 + n, r, W);
            REQUIRE(q.lo == at || q.rows() == 0);
            at += q.rows();
        }
        REQUIRE(at == 1000 + n);
    }
    REQUIRE(l20::rank_rows(5, 5, 0, W).rows() == 0 && l20::rank_rows(0, 8, W, W).rows() == 0);
}

static void check_coverage(const l20::Meta& m, const l20::Plan& p);

// A rank finds its rows at the place where the prefill put them: `first row of its shard` = rank * sp_stride.
// Three ranks round the stride up to an even number, which a plain third does not.
static void test_shards_are_those_of_the_prefill() {
    int differs = 0;
    for (int32_t rows = sp_min(); rows <= C; ++rows) {
        const l20::ChunkShape s{1280, rows, 0, true};
        for (int r = 0; r < W; ++r) {
            const auto want = ds41::tp::sp_rows(rows, r, W);
            const auto got = l20::shard_rows(s, 0, r, s.start, s.end(), W);
            REQUIRE(got.rows() == int32_t(want.size()) && (got.rows() == 0 || got.lo == s.start + int32_t(want.first)));
            const auto plain = l20::rank_rows(s.start, s.end(), r, W);
            differs += plain.lo != got.lo || plain.hi != got.hi;
            if (W == 4) REQUIRE(plain.lo == got.lo && plain.hi == got.hi); // the layout of format version 2
        }
    }
    REQUIRE((differs > 0) == (W == 3));
}

// The halves the runtime selects. No boundary of a prompt may lie across them, or it would get no window.
static void test_selected_splits() {
    int split = 0;
    for (int32_t rows = sp_min(); rows <= C; rows += rows < 4096 ? 7 : 61) {
        auto cfg = ds41::pingpong::PingPongConfig::from_env();
        cfg.total_tokens = rows;
        cfg.world_size = W;
        cfg.sp_active = true;
        cfg.worst_rank_free_mib = 32768;
        const auto sel = ds41::pingpong::select_pingpong_mode(cfg);
        const bool halves = sel.split.valid && sel.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch;
        split += halves;
        for (const int32_t start : {0, C, 3 * C}) {
            const l20::ChunkShape s = halves ? l20::ChunkShape{start, sel.split.a_tokens, sel.split.b_tokens, true}
                                             : l20::ChunkShape{start, rows, 0, true};
            REQUIRE(s.end() == start + rows);
            for (const int32_t c : l20::capture_boundaries(start, rows, start + rows, 128)) {
                const int32_t o = l20::window_owner(s, c, W);
                REQUIRE(o >= 0 && o < W);
            }
        }
    }
    REQUIRE(split > 100);
}

static void test_shapes() {
    std::mt19937 rng(3);
    for (int i = 0; i < 20000; ++i) {
        l20::ChunkShape s;
        s.start = 128 * int32_t(rng() % 500);
        s.sharded = rng() % 4 != 0;
        const int32_t sp = sp_min();
        s.a_rows = s.sharded ? sp + int32_t(rng() % 9000) : 1 + int32_t(rng() % uint32_t(sp - 1));
        s.b_rows = s.sharded && rng() % 2 ? sp + int32_t(rng() % 7000) : 0;
        const int32_t lo = s.start + int32_t(rng() % (s.end() - s.start)), hi = lo + 1 + int32_t(rng() % (s.end() - lo));
        // Each row of [lo, hi) is kept by exactly one rank.
        std::vector<int> kept(size_t(hi - lo), 0);
        for (int r = 0; r < W; ++r)
            for (int half = 0; half < 2; ++half) {
                const auto q = l20::shard_rows(s, half, r, lo, hi, W);
                for (int32_t x = q.lo; x < q.hi; ++x) { REQUIRE(x >= lo && x < hi); ++kept[size_t(x - lo)]; }
            }
        REQUIRE(std::all_of(kept.begin(), kept.end(), [](int k) { return k == 1; }));
        // The owner has every row of the window: its own shard and the 128 rows before it.
        const int32_t b0 = s.start + s.a_rows;
        for (int32_t c = (s.start / 128 + 1) * 128; c <= s.end(); c += 128) {
            const int o = l20::window_owner(s, c, W);
            if (s.sharded && s.b_rows > 0 && c > b0 && c - 128 < b0) { REQUIRE(o == -1); continue; } // in both halves
            REQUIRE(o >= 0 && o < W);
            if (!s.sharded) continue;
            const auto own = l20::shard_rows(s, c > b0 ? 1 : 0, o, s.start, s.end(), W);
            REQUIRE(c - 128 >= own.lo - 128 && c <= own.hi);
        }
        REQUIRE(l20::window_owner(s, s.start, W) == -1 && l20::window_owner(s, s.end() + 128, W) == -1);
    }
}

// Five short turns after a long prompt: each must find a boundary near its end and all frontier rows.
static void test_chain() {
    for (int32_t P0 : {20000, 33000, 65600}) { // the last chunk has 3,616, 232 and 64 rows
        int32_t P = P0;
        l20::Store st;
        st.init(8, 1ull << 30, l20::kDefaultStep, W);
        capture(st, 0, 0, P);
        auto pv = cold_prov(P);
        for (int turn = 0; turn < 6; ++turn) {
            const int32_t next = P + 300;
            const auto m = st.meta(turn, 1);
            const auto p = l20::plan(m, P - 1, next, C, pv, kTh);
            REQUIRE(p.found && P - p.boundary <= 128);
            check_coverage(m, p);
            const int32_t c = p.boundary;
            st.inherit(turn + 1, 1, turn, 1, c);
            const auto own = l20::covered_from({{shape_of(c, next - c), c, next}}, next);
            REQUIRE(own > next + 300 - l20::kTrapRows); // without inheritance the next turn would fail
            capture(st, turn + 1, c, next);
            pv.adopt_checkpoint(c);
            pv.observe_prefill_chunk(c, next - c, next, C, kTh, true);
            P = next;
        }
    }
    REQUIRE(l20::covered_from({{{}, 0, 100}, {{}, 200, 300}}, 300) == 200); // a gap ends the coverage

    // Chained-turn reach: 20 appended turns of +300/+500/+800/+1000 tokens must retain reach across turns
    // (Store::trim keeps up to kMaxStoredWindows = 17 distinct 128-token boundaries within kMaxReach) and
    // beat the old fixed 2048 step on every turn size.
    for (int32_t add : {300, 500, 800, 1000}) {
        auto run_chain = [&](int32_t step) {
            int32_t P = 20000;
            l20::Store st;
            st.init(2, 1ull << 30, step, W);
            capture(st, 0, 0, P);
            auto pv = cold_prov(P);
            int64_t total_probes = 0, uncovered = 0;
            for (int turn = 0; turn < 20; ++turn) {
                const int32_t cur = turn % 2;
                const int32_t nxt = 1 - cur;
                const int32_t P_next = P + add;
                st.inherit(nxt, 1, cur, 1, P);
                capture(st, nxt, P, P_next);
                pv.adopt_checkpoint(P);
                pv.observe_prefill_chunk(P, add, P_next, C, kTh, true);
                P = P_next;
                const auto m = st.meta(nxt, 1);
                REQUIRE(!m.empty() && int32_t(m.size()) <= l20::kMaxStoredWindows);
                REQUIRE(P - m.back().c <= l20::kMaxReach);
                for (int32_t d = 1; d <= l20::kMaxReach; d += 16) {
                    ++total_probes;
                    const auto p = l20::plan(m, P - d, P + 128, C, pv, kTh);
                    if (!p.found) {
                        ++uncovered;
                    } else {
                        check_coverage(m, p);
                    }
                }
            }
            return std::pair<int64_t, int64_t>{uncovered, total_probes};
        };
        const auto [unc_geom, tot_geom] = run_chain(l20::kDefaultStep);
        const auto [unc_2048, tot_2048] = run_chain(2048);
        std::printf("chain +%d (W=%d): geom uncovered %lld/%lld (%.1f%%) vs step2048 %lld/%lld (%.1f%%)\n",
                    add, W, static_cast<long long>(unc_geom), static_cast<long long>(tot_geom),
                    100.0 * double(unc_geom) / double(tot_geom),
                    static_cast<long long>(unc_2048), static_cast<long long>(tot_2048),
                    100.0 * double(unc_2048) / double(tot_2048));
        REQUIRE(tot_geom == tot_2048 && unc_geom * 100 < tot_geom * 10 && unc_geom < unc_2048);
    }
}

// Every row that the resumed run reads is restored, shared or computed by it.
static void check_coverage(const l20::Meta& m, const l20::Plan& p) {
    const int32_t c = p.boundary, P = p.prompt_len;
    REQUIRE(c % 128 == 0 && c < P && lo_of(m, c) >= 0);
    // Encoder layers: rows [c, P) read back to c - 127, which window(c) holds.
    REQUIRE(c - 127 >= c - ds41::kSwaWindow);
    // Decoder layer L of the cold run computes the rows from P - W_in(L) on. Rows below c come from the
    // frontier pass, which starts at frontier_from and loses 127 rows per layer like the trapezoid.
    for (int L = 20; L < ds41::kNumLayers; ++L) {
        const int32_t w = ds41::kSwaWindow + (ds41::kSwaWindow - 1) * (ds41::kNumLayers - 1 - L);
        const int32_t cold_from = std::max(0, P - w);
        if (cold_from < c) REQUIRE(p.frontier_from <= cold_from && p.frontier_from >= lo_of(m, c));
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
    const auto m = captured(20000); // geometric default: {19968, 19840, 19712, 19456, 18944, 17920}
    const auto pv = cold_prov(20000);
    REQUIRE(!l20::plan(m, 17919, 21000, C, pv, kTh).found);               // diverges below every boundary
    REQUIRE(l20::plan(m, 17920, 21000, C, pv, kTh).boundary == 17920);
    // A prompt that ends on a boundary needs at least one row to prefill: geometric steps back 128 rows.
    const auto cut = l20::plan(m, 19968, 19968, C, pv, kTh);
    REQUIRE(cut.boundary == 19840);
    check_coverage(m, cut);
    REQUIRE(l20::plan(m, 19969, 19969, C, pv, kTh).boundary == 19968);    // a truncated prompt
    // Explicit fixed step 2048 still offers {19968, 18432}.
    const auto m2048 = captured(20000, 2048);
    REQUIRE(!l20::plan(m2048, 18431, 21000, C, pv, kTh).found);
    REQUIRE(l20::plan(m2048, 18432, 21000, C, pv, kTh).boundary == 18432);
    const auto cut2048 = l20::plan(m2048, 19968, 19968, C, pv, kTh);
    REQUIRE(cut2048.boundary == 18432);
    check_coverage(m2048, cut2048);
    // Short 2K and 8K prompts with small tail edits (20..127 tokens below newest) hit 1920 and 8064 under geometric default.
    {
        const auto m2k = captured(2056);
        const auto pv2k = cold_prov(2056);
        const auto p2k = l20::plan(m2k, 2000, 2080, C, pv2k, kTh);
        REQUIRE(p2k.found && p2k.boundary == 1920);
        check_coverage(m2k, p2k);
        const auto m8k = captured(8206);
        const auto pv8k = cold_prov(8206);
        const auto p8k = l20::plan(m8k, 8150, 8250, C, pv8k, kTh);
        REQUIRE(p8k.found && p8k.boundary == 8064);
        check_coverage(m8k, p8k);
    }
    REQUIRE(!l20::plan(m, 20000, 21000, C, pr::Provenance{}, kTh).found); // rows of unknown class
    REQUIRE(!l20::plan(l20::Meta{}, 20000, 21000, C, pv, kTh).found);
    auto gap = m;
    for (auto& b : gap) b.frontier_lo = std::max(b.frontier_lo, std::min(b.c, 19000)); // starts too late
    REQUIRE(!l20::plan(gap, 19999, 20100, C, pv, kTh).found);
    REQUIRE(l20::plan(gap, 19999, 23000, C, pv, kTh).boundary == 19968); // needs no frontier row
}

static void test_fuzz() {
    std::mt19937 rng(7);
    int found = 0, with_frontier = 0;
    for (int i = 0; i < 200000; ++i) {
        const int32_t P0 = 300 + int32_t(rng() % 70000);
        const int32_t step = (i % 4 == 0) ? 0 : 128 * (1 + int32_t(rng() % 32));
        const auto m = captured(P0, step);
        const int32_t P = 1 + int32_t(rng() % (P0 + 6000));
        const int32_t lcp = std::max(1, std::min({P, P0, P0 - int32_t(rng() % 3000)}));
        const auto p = l20::plan(m, lcp, P, C, cold_prov(P0), kTh);
        if (!p.found) continue;
        ++found;
        with_frontier += p.frontier_rows() > 0;
        REQUIRE(p.boundary <= lcp);
        check_coverage(m, p);
    }
    std::printf("fuzz: %d plans, %d with frontier rows\n", found, with_frontier);
    REQUIRE(found > 10000 && with_frontier > 4000);
}

static void test_arena() {
    l20::Arena a;
    a.init(10 * 4096 + 5);
    REQUIRE(a.capacity() == 10 * 4096);
    const auto x = a.alloc(4096 * 3), y = a.alloc(1), z = a.alloc(4096 * 6);
    REQUIRE(x == 0 && y == 3 * 4096 && z == 4 * 4096 && a.used() == a.capacity());
    REQUIRE(a.alloc(1) == l20::Arena::kNone && a.alloc(0) == l20::Arena::kNone);
    a.free(y);
    REQUIRE(a.alloc(4097) == l20::Arena::kNone && a.alloc(4096) == y);
    a.free(x); a.free(y); a.free(z); a.free(z);
    REQUIRE(a.used() == 0 && a.alloc(4096 * 10) == 0);
}

// All ranks with their own store and memory. Each stored row carries the hash of the prompt up to that
// row, so a resume that reads a stale, foreign or misplaced row fails here.
static void test_store_contents() {
    constexpr int kSlots = 6;
    constexpr uint64_t kBudget = 160ull << 20;
    struct Rank { l20::Store st; std::map<uint64_t, uint64_t> mem; };
    std::vector<Rank> ranks(static_cast<size_t>(W));
    for (auto& r : ranks) r.st.init(kSlots, kBudget, 1024, W);
    struct Slot { std::vector<uint64_t> h; int32_t prompt = 0; uint64_t epoch = 1; };
    std::array<Slot, kSlots> slots;
    auto epoch_of = [&](int32_t s) { return slots[size_t(s)].epoch; };
    std::mt19937_64 rng(11);
    int resumes = 0, resumed_with_rows = 0, no_room = 0;
    auto extend = [&](Slot& s, int32_t n) {
        for (int32_t i = 0; i < n; ++i) s.h.push_back((s.h.empty() ? 1 : s.h.back()) * 1000003u + rng() % 97);
    };
    auto prefill = [&](int32_t id, int32_t from) {
        Slot& s = slots[size_t(id)];
        const int32_t P = int32_t(s.h.size());
        for (int32_t at = from; at < P;) {
            const int32_t n = std::min(C, P - at);
            const auto sh = shape_of(at, n);
            const bool lost = rng() % 20 == 0; // a forward that failed publishes nothing
            int have = 0;
            for (int r = 0; r < W; ++r) {
                auto& R = ranks[size_t(r)];
                auto p = R.st.begin(id, sh, P, 0, epoch_of);
                have += p != nullptr;
                if (!p || lost) continue;
                for (size_t i = 0; i < p->boundaries.size(); ++i) {
                    if (p->owners[i] == r) R.mem[p->window_off(int32_t(i))] = s.h[size_t(p->boundaries[i] - 1)];
                }
                for (int half = 0; half < 2; ++half) {
                    const auto q = p->held(half, r);
                    for (int32_t x = q.lo; x < q.hi; ++x) {
                        const int32_t k = p->storage_row(half, r, x);
                        REQUIRE(k >= 0 && k < p->max_rows && p->pre_mix_off(k) + 16 <= p->off + p->bytes());
                        R.mem[p->h4_off(k)] = s.h[size_t(x)];
                        R.mem[p->pre_mix_off(k)] = ~s.h[size_t(x)];
                    }
                }
                R.st.publish(id, s.epoch, p);
            }
            REQUIRE(have == 0 || have == W); // all ranks decide alike
            no_room += have == 0;
            at += n;
        }
        s.prompt = P;
    };
    for (int step = 0; step < 4000; ++step) {
        const int32_t d = int32_t(rng() % kSlots), c = int32_t(rng() % kSlots);
        Slot& D = slots[size_t(d)];
        const int op = int(rng() % 10);
        if (D.h.empty() || op == 0) { // a new conversation
            D = Slot{{}, 0, D.epoch + 1};
            extend(D, 200 + int32_t(rng() % 40000));
            prefill(d, 0);
        } else if (op == 1) { // decode, then go back to the prompt end and continue there
            extend(D, int32_t(rng() % 300));
            D.h.resize(size_t(D.prompt));
            for (auto& r : ranks) r.st.cut(d, D.prompt);
            extend(D, 1 + int32_t(rng() % 1500));
            prefill(d, D.prompt);
        } else if (op == 2) { // go back further
            const int32_t to = 1 + int32_t(rng() % D.prompt);
            D.h.resize(size_t(to));
            for (auto& r : ranks) r.st.cut(d, to);
            extend(D, 1 + int32_t(rng() % 1500));
            prefill(d, to);
        } else if (c != d) {
            const auto m = ranks[0].st.meta(d, D.epoch);
            for (auto& r : ranks) {
                const auto o = r.st.meta(d, D.epoch);
                REQUIRE(o.size() == m.size() && std::equal(m.begin(), m.end(), o.begin(), [](auto& x, auto& y) { return x.c == y.c && x.frontier_lo == y.frontier_lo; }));
            }
            if (m.empty()) continue;
            const int32_t b = m[size_t(rng() % m.size())].c, P = b + 1 + int32_t(rng() % 1200);
            const int32_t from = std::min(b, std::max(0, P - l20::kTrapRows));
            if (from < b && from < lo_of(m, b)) continue;
            std::vector<int> seen(size_t(b - from), 0);
            int windows = 0;
            for (int r = 0; r < W; ++r) {
                auto& R = ranks[size_t(r)];
                l20::PieceRef w;
                std::vector<l20::Store::Part> rows;
                REQUIRE(R.st.lookup(d, D.epoch, b, from, &w, &rows));
                const int32_t i = w->index_of(b);
                REQUIRE(i >= 0);
                if (w->owners[size_t(i)] == r) { ++windows; REQUIRE(R.mem.at(w->window_off(i)) == D.h[size_t(b - 1)]); }
                int32_t at = from;
                for (const auto& q : rows) {
                    REQUIRE(q.lo == at);
                    at = q.hi;
                    for (int half = 0; half < 2; ++half) {
                        const auto x = q.piece->held(half, r, q.lo, q.hi);
                        for (int32_t y = x.lo; y < x.hi; ++y) {
                            const int32_t k = q.piece->storage_row(half, r, y);
                            REQUIRE(R.mem.at(q.piece->h4_off(k)) == D.h[size_t(y)] && R.mem.at(q.piece->pre_mix_off(k)) == ~D.h[size_t(y)]);
                            ++seen[size_t(y - from)];
                        }
                    }
                }
                REQUIRE(at == b);
            }
            REQUIRE(windows == 1 && std::all_of(seen.begin(), seen.end(), [](int k) { return k == 1; }));
            ++resumes;
            resumed_with_rows += b > from;
            Slot& K = slots[size_t(c)];
            K = Slot{{D.h.begin(), D.h.begin() + b}, 0, K.epoch + 1};
            for (auto& r : ranks) r.st.inherit(c, K.epoch, d, D.epoch, b);
            extend(K, P - b);
            prefill(c, b);
        }
        for (auto& r : ranks) REQUIRE(r.st.used() == ranks[0].st.used() && r.st.used() <= kBudget);
    }
    REQUIRE(resumes > 500 && resumed_with_rows > 300 && ranks[0].st.evictions() > 50);
    REQUIRE(ranks[0].st.meta(0, slots[0].epoch + 1).empty()); // another epoch: unreachable
    for (auto& r : ranks) for (int s = 0; s < kSlots; ++s) r.st.drop(s);
    for (auto& r : ranks) REQUIRE(r.st.used() == 0); // nothing leaks
    std::printf("store: %d resumes checked row by row (%d with frontier rows), %llu evictions\n", resumes, resumed_with_rows,
                static_cast<unsigned long long>(ranks[0].st.evictions()));
}

// The first rows of a DS41_PREFIX_RESUME replay are not those of a cold prefill.
static void test_valid_from() {
    const int32_t P = 26000, start = 20480, valid = start + pr::kEncoderCone;
    l20::Store st;
    st.init(1, 1ull << 30, 1024, W);
    const auto full = st.begin(0, shape_of(start, P - start), P, 0, epoch0);
    const auto cut = st.begin(0, shape_of(start, P - start), P, valid, epoch0);
    REQUIRE(full && cut && cut->range.lo == std::max(valid, full->range.lo) && cut->range.hi == P);
    for (const int32_t c : cut->boundaries) REQUIRE(c - l20::kGranule >= valid);
    REQUIRE(st.begin(0, shape_of(start, P - start), P, P, epoch0) == nullptr);
    // A boundary right behind the inexact rows is not offered to a prompt that needs rows from before them.
    const int32_t late = P - 1000;
    st.publish(0, 1, st.begin(0, shape_of(start, P - start), P, late, epoch0));
    const auto m = st.meta(0, 1);
    REQUIRE(!m.empty());
    for (const auto& b : m) {
        REQUIRE(b.c - l20::kGranule >= late && b.frontier_lo >= late);
        REQUIRE(!l20::plan({b}, P, b.c + 100, C, cold_prov(P), kTh).found);
        REQUIRE(l20::plan({b}, P, b.c + l20::kTrapRows, C, cold_prov(P), kTh).found);
    }
}

// The engine runs a plan as a third kind of resume.
static void test_resume_plan() {
    const int32_t P0 = 20000, P = P0 + 280;
    const auto p = l20::plan(captured(P0), P0 - 1, P, C, cold_prov(P0), kTh);
    const auto r = l20::as_resume_plan(p, P0 - 1);
    REQUIRE(r.found && r.level == pr::kLevelL20 && r.level != pr::kLevelCone && r.level != pr::kLevelStrict);
    REQUIRE(r.replay_start == p.boundary && r.keep_len == p.boundary && r.keep_len % 128 == 0 && r.prompt_len == P && r.lcp == P0 - 1);
    REQUIRE(r.first_chunk == p.gate.first_chunk && r.micro && r.force_prefill_class && r.replay_rows() == P - p.boundary);
    REQUIRE(!l20::as_resume_plan(l20::Plan{}, 5).found);
    REQUIRE(pr::adopt_has_payload(pr::kAdoptFlagL20) && (pr::kAdoptFlagL20 & (pr::kAdoptFlagResume | pr::kAdoptFlagShare | 0xFFu)) == 0u);
    setenv("DS41_PREFIX_RESUME", "3", 1); // not a way to turn it on
    REQUIRE(pr::level_from_env() == pr::kLevelOff);
    unsetenv("DS41_PREFIX_RESUME");
}

// A submit as in ds41_engine_submit_internal: try `cur`, and after a refusal what `left` gives.
struct Submit {
    std::vector<int32_t> tried;  // plan levels
    pr::ResumeChoice used{};     // not found: checkpoint match or cold prefill
};
static Submit submit(pr::ResumeChoice cur, pr::ResumeFallbacks left, const std::set<int32_t>& refused, const std::set<int32_t>& parked) {
    Submit s;
    while (cur.plan.found) {
        s.tried.push_back(cur.plan.level);
        if (refused.count(cur.plan.level) == 0) { s.used = cur; break; }
        left.voted_down(cur.plan);
        cur = left.take([&](int32_t d) { return parked.count(d) != 0; });
    }
    return s;
}

// A Layer-20 plan that is voted down gives way to the replay plan it displaced, not to a cold prefill.
static void test_refused_plan_falls_back_to_replay() {
    using V = std::vector<int32_t>;
    const int32_t P0 = 128000, P = P0 + 280;
    pr::Inputs in{};
    in.lcp = P0 - 1; in.prompt_len = P; in.donor_len = P0; in.chunk = C; in.prov = cold_prov(P0); in.disp = kTh;
    const pr::ResumeChoice replay{pr::plan_best(pr::kLevelCone, in), 3, true};
    const pr::ResumeChoice ckpt20{l20::as_resume_plan(l20::plan(captured(P0), P0 - 1, P, C, in.prov, kTh), P0 - 1), 5, false};
    REQUIRE(replay.plan.found && replay.plan.level != pr::kLevelL20 && ckpt20.plan.found && ckpt20.plan.level == pr::kLevelL20);
    const int32_t R = replay.plan.level, L = pr::kLevelL20;

    pr::ResumeFallbacks left;
    REQUIRE(left.donor() == -1);
    left.displace(pr::ResumeChoice{}); // there was no plan to displace
    REQUIRE(left.donor() == -1 && !submit(ckpt20, left, {L}, {3, 5}).used.plan.found);
    left.displace(replay);
    REQUIRE(left.donor() == 3);
    REQUIRE((submit(ckpt20, left, {}, {3, 5}).tried == V{L}));

    const auto s = submit(ckpt20, left, {L}, {3, 5});
    REQUIRE((s.tried == V{L, R}) && s.used.plan.found && s.used.donor == 3 && s.used.unsafe);
    const auto& a = s.used.plan;
    const auto& b = replay.plan;
    REQUIRE(a.level == b.level && a.replay_start == b.replay_start && a.keep_len == b.keep_len && a.prompt_len == b.prompt_len &&
            a.lcp == b.lcp && a.first_chunk == b.first_chunk && a.micro == b.micro && a.force_prefill_class == b.force_prefill_class);
    REQUIRE(pr::plan_invariants_hold(a, in) && a.replay_rows() < P / 10); // a cold prefill has P rows

    // The replay is refused too, or its donor was evicted meanwhile: nothing is left, and nothing repeats.
    const auto both = submit(ckpt20, left, {L, R}, {3, 5});
    REQUIRE((both.tried == V{L, R}) && !both.used.plan.found && both.used.donor == -1);
    const auto evicted = submit(ckpt20, left, {L}, {5});
    REQUIRE((evicted.tried == V{L}) && !evicted.used.plan.found);

    // A running donor in front of both. No room for it (no vote): the Layer-20 plan, then the replay.
    left.displace(ckpt20);
    REQUIRE(left.donor() == 5);
    auto no_room = left;
    const auto next = no_room.take([](int32_t) { return true; });
    REQUIRE(next.plan.level == L && next.donor == 5 && no_room.donor() == 3);
    REQUIRE((submit(next, no_room, {L}, {3, 5}).tried == V{L, R}));
    auto donor_gone = left;
    REQUIRE(donor_gone.take([](int32_t d) { return d == 3; }).plan.level == R);
    // The running donor itself was voted down: no second resume, as before.
    pr::ResumeChoice live = replay;
    live.donor = 1;
    const auto refused_live = submit(live, left, {R}, {3, 5});
    REQUIRE((refused_live.tried == V{R}) && !refused_live.used.plan.found);
}

// All ranks, and one resume that a worker refuses although the others can run it. `roll_back` false is a
// rollback that resets only the child slot. True if the ranks still offer the same checkpoints and, after a
// full rollback, also evict in the same order.
static bool ranks_stay_equal(uint32_t seed, bool roll_back) {
    constexpr int kSlots = 6, kSteps = 120;
    struct Rank { l20::Store st; l20::Resume resume; };
    std::vector<Rank> ranks(static_cast<size_t>(W));
    for (auto& r : ranks) r.st.init(kSlots, 160ull << 20, 1024, W);
    std::array<uint64_t, kSlots> epoch;
    std::array<int32_t, kSlots> len{};
    epoch.fill(1);
    auto epoch_of = [&](int32_t s) { return epoch[size_t(s)]; };
    std::mt19937 rng(seed);
    auto prefill = [&](int32_t s, int32_t from, int32_t P) {
        for (int32_t at = from; at < P; at += std::min(C, P - at)) {
            const auto sh = shape_of(at, std::min(C, P - at));
            for (auto& r : ranks) r.st.publish(s, epoch_of(s), r.st.begin(s, sh, P, 0, epoch_of));
        }
        len[size_t(s)] = P;
    };
    auto equal = [&] {
        const auto& a = ranks[0].st;
        for (const auto& r : ranks) {
            if (roll_back && (r.st.eviction_order() != a.eviction_order() || r.st.used() != a.used() || r.st.evictions() != a.evictions())) return false;
            for (int32_t s = 0; s < kSlots; ++s) {
                const auto x = a.meta(s, epoch_of(s)), y = r.st.meta(s, epoch_of(s));
                if (!std::equal(x.begin(), x.end(), y.begin(), y.end(), [](auto& u, auto& v) { return u.c == v.c && u.frontier_lo == v.frontier_lo; })) return false;
            }
        }
        return true;
    };
    bool refused = false;
    int resumed_after = 0;
    for (int step = 0; step < kSteps || resumed_after == 0; ++step) {
        const int32_t d = int32_t(rng() % kSlots), c = int32_t(rng() % kSlots);
        if (len[size_t(d)] == 0 || c == d || rng() % 4 == 0) { // a new conversation
            ++epoch[size_t(d)];
            prefill(d, 0, 200 + int32_t(rng() % 40000));
        } else {
            const auto m = ranks[0].st.meta(d, epoch_of(d));
            if (m.empty()) continue;
            const int32_t b = m[rng() % m.size()].c, P = b + 1 + int32_t(rng() % 1200);
            const int32_t from = std::min(b, std::max(0, P - l20::kTrapRows));
            if (from < b && from < lo_of(m, b)) continue;
            ++epoch[size_t(c)];
            len[size_t(c)] = 0;
            const int no = !refused && step >= 10 ? 1 + int(rng() % uint32_t(W - 1)) : -1; // this worker says no
            bool all = true;
            for (int r = 0; r < W; ++r) {
                auto& R = ranks[size_t(r)];
                R.resume = l20::Resume{};
                const bool yes = r != no && R.st.lookup(d, epoch_of(d), b, from, &R.resume.window, &R.resume.rows);
                if (yes) R.st.inherit(c, epoch_of(c), d, epoch_of(d), b);
                all = all && yes;
            }
            if (!all) {
                if (no < 0) return false; // the stores differ already
                refused = true;
                ++epoch[size_t(c)]; // every rank resets the child
                for (auto& r : ranks) {
                    if (!roll_back) continue;
                    l20::rollback(r.st, r.resume);
                    REQUIRE(!r.resume.window && r.resume.rows.empty() && r.resume.slot == -1 && r.resume.boundary == 0);
                    REQUIRE(r.st.used() == 0 && r.st.eviction_order().empty() && r.st.ready());
                }
            } else {
                for (auto& r : ranks) r.resume = l20::Resume{}; // run_l20_resume
                resumed_after += refused;
                prefill(c, b, P);
            }
        }
        if (!equal()) return false;
    }
    return ranks[0].st.evictions() > 0;
}

static void test_refusal_keeps_ranks_equal() {
    int drifted = 0;
    for (uint32_t seed = 1; seed <= 200; ++seed) {
        REQUIRE(ranks_stay_equal(seed, true));
        drifted += !ranks_stay_equal(seed, false);
    }
    std::printf("refusal: 200 of 200 runs equal on all ranks; %d drift without the rollback\n", drifted);
    REQUIRE(drifted > 50); // the simulation sees the drift
}

// A piece that can never fit must not cost the other conversations their checkpoints.
static void test_piece_without_room_evicts_nothing() {
    l20::Store st;
    st.init(4, (W == 3 ? 171ull : 128ull) << 20, l20::kDefaultStep, W); // a rank share is 4/3 as large with three
    capture(st, 1, 0, 1000);
    capture(st, 2, 0, 600);
    const uint64_t used = st.used();
    REQUIRE(used > 0 && (st.eviction_order() == std::vector<int32_t>{1, 2}));
    // 16K rows in one block: one rank has 4,096 (5,462) of the frontier rows, 160 (213) MiB.
    const l20::ChunkShape unsplit{0, C, 0, true};
    REQUIRE(st.begin(0, unsplit, C, 0, epoch0) == nullptr);
    REQUIRE(st.evictions() == 0 && st.used() == used && (st.eviction_order() == std::vector<int32_t>{1, 2}));
    REQUIRE(!st.meta(1, 1).empty() && !st.meta(2, 1).empty());

    // It fits alone, but not next to the slot's own earlier piece.
    st.publish(0, 1, st.begin(0, {0, 8192, 0, true}, 8192, 0, epoch0));
    const uint64_t with_own = st.used();
    REQUIRE(with_own > used + (64ull << 20) && st.evictions() == 0);
    const l20::ChunkShape next{8192, 8000, 0, true};
    REQUIRE(st.begin(0, next, 16192, 0, epoch0) == nullptr);
    REQUIRE(st.evictions() == 0 && st.used() == with_own && !st.meta(1, 1).empty() && !st.meta(2, 1).empty());
    // The same piece for another slot has room once slot 0 goes: evict as many as needed, oldest first.
    const auto p = st.begin(3, next, 16192, 0, epoch0);
    REQUIRE(p && st.evictions() == 3);

    l20::Arena a;
    a.init(10 * 4096);
    const auto x = a.alloc(4096 * 4), y = a.alloc(4096 * 2), z = a.alloc(4096 * 4);
    REQUIRE(!a.fits_beside(0, {}) && a.fits_beside(4096 * 10, {}) && !a.fits_beside(4096 * 10 + 1, {}));
    REQUIRE(a.fits_beside(4096 * 4, {y}) && !a.fits_beside(4096 * 4 + 1, {y})); // two gaps, not one of 8
    REQUIRE(a.fits_beside(4096 * 6, {x}) && a.fits_beside(4096 * 6, {z, z}) && !a.fits_beside(1, {z, y, x}));
}

// The frontier rows run in one forward, so a plan has at most max_batch_tokens (DS41_PREFILL_CHUNK) of them.
static void test_plan_fits_the_chunk() {
    int found = 0, over = 0, moved = 0;
    for (const int32_t chunk : {1024, 2048, 2560, C}) {
        for (const int32_t step : {0, 128, 1024, 2048}) {
            for (int32_t P0 = 20000; P0 < 24096; P0 += 61) {
                const auto m = captured(P0, step);
                const auto pv = cold_prov(P0, chunk);
                for (const int32_t add : {1, 100, 500, 1024, 1500, 3000}) {
                    const int32_t P = P0 + add;
                    // The latest boundary that is admissible except for the number of its frontier rows.
                    int32_t latest = 0;
                    for (const auto& b : m) {
                        const int32_t from = std::min(b.c, std::max(0, P - l20::kTrapRows));
                        if (b.c < P0 && (from == b.c || from >= b.frontier_lo) &&
                            pr::checkpoint_gate(0, b.c, P, chunk, pv, kTh, true).allowed()) latest = std::max(latest, b.c);
                    }
                    const auto p = l20::plan(m, P0 - 1, P, chunk, pv, kTh);
                    const bool too_many = latest - (P - l20::kTrapRows) > chunk; // every rank would refuse it
                    REQUIRE(too_many ? p.boundary < latest : p.boundary == latest);
                    over += too_many;
                    moved += too_many && p.found;
                    if (!p.found) continue;
                    ++found;
                    REQUIRE(p.frontier_rows() <= chunk);
                    check_coverage(m, p);
                }
            }
        }
    }
    std::printf("chunk cap: %d plans, %d had too many frontier rows, %d of those moved to an earlier boundary\n", found, over, moved);
    REQUIRE(found > 1000 && over > 100 && moved > 100);
}

static void test_cost_and_memory() {
    REQUIRE(l20::kWindowBytes == 2621440u && l20::kFrontierRowBytes == 40976u);
    // At least the whole trapezoid in the decoder; equal to a plain prefill once the new rows cover it.
    REQUIRE(l20::cost_rows(40000, 45000) == pr::prefill_cost_rows(5000));
    REQUIRE(l20::cost_rows(40000, 40100) > pr::prefill_cost_rows(100));
    REQUIRE(l20::cost_rows(40000, 40100) < pr::prefill_cost_rows(pr::kExactMinReplay) / 2);
    for (int32_t P : {17000, 20000, 32768, 64000, 128000}) {
        l20::Store st;
        st.init(1, 1ull << 30, l20::kDefaultStep, W);
        capture(st, 0, 0, P);
        const auto m = st.meta(0, 1);
        REQUIRE(m.size() >= 2 && st.used() <= (W == 3 ? 128ull : 96ull) << 20);
        std::printf("%d ranks, %d tokens: %d boundaries %d..%d, frontier from %d, %.1f MiB on every rank\n", W, P, int(m.size()),
                    m.back().c, m.front().c, m.front().frontier_lo, double(st.used()) / (1 << 20));
    }
}

// DS41_L20_CKPT + DS41_FOLLOWUP_SHARED coexistence:
// Turn 1 (solo cold prefill) captures geometric boundaries; Turn 2 (packed multi-slot follow-up) inherits
// Turn 1's checkpoints and skips capture; Turn 3 (solo follow-up) inherits Turn 2 and captures its own
// range, leaving an uncaptured gap [P0, P1). Continuity (covered_from / lookup / plan) must refuse to
// bridge the gap while still allowing valid inherited boundaries and frontier-free resumes above the gap.
static void test_packed_followup_coexistence() {
    const int32_t P0 = 20000, P1 = 20300, P2 = 20600;
    l20::Store st;
    st.init(4, 1ull << 30, l20::kDefaultStep, W);
    // Turn 1: solo cold prefill [0, P0) on slot 0.
    capture(st, 0, 0, P0, /*epoch=*/1);
    auto pv = cold_prov(P0);

    // Turn 2: packed multi-slot follow-up [P0, P1) on slot 1 adopts slot 0 up to P0, does NOT capture.
    st.inherit(1, /*child_epoch=*/1, 0, /*donor_epoch=*/1, P0);
    pv.adopt_checkpoint(P0);
    pv.observe_prefill_chunk(P0, P1 - P0, P1, C, kTh, true);

    // A divergent follow-up after the packed turn still uses inherited boundaries <= P0 cleanly.
    const auto m1 = st.meta(1, 1);
    REQUIRE(!m1.empty() && m1.front().c == 19968);
    const auto p_after_packed = l20::plan(m1, 20250, 20500, C, pv, kTh);
    REQUIRE(p_after_packed.found && p_after_packed.boundary == 19968);
    check_coverage(m1, p_after_packed);
    l20::PieceRef w1;
    std::vector<l20::Store::Part> rows1;
    REQUIRE(st.lookup(1, 1, p_after_packed.boundary, p_after_packed.frontier_from, &w1, &rows1));

    // Turn 3: solo follow-up [P1, P2) on slot 2 inherits slot 1 (cut to P1; pieces end at P0) and captures [P1, P2).
    st.inherit(2, /*child_epoch=*/1, 1, /*donor_epoch=*/1, P1);
    capture(st, 2, P1, P2, /*epoch=*/1);
    pv.adopt_checkpoint(P1);
    pv.observe_prefill_chunk(P1, P2 - P1, P2, C, kTh, true);

    // Slot 2 has new boundary 20480 (whose window [20352, 20480) lies inside [P1, P2)), plus inherited <= 19968.
    // Because [P0, P1) was not captured, frontier_lo for 20480 MUST stop at P1 = 20300 (cannot cross the gap).
    const auto m2 = st.meta(2, 1);
    REQUIRE(lo_of(m2, 20480) == P1);
    REQUIRE(lo_of(m2, 19968) >= 0 && lo_of(m2, 19968) <= 17920);

    // Lookup for 20480 asking for frontier rows below the gap MUST fail closed.
    l20::PieceRef w_gap;
    std::vector<l20::Store::Part> rows_gap;
    REQUIRE(!st.lookup(2, 1, 20480, 18159, &w_gap, &rows_gap));

    // Turn 4a: diverges at 20550 with P = 20700 (needs frontier from 18159 < P1).
    // Must reject 20480 and fall back to inherited 19968 (continuous coverage without gap!).
    const auto p4a = l20::plan(m2, 20550, 20700, C, pv, kTh);
    REQUIRE(p4a.found && p4a.boundary == 19968);
    check_coverage(m2, p4a);
    REQUIRE(st.lookup(2, 1, p4a.boundary, p4a.frontier_from, &w_gap, &rows_gap));

    // Turn 4b: diverges at 20550 with P = 23100 (P - 20480 = 2620 >= kTrapRows -> needs 0 frontier rows).
    // Boundary 20480 IS valid and exact because no frontier rows below P1 are needed!
    const auto p4b = l20::plan(m2, 20550, 23100, C, pv, kTh);
    REQUIRE(p4b.found && p4b.boundary == 20480 && p4b.frontier_rows() == 0);
    check_coverage(m2, p4b);
    REQUIRE(st.lookup(2, 1, p4b.boundary, p4b.frontier_from, &w_gap, &rows_gap) && rows_gap.empty());
}

int main() {
    test_env();
    test_requirements();
    test_boundaries();
    test_arena();
    for (const int world : {4, 3}) {
        W = world;
        kTh.sp_min_m = sp_min();
        REQUIRE(kTh.sp_min_m == (W == 3 ? 256 : 640));
        test_rank_rows();
        test_shards_are_those_of_the_prefill();
        test_selected_splits();
        test_shapes();
        test_plan();
        test_chain();
        test_packed_followup_coexistence();
        test_fuzz();
        test_store_contents();
        test_valid_from();
        test_resume_plan();
        test_refused_plan_falls_back_to_replay();
        test_refusal_keeps_ranks_equal();
        test_piece_without_room_evicts_nothing();
        test_plan_fits_the_chunk();
        test_cost_and_memory();
    }
    std::printf("PASS l20 ckpt host\n");
    return 0;
}
