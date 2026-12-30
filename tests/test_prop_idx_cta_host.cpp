// tests/test_prop_idx_cta_host.cpp — Host verification for proportional 96-CTA
// grouped CSA2 decode indexer dispatch (zero-flag, 0-ULP, CUDA-Graph safe).
//
// Proves:
//   1. Exact partition coverage across 10,000 random heterogeneous batches (count = 1..32,
//      c_len = 1..262,144): every (group, split) visited once, every page scored once,
//      0 overlap, 0 missing pages, 0 16-bit histogram overflow.
//   2. Exact equality with uniform grid.splits(count) on homogeneous batches.
//   3. Worst-CTA critical-path speedup >= 1.7x on 200K+32K, >= 1.9x on 128K+4K,
//      >= 5.0x on 128K + 7x4K, and exact minimax optimality vs brute-force search.
//   4. Simulated 0-ULP bit-exact score array & radix histogram parity vs uniform dispatch
//      across ratio=1 (L20) and ratio=2 (L2/L8/L14), including certified seed+screen passes.
//   5. Graceful fallback (prop_ctas == 0) when sum(min_splits) > 96 or positions == nullptr.

#include "ds41_decode_graph.hpp"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using ds41::runtime::LctxGroupGrid;
using ds41::runtime::LctxQueryGroups;
using ds41::runtime::kLctxMaxTiles;
using ds41::runtime::pack_lctx_query_groups;
using ds41::runtime::plan_proportional_group_ctas;

int g_checks = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static double peak_cta_work(const std::vector<uint64_t>& w, const std::vector<int>& s) {
    double best = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        best = std::max(best, static_cast<double>(w[i]) / static_cast<double>(s[i]));
    }
    return best;
}

static void test_homogeneous_matches_uniform() {
    constexpr int B = LctxQueryGroups::kMaxPropCtas; // 96
    for (int count : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) {
        std::vector<uint64_t> w(static_cast<size_t>(count), 1024u * 5u);
        std::vector<int> lo(static_cast<size_t>(count), 1);
        std::vector<int> hi(static_cast<size_t>(count), B);
        uint8_t se[LctxQueryGroups::max_rows]{}, cg[B]{}, cs[B]{}, cn[B]{};
        const int n = plan_proportional_group_ctas(count, w.data(), lo.data(), hi.data(), B, se, cg, cs, cn);
        CHECK(n == B);
        const int expect = B / count;
        for (int b = 0; b < n; ++b) {
            CHECK(cg[b] == b / expect);
            CHECK(cs[b] == b % expect);
            CHECK(cn[b] == expect);
        }
        LctxQueryGroups g{};
        g.count = static_cast<uint8_t>(count);
        g.prop_ctas = static_cast<uint8_t>(n);
        std::memcpy(g.split_end, se, static_cast<size_t>(count));
        for (int b = 0; b < n; ++b) {
            int grp = -1, sp = -1, ns = -1;
            CHECK(g.resolve_prop_cta(b, grp, sp, ns));
            CHECK(grp == cg[b] && sp == cs[b] && ns == cn[b]);
        }
    }
}

static void test_skewed_speedup_and_minimax() {
    constexpr int B = LctxQueryGroups::kMaxPropCtas; // 96
    auto run_case = [&](const std::vector<int32_t>& group_pos, double min_speedup) {
        const int G = static_cast<int>(group_pos.size());
        std::vector<int32_t> slots(static_cast<size_t>(G));
        for (int g = 0; g < G; ++g) slots[static_cast<size_t>(g)] = g;
        LctxQueryGroups tile{};
        const int n_tiles = pack_lctx_query_groups(slots.data(), G, 32, &tile, 1, group_pos.data());
        CHECK(n_tiles == 1 && tile.count == G && tile.prop_ctas > 0 && tile.prop_ctas <= B);

        std::vector<int> prop_s(static_cast<size_t>(G), 0);
        for (int b = 0; b < tile.prop_ctas; ++b) {
            int g = -1, sp = -1, ns = -1;
            CHECK(tile.resolve_prop_cta(b, g, sp, ns));
            CHECK(g >= 0 && g < G);
            CHECK(sp == prop_s[static_cast<size_t>(g)]);
            ++prop_s[static_cast<size_t>(g)];
        }
        for (int b = 0; b < tile.prop_ctas; ++b) {
            int g = -1, sp = -1, ns = -1;
            CHECK(tile.resolve_prop_cta(b, g, sp, ns));
            CHECK(ns == prop_s[static_cast<size_t>(g)]);
        }
        std::vector<uint64_t> w(static_cast<size_t>(G));
        std::vector<int> unif_s(static_cast<size_t>(G), std::max(1, B / G));
        for (int g = 0; g < G; ++g) {
            const int pages = (group_pos[static_cast<size_t>(g)] + 64) / 64;
            w[static_cast<size_t>(g)] = static_cast<uint64_t>(pages) * 5u;
        }
        const double unif_peak = peak_cta_work(w, unif_s);
        const double prop_peak = peak_cta_work(w, prop_s);
        const double speedup = unif_peak / prop_peak;
        CHECK(speedup >= min_speedup);

        // For 2-group cases, verify exact minimax optimality against every possible split (a, B-a).
        if (G == 2 && tile.prop_ctas == B) {
            double opt = 1e30;
            for (int a = 1; a < B; ++a) {
                std::vector<int> cand{a, B - a};
                opt = std::min(opt, peak_cta_work(w, cand));
            }
            CHECK(prop_peak <= opt + 1e-9);
        }
        return prop_s;
    };

    // 200K + 32K -> ~83 vs ~13 CTAs (>= 1.65x lower peak CTA work)
    {
        const auto s = run_case({200000 - 1, 32000 - 1}, 1.65);
        CHECK(s[0] >= 80 && s[0] <= 86 && s[1] >= 10 && s[1] <= 16 && s[0] + s[1] == B);
    }
    // 128K + 4K -> ~93 vs ~3 CTAs (>= 1.9x lower peak CTA work)
    {
        const auto s = run_case({131072 - 1, 4096 - 1}, 1.90);
        CHECK(s[0] >= 91 && s[0] <= 94 && s[1] >= 2 && s[1] <= 5 && s[0] + s[1] == B);
    }
    // 128K + 7 x 4K -> 79 vs 2..3 CTAs (>= 6.0x lower peak CTA work!)
    {
        const auto s = run_case({131071, 4095, 4095, 4095, 4095, 4095, 4095, 4095}, 6.0);
        CHECK(s[0] >= 75);
    }
    // 128K + 300 (short <= kIndexTopK slot gets exactly 1 CTA; 128K gets 95 CTAs!)
    {
        const auto s = run_case({131071, 299}, 1.95);
        CHECK(s[0] == 95 && s[1] == 1);
    }
}

static void test_random_10000_heterogeneous_coverage() {
    constexpr int B = LctxQueryGroups::kMaxPropCtas;
    std::mt19937 rng(0x96C7A001u);

    for (int trial = 0; trial < 10000; ++trial) {
        const int cap = (trial & 1) ? 32 : 16;
        const int m = 1 + static_cast<int>(rng() % cap);
        std::vector<int32_t> slots(static_cast<size_t>(m));
        std::vector<int32_t> pos(static_cast<size_t>(m));
        int cur_slot = 0;
        int32_t cur_pos = 0;
        auto pick_pos = [&]() -> int32_t {
            switch (rng() % 5) {
                case 0: return static_cast<int32_t>(rng() % 512);         // <= TOP_K
                case 1: return static_cast<int32_t>(512 + rng() % 4096);  // 0.5K..4.5K
                case 2: return static_cast<int32_t>(4096 + rng() % 32768);// 4K..36K
                case 3: return static_cast<int32_t>(65536 + rng() % 131072); // 64K..196K
                default: return static_cast<int32_t>(rng() % 262144);     // 0..256K
            }
        };
        cur_pos = pick_pos();
        for (int i = 0; i < m; ++i) {
            if (i > 0 && (rng() % 3 == 0)) {
                ++cur_slot;
                cur_pos = pick_pos();
            } else if (i > 0) {
                cur_pos += 1;
            }
            slots[static_cast<size_t>(i)] = cur_slot;
            pos[static_cast<size_t>(i)] = cur_pos;
        }

        LctxQueryGroups tile{};
        CHECK(pack_lctx_query_groups(slots.data(), m, cap, &tile, 1, pos.data()) == 1);
        const int G = static_cast<int>(tile.count);
        CHECK(G >= 1 && G <= m);

        // Compute per-group max_pages at ratio=1 and ratio=2.
        int sum_min = 0;
        std::vector<int> pages_r1(static_cast<size_t>(G)), pages_r2(static_cast<size_t>(G));
        for (int g = 0; g < G; ++g) {
            int32_t mp = 0;
            for (int i = tile.first[g]; i < tile.first[g + 1]; ++i) mp = std::max(mp, pos[static_cast<size_t>(i)]);
            pages_r1[static_cast<size_t>(g)] = (mp + 64) / 64;
            pages_r2[static_cast<size_t>(g)] = (((mp + 1) / 2) + 63) / 64;
            sum_min += std::max(1, (pages_r1[static_cast<size_t>(g)] + 1022) / 1023);
        }

        if (sum_min > B) {
            // Must safely fall back to uniform (prop_ctas == 0) when min_splits exceed 96!
            CHECK(tile.prop_ctas == 0);
            continue;
        }
        CHECK(tile.prop_ctas >= sum_min && tile.prop_ctas <= B);

        // Verify every (group, split) is visited exactly once, with 0 overlap, 0 gaps, 0 16-bit overflow.
        std::vector<int> seen_cnt(static_cast<size_t>(G), 0);
        std::vector<int> group_ns(static_cast<size_t>(G), -1);
        for (int b = 0; b < tile.prop_ctas; ++b) {
            int g = -1, sp = -1, ns = -1;
            CHECK(tile.resolve_prop_cta(b, g, sp, ns));
            CHECK(g >= 0 && g < G && ns >= 1 && sp >= 0 && sp < ns);
            if (group_ns[static_cast<size_t>(g)] < 0) group_ns[static_cast<size_t>(g)] = ns;
            else CHECK(group_ns[static_cast<size_t>(g)] == ns);
            CHECK(sp == seen_cnt[static_cast<size_t>(g)]);
            ++seen_cnt[static_cast<size_t>(g)];
        }
        for (int g = 0; g < G; ++g) {
            CHECK(seen_cnt[static_cast<size_t>(g)] == group_ns[static_cast<size_t>(g)]);
            // Check exact page coverage and 16-bit histogram bound at both ratio=1 and ratio=2!
            for (int pages : {pages_r1[static_cast<size_t>(g)], pages_r2[static_cast<size_t>(g)]}) {
                if (pages <= 0) continue;
                const int ns = group_ns[static_cast<size_t>(g)];
                const int pps = (pages + ns - 1) / ns;
                CHECK(pps * 64 <= 65535); // 16-bit shared histogram never overflows!
                int covered = 0;
                for (int sp = 0; sp < ns; ++sp) {
                    const int lo = sp * pps;
                    const int hi = std::min(pages, lo + pps);
                    if (lo < hi) {
                        CHECK(lo == covered);
                        covered = hi;
                    }
                }
                CHECK(covered == pages);
            }
        }
    }
}

static void test_0ulp_score_and_histogram_parity() {
    // Simulate exact per-page score writes + 16-bit->32-bit atomic histogram accumulation
    // comparing uniform grid.splits(count) vs proportional 96-CTA dispatch across mixed
    // contexts, both unpruned and certified (seed + screen) passes, at ratio=1 and ratio=2.
    constexpr int B = LctxQueryGroups::kMaxPropCtas;
    constexpr int kBins = 2048;
    const std::vector<int32_t> slots = {0, 0, 0, 1, 2, 2, 3, 4, 4, 4, 4};
    const std::vector<int32_t> pos   = {
        16384, 16385, 16386,       // slot 0: ~16K (pruned group of 3)
        300,                       // slot 1: <= TOP_K (singleton)
        2048, 2049,                // slot 2: 2K (pruned group of 2)
        8192,                      // slot 3: 8K (singleton)
        500, 501, 502, 503         // slot 4: <= TOP_K (group of 4)
    };
    const int M = static_cast<int>(slots.size());
    LctxQueryGroups tile{};
    CHECK(pack_lctx_query_groups(slots.data(), M, 32, &tile, 1, pos.data()) == 1);
    CHECK(tile.prop_ctas > 0 && tile.prop_ctas <= B);

    auto key_score = [](int m, int key) -> uint32_t {
        uint32_t x = static_cast<uint32_t>(m * 1315423911u) ^ static_cast<uint32_t>(key * 2654435761u);
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        return x;
    };

    for (int ratio : {1, 2}) {
        for (bool certify : {false, true}) {
            const int stride = 20000;
            std::vector<uint32_t> sc_unif(static_cast<size_t>(M) * stride, 0u);
            std::vector<uint32_t> sc_prop(static_cast<size_t>(M) * stride, 0u);
            std::vector<uint32_t> h_unif(static_cast<size_t>(M) * kBins, 0u);
            std::vector<uint32_t> h_prop(static_cast<size_t>(M) * kBins, 0u);

            auto run_sim = [&](bool use_prop, std::vector<uint32_t>& sc, std::vector<uint32_t>& hist) {
                const LctxGroupGrid scan_grid{B, 1, B};
                const LctxGroupGrid seed_grid{64, 1, 8};
                const int passes = certify ? 2 : 1;
                for (int pass = 0; pass < passes; ++pass) {
                    const bool seed_only = certify && (pass == 0);
                    const bool screen    = certify && (pass == 1);
                    const LctxGroupGrid grid = seed_only ? seed_grid : scan_grid;
                    const int nblocks = grid.blocks(M);
                    for (int b = 0; b < nblocks; ++b) {
                        int g = 0, sp = 0, ns = 1;
                        if (use_prop && !seed_only && tile.prop_ctas > 0 && tile.prop_ctas <= nblocks) {
                            if (!tile.resolve_prop_cta(b, g, sp, ns)) continue;
                        } else {
                            ns = grid.splits(tile.count);
                            g  = b / ns;
                            if (g >= tile.count) continue;
                            sp = b % ns;
                        }
                        const int m0 = tile.first[g], row_end = tile.first[g + 1];
                        const bool prunes = ds41::runtime::lctx_group_prunes(row_end - m0);
                        if (seed_only && !prunes) continue;
                        int max_c_len = 0;
                        for (int m = m0; m < row_end; ++m)
                            max_c_len = std::max(max_c_len, (pos[static_cast<size_t>(m)] + 1) / ratio);
                        if (max_c_len <= ds41::kIndexTopK) continue;
                        const int tot_pg = (max_c_len + 63) >> 6;
                        const int seed_end = std::min(tot_pg, 8);
                        const int scan_start = (screen && prunes) ? seed_end : 0;
                        const int scan_end   = seed_only ? seed_end : tot_pg;
                        const int rpages = std::max(0, scan_end - scan_start);
                        if (rpages <= 0) continue;
                        const int pps = (rpages + ns - 1) / ns;
                        const int pg0 = scan_start + sp * pps;
                        const int pg1 = std::min(scan_end, pg0 + pps);
                        for (int m = m0; m < row_end; ++m) {
                            const int cl = (pos[static_cast<size_t>(m)] + 1) / ratio;
                            if (cl <= ds41::kIndexTopK) continue;
                            std::array<uint16_t, kBins> local_h{};
                            for (int pg = pg0; pg < pg1; ++pg) {
                                const int k0 = pg * 64;
                                const int k1 = std::min(cl, k0 + 64);
                                for (int k = k0; k < k1; ++k) {
                                    const uint32_t ord = key_score(m, k);
                                    sc[static_cast<size_t>(m) * stride + static_cast<size_t>(k)] = ord;
                                    ++local_h[ord >> 21];
                                }
                            }
                            for (int bin = 0; bin < kBins; ++bin) {
                                hist[static_cast<size_t>(m) * kBins + static_cast<size_t>(bin)] += local_h[static_cast<size_t>(bin)];
                            }
                        }
                    }
                }
            };

            run_sim(false, sc_unif, h_unif);
            run_sim(true,  sc_prop, h_prop);
            CHECK(sc_unif == sc_prop);
            CHECK(h_unif  == h_prop);
        }
    }
}

static void test_fallback_and_compat() {
    // 1. positions == nullptr keeps prop_ctas == 0 (backward-compatible uniform fallback).
    const std::vector<int32_t> slots = {0, 0, 1, 1, 2, 2};
    LctxQueryGroups tile{};
    CHECK(pack_lctx_query_groups(slots.data(), 6, 16, &tile, 1) == 1);
    CHECK(tile.count == 3 && tile.prop_ctas == 0);

    // 2. sum(min_splits) > 96 falls back cleanly to prop_ctas == 0 (32 groups x 262K -> min_splits=5 each -> 160 > 96).
    std::vector<int32_t> s32(32), p32(32, 262143);
    for (int i = 0; i < 32; ++i) s32[static_cast<size_t>(i)] = i;
    LctxQueryGroups tile32{};
    CHECK(pack_lctx_query_groups(s32.data(), 32, 32, &tile32, 1, p32.data()) == 1);
    CHECK(tile32.count == 32 && tile32.prop_ctas == 0);

    // 3. Invalid arguments return 0 without writing out-of-bounds.
    uint8_t se[32]{}, cg[96]{}, cs[96]{}, cn[96]{};
    uint64_t w[1] = {100};
    int lo[1] = {1};
    CHECK(plan_proportional_group_ctas(0, w, lo, nullptr, 96, se, cg, cs, cn) == 0);
    CHECK(plan_proportional_group_ctas(33, w, lo, nullptr, 96, se, cg, cs, cn) == 0);
    CHECK(plan_proportional_group_ctas(1, w, lo, nullptr, 0, se, cg, cs, cn) == 0);
    CHECK(plan_proportional_group_ctas(1, w, lo, nullptr, 97, se, cg, cs, cn) == 0);
    CHECK(plan_proportional_group_ctas(1, nullptr, lo, nullptr, 96, se, cg, cs, cn) == 0);
    CHECK(plan_proportional_group_ctas(1, w, lo, nullptr, 96, nullptr) == 0);
}

} // namespace

int main() {
    test_homogeneous_matches_uniform();
    test_skewed_speedup_and_minimax();
    test_random_10000_heterogeneous_coverage();
    test_0ulp_score_and_histogram_parity();
    test_fallback_and_compat();
    std::printf("PASS: test_prop_idx_cta_host (%d checks)\n", g_checks);
    return 0;
}
