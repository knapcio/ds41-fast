// tests/test_csa2_groups_host.cpp: shared CSA2 page reads for decode steps of 9 to 192 rows
// (DS41_CSA2_SHARED_BIGM). The captured launches may depend on the row count only. The row groups
// travel in the metadata slab, and the score kernel divides its blocks among them at replay.

#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_longctx_decode.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ds41::runtime;

#define REQUIRE(c)                                                            \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

using Slots = std::vector<int32_t>;

Slots from_runs(const std::vector<int>& runs) {
    Slots out;
    for (size_t i = 0; i < runs.size(); ++i) out.insert(out.end(), runs[i], static_cast<int32_t>(i));
    return out;
}

// M rows of C slots, C <= M: even runs, random runs, interleaved rows, fork branches that return to
// a slot already seen, one row per slot with one long run, one slot.
std::vector<Slots> layouts(int m, int c, std::mt19937& rng) {
    std::vector<Slots> out;
    std::vector<int> even(c, m / c), ragged(c, 1);
    for (int i = 0; i < m % c; ++i) ++even[i];
    for (int i = c; i < m; ++i) ++ragged[rng() % static_cast<unsigned>(c)];
    out.push_back(from_runs(even));
    out.push_back(from_runs(ragged));
    Slots interleaved(m), forks = out[1], tail(m, 0);
    for (int i = 0; i < m; ++i) interleaved[i] = i % c;
    for (int i = 0; i < m; ++i)
        if (rng() % 4 == 0) forks[i] = static_cast<int32_t>(rng() % static_cast<unsigned>(c));
    for (int i = 0; i < c; ++i) tail[m - c + i] = i;
    out.insert(out.end(), {interleaved, forks, tail, Slots(m, 63)});
    return out;
}

void test_gate() {
    static_assert(!csa2_shared_decode(true, false, 8) && csa2_shared_decode(true, false, 9));
    static_assert(csa2_shared_decode(true, false, 192) && !csa2_shared_decode(true, false, 193));
    static_assert(!csa2_shared_decode(false, false, 192) && !csa2_shared_decode(true, true, 192));
    static_assert(csa2_cert_layer(2) && csa2_cert_layer(8) && csa2_cert_layer(14));
    static_assert(!csa2_cert_layer(20) && !csa2_cert_layer(24));
    unsetenv("DS41_CSA2_SHARED_BIGM");
    REQUIRE(csa2_shared_bigm_enabled());
    for (const char* v : {"0", "1", "", "00", "x"}) {
        setenv("DS41_CSA2_SHARED_BIGM", v, 1);
        REQUIRE(csa2_shared_bigm_enabled() == (std::strcmp(v, "0") != 0));
    }
    unsetenv("DS41_CSA2_SHARED_BIGM");
    // Every reachable tile fits the table: the workspace holds 16 or 32 rows, or the whole batch.
    for (int m = 1; m <= kDecodeGraphMaxM; ++m)
        for (int cap : {16, 32}) REQUIRE(lctx_group_tiles(m, std::min(m, cap)) <= kLctxMaxTiles);
    static_assert(LctxQueryGroups::max_rows <= 255);
}

// The buffers have the exact size, so a sanitizer reports any access past the rows or the tiles.
void check_packing(const Slots& slots, int cap) {
    const int m = static_cast<int>(slots.size());
    const int tile_rows = std::min(cap, LctxQueryGroups::max_rows);
    const int tiles = (m + tile_rows - 1) / tile_rows;
    REQUIRE(lctx_group_tiles(m, cap) == tiles);
    std::unique_ptr<LctxQueryGroups[]> table(new LctxQueryGroups[tiles]);
    std::memset(static_cast<void*>(table.get()), 0xA5, sizeof(LctxQueryGroups) * tiles);
    REQUIRE(pack_lctx_query_groups(slots.data(), m, cap, table.get(), tiles) == tiles);

    int next = 0;
    for_each_lctx_group_tile(m, cap, [&](int tile, int first, int n) {
        REQUIRE(tile * tile_rows == first && first == next && n == std::min(tile_rows, m - first));
        const LctxQueryGroups& g = table[tile];
        REQUIRE(g.count >= 1 && g.count <= n && g.first[0] == 0 && g.first[g.count] == n);
        for (int j = 0; j < g.count; ++j) {
            const int lo = first + g.first[j], hi = first + g.first[j + 1];
            REQUIRE(lo == next && hi > lo && hi - lo <= LctxQueryGroups::max_width);
            REQUIRE(hi - lo <= lctx_group_width(hi - lo));
            for (; next < hi; ++next) REQUIRE(slots[next] == slots[lo]);
            // Nothing to share is left behind: two groups of one slot touch only after a full group.
            if (hi < first + n && slots[hi] == slots[lo]) REQUIRE(hi - lo == LctxQueryGroups::max_width);
        }
        for (int j = g.count + 1; j <= LctxQueryGroups::max_rows; ++j) REQUIRE(g.first[j] == 0);
    });
    REQUIRE(next == m);

    // Physical slot IDs do not matter, only the runs.
    Slots renamed = slots;
    for (auto& s : renamed) s = 1000 - 7 * s;
    std::unique_ptr<LctxQueryGroups[]> again(new LctxQueryGroups[tiles]);
    REQUIRE(pack_lctx_query_groups(renamed.data(), m, cap, again.get(), tiles) == tiles);
    REQUIRE(std::memcmp(table.get(), again.get(), sizeof(LctxQueryGroups) * tiles) == 0);

    // A table that is too small is refused and not touched.
    REQUIRE(pack_lctx_query_groups(renamed.data(), m, cap, again.get(), tiles - 1) == 0);
    REQUIRE(std::memcmp(table.get(), again.get(), sizeof(LctxQueryGroups) * tiles) == 0);
}

void test_packing() {
    std::mt19937 rng(13);
    for (int m = 9; m <= kDecodeGraphMaxM; ++m)
        for (int c = 1; c <= std::min(m, 64); ++c)
            for (const Slots& slots : layouts(m, c, rng))
                for (int cap : {16, 32}) check_packing(slots, cap);
    for (int cap : {1, 7, 9, 31, 33, 64}) check_packing(from_runs({3, 8, 9, 1, 1, 17, 25}), cap);

    LctxQueryGroups g[kLctxMaxTiles];
    const Slots slots(192, 1);
    REQUIRE(pack_lctx_query_groups(nullptr, 9, 16, g, kLctxMaxTiles) == 0);
    REQUIRE(pack_lctx_query_groups(slots.data(), 9, 16, nullptr, kLctxMaxTiles) == 0);
    REQUIRE(pack_lctx_query_groups(slots.data(), 9, 0, g, kLctxMaxTiles) == 0);
    REQUIRE(pack_lctx_query_groups(slots.data(), 0, 16, g, kLctxMaxTiles) == 0);
    REQUIRE(pack_lctx_query_groups(slots.data(), 192, 15, g, kLctxMaxTiles) == 0);
    // Five rows of one stream and three of the next cross no tile, the third stream crosses row 16.
    const Slots mixed = from_runs({5, 3, 6, 4});
    REQUIRE(pack_lctx_query_groups(mixed.data(), 18, 16, g, kLctxMaxTiles) == 2);
    const uint8_t head[] = {0, 5, 8, 14, 16};
    REQUIRE(g[0].count == 4 && std::equal(head, head + 5, g[0].first));
    REQUIRE(g[1].count == 1 && g[1].first[1] == 2);
}

// The grids of launch_decode_indexer_mxf4_radix, captured and eager.
constexpr int kSeedPages = ds41::longctx::kDecodeSeedKeys / 64;
constexpr LctxGroupGrid kSeedGrid{8 * kSeedPages, 1, kSeedPages};
LctxGroupGrid scan_grid(int capacity_pages) {
    const int lo = std::max(1, (capacity_pages + 1022) / 1023);
    return {96, lo, std::max(96, lo)};
}

void test_grid() {
    std::vector<LctxGroupGrid> grids{kSeedGrid};
    for (int pages : {1, 512, 1023, 1024, 2048, 4096, 16384, 32768}) grids.push_back(scan_grid(pages));
    for (int pages : {1, 2, 7, 47, 48, 500, 1024, 16384})
        for (int budget : {48, 96}) grids.push_back({budget, (pages + 1022) / 1023, pages});
    for (const auto& grid : grids) {
        for (int rows = 1; rows <= LctxQueryGroups::max_rows; ++rows) {
            const int blocks = grid.blocks(rows);
            for (int groups = 1; groups <= rows; ++groups) {
                const int splits = grid.splits(groups);
                // The splits of a launch whose grid is sized for exactly this many groups.
                REQUIRE(splits == std::min(std::max(grid.min_splits, grid.budget / groups), grid.max_splits));
                // Every (group, split) has a block. They come first, in the order of dim3(splits, groups).
                REQUIRE(groups * splits <= blocks);
                for (int b = 0; b < blocks; ++b) {
                    const bool active = b / splits < groups;
                    REQUIRE(active == (b < groups * splits));
                    if (active) REQUIRE((b / splits) * splits + b % splits == b && b % splits < splits);
                }
                // Replayed group counts keep the GPU as busy as a grid of their own.
                if (grid.budget == 96 && grid.max_splits >= 96) REQUIRE(groups * splits > 96 - groups);
            }
        }
    }
    // A grid per possible group would give 4 groups in a 32-row tile 4 * 96 / 32 = 12 busy blocks.
    REQUIRE(scan_grid(1024).splits(4) == 24 && scan_grid(1024).blocks(32) == 96);
    for (int g = 1; g <= 8; ++g) REQUIRE(kSeedGrid.splits(g) == kSeedPages);
    REQUIRE(kSeedGrid.blocks(32) == 256 && kSeedGrid.splits(32) == 8);
    for (int rows = 1; rows <= 8; ++rows)
        REQUIRE(lctx_group_width(rows) >= rows && (rows == 1 || lctx_group_width(rows) < 2 * rows));
    // Only rows without neighbours are not pruned. The kernel picks its variant by width.
    for (int rows = 1; rows <= LctxQueryGroups::max_width; ++rows)
        REQUIRE(lctx_group_prunes(rows) == (rows > 1) &&
                lctx_group_prunes(rows) == lctx_group_prunes(lctx_group_width(rows)));
}

// The page ranges of lctx_mq_radix_score_rows. Each row scores each of its pages exactly once, for
// every number of groups: seed pages first, then the rest, or everything in one pass. In a certified
// launch, a group that is not pruned (every third one here, or all) leaves everything to the last pass.
void test_pages() {
    auto visit = [](const LctxGroupGrid& grid, int rows, int groups, auto range, std::vector<int>& seen, int pages) {
        for (int b = 0; b < grid.blocks(rows); ++b) {
            const int splits = grid.splits(groups), group = b / splits, split = b % splits;
            if (group >= groups) continue;
            const auto [begin, end] = range(group);
            if (end <= begin) continue;
            const int per_split = (end - begin + splits - 1) / splits;
            REQUIRE(per_split * 64 <= 65535); // 16-bit histogram bins
            const int lo = begin + split * per_split, hi = std::min(end, lo + per_split);
            for (int pg = lo; pg < hi; ++pg) ++seen[static_cast<size_t>(group) * pages + pg];
        }
    };
    for (int capacity : {2048, 16384}) {
        const LctxGroupGrid scan = scan_grid(capacity);
        for (int groups : {1, 2, 3, 4, 7, 8, 9, 16, 31, 32}) {
            for (int pages : {9, 31, 32, 33, 97, 800, 1600, capacity}) {
                const int seed_end = std::min(pages, kSeedPages);
                const std::vector<int> once(static_cast<size_t>(groups) * pages, 1);
                std::vector<int> full(once.size());
                visit(scan, 32, groups, [&](int) { return std::pair(0, pages); }, full, pages);
                REQUIRE(full == once);
                for (int every : {0, 1, 3}) {
                    auto prunes = [&](int g) { return lctx_group_prunes(every != 0 && g % every == 0 ? 1 : 2); };
                    std::vector<int> cert(once.size());
                    visit(kSeedGrid, 32, groups, [&](int g) { return std::pair(0, prunes(g) ? seed_end : 0); }, cert, pages);
                    for (int g = 0; g < groups; ++g)
                        REQUIRE(cert[static_cast<size_t>(g) * pages] == (prunes(g) ? 1 : 0));
                    visit(scan, 32, groups, [&](int g) { return std::pair(prunes(g) ? seed_end : 0, pages); }, cert, pages);
                    REQUIRE(cert == once);
                }
            }
        }
    }
}

// The slot-dependent part of the key, as forward_tokens builds it.
DecodeGraphKey key_for(const Slots& slots, bool shared_bigm, int max_pos = 100000) {
    DecodeGraphKey key{};
    key.M = static_cast<int32_t>(slots.size());
    key.do_head = key.keep_full_logits = key.has_spec_snapshot = 1;
    key.short_idx_skip = decode_short_idx_skip_mask(max_pos, true);
    const bool grouped = csa2_shared_decode(shared_bigm, false, key.M);
    key.longctx_flags = grouped ? 7u : 3u;
    const bool same = std::all_of(slots.begin(), slots.end(), [&](int32_t s) { return s == slots[0]; });
    const DecodeSlotLayout layout = decode_slot_layout(key.M, same, true, grouped, key.short_idx_skip);
    key.all_same_slot = layout.one_slot;
    key.mixed_slots = layout.mixed_slots;
    return key;
}

using KeySet = std::unordered_set<DecodeGraphKey, DecodeGraphKeyHash>;

void test_key_invariance() {
    std::mt19937 rng(29);
    for (int m = 9; m <= kDecodeGraphMaxM; ++m) {
        for (int pos : {400, 800, 100000}) {
            KeySet on, off, one_slot;
            for (int c = 1; c <= std::min(m, 64); ++c) {
                for (const Slots& slots : layouts(m, c, rng)) {
                    const bool same = std::all_of(slots.begin(), slots.end(), [&](int32_t s) { return s == slots[0]; });
                    // Above kSwaWindow rows the KV writers take a contiguous path for one slot.
                    ((same && m > ds41::kSwaWindow) ? one_slot : on).insert(key_for(slots, true, pos));
                    off.insert(key_for(slots, false, pos));
                }
            }
            REQUIRE(on.size() == 1);
            REQUIRE(one_slot.size() == (m > ds41::kSwaWindow ? 1u : 0u));
            for (const auto& k : one_slot) REQUIRE(on.count(k) == 0);
            // Never more keys than with the flag off, whose keys are those of v0.11.1.
            REQUIRE(off.size() == ((m >= 64 || pos > 511) ? 2u : 1u));
            REQUIRE(on.size() + one_slot.size() <= off.size());
            for (const auto& k : on) REQUIRE(off.count(k) == 0);
            for (uint8_t seg : {kDecodeGraphSegmentFull, kDecodeGraphSegmentA, kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
                KeySet split;
                for (const auto& k : on) split.insert(make_decode_graph_segment_key(k, seg, 3));
                REQUIRE(split.size() == 1);
            }
        }
    }
    // Small steps keep their key: the flag does not reach them.
    for (int m = 1; m <= 8; ++m) REQUIRE(key_for(Slots(m, 0), true) == key_for(Slots(m, 0), false));
}

// Four streams of 1 to 6 rows have 1,296 splits, of which 1,226 have 9 rows or more. The previous
// key captured a graph for each. Now the row count alone decides, and the cache never evicts.
void test_cache_churn() {
    struct Destroy { void operator()(int) const noexcept {} };
    for (bool shared : {false, true}) {
        SpeculativeDecodeGraphCacheT<int, Destroy> cache;
        std::set<int> row_counts;
        int steps = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const auto before = cache.stats();
            for (int code = 0; code < 6 * 6 * 6 * 6; ++code) {
                const Slots slots = from_runs({1 + code % 6, 1 + code / 6 % 6, 1 + code / 36 % 6, 1 + code / 216});
                if (slots.size() < 9) continue;
                row_counts.insert(static_cast<int>(slots.size()));
                ++steps;
                DecodeGraphKey base = key_for(slots, shared);
                base.generation = cache.generation();
                for (uint8_t seg : {kDecodeGraphSegmentA, kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
                    const DecodeGraphKey key = make_decode_graph_segment_key(base, seg, 3);
                    int exec = 0;
                    if (cache.find(key, exec)) REQUIRE(exec == base.M * 10 + seg);
                    else if (cache.should_capture_on_miss(key)) cache.insert(key, base.M * 10 + seg);
                    else cache.record_eager_fallback();
                }
            }
            const auto after = cache.stats();
            REQUIRE(after.evictions == 0 && after.eager_fallbacks == 0);
            REQUIRE(after.captures == 3 * row_counts.size());
            if (pass == 1) REQUIRE(after.captures == before.captures);
        }
        REQUIRE(steps == 2 * 1226);
        REQUIRE(row_counts.size() == 16); // 9..24
    }
}

// The groups travel in the one copy of the step: always inside its prefix, never in the window rows.
void test_slab() {
    using ds41::p17g::DecodeMetaSlab;
    using ds41::p17g::decode_meta_slab_copy_bytes;
    constexpr size_t begin = offsetof(DecodeMetaSlab, csa2_groups);
    constexpr size_t end = begin + sizeof(DecodeMetaSlab::csa2_groups);
    static_assert(begin == offsetof(DecodeMetaSlab, sample_temps) + sizeof(DecodeMetaSlab::sample_temps));
    static_assert(end <= offsetof(DecodeMetaSlab, batch_win_prev));
    static_assert(sizeof(DecodeMetaSlab::csa2_groups) == kLctxMaxTiles * sizeof(LctxQueryGroups));
    std::unique_ptr<DecodeMetaSlab> host(new DecodeMetaSlab{}), device(new DecodeMetaSlab{});
    std::mt19937 rng(5);
    for (int m = 9; m <= kDecodeGraphMaxM; ++m) {
        REQUIRE(decode_meta_slab_copy_bytes(m) >= end);
        for (int cap : {16, 32}) {
            const Slots slots = layouts(m, 1 + static_cast<int>(rng() % 9u), rng)[1];
            const int tiles = pack_lctx_query_groups(slots.data(), m, cap, host->csa2_groups, kLctxMaxTiles);
            REQUIRE(tiles == lctx_group_tiles(m, cap));
            std::memcpy(static_cast<void*>(device.get()), host.get(), decode_meta_slab_copy_bytes(m));
            int rows = 0;
            for (int t = 0; t < tiles; ++t) {
                const LctxQueryGroups& g = device->csa2_groups[t];
                rows += g.first[g.count];
            }
            REQUIRE(rows == m);
            for (int i = 0; i < kDecodeGraphMaxM; ++i) REQUIRE(device->sample_temps[i] == 0.0f);
            for (int i = 0; i < ds41::kSwaWindow; ++i) REQUIRE(device->batch_win_prev[i] == 0);
        }
    }
}

} // namespace

int main() {
    test_gate();
    test_packing();
    test_grid();
    test_pages();
    test_key_invariance();
    test_cache_churn();
    test_slab();
    std::puts("CSA2 row groups: packing, block grid, page cover, graph keys and slab PASS");
}
