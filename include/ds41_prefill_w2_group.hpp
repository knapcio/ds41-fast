#pragma once
// DS41_PREFILL_W2_GROUP: the last expert matrix (W2) of a prefill layer over groups of rows that share experts.
//
// W2 reads the activations of all rows once per band of output columns, because only a narrow band of all rows fits into
// the L2 cache. Half the rows leave room for a band twice as wide, so the activations are read half as often. The price:
// an expert with rows in both halves is read twice. So the rows are sorted first, by the rarest of their six experts, and
// most rare experts then have all their rows in one half.
//
// Every rank keeps the rows it owns: they change places only among each other. W1/W3 still read a row at its old place and
// W2 works on the new places. The last store of the reduce puts every row back. Within a row nothing changes: the shared
// expert, then the slots 0..5 in their order, then the ranks in theirs.
//
// Both ranks build the map from the same routing, so they agree without a message.
//
// Host and device code. The kernels are in ds41_prefill_w2_group.cuh.

#include "ds41_config.h"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define DS41_W2G_HD __host__ __device__ __forceinline__
#else
#define DS41_W2G_HD inline
#endif

namespace ds41::w2_group {

inline constexpr int kMaxGroups = 4;
inline constexpr int kStrip     = 256; // rows of a rank that one block of the map kernels takes

// DS41_PREFILL_W2_GROUP: 1 = on, everything else = off. Without it TpFeaturePolicy::w2_groups decides: on with two nodes,
// off with four. Other numbers have no groups.
inline constexpr bool parse_switch(const char* raw, bool by_default) noexcept {
    return raw && raw[0] ? raw[0] == '1' && raw[1] == '\0' : by_default;
}
inline bool env_switch(bool by_default) noexcept { return parse_switch(std::getenv("DS41_PREFILL_W2_GROUP"), by_default); }
inline constexpr bool world_ok(int world) noexcept { return world == 2; }
// Four ranks have it in the paired 32K layer only, see quarters().
inline constexpr bool pair_world_ok(int world) noexcept { return world == 4; }

// `stride` rows of every rank, one rank after the other, from row `first` on.
struct RowRange {
    int first  = 0;
    int stride = 0;
};

// Where the rows of a pass are before (`from`) and after the sort (`to`). Every rank has `own` places, and place i of a
// rank is the i-th one of its parts of the ranges. Padding is allowed in one range only and lies behind the rows of the
// last rank. It stays there.
struct Layout {
    int      world  = 0;
    int      rows   = 0; // without padding
    int      own    = 0;
    int      n_from = 0;
    int      n_to   = 0;
    RowRange from[kMaxGroups]{};
    RowRange to[kMaxGroups]{};

    DS41_W2G_HD int places() const noexcept { return world * own; }
    // Rows of `rank`, the others of its places are padding.
    DS41_W2G_HD int live(int rank) const noexcept {
        const int n = rows - rank * own;
        return n < 0 ? 0 : n < own ? n : own;
    }
    DS41_W2G_HD static int at(const RowRange* r, int rank, int i) noexcept {
        while (i >= r->stride) i -= (r++)->stride;
        return r->first + rank * r->stride + i;
    }
    DS41_W2G_HD int old_row(int rank, int i) const noexcept { return at(from, rank, i); }
    DS41_W2G_HD int new_row(int rank, int i) const noexcept { return at(to, rank, i); }
    DS41_W2G_HD static int range(const RowRange* r, int n, int row) noexcept {
        int g = 0;
        while (g + 1 < n && row >= r[g + 1].first) ++g;
        return g;
    }
    DS41_W2G_HD int group(int row) const noexcept { return range(to, n_to, row); }
    // Rows of group g without padding.
    DS41_W2G_HD int group_rows(int g) const noexcept {
        const int n = rows - to[g].first, all = world * to[g].stride;
        return n < all ? n : all;
    }
};

// Sort key of a row: the rarest expert it has. Among equally rare ones the lower ID.
inline constexpr int kKeyIdBits = 9;
static_assert(kNumRoutedExperts <= (1 << kKeyIdBits));
inline constexpr int kNoKey = 0x7f7f7f7f; // of padding, what a byte-wise memset gives
DS41_W2G_HD int expert_key(int pairs, int eid) noexcept { return (pairs << kKeyIdBits) + eid; }
DS41_W2G_HD int key_expert(int key) noexcept { return key & ((1 << kKeyIdBits) - 1); }

// The bands of a group have this many tiles of 256 columns, today's pass has one for as many rows. The store of the reduce
// is compiled for this width.
inline constexpr int kBandTiles = 2;

// One band of one group: a launch of W2 and a packet.
struct Packet {
    const prefill_p16b::W2DirectMrBandPlan* plan = nullptr; // rows per rank, padding
    int    group   = 0;
    int    band    = 0; // of the group
    int    row0    = 0; // first row of the group
    int    rows    = 0; // of the group, without padding
    int    own_row = 0; // first place of the group among those of a rank
    size_t at      = 0; // first float among those of a rank
};

// One chunk of two ranks in two halves with their bands, or !valid.
struct Halves {
    bool                                            valid = false;
    Layout                                          layout{};
    std::array<prefill_p16b::W2DirectMrBandPlan, 2> bands{};

    int packets() const noexcept { return bands[0].num_bands + bands[1].num_bands; }
    Packet packet(int p, int hidden) const noexcept {
        const int   g = p / bands[0].num_bands, b = p % bands[0].num_bands, own_row = layout.to[g].first / layout.world;
        const auto& plan = bands[static_cast<size_t>(g)];
        return {&plan, g, b, layout.to[g].first, layout.group_rows(g), own_row,
                static_cast<size_t>(own_row) * static_cast<size_t>(hidden) + static_cast<size_t>(b) * plan.q_elems};
    }
};
inline Halves plan_halves(int rows, int hidden, size_t max_q_bytes, int world, int max_packets) noexcept {
    Halves h{};
    if (!world_ok(world) || rows <= 0) return h;
    const int own  = static_cast<int>(tp::sp_stride(rows, world));
    const int half = (own / 2 + 1) & ~1; // the band plan and the KV pairs want even strides
    if (own % 2 != 0 || half >= own || world * own - rows >= own - half) return h; // the padding stays in the second half
    Layout& l = h.layout;
    l.world   = world;
    l.rows    = rows;
    l.own     = own;
    l.n_from  = 1;
    l.from[0] = {0, own};
    l.n_to    = 2;
    l.to[0]   = {0, half};
    l.to[1]   = {world * half, own - half};
    for (int g = 0; g < 2; ++g) {
        const auto& p = h.bands[static_cast<size_t>(g)] =
            prefill_p16b::plan_w2_direct_mr_bands(l.group_rows(g), hidden, max_q_bytes, 0, 0, 0, -1, world);
        if (!p.valid || p.q_rows != l.to[g].stride || p.tiles_per_band != kBandTiles || p.sub_nt != kBandTiles) return h;
    }
    h.valid = h.bands[0].num_bands == h.bands[1].num_bands && h.packets() <= max_packets;
    return h;
}

// Four ranks run a pair of chunks as four parts. The sorted rows fill the same four ranges, so nothing changes for the
// ring. The next layer starts with the rows of the first part while the last set is still on the cable. So no row of the
// first part may be in the last set: launch_map() exchanges those with non-first-part rows from the preceding
// `swap_span(l) = max(from[0].stride, to[2].stride)` places.
inline constexpr int kMaxTail = 4096; // max rows of a rank scanned per pass in rt_w2_group_free_first_kernel
DS41_W2G_HD int swap_span(const Layout& l) noexcept {
    return l.from[0].stride > l.to[2].stride ? l.from[0].stride : l.to[2].stride;
}
inline Layout quarters(const std::array<int, 4>& rows, int world) noexcept {
    Layout l{};
    if (!pair_world_ok(world)) return l;
    int first = 0, own = 0;
    for (int i = 0; i < 4; ++i) {
        const int n = rows[static_cast<size_t>(i)];
        if (n <= 0 || n % world != 0 || n / world > 65536) return Layout{}; // no padding, bounded place index
        l.from[i] = l.to[i] = {first, n / world};
        first += n;
        own += n / world;
    }
    // By pigeonhole: if t <= F1 rows of the first part land in the last Z = to[3].stride places,
    // at most F1 - t lie in the preceding span = max(F1, to[2].stride) places, leaving >= t spares.
    // Both scan passes fit in pick[2][kMaxTail] / before[kMaxTail / 32], and place indices fit in uint16_t.
    const int last = l.to[3].stride;
    const int span = swap_span(l);
    if (last > kMaxTail || span > kMaxTail || span > own - last || own > 65536) return Layout{};
    l.world  = world;
    l.rows   = first;
    l.own    = own;
    l.n_from = l.n_to = 4;
    return l;
}

// Where the reduce stores the rows of a rank: row i goes to row to[i] of the output, or on four ranks to the part of the
// output that begins with a row not above to[i].
struct RowTable {
    const int32_t*           to = nullptr;
    std::array<uint16_t*, 4> part{};
    std::array<int, 4>       first{};
};

// What W2 reads, counted from the CSR: `bounds` are group * experts + i -> first pair of active expert i in the group, and
// behind the last group the end of the expert.
struct Reads {
    int visits = 0; // experts of the groups together, each one is read once per band of columns
    int tiles  = 0; // of 128 rows
};
inline Reads count_reads(const int32_t* bounds, int groups, int active) noexcept {
    Reads r{};
    for (int g = 0; g < groups; ++g) {
        const int32_t* const lo = bounds + g * kNumRoutedExperts;
        for (int i = 0; i < active; ++i) {
            const int n = lo[i + kNumRoutedExperts] - lo[i];
            r.visits += n > 0;
            r.tiles += (n + 127) / 128;
        }
    }
    return r;
}

// Does the pass in groups take less time? Times of one GB10 with two ranks' width, fitted to 160 real layers of 12288
// and 16384 rows. Only the cost of a visit is higher than in that fit (11.4), as made-up layers with an even spread show it:
// more than about 280 extra visits at 12288 rows lose time.
// The map is the same on both ranks, and so are the counts and the answer.
inline constexpr int64_t kPairGain  = 622;       // x 0.1 ns: the activations of a pair are read half as often
inline constexpr int64_t kVisitCost = 135'000;   // one more expert to read
inline constexpr int64_t kFixedCost = 7'500'000; // the map, the shared rows and the scattered store of the reduce
inline constexpr bool worth_it(int pairs, int extra_visits) noexcept {
    return kPairGain * pairs - kVisitCost * extra_visits - kFixedCost > 0;
}
// Every expert in both groups would still pay (from 15901 rows): nobody has to count.
inline constexpr bool always_worth_it(int pairs) noexcept { return worth_it(pairs, kNumRoutedExperts); }

// Four ranks read the activations as often as before, so only fewer visits can pay for the map. A calculated limit, not a
// measured one yet.
inline constexpr int kMinSavedVisits = 300;

// The ranks have to order the rows alike, and the ring would not notice if they did not. So this is part of what they
// agree on. Raise the number when the map or the order of the packets changes.
inline constexpr uint64_t kMapRevision = 2;
inline constexpr uint64_t agreement_tag() noexcept {
    uint64_t h = 14695981039346656037ull;
    for (const uint64_t v : {kMapRevision, uint64_t(kPairGain), uint64_t(kVisitCost), uint64_t(kFixedCost),
                             uint64_t(kMinSavedVisits), uint64_t(kMaxTail)}) h = (h ^ v) * 1099511628211ull;
    return h;
}

// Forgets a buffer and frees it, unless the GPU may still use it (`keep`, after a fence that failed).
template <class T, class Free>
void drop(T*& p, bool keep, Free&& free) noexcept {
    if (p && !keep) free(p);
    p = nullptr;
}

// The tables of one pass in one block of memory.
struct Tables {
    int32_t* key    = nullptr; // [places] rarest expert of the row
    int32_t* order  = nullptr; // [places] rows with the same expert in front of it, in its block
    int32_t* hist   = nullptr; // [world * strips * experts]
    int32_t* new_of = nullptr; // [places] old row -> new row
    int32_t* old_of = nullptr; // [places] new row -> old row, -1 = padding
    int32_t* own    = nullptr; // [own] where the reduce puts the i-th row of this rank
    int32_t* bounds = nullptr; // [(kMaxGroups + 1) * experts], see count_reads()
    int32_t* row13  = nullptr; // [pairs] old rows, for W1/W3
    int32_t* row2   = nullptr; // [pairs] new rows, for W2
    float*   rw     = nullptr; // [pairs]
    uint8_t* slot   = nullptr; // [pairs]
    int32_t* saved  = nullptr; // [1] visits that the sorted order saves, quarters() only

    DS41_W2G_HD static constexpr size_t strips(size_t own) noexcept { return (own + kStrip - 1u) / kStrip; }
    // For any split of `places` rows and padding among at most four ranks.
    static constexpr size_t hist_words(size_t places) noexcept { return (strips(places) + 4u) * kNumRoutedExperts; }
    static constexpr size_t bytes(size_t places) noexcept {
        const size_t pairs = places * kTopK;
        return sizeof(int32_t) * (1u + 5u * places + hist_words(places) + (kMaxGroups + 1u) * kNumRoutedExperts + 3u * pairs) + pairs;
    }
    static Tables in(void* mem, size_t places) noexcept {
        const size_t pairs = places * kTopK;
        int32_t* p = static_cast<int32_t*>(mem);
        const auto take = [&p](size_t n) noexcept { int32_t* const at = p; p += n; return at; };
        Tables t{};
        t.saved  = take(1u);
        t.key    = take(places);
        t.order  = take(places);
        t.new_of = take(places);
        t.old_of = take(places);
        t.own    = take(places);
        t.hist   = take(hist_words(places));
        t.bounds = take((kMaxGroups + 1u) * kNumRoutedExperts);
        t.row13  = take(pairs);
        t.row2   = take(pairs);
        t.rw     = reinterpret_cast<float*>(take(pairs));
        t.slot   = reinterpret_cast<uint8_t*>(p);
        return t;
    }
};

} // namespace ds41::w2_group
