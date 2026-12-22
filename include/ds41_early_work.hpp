#pragma once

// ============================================================================
// include/ds41_early_work.hpp — decode work started before the critical path needs it
//
// `DS41_EARLY_WORK` is a decimal bit mask (unset or empty: the default, 0: off).
// Every part computes the same values with the same kernels; only when, on which
// stream and over which link the work runs changes.
//
//   1  Engram L14. Its rows are known a dozen layers before layer 14 needs them.
//      The sharded wkv projection runs on a side stream while the main stream is
//      in L1..L13, and its all-gather goes over the host links (the main thread is
//      idle there), so neither is on the path of layer 14 any more.
//   2  DSpark window seed. The seed of a verify row depends only on that row's taps
//      and position. All rows are seeded into a staging buffer right behind the
//      verify pass, while the host accepts; the commit copies the accepted rows.
//   4  Layer 1 Engram gap. While the GPU waits for the layer 1 rows (NVMe), a side
//      stream warms L2 with the head of the wkv shard that is read next.
//   8  Draft -> verify seam. While the host plans the verify batch, a side stream
//      warms L2 with layer 0's wq_a, wkv and wq_b shards.
//
// Bits 1 and 2 change the order or the carrier of a collective, so they are part of
// the startup agreement. Bits 4 and 8 only issue prefetch hints.
//
// `DS41_DSPARK_PREP_FAST` (default 1) lets bit 2 act on verify passes of up to 64 rows
// instead of 16. Above the limit the accepted rows are seeded inside the next draft:
// main_proj, its all-gather and three wkv projections, 27.5 MB of weights that show up
// as dspark_prep. It is carried as the internal mask bit kSeedWide.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::early_work {

enum Bits : unsigned {
    kEngramL14  = 1u,
    kDsparkSeed = 2u,
    kL1GapL2    = 4u,
    kSeamL2     = 8u,
    kAll        = 15u,
    kSeedWide   = 16u, // not a DS41_EARLY_WORK value: set by DS41_DSPARK_PREP_FAST, only with kDsparkSeed
};
// The bits that move a collective.
inline constexpr unsigned kCollectiveBits = kEngramL14 | kDsparkSeed | kSeedWide;
inline constexpr unsigned kDefaultMask = kAll;

// One tc-decode instantiation covers 1..16 rows, so a row's bits do not depend on
// how many rows share the batch. It also bounds the pinned and staging buffers.
inline constexpr int kMaxRows = 16;

// Row limit of the staged seed with kSeedWide, and the capacity of its buffers. Passes of 17..32 and
// 33..64 rows use wider instantiations of the same tc-decode kernel. Each accumulates K in the same
// order from zero in one warp per 16 rows, so a row keeps its bits (make test-dspark-prep-g16-gpu).
inline constexpr int kSeedMaxRows = 64;

inline constexpr size_t kL1GapBytes = 12u * 1024u * 1024u; // of 24 MB L2
inline constexpr int    kPfThreads  = 256;

inline bool recognised(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    unsigned x = 0u;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || p - v >= 2) return false;
        x = x * 10u + static_cast<unsigned>(*p - '0');
    }
    return x <= kAll;
}
inline unsigned parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDefaultMask;
    return recognised(v) ? static_cast<unsigned>(std::atoi(v)) : 0u;
}
// DS41_DSPARK_PREP_FAST: unset, empty or "1" is on, anything else is off.
inline bool parse_prep_fast(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0');
}
inline constexpr unsigned with_wide_seed(unsigned m, bool wide) noexcept {
    return (wide && (m & kDsparkSeed) != 0u) ? (m | kSeedWide) : (m & ~static_cast<unsigned>(kSeedWide));
}
inline unsigned mask() noexcept {
    static const unsigned m = with_wide_seed(parse(std::getenv("DS41_EARLY_WORK")),
                                             parse_prep_fast(std::getenv("DS41_DSPARK_PREP_FAST")));
    return m;
}

// Folded into the startup digest: ranks must agree on every bit that moves a collective.
inline constexpr uint64_t startup_tag(unsigned m) noexcept {
    const uint64_t c = m & kCollectiveBits;
    return c ? (0x4557000000000000ULL | c) : 0ULL;
}

inline constexpr bool engram_l14_on(unsigned m, int M, bool split_graph, bool sharded, bool host_gather) noexcept {
    return (m & kEngramL14) != 0u && M >= 1 && M <= kMaxRows && split_graph && (!sharded || host_gather);
}

inline constexpr int seed_row_limit(unsigned m) noexcept {
    return (m & kDsparkSeed) == 0u ? 0 : ((m & kSeedWide) != 0u ? kSeedMaxRows : kMaxRows);
}

// A verify pass has rows that may be rejected. Passes whose rows are all committed
// seed the window directly (`auto_seed`), and the queued C1 pipeline seeds on its own.
inline constexpr bool seed_on(unsigned m, int M, bool dspark_window, bool auto_seed, bool queued_c1,
                              int max_tap_rows) noexcept {
    return M >= 2 && M <= seed_row_limit(m) && M <= max_tap_rows &&
           dspark_window && !auto_seed && !queued_c1;
}

// How often each part ran (tests, diagnostics).
struct Stats {
    uint64_t l14 = 0, seeds = 0, staged_commits = 0, prefetches = 0;
};

// Rows [0, M) of the last verify pass, seeded into the staging buffer.
struct StagedSeed {
    int     M = 0;
    int32_t pos[kSeedMaxRows]{};

    void clear() noexcept { M = 0; }
    void arm(const int32_t* positions, int rows) noexcept {
        M = (positions != nullptr && rows >= 1 && rows <= kSeedMaxRows) ? rows : 0;
        for (int i = 0; i < M; ++i) pos[i] = positions[i];
    }
    // The staged value embeds the row's RoPE position, so the commit must use the same one.
    bool covers(const int32_t* rows, const int32_t* positions, int count) const noexcept {
        if (M <= 0 || count <= 0 || count > M) return false;
        for (int i = 0; i < count; ++i) {
            if (rows[i] < 0 || rows[i] >= M || positions[i] != pos[rows[i]]) return false;
        }
        return true;
    }
};

// By-value kernel argument of the commit: no metadata upload.
struct CommitRows {
    int32_t n = 0;
    int32_t row[kSeedMaxRows]{};
    int32_t slot[kSeedMaxRows]{};
    int32_t ring[kSeedMaxRows]{}; // position modulo the window
};
static_assert(sizeof(CommitRows) == 772, "stays far below the 4 KB kernel argument limit");
inline CommitRows make_commit(const int32_t* slots, const int32_t* rows, const int32_t* positions,
                              int count, int window) noexcept {
    CommitRows c;
    c.n = count < kSeedMaxRows ? count : kSeedMaxRows;
    for (int i = 0; i < c.n; ++i) {
        c.row[i]  = rows[i];
        c.slot[i] = slots[i];
        c.ring[i] = positions[i] % window;
    }
    return c;
}

// Prefetch plan: the first `head` bytes of every row of up to three weight shards. Taking a
// K prefix of each row, not whole rows, shortens every CTA of the GEMV by the same amount.
struct PfSpan {
    const uint8_t* ptr = nullptr;
    uint32_t rows = 0, stride = 0, head = 0;
};
inline PfSpan pf_span(const void* p, int row_off, int rows, int cols, size_t cap_bytes) noexcept {
    PfSpan s;
    if (p == nullptr || row_off < 0 || rows <= 0 || cols <= 0) return s;
    size_t head = cap_bytes / static_cast<size_t>(rows) / 128u * 128u;
    if (head > static_cast<size_t>(cols)) head = static_cast<size_t>(cols);
    if (head == 0u) return s;
    s.ptr    = static_cast<const uint8_t*>(p) + static_cast<size_t>(row_off) * static_cast<size_t>(cols);
    s.rows   = static_cast<uint32_t>(rows);
    s.stride = static_cast<uint32_t>(cols);
    s.head   = static_cast<uint32_t>(head);
    return s;
}

} // namespace ds41::early_work
