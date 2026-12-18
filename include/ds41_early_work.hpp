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
};
inline constexpr unsigned kDefaultMask = kAll;

// One tc-decode instantiation covers 1..16 rows, so a row's bits do not depend on
// how many rows share the batch. It also bounds the pinned and staging buffers.
inline constexpr int kMaxRows = 16;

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
inline unsigned mask() noexcept {
    static const unsigned m = parse(std::getenv("DS41_EARLY_WORK"));
    return m;
}

// Folded into the startup digest: ranks must agree on every bit that moves a collective.
inline constexpr uint64_t startup_tag(unsigned m) noexcept {
    const uint64_t c = m & (kEngramL14 | kDsparkSeed);
    return c ? (0x4557000000000000ULL | c) : 0ULL;
}

inline constexpr bool engram_l14_on(unsigned m, int M, bool split_graph, bool sharded, bool host_gather) noexcept {
    return (m & kEngramL14) != 0u && M >= 1 && M <= kMaxRows && split_graph && (!sharded || host_gather);
}

// A verify pass has rows that may be rejected. Passes whose rows are all committed
// seed the window directly (`auto_seed`), and the queued C1 pipeline seeds on its own.
inline constexpr bool seed_on(unsigned m, int M, bool dspark_window, bool auto_seed, bool queued_c1,
                              int max_tap_rows) noexcept {
    return (m & kDsparkSeed) != 0u && M >= 2 && M <= kMaxRows && M <= max_tap_rows &&
           dspark_window && !auto_seed && !queued_c1;
}

// How often each part ran (tests, diagnostics).
struct Stats {
    uint64_t l14 = 0, seeds = 0, staged_commits = 0, prefetches = 0;
};

// Rows [0, M) of the last verify pass, seeded into the staging buffer.
struct StagedSeed {
    int     M = 0;
    int32_t pos[kMaxRows]{};

    void clear() noexcept { M = 0; }
    void arm(const int32_t* positions, int rows) noexcept {
        M = (positions != nullptr && rows >= 1 && rows <= kMaxRows) ? rows : 0;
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
    int32_t row[kMaxRows]{};
    int32_t slot[kMaxRows]{};
    int32_t ring[kMaxRows]{}; // position modulo the window
};
inline CommitRows make_commit(const int32_t* slots, const int32_t* rows, const int32_t* positions,
                              int count, int window) noexcept {
    CommitRows c;
    c.n = count < kMaxRows ? count : kMaxRows;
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
