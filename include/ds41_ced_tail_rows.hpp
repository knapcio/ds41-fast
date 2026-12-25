// include/ds41_ced_tail_rows.hpp — which rows of the decoder tail of a prompt the experts, the read-ahead and the row
// exchange still handle on one and two nodes. Plain arithmetic for the runtime and tests/test_ced_tail_rows_host.cpp.
//
// Behind layer 19 every layer needs 127 rows less than the one before (ced_exact_compute_tail_for_layer). Two nodes
// split the rows in blocks and cut them only at layers 20, 24, 28, 32 and 36, so the oldest 127 to 508 rows of a layer
// feed nothing any more. Three and four nodes deal their rows out one by one and drop them at every layer.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace ds41::ced_tail {

// DS41_CED_TAIL_ROWS, the sum of
//   1  two nodes: the experts skip the rows that no later layer reads
//   2  the experts of the next layer are guessed only from rows that it computes
//   4  two nodes: a cut sends only the rows that change their node
enum : int { kExperts = 1, kGuess = 2, kReshard = 4, kAll = 7 };
// On with two nodes. One node would only guess from fewer rows, which is not measured there.
inline constexpr int default_mask(int world) noexcept { return world == 2 ? kAll : 0; }

// Three and four nodes keep their schedule. The ranks compare the value at startup: with different lists of rows they
// would wait for different experts. `shared_pass`: this chunk goes through the layers together with chunks of other
// prompts (DS41_PREFILL_SHARED). On two nodes it then keeps all rows, because the shared expert waits at the front of
// the output of the experts, and the buffers of a part hold only the rows of its chunk.
inline int mask_from_env(int world, bool shared_pass = false) noexcept {
    if (world > 2 || (world == 2 && shared_pass)) return 0;
    const char* const raw = std::getenv("DS41_CED_TAIL_ROWS");
    if (!raw || raw[0] == '\0') return default_mask(world);
    const int v = std::atoi(raw);
    return v < 0 || v > kAll ? default_mask(world) : v;
}

// Rows at the end of a chunk that the experts of a layer have to compute, and those of the layer behind it.
struct Rows {
    int live = std::numeric_limits<int>::max();
    int next = std::numeric_limits<int>::max();
};

// Rows at the front that the experts skip. One row is always left, because a chunk without rows has no wave.
inline constexpr int dead_rows(int rows, int live) noexcept {
    return rows <= 1 ? 0 : rows - std::max(1, std::min(rows, live));
}

// The rows that change their node when the front `drop` rows of a chunk in blocks go away. Row numbers count from the
// front of the old chunk. Returns the largest number of rows from one rank to another, the stride of the packed buffers.
// `moved_only`: a row that stays on its rank also keeps its place in memory and is not counted.
template <typename Range>
inline int reshard_plan(int world, int rank, int rows, int drop, int old_stride, int new_stride, bool moved_only,
                        Range& send, Range& recv) noexcept {
    int pair_cap = 0;
    for (int src = 0; src < world; ++src) {
        const int s_lo = src * old_stride;
        const int s_hi = std::min(rows, (src + 1) * old_stride);
        for (int dst = 0; dst < world; ++dst) {
            const int d_lo = drop + dst * new_stride;
            const int d_hi = std::min(rows, drop + (dst + 1) * new_stride);
            const int lo   = std::max(s_lo, d_lo);
            const int hi   = std::min(s_hi, d_hi);
            const int cnt  = moved_only && src == dst ? 0 : std::max(0, hi - lo);
            pair_cap       = std::max(pair_cap, cnt);
            if (src == rank) { send.lo[dst] = lo; send.cnt[dst] = cnt; }
            if (dst == rank) { recv.lo[src] = lo; recv.cnt[src] = cnt; }
        }
    }
    return pair_cap;
}

// The three ways through a cut.
//   Moved   only the rows that change their node. Send and receive buffer both lie in the scratch buffer.
//   All     every row of the new blocks goes through the exchange, also from a rank to itself. The scratch buffer holds
//           what is sent, and afterwards the new block as a whole.
//   Gather  every rank gets all rows that are left.
enum class Exchange { Moved, All, Gather };

// Picks the way and fills the plan that belongs to it. The result is the same on all ranks. If the two buffers of Moved
// do not fit (only with DS41_PREFILL_CHUNK of 5,121 or less), the rows are planned again as without DS41_CED_TAIL_ROWS:
// All must never run with the plan of Moved, in which the rows that stay are missing.
template <typename Range>
inline Exchange plan_exchange(int world, int rank, int rows, int drop, int old_stride, int new_stride, bool moved_only,
                              size_t row_bytes, size_t scratch_bytes, Range& send, Range& recv, int& pair_cap) noexcept {
    const auto fits = [&](size_t buffers) {
        return pair_cap < old_stride &&
               buffers * static_cast<size_t>(world) * static_cast<size_t>(pair_cap) * row_bytes <= scratch_bytes;
    };
    if (moved_only) {
        pair_cap = reshard_plan(world, rank, rows, drop, old_stride, new_stride, true, send, recv);
        if (fits(2u)) return Exchange::Moved;
    }
    pair_cap = reshard_plan(world, rank, rows, drop, old_stride, new_stride, false, send, recv);
    return pair_cap > 0 && fits(1u) ? Exchange::All : Exchange::Gather;
}

} // namespace ds41::ced_tail
