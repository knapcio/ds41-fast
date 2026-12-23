#pragma once

// ============================================================================
// include/ds41_decode_evict_first.hpp — L2 hint for decode weights that are read once
//
// A decode step streams every dense weight through the 24 MiB L2 once. Most kernels
// already load them with L2::evict_first, so they give way to lines that are used
// again. Passes of 49 to 64 rows still have three loads without it.
// `DS41_DECODE_EVICT_FIRST` is a bit mask that gives those the hint too. Default 0.
//
//   1   attention: wo_b, also in the draft model
//   2   MoE: the BF16 router, which pins its gate with evict_last, and shared W2
//   3   both
//
// Only 49 to 64 rows. Up to 48 rows Z2B and the co-scheduled router serve these
// weights, with their own hints. From 65 rows on a second row tile reads the same
// weights again, so there they must stay in L2. Activations are not touched.
//
// The hint moves no arithmetic, so outputs are bit-identical, and nothing about
// collectives or buffers changes: the flag is not part of the startup agreement.
// ============================================================================

#include <cstdlib>

namespace ds41::decode_evict_first {

enum Bits : unsigned {
    kAttention = 1u,
    kMoe       = 2u,
    kKnown     = kAttention | kMoe,
};

inline constexpr int kMinRows = 49; // one more than Z2B and the co-scheduled router take
inline constexpr int kMaxRows = 64; // one row tile

// Unset, empty or "0": off. "1", "2", "3": that mask. Anything else is off, and init prints a warning.
inline constexpr bool parse_into(const char* v, unsigned& out) noexcept {
    out = 0u;
    if (v == nullptr || v[0] == '\0') return true;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '0' + static_cast<int>(kKnown)) return false;
    out = static_cast<unsigned>(v[0] - '0');
    return true;
}

// Read once per process: a captured graph must not outlive a change of the variable.
struct Snapshot {
    unsigned mask  = 0u;
    bool     known = true; // false: not a valid value, so off
};
inline const Snapshot& snapshot() noexcept {
    static const Snapshot s = [] {
        Snapshot v;
        v.known = parse_into(std::getenv("DS41_DECODE_EVICT_FIRST"), v.mask);
        return v;
    }();
    return s;
}
inline unsigned mask() noexcept { return snapshot().mask; }

inline constexpr bool applies(unsigned m, unsigned bit, int M) noexcept {
    return (m & bit) != 0u && M >= kMinRows && M <= kMaxRows;
}

} // namespace ds41::decode_evict_first
