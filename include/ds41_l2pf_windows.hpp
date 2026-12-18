#pragma once

// ============================================================================
// include/ds41_l2pf_windows.hpp — opt-in L2 prefetch in the decode wait windows
//
// `DS41_MHC_SIDE_STREAM=1` (default since v0.7.8) moved the deferred mHC
// projection out of the attention and MoE AllReduce windows. Those windows,
// and the q AllGather wait, now hold a collective wait with DRAM idle.
//
// `DS41_L2PF_WINDOWS` is a bit mask (decimal). Default since v0.7.9: 15 (all
// four windows, the fastest arm of a four-node A/B). `0` turns every bit off (v0.7.8 behaviour):
//
//   1  W2  q AllGather wait (Direct-MR, post-norm path): the waiting kernel's
//          spare warps prefetch this layer's wq_b slice (raw FP8, or the Z2B
//          blob when Z2B wq_b is active) and stop when the gather lands.
//   2  W4  attention AllReduce wait: prefetch the router gate (bf16, read by
//          the 48 router CTAs, the long pole of the co-scheduled router +
//          shared W1W3 grid) first, then shared_w1. Today: shared_w1 + w3.
//   4  W3  attention-core prefetch (`DS41_ATTN_WINDOW_L2PF`, default on): use the
//          `evict_normal` hint instead of `evict_last`, so prefetched wo_a/wo_b
//          lines do not outlive their one use and crowd later prefetches.
//   8  W1  MoE AllReduce wait: prefetch the next layer's sharded wq_a + wkv
//          slices (exactly the next GEMV's bytes), leaving wq_b to W2. Same
//          spans as `DS41_P38A_QKV_PREFETCH=1`, without its Z2B-only AG part.
//
// Every bit issues only `prefetch.global.L2*` / `cp.async.bulk.prefetch.L2`
// hints: no store, no change to any kernel's inputs, launch shape of a compute
// kernel, collective order or payload, so outputs are bit-identical by
// construction. The decision depends only on the env value, M and the layer,
// so it is identical on every rank and fixed for a captured graph.
//
// Also: the opt-in `DS41_RING_WAIT_L2PF_SKIP_WHEN_MHC_DEFERRED` skipped the
// AR-window prefetch whenever Pass 17B deferral was active. With the side
// stream the projection no longer runs in that window, so the skip is stale;
// `skip_ring_l2pf_for_deferred_mhc` now keeps the prefetch armed there.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::l2pf_windows {

enum Bits : unsigned {
    kAgWqb         = 1u,
    kAttnArGate    = 2u,
    kW3EvictNormal = 4u,
    kW1Qkv         = 8u,
    kAll           = 15u,
};

// Same caps as the existing ring-wait prefetch (M <= 42) and the P38A split
// (M <= 8). C1 verify runs at M = 1..8.
inline constexpr int    kAgWqbMaxM     = 16;
inline constexpr int    kAttnArMaxM    = 42;
inline constexpr int    kW1QkvMaxM     = 8;
inline constexpr size_t kSpanCapBytes  = 8u * 1024u * 1024u; // == kGpuDirectRingWaitL2PfMaxBytes

inline constexpr unsigned kDefaultMask = kAll;

// Unset or empty: the default (15). Decimal 0..15: that mask. Anything else
// (sign, garbage, out of range) is 0, i.e. off, and init prints a warning.
inline unsigned parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDefaultMask;
    unsigned out = 0u;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        out = out * 10u + static_cast<unsigned>(*p - '0');
        if (out > kAll) return 0u;
    }
    return out;
}

// False for a set value that `parse` maps to off only because it is malformed.
inline bool recognised(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return parse(v) != 0u || (v[0] == '0' && v[1] == '\0');
}

inline unsigned mask() noexcept {
    static const unsigned m = parse(std::getenv("DS41_L2PF_WINDOWS"));
    return m;
}

inline constexpr bool ag_wqb_on(unsigned m, int M) noexcept {
    return (m & kAgWqb) != 0u && M >= 1 && M <= kAgWqbMaxM;
}
inline constexpr bool attn_ar_gate_on(unsigned m, int M) noexcept {
    return (m & kAttnArGate) != 0u && M >= 1 && M <= kAttnArMaxM;
}
inline constexpr bool w3_evict_normal_on(unsigned m) noexcept {
    return (m & kW3EvictNormal) != 0u;
}
inline constexpr bool w1_qkv_on(unsigned m, int M) noexcept {
    return (m & kW1Qkv) != 0u && M >= 1 && M <= kW1QkvMaxM;
}

inline bool ag_wqb(int M) noexcept { return ag_wqb_on(mask(), M); }
inline bool attn_ar_gate(int M) noexcept { return attn_ar_gate_on(mask(), M); }
inline bool w3_evict_normal() noexcept { return w3_evict_normal_on(mask()); }
inline bool w1_qkv(int M) noexcept { return w1_qkv_on(mask(), M); }

struct Span {
    const void* ptr   = nullptr;
    size_t      bytes = 0u;
    bool valid() const noexcept { return ptr != nullptr && bytes > 0u; }
};

// This rank's raw FP8 wq_b rows, as `launch_wq_b_rope_p12` reads them:
// `rows_local` rows from `row_off`, `cols` bytes per row. Empty when the
// slice does not fit the matrix.
inline Span wq_b_raw_span(const uint8_t* weight, int rows_total, int cols,
                          int row_off, int rows_local, size_t cap = kSpanCapBytes) noexcept {
    if (weight == nullptr || rows_total <= 0 || cols <= 0 || row_off < 0 || rows_local <= 0 ||
        row_off > rows_total - rows_local) {
        return {};
    }
    const size_t bytes = static_cast<size_t>(rows_local) * static_cast<size_t>(cols);
    return {weight + static_cast<size_t>(row_off) * static_cast<size_t>(cols), std::min(bytes, cap)};
}

// W4 order: gate first (bf16 [384, H]), then shared_w1. Falls back to the
// current shared_w1 + shared_w3 pair when the gate is missing.
struct SpanPair {
    Span s0, s1;
};
inline SpanPair attn_ar_spans(bool gate_first,
                              const void* gate, size_t gate_bytes,
                              const void* w1, size_t w1_bytes,
                              const void* w3, size_t w3_bytes,
                              size_t cap = kSpanCapBytes) noexcept {
    const Span g{gate, std::min(gate_bytes, cap)};
    const Span a{w1, std::min(w1_bytes, cap)};
    const Span b{w3, std::min(w3_bytes, cap)};
    if (gate_first && g.valid()) return {g, a.valid() ? a : b};
    return {a, b};
}

// The stale-gate fix. `projection_on_side_stream` is true when the side
// stream (not the AR window) runs this sublayer's deferred projection.
inline constexpr bool skip_ring_l2pf_for_deferred_mhc(bool skip_knob, bool mhc_behind_ar,
                                                      bool ar_overlap_supported,
                                                      bool projection_on_side_stream) noexcept {
    return skip_knob && mhc_behind_ar && ar_overlap_supported && !projection_on_side_stream;
}

} // namespace ds41::l2pf_windows
