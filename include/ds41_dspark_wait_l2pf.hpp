#pragma once

// ============================================================================
// include/ds41_dspark_wait_l2pf.hpp — L2 prefetch in the six DSpark AllReduce waits
//
// `DS41_DSPARK_WAIT_L2PF` (default 1 with two or three ranks, 0 with four; an explicit value wins). Each of
// the three draft blocks waits for two AllReduces. While they are in flight, the spare warps of the
// wait kernel load up to 2 MiB of the weights that the next kernels read:
//
//   attention wait          this block's router gate, then shared_w1 where the rank runs the shared expert
//   MoE wait, blocks 0, 1   this rank's wq_a rows of the next block, then its wkv rows
//   MoE wait, last block    the start of the plane that the draft head scans
//
// Passes of up to 8 rows. Prefetch hints only: no store and no other kernel argument changes. The spans are
// handed over with the fused AllReduce call, so a fallback collective cannot pick them up.
// ============================================================================

#include "ds41_l2pf_windows.hpp"
#include "ds41_sharded_reads.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ds41::dspark_wait_l2pf {

using l2pf_windows::Span;
using l2pf_windows::SpanPair;

inline constexpr int    kMaxM     = 8;
inline constexpr size_t kCapBytes = 2u << 20;

// `env` is the value of DS41_DSPARK_WAIT_L2PF. Unset: on with two or three ranks.
inline constexpr bool enabled(const char* env, int world) noexcept {
    return world > 1 && parse_bool_with_default(env, world == 2 || world == 3);
}
inline constexpr bool rows_ok(int M) noexcept { return M >= 1 && M <= kMaxM; }

// `a`, then what is left of the cap for `b`.
inline SpanPair capped(Span a, Span b) noexcept {
    SpanPair r;
    if (a.valid()) r.s0 = {a.ptr, std::min(a.bytes, kCapBytes)};
    const size_t left = kCapBytes - r.s0.bytes;
    if (b.valid() && left > 0u) r.s1 = {b.ptr, std::min(b.bytes, left)};
    return r;
}

inline SpanPair attention_wait(int M, Span gate, Span shared_w1, bool runs_shared) noexcept {
    return rows_ok(M) ? capped(gate, runs_shared ? shared_w1 : Span{}) : SpanPair{};
}

// The rows of a [rows, cols] FP8 projection that `rank` reads: all of them unless the reads are sharded.
inline Span projection_rows(const uint8_t* weight, int rows, int cols, int dim,
                            int rank, int world, bool sharded_reads) noexcept {
    if (weight == nullptr || rows <= 0 || cols <= 0) return {};
    if (!sharded_reads) return {weight, static_cast<size_t>(rows) * static_cast<size_t>(cols)};
    const auto s = sharded::qkv_weight_span(rank, rows, cols, dim, world);
    return s.bytes ? Span{weight + s.offset, s.bytes} : Span{};
}
inline SpanPair next_qkv_wait(int M, Span wq_a, Span wkv) noexcept {
    return rows_ok(M) ? capped(wq_a, wkv) : SpanPair{};
}

inline SpanPair draft_head_wait(int M, Span plane) noexcept {
    return rows_ok(M) ? capped(plane, {}) : SpanPair{};
}

} // namespace ds41::dspark_wait_l2pf
