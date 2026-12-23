#pragma once

// ============================================================================
// include/ds41_l2pf_windows.hpp — opt-in L2 prefetch in the decode wait windows
//
// `DS41_MHC_SIDE_STREAM=1` (default since v0.7.8) moved the deferred mHC
// projection out of the attention and MoE AllReduce windows. Those windows,
// and the q AllGather wait, now hold a collective wait with DRAM idle.
//
// `DS41_L2PF_WINDOWS` is a bit mask (decimal). Default 31 (v0.7.9: 15, the four
// windows; four-node A/B). `0` turns every bit off (v0.7.8 behaviour):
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
//  16  W1  post-arrival continuation, decode rows 17..32: when the 2-wave MoE
//          AllReduce lands, a side-stream kernel (ds41_l2pf_post.cuh) goes on
//          prefetching the next layer's wq_a / wq_b from exactly where each warp
//          of the wait kernel stopped, for at most 60 us after the arrival:
//          the epilogue, the small wq_a/wkv read and the q AllGather wait. The idea is MiaAI-Lab's
//          (fab1e46, `p4=16`: 16 us of gate/shared weights after the attention
//          AllReduce). On GB10 that window measured no net gain for our kernels;
//          the MoE window does, because wq_b is a pure DRAM-bound read.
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
//
// `DS41_L2PF_W1_WQB_TAIL` (default 1) gives the MoE AllReduce wait more to prefetch at
// 4..8 decode rows. wq_a + wkv take about 10 us of an 18-25 us wait; after that DRAM idles.
//
//   any layer   wq_a, wkv, then the last 6 MiB of this rank's wq_b slice (10 MiB). W2 starts at
//               the head of the same slice, so the two meet only if W2 reads more than 4 MiB.
//   L0 -> L1    the Engram wkv shard, which L1 reads first, then wq_a and wkv.
//   last layer  the first 5 MB of the plane the target LM head streams first.
//
// With three ranks the tail of wq_b comes first and wkv last. The wait is shorter there (about 14 us) and the wq_b
// slice is larger, so the old order rarely reached the tail. The Engram order of L1 is the same for both.
// `DS41_L2PF_W1_TAIL_MIN_M` (1..8, default 4) moves the lower end of the row range, for the LM head hint too.
//
// Needs bits 1 and 8 above. Hints only, and decided from the env value, the row count and the
// layer, so like the mask it is not part of the startup agreement.
//
// `DS41_TP3_WQB_FULL_L2PF` (three ranks only, default 1; four ranks ignore it) covers the whole wq_b slice at
// 9..42 decode rows. Ranks 0 and 1 read 24 heads, 15.7 MB, and the span cap is 8 MiB, so the rest was never hinted:
//
//    9..16 rows   wq_a, the last 8 MiB of the slice, wkv. W2 still takes the first 8 MiB in the q AllGather wait.
//   17..42 rows   the first 8 MiB of the slice, the rest of it, wq_a. W2 does not run here.
//
// Bit 16 has no effect with three ranks: its kernel sits behind the 2-wave AllReduce, which needs four.
// ============================================================================

#include "ds41_config.h"
#include "ds41_early_work.hpp"
#include "ds41_tp_layout.hpp"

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
    kW1Post        = 16u,
    kAll           = 31u,
};

// Same caps as the existing ring-wait prefetch (M <= 42) and the P38A split
// (M <= 8). C1 verify runs at M = 1..8.
inline constexpr int    kAgWqbMaxM     = 16;
inline constexpr int    kAttnArMaxM    = 42;
inline constexpr int    kW1QkvMaxM     = 8;
inline constexpr int    kW1PostMinM    = 17;
inline constexpr int    kW1PostMaxM    = 32;
// From the arrival, absolute. GB10, us per layer over 12 (M, wait) cells x 2 runs: 16 us +0.5,
// 30 us -1.3, 45 us -4.8, 60 us -5.4, 80 us -6.3 (tests/test_l2pf_post_gpu.cu).
inline constexpr unsigned kPostBudgetNs = 60000u;
inline constexpr unsigned kPostIterNs   = 287u;   // 7 x 4 KiB per iteration: 100 GB/s
inline constexpr size_t kSpanCapBytes  = 8u * 1024u * 1024u; // == kGpuDirectRingWaitL2PfMaxBytes

inline constexpr unsigned kDefaultMask = kAll;

// Unset or empty: the default (31). Decimal 0..31: that mask. Anything else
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

inline constexpr bool w1_post_on(unsigned m, int M) noexcept {
    return (m & kW1Post) != 0u && M >= kW1PostMinM && M <= kW1PostMaxM;
}

inline bool w1_post(int M) noexcept { return w1_post_on(mask(), M); }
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

// The wq_b rows that `rank` reads. A full matrix is entered at the rank's first head, which is not
// rank * heads at world_size 3. A pack with only the rank's rows starts at 0.
inline Span wq_b_shard_span(const uint8_t* weight, int rows_total, int cols, int rank, int world,
                            bool sharded_in_pack, size_t cap = kSpanCapBytes) noexcept {
    const auto s = tp::attn_shard(rank, world);
    return wq_b_raw_span(weight, rows_total, cols, s.wq_b_off(sharded_in_pack), s.q_rows, cap);
}

// ---- DS41_L2PF_W1_WQB_TAIL ----
inline constexpr int    kW1TailMinM   = 4; // below, wq_a + wkv alone outlast the wait of four ranks
inline constexpr int    kW1TailMaxM   = kW1QkvMaxM;
inline constexpr size_t kW1TailBytes  = 6u * 1024u * 1024u; // beat 4 MiB at 5 and 6 rows on one GB10
inline constexpr size_t kHeadHintBytes = 5u * 1000u * 1000u;

inline bool w1_tail_enabled() noexcept {
    static const bool on = ds41::parse_bool_with_default(std::getenv("DS41_L2PF_W1_WQB_TAIL"), true);
    return on;
}
// DS41_L2PF_W1_TAIL_MIN_M: one digit, 1..8. Unset, empty or anything else is the default.
inline constexpr bool w1_tail_min_m_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] >= '1' && v[0] <= '0' + kW1TailMaxM && v[1] == '\0');
}
inline constexpr int parse_w1_tail_min_m(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && w1_tail_min_m_recognised(v) ? v[0] - '0' : kW1TailMinM;
}
inline int w1_tail_min_m() noexcept {
    static const int m = parse_w1_tail_min_m(std::getenv("DS41_L2PF_W1_TAIL_MIN_M"));
    return m;
}
inline constexpr bool w1_tail_on(bool enabled, unsigned m, int M, int min_m = kW1TailMinM) noexcept {
    return enabled && ag_wqb_on(m, M) && w1_qkv_on(m, M) && M >= min_m && M <= kW1TailMaxM;
}
inline bool w1_tail(int M) noexcept { return w1_tail_on(w1_tail_enabled(), mask(), M, w1_tail_min_m()); }

// The first / last whole units (weight rows, head tiles) of `s` that fit in `cap` bytes.
inline Span span_head(Span s, size_t unit, size_t cap) noexcept {
    if (!s.valid() || unit == 0u) return {};
    return {s.ptr, std::min(s.bytes, cap) / unit * unit};
}
inline Span span_tail(Span s, size_t unit, size_t cap) noexcept {
    const Span h = span_head(s, unit, cap);
    if (!h.valid()) return {};
    return {static_cast<const uint8_t*>(s.ptr) + (s.bytes - h.bytes), h.bytes};
}

// The wait kernels take their third span as rows with a stride, so it can also be a prefix of
// every row (early_work::pf_span). A contiguous span is one row.
inline early_work::PfSpan as_rows(Span s) noexcept {
    early_work::PfSpan r;
    if (!s.valid() || s.bytes > kSpanCapBytes) return r;
    r.ptr    = static_cast<const uint8_t*>(s.ptr);
    r.rows   = 1u;
    r.stride = r.head = static_cast<uint32_t>(s.bytes);
    return r;
}

inline constexpr bool w1_tail_first(int world) noexcept { return world == 3; }

// What the wait prefetches, in this order.
struct W1Plan {
    Span s0, s1;
    early_work::PfSpan s2;
};
// `engram` is valid only in front of the layer whose Engram projection runs first.
inline W1Plan w1_tail_plan(Span qa, Span kv, Span wqb_tail, Span engram, int world) noexcept {
    if (engram.valid()) return {engram, qa, as_rows(kv)};
    if (w1_tail_first(world) && wqb_tail.valid()) return {wqb_tail, qa, as_rows(kv)};
    return {qa, kv, as_rows(wqb_tail)};
}

// ---- DS41_TP3_WQB_FULL_L2PF ----
inline constexpr int kWqbFullMinM = 9;
inline constexpr int kWqbFullMaxM = 42; // the row limit of every AllReduce wait prefetch

inline bool wqb_full_enabled() noexcept {
    static const bool on = ds41::parse_bool_with_default(std::getenv("DS41_TP3_WQB_FULL_L2PF"), true);
    return on;
}
inline constexpr bool wqb_full_on(bool enabled, int world, int M) noexcept {
    return enabled && world == 3 && M >= kWqbFullMinM && M <= kWqbFullMaxM;
}
inline bool wqb_full(int world, int M) noexcept { return wqb_full_on(wqb_full_enabled(), world, M); }

// The slice in whole `unit`s: up to `cap` bytes from its start, then up to `cap` bytes behind those.
struct SpanPair {
    Span s0, s1;
};
inline SpanPair span_split(Span s, size_t unit, size_t cap = kSpanCapBytes) noexcept {
    const Span head = span_head(s, unit, cap);
    if (!head.valid()) return {};
    return {head, span_head({static_cast<const uint8_t*>(s.ptr) + head.bytes, s.bytes - head.bytes}, unit, cap)};
}

// What the MoE AllReduce wait prefetches at 9..42 rows. `wqb` is the uncapped slice. Up to kAgWqbMaxM rows the
// caller has checked that W2 will take the start of the slice.
inline W1Plan wqb_full_plan(int M, Span qa, Span kv, Span wqb, size_t unit) noexcept {
    if (M <= kAgWqbMaxM) return {qa, span_tail(wqb, unit, kSpanCapBytes), as_rows(kv)};
    const SpanPair p = span_split(wqb, unit);
    return {p.s0, p.s1, as_rows(qa)};
}

// W4 order: gate first (bf16 [384, H]), then shared_w1. Falls back to the
// current shared_w1 + shared_w3 pair when the gate is missing.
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

// DS41_TP3_ROUTER_RANK2, the attention AllReduce wait: only rank 2 reads the gate. The others start with
// what they read next, shared_w1 and shared_w3. Without a gate span rank 2 does the same.
inline W1Plan attn_ar_router_rank2_plan(bool routes, Span gate, Span w1, Span w3) noexcept {
    if (routes && gate.valid()) return {gate, w1, as_rows(w3)};
    return {w1, w3, {}};
}

// Iteration space shared by the wait kernel's prefetch warps and the post-arrival kernel.
// Worker warp w (of 7), iteration k of a span covers the 4 KiB chunk of lines
// [(7k + w) * 32, +32); spans are concatenated in k. A warp that stopped at cursor k has
// issued exactly its iterations < k, so resuming at k repeats nothing and skips nothing.
#if defined(__CUDACC__)
#define DS41_L2PF_HD __host__ __device__ __forceinline__
#else
#define DS41_L2PF_HD inline
#endif
inline constexpr uint32_t kPfWarps     = 7u;
inline constexpr uint32_t kPfWarpLines = 32u;

struct PostSpans {
    const uint8_t* ptr[2] = {nullptr, nullptr};
    uint64_t       bytes[2] = {0u, 0u};
};
struct PfChunk {
    uint64_t off   = 0u;
    uint32_t bytes = 0u; // 0: this warp has no line here (span tail)
    int      span  = -1;
};
DS41_L2PF_HD uint32_t pf_span_iters(uint64_t bytes) noexcept {
    const uint64_t lines = (bytes + 127u) >> 7;
    return static_cast<uint32_t>((lines + kPfWarps * kPfWarpLines - 1u) / (kPfWarps * kPfWarpLines));
}
DS41_L2PF_HD uint32_t pf_total_iters(const PostSpans& s) noexcept {
    return pf_span_iters(s.ptr[0] ? s.bytes[0] : 0u) + pf_span_iters(s.ptr[1] ? s.bytes[1] : 0u);
}
DS41_L2PF_HD PfChunk pf_chunk(const PostSpans& s, uint32_t k, uint32_t w) noexcept {
    const uint32_t n0 = pf_span_iters(s.ptr[0] ? s.bytes[0] : 0u);
    const int i = k < n0 ? 0 : 1;
    if (i) k -= n0;
    PfChunk c{};
    const uint64_t size = s.ptr[i] ? s.bytes[i] : 0u;
    c.off = (static_cast<uint64_t>(k) * kPfWarps + w) * kPfWarpLines * 128u;
    if (w >= kPfWarps || c.off >= size) return c;
    const uint64_t left = size - c.off;
    c.bytes = static_cast<uint32_t>(left < kPfWarpLines * 128u ? left : kPfWarpLines * 128u);
    c.span  = i;
    return c;
}

// The stale-gate fix. `projection_on_side_stream` is true when the side
// stream (not the AR window) runs this sublayer's deferred projection.
inline constexpr bool skip_ring_l2pf_for_deferred_mhc(bool skip_knob, bool mhc_behind_ar,
                                                      bool ar_overlap_supported,
                                                      bool projection_on_side_stream) noexcept {
    return skip_knob && mhc_behind_ar && ar_overlap_supported && !projection_on_side_stream;
}

} // namespace ds41::l2pf_windows
