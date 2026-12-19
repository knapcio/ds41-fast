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
// ============================================================================

#include "ds41_sharded_reads.cuh"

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

// DSpark draft AllReduce waits (three blocks, attention + MoE each). Hint cap in
// MiB per wait; 2 = the measured-safe default, 3 allowed for the explicit A/B,
// 0 = off. Malformed or out of range reads as off, and init prints a warning.
inline constexpr int kDefaultDsparkWaitMb = 2;
inline constexpr int kMaxDsparkWaitMb     = 3;
inline constexpr int kDsparkWaitMaxM      = 8;

struct DsparkWaitMbParse {
    int  mb = kDefaultDsparkWaitMb;
    bool ok = true;
};

// Unset or empty: default (2 MiB). Canonical single-digit "0".."3": that cap in
// MiB. Anything else (leading zeros such as "00"/"02", signs, spaces, suffixes,
// or out of range) maps to 0 (off) with ok=false so init warns consistently.
inline DsparkWaitMbParse parse_dspark_wait_mb_strict(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return {kDefaultDsparkWaitMb, true};
    if (v[1] == '\0' && v[0] >= '0' && v[0] <= static_cast<char>('0' + kMaxDsparkWaitMb)) {
        return {static_cast<int>(v[0] - '0'), true};
    }
    return {0, false};
}

inline int parse_dspark_wait_mb(const char* v) noexcept {
    return parse_dspark_wait_mb_strict(v).mb;
}

inline bool dspark_wait_mb_recognised(const char* v) noexcept {
    return parse_dspark_wait_mb_strict(v).ok;
}

inline int dspark_wait_mb_from_env() noexcept {
    return parse_dspark_wait_mb(std::getenv("DS41_DSPARK_L2PF_MB"));
}
inline int dspark_wait_mb() noexcept {
    static const int n = dspark_wait_mb_from_env();
    return n;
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

// Fill up to two DSpark wait-window prefetch spans within a shared byte cap.
inline SpanPair dspark_budget_pair(const void* p0, size_t len0,
                                   const void* p1, size_t len1,
                                   size_t cap_bytes) noexcept {
    if (cap_bytes == 0u) return {};
    const size_t b0 = (p0 != nullptr && len0 > 0u) ? std::min(len0, cap_bytes) : 0u;
    const size_t rem = cap_bytes - b0;
    const size_t b1 = (p1 != nullptr && len1 > 0u && rem > 0u) ? std::min(len1, rem) : 0u;
    return {b0 ? Span{p0, b0} : Span{}, b1 ? Span{p1, b1} : Span{}};
}

// DSpark attention AR wait: this layer's ffn_gate_weight, then shared_w1 on ranks
// that execute the shared expert (!shared_replicated || rank == 0).
inline SpanPair dspark_attn_ar_spans(int hint_mb, int M_cur, int rank,
                                     const void* gate_ptr, size_t gate_bytes,
                                     const void* shared_w1_ptr, size_t shared_w1_bytes,
                                     bool shared_replicated) noexcept {
    if (hint_mb <= 0 || M_cur < 1 || M_cur > kDsparkWaitMaxM) return {};
    const size_t cap = static_cast<size_t>(hint_mb) << 20;
    const bool run_shared = (!shared_replicated) || (rank == 0);
    return dspark_budget_pair(gate_ptr, gate_bytes,
                              run_shared ? shared_w1_ptr : nullptr,
                              run_shared ? shared_w1_bytes : 0u,
                              cap);
}

// DSpark MoE AR wait (blocks with a next layer): next layer's wq_a then wkv.
// When TP4 sharded QKV is active, each rank prefetches only its own contiguous
// row slice via ds41::sharded::qkv_weight_span (matching target W1).
inline SpanPair dspark_moe_next_qkv_spans(int hint_mb, int M_cur, int rank, bool shard_qkv,
                                          const uint8_t* wq_a_ptr, int wq_a_rows, int wq_a_cols, int qr_dim,
                                          const uint8_t* wkv_ptr, int wkv_rows, int wkv_cols, int kv_dim) noexcept {
    if (hint_mb <= 0 || M_cur < 1 || M_cur > kDsparkWaitMaxM) return {};
    const size_t cap = static_cast<size_t>(hint_mb) << 20;
    const uint8_t* p0 = nullptr;
    size_t len0 = 0u;
    const uint8_t* p1 = nullptr;
    size_t len1 = 0u;
    auto resolve = [&](const uint8_t* base, int rows, int cols, int dim,
                       const uint8_t*& out_p, size_t& out_len) {
        if (base == nullptr || rows <= 0 || cols <= 0) return;
        if (shard_qkv) {
            const auto span = ds41::sharded::qkv_weight_span(rank, rows, cols, dim);
            if (span.bytes > 0u) {
                out_p = base + span.offset;
                out_len = span.bytes;
            }
        } else {
            out_p = base;
            out_len = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        }
    };
    resolve(wq_a_ptr, wq_a_rows, wq_a_cols, qr_dim, p0, len0);
    resolve(wkv_ptr, wkv_rows, wkv_cols, kv_dim, p1, len1);
    return dspark_budget_pair(p0, len0, p1, len1, cap);
}

// DSpark final-block MoE AR wait: Packed5 draft5 head if present, else Packed7
// tiles, strictly bounded by the recorded allocation size (0 if unrecorded).
inline SpanPair dspark_moe_head_spans(int hint_mb, int M_cur,
                                      const void* draft5_ptr, size_t draft5_bytes,
                                      const void* tiles_ptr, size_t tiles_bytes) noexcept {
    if (hint_mb <= 0 || M_cur < 1 || M_cur > kDsparkWaitMaxM) return {};
    const size_t cap = static_cast<size_t>(hint_mb) << 20;
    if (draft5_ptr != nullptr) {
        return draft5_bytes > 0u ? dspark_budget_pair(draft5_ptr, draft5_bytes, nullptr, 0u, cap) : SpanPair{};
    }
    if (tiles_ptr != nullptr && tiles_bytes > 0u) {
        return dspark_budget_pair(tiles_ptr, tiles_bytes, nullptr, 0u, cap);
    }
    return {};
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
