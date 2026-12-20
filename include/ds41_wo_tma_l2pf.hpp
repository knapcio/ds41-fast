#pragma once

// ============================================================================
// include/ds41_wo_tma_l2pf.hpp — Stateful Cross-Window (W1 -> W2 -> W3)
//   8 KiB TMA Bulk L2 Prefetch for Decode `wo_a + wo_b` (0-ULP, Graph-Safe)
//
// Pure C++17 host+device planning, alignment, and env-parsing logic.
//
// Design:
//   - A per-layer device state (`WoTmaState`) tracks a monotonic 8 KiB chunk
//     cursor across three low-DRAM windows in each decode layer:
//       * W1 (layer L-1 MoE AllReduce wait overflow, after `wq_a + wkv` 2.29 MB)
//       * W2 (layer L q AllGather wait overflow, after `wq_b` or wo-first)
//       * W3 (layer L attention core on a dedicated low-priority side stream)
//   - Every window issues read-only `cp.async.bulk.prefetch.L2.global` (8 KiB
//     evict-normal) hints paced at `DS41_WO_L2PF_GBPS` (default 200 GB/s).
//   - Because `q_a_kv` and `wq_b` already stream with `L2::evict_first`
//     (`ds41_sharded_reads.cuh:load_weight_pair`), `wo_a + wo_b` lines prefetched
//     in W1/W2 survive in GB10's 24 MiB L2 until `wo_a`/`wo_b` execute.
//   - W3 stops immediately when `flash_split_merge` (or 1-split `flash_decode`)
//     bumps `w3_done_epoch` — zero extra kernel launches, zero cross-replay race,
//     and bounded by a hard 48 us wall-clock cap.
//   - Opt-in (`DS41_WO_STATEFUL_L2PF=0` by default): zero feature CUDA
//     allocations and zero added kernel launches when disabled.
//
// Attribution: The persistent cross-window cursor and 1-warp token-bucket-paced
// 8 KiB `cp.async.bulk.prefetch.L2.global` loop are adapted from MiaAI-Lab's
// MIT-licensed `engine/kernels/l2pf.cu` (Copyright (c) 2026 Andy Shu,
// `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`, read at `b338f88`).
// See `CREDITS.md` for the full verbatim MIT copyright and permission notice.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define DS41_WO_L2PF_HD __host__ __device__ __forceinline__
#else
#define DS41_WO_L2PF_HD inline
#endif

namespace ds41::wo_tma_l2pf {

// ============================================================================
// Constants
// ============================================================================
inline constexpr uint32_t kChunkBytes       = 8192u;   // 8 KiB TMA bulk prefetch chunk
inline constexpr uint32_t kChunkShift       = 13u;     // log2(8192)
inline constexpr uint32_t kAlignBytes       = 16u;     // Hardware alignment for cp.async.bulk.prefetch.L2
inline constexpr int      kMaxSpans         = 4;       // wo_a wt, wo_a sc, wo_b wt/z2b, wo_b sc
inline constexpr double   kDefaultBudgetMb  = 8.0;     // 8 MiB (covers full wo_a; leaves 16 MiB L2 free)
inline constexpr double   kMaxBudgetMb      = 16.0;    // Hard ceiling below GB10's 24 MiB L2
inline constexpr int      kDefaultMaxM      = 8;       // C1 verify regime (M = 1..8)
inline constexpr int      kHardMaxM         = 16;
inline constexpr double   kDefaultGbps      = 200.0;   // Token-bucket pace (~41 ns / 8 KiB chunk)
inline constexpr double   kMinGbps          = 50.0;
inline constexpr double   kMaxGbps          = 240.0;
inline constexpr uint32_t kW3MaxDurationNs  = 48000u;  // 48 us hard safety timeout in W3

// ============================================================================
// Strict Environment Parsers (pure, deterministic, rank-symmetric)
// ============================================================================
inline bool parse_enabled(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false; // Opt-in default OFF
    return v[0] == '1' && v[1] == '\0';
}

inline bool recognised_enabled(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return (v[0] == '0' || v[0] == '1') && v[1] == '\0';
}

inline bool env_enabled() noexcept {
    static const bool on = parse_enabled(std::getenv("DS41_WO_STATEFUL_L2PF"));
    return on;
}

// Optional override: in W2 (q_ag wait), skip `wq_b` and prefetch `wo_a + wo_b` directly
// (optimal when Blackwell PDL hides `q_ag` behind `wq_b`'s weight preload). Default OFF.
inline bool parse_skip_wqb(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    return v[0] == '1' && v[1] == '\0';
}

inline bool env_skip_wqb() noexcept {
    static const bool on = parse_skip_wqb(std::getenv("DS41_WO_L2PF_SKIP_WQB"));
    return on;
}

inline size_t parse_budget_bytes(const char* v) noexcept {
    double mb = kDefaultBudgetMb;
    if (v != nullptr && v[0] != '\0') {
        char* endp = nullptr;
        const double parsed = std::strtod(v, &endp);
        if (endp == nullptr || endp == v || *endp != '\0' || !std::isfinite(parsed)) {
            return static_cast<size_t>(kDefaultBudgetMb * (1024.0 * 1024.0)) &
                   ~static_cast<size_t>(kChunkBytes - 1u);
        }
        mb = parsed;
    }
    if (mb <= 0.0) return 0u;
    if (mb > kMaxBudgetMb) mb = kMaxBudgetMb;
    const size_t raw = static_cast<size_t>(mb * (1024.0 * 1024.0));
    return raw & ~static_cast<size_t>(kChunkBytes - 1u);
}

inline bool recognised_budget_mb(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    char* endp = nullptr;
    const double parsed = std::strtod(v, &endp);
    return endp != nullptr && endp != v && *endp == '\0' && std::isfinite(parsed) && parsed >= 0.0;
}

inline size_t env_budget_bytes() noexcept {
    static const size_t b = parse_budget_bytes(std::getenv("DS41_WO_L2PF_MB"));
    return b;
}

inline int parse_max_m(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDefaultMaxM;
    char* endp = nullptr;
    const long parsed = std::strtol(v, &endp, 10);
    if (endp == nullptr || endp == v || *endp != '\0') return kDefaultMaxM;
    if (parsed <= 0) return 0;
    return parsed > kHardMaxM ? kHardMaxM : static_cast<int>(parsed);
}

inline int env_max_m() noexcept {
    static const int m = parse_max_m(std::getenv("DS41_WO_L2PF_MAX_M"));
    return m;
}

inline uint32_t parse_ns_per_chunk(const char* v) noexcept {
    double gbps = kDefaultGbps;
    if (v != nullptr && v[0] != '\0') {
        char* endp = nullptr;
        const double parsed = std::strtod(v, &endp);
        if (endp != nullptr && endp != v && *endp == '\0' && std::isfinite(parsed) && parsed > 0.0) {
            gbps = parsed;
        }
    }
    if (gbps < kMinGbps) gbps = kMinGbps;
    if (gbps > kMaxGbps) gbps = kMaxGbps;
    // 8192 bytes / (gbps bytes/ns) -> integer ns per 8 KiB chunk (minimum 1 ns)
    const uint32_t ns = static_cast<uint32_t>(static_cast<double>(kChunkBytes) / gbps + 0.5);
    return ns < 1u ? 1u : ns;
}

inline uint32_t env_ns_per_chunk() noexcept {
    static const uint32_t ns = parse_ns_per_chunk(std::getenv("DS41_WO_L2PF_GBPS"));
    return ns;
}

inline constexpr bool should_run(
    bool enabled,
    bool force_prefill_kernels,
    bool sp_active,
    bool use_enc_cqsp64,
    bool use_lctx_flash_decode,
    int M,
    int max_m,
    bool has_resources,
    size_t budget_bytes
) noexcept {
    return enabled && !force_prefill_kernels && !sp_active && !use_enc_cqsp64 &&
           use_lctx_flash_decode && M >= 1 && M <= max_m && has_resources &&
           budget_bytes >= static_cast<size_t>(kChunkBytes);
}

// Unsigned wrap-safe elapsed nanoseconds (`globaltimer` is monotonic u64).
DS41_WO_L2PF_HD uint64_t elapsed_ns_wrap_safe(uint64_t now_ns, uint64_t start_ns) noexcept {
    return static_cast<uint64_t>(now_ns - start_ns);
}

// ============================================================================
// Device State & Span Queue
// ============================================================================
// One cache-line-aligned slot per layer (40 * 64 B = 2.5 KiB total).
// Zero-initialized once at runtime init; self-synchronized across infinite
// CUDA Graph replays via monotonic `w3_seen_epoch` / `w3_done_epoch`.
struct alignas(64) WoTmaState {
    uint32_t cursor_chunks;   // 8 KiB chunks already hinted for this layer in the current step
    uint32_t w3_seen_epoch;   // incremented by W3 at entry on s_wo_l2pf_
    uint32_t w3_done_epoch;   // incremented by flash_split_merge / 1-split flash_decode on stream_
    uint32_t pad[13];
};
static_assert(sizeof(WoTmaState) == 64u, "WoTmaState must be one 64B cache line");

// Up to 4 hardware-aligned (16 B base & length) contiguous spans for a layer's
// `{wo_a, wo_a_sc, wo_b (Z2B or raw), wo_b_sc}`. Passed by `__grid_constant__` value.
struct WoTmaQueue {
    const uint8_t* ptr[kMaxSpans]       = {nullptr, nullptr, nullptr, nullptr};
    uint32_t       bytes[kMaxSpans]     = {0u, 0u, 0u, 0u};
    uint32_t       end_chunk[kMaxSpans] = {0u, 0u, 0u, 0u};
    int            count                = 0;
    uint32_t       total_chunks         = 0u;
    uint32_t       budget_chunks        = 0u;

    DS41_WO_L2PF_HD bool valid() const noexcept {
        return count > 0 && budget_chunks > 0u;
    }
};

// Attached to W1 (`moe_ar` wait) or W2 (`q_ag` wait) to spill remaining RDMA wait
// time into `{wo_a, wo_b}` via 8 KiB TMA bulk L2 hints and update `state->cursor_chunks`.
struct WoTmaOverflowSpec {
    WoTmaQueue  queue{};
    WoTmaState* state        = nullptr;
    uint32_t    max_chunks   = 0u;   // per-window chunk cap (<= queue.budget_chunks)
    uint32_t    ns_per_chunk = 41u;
    uint32_t    reset_cursor = 0u;   // 1 = start from chunk 0 (W1, or W2 when W1 did not run)

    DS41_WO_L2PF_HD bool valid() const noexcept {
        return state != nullptr && queue.valid() && max_chunks > 0u;
    }
};

// Trim `[raw_ptr, raw_ptr + raw_bytes)` inward to 16-byte aligned boundaries and
// clamp to UINT32_MAX so every 8 KiB sub-chunk is strictly hardware-legal for
// `cp.async.bulk.prefetch.L2.global`.
inline void append_aligned_span(WoTmaQueue& q, const void* raw_ptr, size_t raw_bytes) noexcept {
    if (q.count >= kMaxSpans || raw_ptr == nullptr || raw_bytes < kAlignBytes) return;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw_ptr);
    if (raw_bytes > UINTPTR_MAX - base) return; // wrap guard
    const uintptr_t aligned_base = (base + (kAlignBytes - 1u)) & ~static_cast<uintptr_t>(kAlignBytes - 1u);
    const size_t lead = static_cast<size_t>(aligned_base - base);
    if (lead >= raw_bytes) return;
    size_t usable = (raw_bytes - lead) & ~static_cast<size_t>(kAlignBytes - 1u);
    if (usable < kAlignBytes) return;
    // Cap each single span to 128 MiB (well within uint32_t and far above any single layer matrix).
    constexpr size_t kMaxSingleSpan = 128u * 1024u * 1024u;
    if (usable > kMaxSingleSpan) usable = kMaxSingleSpan;
    const uint32_t n32 = static_cast<uint32_t>(usable);
    const uint32_t chunks = (n32 + kChunkBytes - 1u) >> kChunkShift;
    const int idx = q.count++;
    q.ptr[idx]       = reinterpret_cast<const uint8_t*>(aligned_base);
    q.bytes[idx]     = n32;
    q.total_chunks  += chunks;
    q.end_chunk[idx] = q.total_chunks;
}

inline WoTmaQueue plan_queue(
    const void* woa_ptr,    size_t woa_bytes,
    const void* woa_sc_ptr, size_t woa_sc_bytes,
    const void* wob_ptr,    size_t wob_bytes,
    const void* wob_sc_ptr, size_t wob_sc_bytes,
    size_t budget_bytes
) noexcept {
    WoTmaQueue q{};
    if (budget_bytes < static_cast<size_t>(kChunkBytes)) return q;
    append_aligned_span(q, woa_ptr, woa_bytes);
    append_aligned_span(q, woa_sc_ptr, woa_sc_bytes);
    append_aligned_span(q, wob_ptr, wob_bytes);
    append_aligned_span(q, wob_sc_ptr, wob_sc_bytes);
    const uint32_t cap_chunks = static_cast<uint32_t>(
        std::min<size_t>(budget_bytes >> kChunkShift, static_cast<size_t>(q.total_chunks)));
    q.budget_chunks = cap_chunks;
    return q;
}

// Resolve logical chunk index `c` into `(addr, bytes)` guaranteed 16-byte aligned and
// inside the owning span. Returns `false` iff `c >= q.total_chunks`.
DS41_WO_L2PF_HD bool lookup_chunk(
    const WoTmaQueue& q,
    uint32_t c,
    const uint8_t*& out_ptr,
    uint32_t& out_bytes
) noexcept {
    if (c >= q.total_chunks || q.count <= 0) {
        out_ptr   = nullptr;
        out_bytes = 0u;
        return false;
    }
    int i = 0;
    while (i + 1 < q.count && c >= q.end_chunk[i]) ++i;
    const uint32_t prev = (i > 0) ? q.end_chunk[i - 1] : 0u;
    const uint32_t off  = (c - prev) << kChunkShift;
    if (off >= q.bytes[i]) {
        out_ptr   = nullptr;
        out_bytes = 0u;
        return false;
    }
    const uint32_t left = q.bytes[i] - off;
    out_ptr   = q.ptr[i] + off;
    out_bytes = left < kChunkBytes ? left : kChunkBytes;
    return true;
}

// Hardware legality predicate (for tests and debug assertions).
DS41_WO_L2PF_HD bool chunk_legal(uintptr_t addr, uint32_t bytes) noexcept {
    return addr != 0u && bytes >= kAlignBytes && bytes <= kChunkBytes &&
           (addr & (kAlignBytes - 1u)) == 0u && (bytes & (kAlignBytes - 1u)) == 0u;
}

// Maximum chunks W3 may issue within `kW3MaxDurationNs` at `ns_per_chunk`.
DS41_WO_L2PF_HD uint32_t w3_max_chunks_for_pace(uint32_t ns_per_chunk, uint32_t budget_chunks) noexcept {
    if (ns_per_chunk == 0u || budget_chunks == 0u) return 0u;
    const uint32_t time_cap = kW3MaxDurationNs / ns_per_chunk;
    return time_cap < budget_chunks ? time_cap : budget_chunks;
}

} // namespace ds41::wo_tma_l2pf
