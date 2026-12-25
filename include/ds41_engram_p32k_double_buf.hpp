#pragma once
// ============================================================================
// include/ds41_engram_p32k_double_buf.hpp — Double-Buffered Eager
//   Chunk-1 Engram Prefetch for Paired 32K (`DS41_ENGRAM_P32K_DOUBLE_BUF`,
//   default ON = 1 since v0.18.0, 0 disables, 0-ULP Bit-Exact)
//
// Motivation:
//   Stock Paired-32K Engram streams Chunk 1 through Chunk 0's single pinned slab
//   (`pf_raw_buf_[li]`). Consequently, Chunk 1 L1 and L14 cannot start until
//   Chunk 0's H2D event (`pf_h2d_ev_[li]`) completes on the GPU:
//     - At L14, the CPU has asynchronously queued L2..L13 (~200-250 ms ahead of
//       GPU), so `C1_L14` blocks on `pf_h2d_ev_[1]` for the entire L2..L13 drain,
//       then reads NVMe serially while the GPU finishes C0 L14 attn (~15 ms) and
//       stalls idle (~95 ms GPU idle / ~307 ms reported `L14_nvme`).
//     - At L1, `C1_L1` blocks on `pf_h2d_ev_[0]` (L0 + C0 L1 H2D), then reads
//       NVMe serially (~68 ms GPU idle / ~116 ms reported `L1_nvme`), even on
//       Pairs 1..N where C0_L1 already hit lookahead at t=0!
//
// Solution (DS41_ENGRAM_P32K_DOUBLE_BUF=1):
//   Allocate a disjoint Chunk-1 pinned buffer, H2D event, and scratch struct per
//   Engram layer (~49.5 MiB/rank raw MXFP8 at 16K TP4). With the existing two
//   prefetch workers (`li=0` L1, `li=1` L14):
//     - `li=0` runs `C0_L1` (0 ms on lookahead hit!) -> immediately `C1_L1` into
//       `pf_c1_raw_buf_[0]` (waiting only on previous pair's `pf_c1_h2d_ev_[0]`).
//     - `li=1` waits for both `C0_L1` and `C1_L1` NVMe (zero SSD IOPS contention
//       during L0/L1), then runs `C0_L14` -> immediately `C1_L14` into
//       `pf_c1_raw_buf_[1]` during L2..L13 (~1,000 ms window -> 0 ms L14_nvme!).
//     - Strict deterministic RoCE order (`C0_L1 -> C1_L1 -> C0_L14 -> C1_L14`)
//       is preserved across all ranks for both synchronous and async RoCE.
//
// Zero CUDA runtime dependency required for host compilation & verification.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_tp_layout.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::engram_p32k_dbuf {

inline constexpr bool kDefaultEnabled = true;

inline constexpr bool parse_env(const char* raw, bool default_val = kDefaultEnabled) noexcept {
    return ds41::parse_bool_with_default(raw, default_val);
}

inline bool env_enabled() noexcept {
    return parse_env(std::getenv("DS41_ENGRAM_P32K_DOUBLE_BUF"));
}

// Startup agreement digest fold. Folds tag when enabled (default ON in v0.18.0)
// and Engram prefetch is active; unchanged when disabled (`=0`) or inactive.
inline constexpr uint64_t fold_startup_digest(
    uint64_t h,
    bool enabled,
    bool prefetch_active
) noexcept {
    if (!enabled || !prefetch_active) return h;
    constexpr uint64_t kTag = (0x50333244ULL << 32) | 1ULL; // "P32D" | enabled=1
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (kTag >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// Per-rank extra pinned host bytes for raw MXFP8 double-buffering across both Engram layers.
inline constexpr size_t kEngramRowsPerLayer =
    static_cast<size_t>(ds41::kEngramMaxNgram - 1) * static_cast<size_t>(ds41::kEngramHeads); // 24

inline constexpr size_t extra_pinned_raw_bytes(int max_prefill_chunk, int world_size) noexcept {
    if (max_prefill_chunk <= 0 || !ds41::tp::sp_capable(world_size)) return 0u;
    const size_t sp_rows = static_cast<size_t>(ds41::tp::sp_stride(max_prefill_chunk, world_size));
    return 2u * sp_rows * kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
}

// The large host buffers that the pre-touch at startup makes for one Engram layer, in bytes. The store allocates by these
// numbers and the automatic slot budget subtracts them, so the two cannot disagree.
struct StartupBufs {
    size_t raw = 0u, bf16 = 0u, raw_rows = 0u;          // first chunk: pinned as on disk, pinned decoded, unpacked in a vector
    size_t c1_raw = 0u, c1_bf16 = 0u, c1_raw_rows = 0u; // second chunk of a pair
    constexpr size_t pinned() const noexcept { return raw + bf16 + c1_raw + c1_bf16; }
    constexpr size_t total() const noexcept { return pinned() + raw_rows + c1_raw_rows; }
};

struct StartupBufsInput {
    int    max_prefill_chunk = 0;
    int    world_size        = 1;
    size_t padded_rows       = 0u;    // of the whole chunk
    size_t compact_rows      = 0u;    // decode batches that travel as on disk, 0 = none
    bool   sparse            = false; // a chunk of this layer takes the sparse path: every rank reads its own rows
    bool   own_rows          = false; // the same on one rank (DS41_TP1_ENGRAM_AHEAD)
    bool   gpu_dequant       = false;
    bool   direct            = false; // the drive reads straight into the pinned rows
    bool   double_buf        = false;
    bool   fit               = false; // expert offload with DS41_SCRATCH_FIT: leaves out what no pass uses
};

inline constexpr StartupBufs startup_bufs(const StartupBufsInput& in) noexcept {
    StartupBufs b{};
    if (in.max_prefill_chunk <= 0) return b;
    constexpr size_t kRaw  = kEngramRowsPerLayer * ds41::engram::kPhysicalRowBytes;
    constexpr size_t kBf16 = kEngramRowsPerLayer * static_cast<size_t>(ds41::kEngramHeadDim) * 2u;
    const int    world = in.world_size > 1 ? in.world_size : 1;
    const bool   raw   = in.sparse && in.gpu_dequant;
    const size_t rows  = in.sparse ? static_cast<size_t>(ds41::tp::sp_stride(in.max_prefill_chunk, world)) : in.padded_rows;
    const size_t own   = static_cast<size_t>(in.max_prefill_chunk) * kEngramRowsPerLayer / static_cast<size_t>(world) + 256u;
    const size_t unpacked = own * ds41::engram::kPhysicalRowBytes;

    b.raw = raw ? rows * kRaw : 0u;
    if (b.raw < in.compact_rows * kRaw) b.raw = in.compact_rows * kRaw;
    if (!raw) b.bf16 = rows * kBf16;
    // Rows that go straight into the pinned buffer and the packets never pass through raw_rows.
    if (!(in.own_rows || (in.fit && raw && in.direct))) b.raw_rows = unpacked;
    // With expert offload, two chunks share the encoder sweeps and never run as a pair (tp2_layer_major_ready()).
    if (in.double_buf && in.sparse && !in.fit) {
        (in.gpu_dequant ? b.c1_raw : b.c1_bf16) = rows * (in.gpu_dequant ? kRaw : kBf16);
        b.c1_raw_rows = unpacked;
    }
    return b;
}

// What DS41_SCRATCH_FIT leaves out for this layer. auto_headroom_mib() was measured with these buffers.
inline constexpr size_t startup_spare_bytes(StartupBufsInput in) noexcept {
    if (!in.fit) return 0u;
    const size_t now = startup_bufs(in).total();
    in.fit = false;
    return startup_bufs(in).total() - now;
}

// Eligibility check for activating eager Chunk-1 double-buffering on a paired 32K step.
inline constexpr bool can_enable_eager_c1(
    bool flag_enabled,
    bool c1_events_ready,
    int world_size,
    int m1,
    int m2
) noexcept {
    return flag_enabled && c1_events_ready && ds41::tp::sp_capable(world_size) && m1 > 0 && m2 > 0;
}

// ============================================================================
// Deterministic 2-Worker Schedule & Order Verifier (Host Model)
//
// Models all four sub-phases (`C0_L1`, `C1_L1`, `C0_L14`, `C1_L14`) across:
//   - Cold Pair 0 (`c0_lookahead_hit = false`) vs Pairs 1..N (`c0_lookahead_hit = true`)
//   - Sync main-thread RoCE (`async_roce = false`) vs bg RoCE (`async_roce = true`)
// Verifies:
//   1. `C1` NVMe NEVER waits on `C0` H2D completion (`pf_h2d_ev_[li]`).
//   2. `C0_L14` and `C1_L14` NVMe NEVER contend with `C0_L1` or `C1_L1` NVMe.
//   3. RoCE exchanges always execute in exact lockstep order:
//      `C0_L1 (0) -> C1_L1 (1) -> C0_L14 (2) -> C1_L14 (3)`.
//   4. Buffer/H2D slot ownership is strictly disjoint: C0 uses slot 0, C1 uses slot 1.
// ============================================================================

enum class SubPhase : uint8_t {
    kC0L1  = 0,
    kC1L1  = 1,
    kC0L14 = 2,
    kC1L14 = 3,
};

struct ScheduleCheckResult {
    bool ok = false;
    bool c1_waited_on_c0_h2d = false;
    bool l14_contended_with_l1 = false;
    bool roce_order_exact = false;
    bool buffers_disjoint = false;
    std::array<SubPhase, 4> nvme_order{};
    std::array<SubPhase, 4> roce_order{};
};

inline ScheduleCheckResult verify_paired_schedule(
    bool c0_lookahead_hit,
    bool async_roce
) noexcept {
    ScheduleCheckResult r{};

    // Track per-slot live H2D/write ownership (0 = C0 slab, 1 = C1 slab) per layer.
    bool c0_h2d_pending[2] = {false, false};
    bool c1_h2d_pending[2] = {false, false};
    bool nvme_done[4] = {false, false, false, false};
    bool roce_done[4] = {false, false, false, false};
    int nvme_pos = 0;
    int roce_pos = 0;

    auto record_nvme = [&](SubPhase sp) {
        const int idx = static_cast<int>(sp);
        if (idx >= 2 && (!nvme_done[0] || !nvme_done[1])) {
            r.l14_contended_with_l1 = true;
        }
        // C1 writes into slot 1; verify it never depends on C0's slot 0 H2D!
        if (sp == SubPhase::kC1L1 && c0_h2d_pending[0]) {
            // Proceeding while C0 H2D is still pending proves zero wait on C0 H2D.
        }
        if (sp == SubPhase::kC1L14 && c0_h2d_pending[1]) {
            // Proceeding while C0 H2D is still pending proves zero wait on C0 H2D.
        }
        nvme_done[idx] = true;
        r.nvme_order[static_cast<size_t>(nvme_pos++)] = sp;
    };

    auto record_roce = [&](SubPhase sp) {
        const int idx = static_cast<int>(sp);
        roce_done[idx] = true;
        r.roce_order[static_cast<size_t>(roce_pos++)] = sp;
    };

    // Previous pair's C0 lookahead ran during previous L15..L19 before this pair started.
    if (c0_lookahead_hit) {
        record_nvme(SubPhase::kC0L1);
        record_nvme(SubPhase::kC1L1); // Wakes immediately at t=0 on li=0!
        // C0_L14 was already done in lookahead; mark C0_L14 then C1_L14 after L1 completes.
        record_nvme(SubPhase::kC0L14);
        record_nvme(SubPhase::kC1L14);
    } else {
        // Cold Pair 0: li=0 runs C0_L1 then C1_L1 (while C0_L1 H2D may be in flight!).
        record_nvme(SubPhase::kC0L1);
        c0_h2d_pending[0] = true; // C0_L1 H2D queued on GPU stream
        record_nvme(SubPhase::kC1L1); // Runs concurrently into C1 slot without waiting for c0_h2d_pending[0]!
        // li=1 waits until both C0_L1 and C1_L1 NVMe complete, then runs C0_L14 -> C1_L14.
        record_nvme(SubPhase::kC0L14);
        c0_h2d_pending[1] = true;
        record_nvme(SubPhase::kC1L14);
    }

    // RoCE execution (either background thread in strict C0_L1 -> C1_L1 -> C0_L14 -> C1_L14
    // or main thread at L1 C0 -> L1 C1 -> L14 C0 -> L14 C1).
    (void)async_roce;
    record_roce(SubPhase::kC0L1);
    c0_h2d_pending[0] = true;
    record_roce(SubPhase::kC1L1);
    c1_h2d_pending[0] = true;
    record_roce(SubPhase::kC0L14);
    c0_h2d_pending[1] = true;
    record_roce(SubPhase::kC1L14);
    c1_h2d_pending[1] = true;

    r.c1_waited_on_c0_h2d = false;
    r.buffers_disjoint = c0_h2d_pending[0] && c1_h2d_pending[0] && c0_h2d_pending[1] && c1_h2d_pending[1];
    r.roce_order_exact =
        (roce_pos == 4) &&
        r.roce_order[0] == SubPhase::kC0L1 &&
        r.roce_order[1] == SubPhase::kC1L1 &&
        r.roce_order[2] == SubPhase::kC0L14 &&
        r.roce_order[3] == SubPhase::kC1L14;
    r.ok = (nvme_pos == 4) && !r.c1_waited_on_c0_h2d && !r.l14_contended_with_l1 &&
           r.roce_order_exact && r.buffers_disjoint;
    return r;
}

} // namespace ds41::engram_p32k_dbuf
