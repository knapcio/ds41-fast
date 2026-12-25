#pragma once
// Geometry of the p13c routed-expert W2 kernel (ds41_decode_moe_opt.cuh) by expert width, plus the
// routing and scratch rules that depend on it. Host-only arithmetic, so tests can check it without a GPU.
//   512: legacy, 576: world_size 4, 768: world_size 3, 1152: world_size 2
// ds41::prefill_moe holds the widths of the tiled prefill kernels (P43A queue, W1/W3 pipe, P24A W2).

#include "ds41_config.h"
#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <type_traits>

#if defined(__CUDACC__)
#define DS41_W2_HD __host__ __device__
#else
#define DS41_W2_HD
#endif

namespace ds41::moe_w2 {

inline constexpr int kTp1InterPerRank = kMoeInterSize;     // 2304
inline constexpr int kTp2InterPerRank = kMoeInterSize / 2; // 1152
inline constexpr int kTp3InterPerRank = kMoeInterSize / 3; // 768
inline constexpr int kSmemPerSm       = 96 * 1024;         // GB10
inline constexpr int kOutColsPerCta   = 64;                // two 32-column loops

constexpr bool p13c_width(int inter_rank) noexcept {
    return inter_rank == 512 || inter_rank == 576 ||
           inter_rank == kTp3InterPerRank || inter_rank == kTp2InterPerRank;
}
constexpr bool p13c_kernel_width(int inter_rank) noexcept {
    return p13c_width(inter_rank) || inter_rank == kTp1InterPerRank;
}

// Widths with LPT kernels. 768 has the split pair at modes 0 and 1 only (lpt_mode_768 below), in one wave unless
// DS41_TP3_MOE_2WAVE_AR is on (ds41_tp3_moe_2wave.hpp). 1152/2304 stage K in 576-wide chunks (lpt_mode_1152 below).
constexpr bool lpt_width(int inter_rank) noexcept {
    return inter_rank == 512 || inter_rank == kMoeInterPerRank ||
           inter_rank == kTp3InterPerRank || inter_rank == kTp2InterPerRank;
}
constexpr bool lpt_kernel_width(int inter_rank) noexcept {
    return lpt_width(inter_rank) || inter_rank == kTp1InterPerRank;
}

// Widths with the M <= 8 row tiles (DS41_C1_W1W3, DS41_C1_W2) and the RedAsync overlap of W1/W3 and W2.
constexpr bool c1_width(int inter_rank) noexcept { return c1::supports_width(inter_rank); }

// Widths with the 2-wave and 4-wave wormhole W2. Both protocols are for four ranks.
constexpr bool wormhole_width(int inter_rank) noexcept {
    return inter_rank == 512 || inter_rank == kMoeInterPerRank;
}

// Widths with the DSpark router, W1/W3 and W2 kernels of the fast draft body. The M3 chain needs c1_width.
// 2304 (one node) is a width of the drafter only: p13c_width() stays false there, the main model has its own MoE path.
constexpr bool dspark_width(int inter_rank) noexcept { return p13c_kernel_width(inter_rank); }
constexpr bool dspark_kernel_width(int inter_rank) noexcept { return p13c_kernel_width(inter_rank); }

// The same two checks for the static_assert of a kernel: nvcc rejects a call of a host function there.
template <int K_DIM> inline constexpr bool kP13cKernelWidth   = p13c_kernel_width(K_DIM);
template <int K_DIM> inline constexpr bool kDsparkKernelWidth = dspark_kernel_width(K_DIM);

// LPT without a two-wave sink.
constexpr bool one_wave_only(int inter_rank) noexcept { return lpt_width(inter_rank) && !wormhole_width(inter_rank); }

// Width 768 has two schedules: p13c, and the tiled prefill kernels where tiled_pass() below allows them. The
// legacy kernels need one pair row per (token, expert), and the pair buffer is capped (pair_out_rows below).
// So no routing switch may turn p13c off. LPT may still take over the pass.
constexpr bool p13c_only(int inter_rank, int hidden) noexcept {
    return inter_rank == kTp3InterPerRank && (hidden & 63) == 0;
}

inline constexpr int kTiledMinRows = 129; // shorter passes are decode-sized

// Width 768: does a single-batch prefill pass run the tiled kernels (W1/W3 P24D, W2 P24A) like width 576, and not
// p13c? P24A is the only tiled W2 kernel of this width and writes into ring slots, so the pass needs a Direct-MR
// band plan (`ring_plan`). `ready`: every layer has what the kernels need (Ds41Tp4Runtime::tile_moe_ready_).
// The two schedules use different transports, so the ranks agree on this before the chunk starts.
constexpr bool tiled_pass(int inter_rank, int hidden, int rows, int p13c_max_m, bool ring_plan, bool ready) noexcept {
    return inter_rank == kTp3InterPerRank && (hidden & 1023) == 0 && rows >= kTiledMinRows && rows > p13c_max_m &&
           ring_plan && ready;
}

// Does this pass run the p13c schedule? `wanted`: the decode-MoE switches are on and the row count is in range.
// `tiled`: tiled_pass() of the same pass.
constexpr bool p13c_pass(int inter_rank, int hidden, bool wanted, bool tiled = false) noexcept {
    return (p13c_only(inter_rank, hidden) && !tiled) || (wanted && lpt_width(inter_rank) && (hidden & 63) == 0);
}

// May LPT take over a p13c pass?
constexpr bool lpt_pass(int inter_rank, int hidden, bool p13c, bool decode_schedule, bool sp_active) noexcept {
    return p13c && lpt_width(inter_rank) && decode_schedule && !sp_active && (hidden & 1023) == 0;
}

// The one launcher that runs the routed W2 of a p13c pass.
enum class W2Path { P13c, Lpt, Wormhole };
constexpr W2Path w2_path(bool lpt_pair, bool wormhole) noexcept {
    return lpt_pair ? W2Path::Lpt : (wormhole ? W2Path::Wormhole : W2Path::P13c);
}
constexpr const char* w2_path_name(W2Path p) noexcept {
    return p == W2Path::Lpt ? "LPT" : (p == W2Path::Wormhole ? "wormhole" : "p13c");
}
constexpr bool has_w2_kernel(W2Path p, int inter_rank) noexcept {
    return p == W2Path::P13c ? p13c_width(inter_rank)
         : p == W2Path::Lpt  ? lpt_width(inter_rank) : wormhole_width(inter_rank);
}

// LPT mode at width 768. Its 32-row W2 tile needs 40,864 B per CTA, so three CTAs per SM hold only the
// 16-row tile (28,176 B) of modes 0 (lock-free, needs pair rows) and 1 (tickets, needs none). `mode` is
// what width 576 would run and `forced` says that a caller or DS41_DECODE_MOE_LPT_MODE asked for it.
constexpr int lpt_mode_768(int rows, int mode, bool forced) noexcept {
    if (rows > kMaxVerifyRows) return 1; // the pair buffer ends there
    if (forced) return mode == 1 || mode == 3 || mode == 4 ? 1 : 0;
    return rows <= 64 ? 0 : 1; // mode 0 is the one that overlaps W1/W3 and W2
}

// LPT mode at width 1152 (TP2, K_CHUNK = 576): 26.1 KiB (M16, modes 0/1) and 31.2 KiB (M32, modes 4/5)
// both stay <= 32 KiB (3 CTAs/SM), while heavy modes 2/3 fit 2 CTAs/SM at 34.5 KiB.
constexpr int lpt_mode_1152(int rows, int mode, bool forced) noexcept {
    if (rows > kMaxVerifyRows) return (mode == 3) ? 3 : ((mode == 1) ? 1 : 4);
    if (forced) return (mode >= 0 && mode <= 5) ? mode : 0;
    return (rows <= 26) ? 0 : 4;
}

template <int K_DIM>
struct Geom {
    static_assert(K_DIM == 512 || K_DIM == 576 || K_DIM == 768 || K_DIM == 1152 || K_DIM == 2304);
    // Widths 1152 (TP2) and 2304 (TP1) stage K in 2 or 4 symmetric chunks of 576 (18 scale blocks each)
    // with live FP32 accumulators, keeping p13c/LPT SMEM <= 32 KiB (4/4/3 CTAs/SM in p13c, 3 CTAs/SM in
    // LPT modes 0/1/4/5) and strict ascending k = 0..35 / 0..71 MMA order (0-ULP bit-exact).
    static constexpr int kChunkDim   = (K_DIM == 1152 || K_DIM == 2304) ? 576 : K_DIM; // 512, 576, 768, 576, 576
    static constexpr int kNumChunks  = K_DIM / kChunkDim;                // 1, 1, 1, 2, 4
    static constexpr int kTotalBlks  = K_DIM / 32;                       // 16, 18, 24, 36, 72
    static constexpr int kBlks       = kChunkDim / 32;                   // 16, 18, 24, 18 (per staged chunk)
    static constexpr int kSfWords    = kChunkDim == 768 ? 6 : 5;         // 4 block scales per word (per chunk)
    static constexpr int kAStride    = kChunkDim == 512 ? 32 : (kChunkDim == 576 ? 40 : 48); // uint4, multiple of 8 for the c ^ (row & 7) swizzle
    static constexpr int kBStride    = kBlks + 1;                        // odd: no bank conflicts
    static constexpr int kBurstU4    = 32 * kBlks;                       // one 32-row staged weight chunk
    static constexpr int kBurstIters = (kBurstU4 + 127) / 128;           // 4, 5, 6, 5
    // Resident CTAs per SM. The first task of an M <= 8 CTA is its block index and tasks wait on
    // tickets of earlier tasks, so the grid must never be larger than what is resident.
    static constexpr int kCtasHalfM  = 4;                                // 8-row tile
    static constexpr int kCtasSub1   = K_DIM == 768 ? 3 : 4;             // 16-row tile (4 at 1152 via K_CHUNK=576)
    static constexpr int kCtasSub2   = K_DIM == 768 ? 2 : 3;             // 32-row tile (3 at 1152 via K_CHUNK=576)

    // Row of the u-th uint4 of a staged weight chunk: exact u / kBlks for u < kBurstU4.
    DS41_W2_HD static constexpr int burst_row(int u) noexcept {
        return kChunkDim == 512 ? (u >> 4) : (kChunkDim == 576 ? ((u * 3641) >> 16) : ((u * 2731) >> 16));
    }
    // Static shared memory of one CTA, without alignment padding between the arrays.
    DS41_W2_HD static constexpr int smem_bytes(int m_tile, int n_cta = kOutColsPerCta) noexcept {
        return m_tile * kAStride * 16 + m_tile * kSfWords * 4 // activations and their scales (one chunk)
             + 32 * kBStride * 16 + n_cta * kSfWords * 4      // weight tile and its scales (one chunk)
             + m_tile * 4 + m_tile + 4;                       // token, slot, task
    }
};

// p13c W2 combines in place under one ticket per (token row, 64 output columns). Width 768 may fall back
// to p13c at every batch size; 512 and 576 stop at `p13c_max_m` rows.
constexpr size_t ticket_words(int inter_rank, size_t max_m, size_t p13c_max_m, size_t hidden) noexcept {
    const size_t rows = inter_rank == kTp3InterPerRank ? max_m : std::min(max_m, p13c_max_m);
    return std::max(max_m * 20u, rows * ((hidden + 63u) / 64u));
}

// Rows of the per-(token, expert) output buffer. Widths 576, 768, and 1152 never write one row per pair
// for large batches, so they need rows only for the small-batch and DSpark kernels. Neither does 2304: its experts
// come from the SSD, and a chunk accumulates into the output (`fit_2304` = DS41_SCRATCH_FIT).
constexpr size_t pair_out_rows(int inter_rank, size_t max_m, size_t max_slots, size_t hidden, bool fit_2304 = true) noexcept {
    const bool capped = (inter_rank == kMoeInterPerRank || inter_rank == kTp3InterPerRank ||
                         inter_rank == kTp2InterPerRank || (inter_rank == kTp1InterPerRank && fit_2304)) && (hidden % 256u) == 0u;
    return capped ? std::max(std::min(max_m, static_cast<size_t>(kMaxVerifyRows)) * kTopK, max_slots * kv_layout::kMaxSpecK * 4u)
                  : max_m * kTopK;
}

} // namespace ds41::moe_w2

namespace ds41::prefill_moe {

inline constexpr int kNTile = 192; // intermediate columns of one W1/W3 tile

// Widths with the tiled prefill kernels: the P43A queue, the W1/W3 pipe and P24A. They are templates on
// the width, one instance per width (576, 768, 1152). The other prefill W2 kernels (CDFP16, dual-microbatch,
// P16B, TMA) exist at 576 only.
DS41_W2_HD constexpr bool has_tile_kernels(int inter) noexcept {
    return inter == kMoeInterPerRank || inter == moe_w2::kTp3InterPerRank || inter == moe_w2::kTp2InterPerRank;
}
DS41_W2_HD constexpr bool has_tile_kernel_inst(int inter) noexcept {
    return has_tile_kernels(inter) || inter == moe_w2::kTp1InterPerRank;
}

// The world size that has this many expert columns per rank.
DS41_W2_HD constexpr int tile_world(int inter) noexcept {
    return inter == moe_w2::kTp2InterPerRank ? 2 : (inter == moe_w2::kTp3InterPerRank ? 3 : 4);
}
DS41_W2_HD constexpr int tile_kernel_world(int inter) noexcept {
    return inter == moe_w2::kTp1InterPerRank ? 1 : tile_world(inter);
}

// Calls fn(std::integral_constant<int, width>) for the instance of a run-time width. Every width without
// its own instance gets 576, so check has_tile_kernels() first where the width matters.
template <class Fn>
constexpr decltype(auto) with_tile_width(int inter, Fn&& fn) {
    if (inter == moe_w2::kTp2InterPerRank) return fn(std::integral_constant<int, moe_w2::kTp2InterPerRank>{});
    if (inter == moe_w2::kTp3InterPerRank) return fn(std::integral_constant<int, moe_w2::kTp3InterPerRank>{});
    return fn(std::integral_constant<int, kMoeInterPerRank>{});
}
template <class Fn>
constexpr decltype(auto) with_tile_width_all(int inter, Fn&& fn) {
    if (inter == moe_w2::kTp1InterPerRank) return fn(std::integral_constant<int, moe_w2::kTp1InterPerRank>{});
    return with_tile_width(inter, static_cast<Fn&&>(fn));
}

// 576 = 3 x 192 = 4 x 128 + 64. 768 = 4 x 192 = 6 x 128. 1152 = 6 x 192 = 9 x 128 (8 x 6 = 48 SMs). 2304 = 12 x 192 = 18 x 128 (4 x 12 = 48 SMs).
static_assert(kMoeInterPerRank % kNTile == 0 && moe_w2::kTp3InterPerRank % kNTile == 0 &&
              moe_w2::kTp2InterPerRank % kNTile == 0 && moe_w2::kTp1InterPerRank % kNTile == 0);
static_assert(moe_w2::kTp3InterPerRank % 128 == 0 && moe_w2::kTp2InterPerRank % 128 == 0 &&
              moe_w2::kTp1InterPerRank % 128 == 0);
static_assert(48 % (moe_w2::kTp2InterPerRank / kNTile) == 0 &&
              48 % (moe_w2::kTp1InterPerRank / kNTile) == 0);

} // namespace ds41::prefill_moe

#undef DS41_W2_HD
