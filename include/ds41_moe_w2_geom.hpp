#pragma once
// Geometry of the p13c routed-expert W2 kernel (ds41_decode_moe_opt.cuh) by expert width, plus the
// scratch rules that depend on it. Host-only arithmetic, so tests can check it without a GPU.
//   512: legacy, 576: world_size 4, 768: world_size 3

#include "ds41_config.h"
#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cstddef>

#if defined(__CUDACC__)
#define DS41_W2_HD __host__ __device__
#else
#define DS41_W2_HD
#endif

namespace ds41::moe_w2 {

inline constexpr int kTp3InterPerRank = kMoeInterSize / 3; // 768
inline constexpr int kSmemPerSm       = 96 * 1024;         // GB10
inline constexpr int kOutColsPerCta   = 64;                // two 32-column loops

constexpr bool p13c_width(int inter_rank) noexcept {
    return inter_rank == 512 || inter_rank == 576 || inter_rank == kTp3InterPerRank;
}

template <int K_DIM>
struct Geom {
    static_assert(K_DIM == 512 || K_DIM == 576 || K_DIM == 768);
    static constexpr int kBlks       = K_DIM / 32;                       // 16, 18, 24
    static constexpr int kSfWords    = K_DIM == 768 ? 6 : 5;             // 4 block scales per word
    static constexpr int kAStride    = K_DIM == 512 ? 32 : (K_DIM == 576 ? 40 : 48); // uint4, multiple of 8 for the c ^ (row & 7) swizzle
    static constexpr int kBStride    = kBlks + 1;                        // odd: no bank conflicts
    static constexpr int kBurstU4    = 32 * kBlks;                       // one 32-row weight tile
    static constexpr int kBurstIters = (kBurstU4 + 127) / 128;           // 4, 5, 6
    // Resident CTAs per SM. The first task of an M <= 8 CTA is its block index and tasks wait on
    // tickets of earlier tasks, so the grid must never be larger than what is resident.
    static constexpr int kCtasHalfM  = 4;                                // 8-row tile
    static constexpr int kCtasSub1   = K_DIM == 768 ? 3 : 4;             // 16-row tile
    static constexpr int kCtasSub2   = K_DIM == 768 ? 2 : 3;             // 32-row tile

    // Row of the u-th uint4 of a weight tile: exact u / kBlks for u < kBurstU4.
    DS41_W2_HD static constexpr int burst_row(int u) noexcept {
        return K_DIM == 512 ? (u >> 4) : (K_DIM == 576 ? ((u * 3641) >> 16) : ((u * 2731) >> 16));
    }
    // Static shared memory of one CTA, without alignment padding between the arrays.
    DS41_W2_HD static constexpr int smem_bytes(int m_tile, int n_cta = kOutColsPerCta) noexcept {
        return m_tile * kAStride * 16 + m_tile * kSfWords * 4 // activations and their scales
             + 32 * kBStride * 16 + n_cta * kSfWords * 4      // weight tile and its scales
             + m_tile * 4 + m_tile + 4;                       // token, slot, task
    }
};

// p13c W2 combines in place under one ticket per (token row, 64 output columns). Width 768 uses
// p13c for every batch size; 512 and 576 stop at `p13c_max_m` rows.
constexpr size_t ticket_words(int inter_rank, size_t max_m, size_t p13c_max_m, size_t hidden) noexcept {
    const size_t rows = inter_rank == kTp3InterPerRank ? max_m : std::min(max_m, p13c_max_m);
    return std::max(max_m * 20u, rows * ((hidden + 63u) / 64u));
}

// Rows of the per-(token, expert) output buffer. Widths 576 and 768 never write one row per pair
// for large batches, so they need rows only for the small-batch and DSpark kernels.
constexpr size_t pair_out_rows(int inter_rank, size_t max_m, size_t max_slots, size_t hidden) noexcept {
    const bool capped = (inter_rank == kMoeInterPerRank || inter_rank == kTp3InterPerRank) && (hidden % 256u) == 0u;
    return capped ? std::max(std::min(max_m, static_cast<size_t>(kMaxVerifyRows)) * kTopK, max_slots * kv_layout::kMaxSpecK * 4u)
                  : max_m * kTopK;
}

} // namespace ds41::moe_w2

#undef DS41_W2_HD
