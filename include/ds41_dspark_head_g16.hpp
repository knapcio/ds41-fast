#pragma once

// ============================================================================
// include/ds41_dspark_head_g16.hpp - DSpark proposal head on the coarse 4-bit plane of the
// target LM head (DS41_DSPARK_HEAD_G16=1, default 0). Policy and arithmetic shared by host and
// device; kernels in src/runtime/16c_dspark_head_g16.cuh. No CUDA types, so
// tests/test_dspark_head_g16_host.cpp covers every decision made here.
//
// DSpark has no LM head of its own: it multiplies its hidden states by head.weight of the target.
// The stock drafter keeps private copies of it (Packed5 103.4 MB, Packed7 about 145 MB, raw INT8
// 165.5 MB above 8 rows). DS41_LMHEAD_G16 already keeps a 93.1 MB 4-bit plane of the same matrix.
//
//   scan      y = x.A1 for the whole vocabulary   93.08 MB, independent of the number of rows
//   select    the best refine_cap() tokens of each draft row
//   refine    their INT8 logits from Packed7      about 4.6 KB per token
//
// What is exact. A refined logit has the bits of the stock INT8 head for that batch size (FP32 GEMV
// order up to 8 rows, tensor-core order above). Every other logit is the 4-bit approximation. The
// rollout also reads those: they enter the residual mass and can win after the Markov bias. So the
// proposals equal the stock ones nearly always, not by construction. The target verifies every
// proposal, so the output of the engine does not depend on this head.
// ============================================================================

#include "ds41_lmhead_g16_rt.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::dspark_g16 {

namespace g16 = ds41::lmhead_g16;

inline constexpr int kMaxRows    = 96;            // draft rows (slots x depth) per scan
inline constexpr int kCapSmall   = 128;           // refined tokens per row, up to 8 rows
inline constexpr int kCapMid     = 96;            // up to 16 rows
inline constexpr int kCapWide    = 64;            // above
inline constexpr int kMaxCap     = 256;           // capacity of the id buffer (benchmark sweeps)
inline constexpr int kBins       = 2048;          // selection histogram
inline constexpr int kGemvRows   = 8;             // the stock head changes its arithmetic above this
inline constexpr int kWideParts  = 5;             // X of a wide scan is staged in parts of 1,024 columns
inline constexpr int kScanWarps  = 16;
static_assert(kCapSmall <= kMaxCap && kCapMid <= kMaxCap && kCapWide <= kMaxCap);
static_assert(kCapSmall % 8 == 0 && kCapMid % 8 == 0 && kCapWide % 8 == 0, "one tensor-core CTA takes 8 tokens");
static_assert(g16::kSupers % kWideParts == 0);

// Only "1" turns it on.
inline constexpr bool parse_enabled(const char* v) noexcept { return conc_unify::parse_strict_opt_in(v); }
inline bool env_enabled() noexcept { return parse_enabled(std::getenv("DS41_DSPARK_HEAD_G16")); }

inline constexpr bool can_launch(int rows, int vocab_local, int hidden) noexcept {
    return rows >= 1 && rows <= kMaxRows && vocab_local == g16::kVocabLocal && hidden == g16::kHidden;
}

// Rows of X per CTA of the scan: 8, 16, or a multiple of 16.
inline constexpr int tile_rows(int rows) noexcept { return rows <= 8 ? 8 : (rows + 15) / 16 * 16; }
inline constexpr size_t scan_smem(int tile) noexcept {
    constexpr size_t row = static_cast<size_t>(g16::kHidden) * 2; // BF16
    return tile <= 16 ? row * 8 : row / kWideParts * static_cast<size_t>(tile);
}
static_assert(scan_smem(16) == 80 * 1024 && scan_smem(32) == 64 * 1024 && scan_smem(96) == 192 * 1024);

inline constexpr int refine_cap(int rows) noexcept {
    return rows <= kGemvRows ? kCapSmall : (rows <= 16 ? kCapMid : kCapWide);
}

// ------------------------------------------------------------------- selection
// Scores are binned downwards from the best finite score of the row. The refined set is every token
// in the leading bins that hold at most `cap` tokens together. It depends on the scores alone, not on
// the order in which threads visit them, so equal inputs give equal proposals.
DS41_G16_HD float bin_scale(float hi, float lo) noexcept {
    const float span = hi - lo;
    return (span > 0.0f && span <= 3.402823466e+38f) ? static_cast<float>(kBins) / span : 0.0f;
}
DS41_G16_HD int bin_of(float y, float hi, float scale) noexcept {
    const float b = (hi - y) * scale;
    return b < static_cast<float>(kBins - 1) ? static_cast<int>(b) : kBins - 1;
}
// Host reference of the prefix search in the selection kernel.
inline int leading_bins(const int* hist, int cap) noexcept {
    int sum = 0, b = 0;
    while (b < kBins && sum + hist[b] <= cap) sum += hist[b++];
    return b;
}

// ---------------------------------------------------------------------- memory
inline constexpr size_t kCandBytes      = static_cast<size_t>(kMaxRows) * kMaxCap * sizeof(int32_t);
inline constexpr size_t kPlaneBytes     = static_cast<size_t>(g16::kVocabLocal) * g16::kRowBytes;
inline constexpr size_t kPacked5Bytes   = static_cast<size_t>(g16::kVocabLocal) * 10 * 320;
inline constexpr size_t kPacked7RowMin  = 10 * (96 * 4 + 32 * 2 + 8); // without its patches
static_assert(kPlaneBytes == 93'081'600 && kPacked5Bytes == 103'424'000);

} // namespace ds41::dspark_g16
