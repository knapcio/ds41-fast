#pragma once

// ============================================================================
// include/ds41_dspark_head_g16.hpp - DSpark proposal head on the coarse 4-bit plane of the
// target LM head (DS41_DSPARK_HEAD_G16, default 1 on one and two nodes, 0 on three and four). Policy and arithmetic shared by host and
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
// Packed7 is a copy of the INT8 weights: 147 MB on four ranks, 590 MB on one. With DS41_DSPARK_HEAD_BF16_REFINE
// (default on for one and two ranks, where RAM holds experts) the refinement quantizes the rows of head.weight
// again instead, 10 KB per token. int8_weight() is what made the INT8 table, so the logits keep their bits.
//
// What is exact. A refined logit has the bits of the stock INT8 head for that batch size (FP32 GEMV
// order up to 8 rows, tensor-core order above). Every other logit is the 4-bit approximation. The
// rollout also reads those: they enter the residual mass and can win after the Markov bias. So the
// proposals equal the stock ones nearly always, not by construction. With the default Shared-Gumbel
// verification the output does not depend on them. Exact Token/Block verification accepts with
// min(1, p/q), so there q decides which tokens a seed gives. Drafts that save their logits for it
// (save_draft_logits) keep the INT8 head: see use_for_draft().
// ============================================================================

#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_tp_layout.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::dspark_g16 {

namespace g16 = ds41::lmhead_g16;

// Draft rows (slots x depth) per scan. On one GB10 the scan beat the stock head at every measured row
// count up to 56 (by 0.09 ms there), gained almost nothing at 64 and lost 0.05 ms at 80.
inline constexpr int kMaxRows    = 56;
inline constexpr int kCapSmall   = 128;           // refined tokens per row, up to 8 rows
inline constexpr int kCapMid     = 96;            // up to 16 rows
inline constexpr int kCapWide    = 64;            // above
inline constexpr int kMaxCap     = 256;           // capacity of the id buffer (benchmark sweeps)
inline constexpr int kBins       = 2048;          // selection histogram
inline constexpr int kGemvRows   = 8;             // the stock head changes its arithmetic above this
inline constexpr size_t kMaxSmem = 99 * 1024;     // shared memory of one CTA on GB10 (sm_121a), static + dynamic
inline constexpr int kScanWarps  = 16;
static_assert(kCapSmall <= kMaxCap && kCapMid <= kMaxCap && kCapWide <= kMaxCap);
static_assert(kCapSmall % 8 == 0 && kCapMid % 8 == 0 && kCapWide % 8 == 0, "one tensor-core CTA takes 8 tokens");

// On by default with one and two nodes, where the memory it saves holds more experts. Four nodes lost prose, C32 and
// C64 speed with it, so three and four nodes need "1". Every other value turns it off.
inline constexpr bool parse_enabled(const char* v, int world_size) noexcept {
    return v == nullptr || v[0] == '\0' ? tp::uses_nvme_offload(world_size) : conc_unify::parse_strict_opt_in(v);
}
inline bool env_enabled(int world_size) noexcept { return parse_enabled(std::getenv("DS41_DSPARK_HEAD_G16"), world_size); }

// Refine from the BF16 head.weight instead of Packed7.
inline constexpr bool refine_from_bf16(int world_size, const char* v) noexcept {
    return v == nullptr || v[0] == '\0' ? world_size <= 2 : conc_unify::parse_strict_opt_in(v);
}
// Streams per draft batch while no other INT8 copy is in RAM: a wider scan than kMaxRows would have to build one, up to
// 631 MiB behind the back of the memory floor.
inline constexpr int streams_without_int8_copy(int streams, int rows_per_stream) noexcept {
    const int fit = rows_per_stream > 0 ? kMaxRows / rows_per_stream : streams;
    return streams < fit ? streams : (fit > 1 ? fit : 1);
}
inline bool env_refine_from_bf16(int world_size) noexcept {
    return refine_from_bf16(world_size, std::getenv("DS41_DSPARK_HEAD_BF16_REFINE"));
}

// One INT8 weight of the certified head: a BF16 weight times 1 / row scale, rounded to nearest even.
DS41_G16_HD int int8_weight(float val, float inv_scale) noexcept {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(fminf(127.0f, fmaxf(-127.0f, val * inv_scale)));
#else
    return static_cast<int>(std::lrintf(std::fminf(127.0f, std::fmaxf(-127.0f, val * inv_scale))));
#endif
}
// 1 / row scale. 0 marks a row of zeros: all of it is zero, or it has a NaN or infinity and is never screened.
DS41_G16_HD float int8_inv_scale(float row_scale) noexcept { return row_scale > 0.0f ? 1.0f / row_scale : 0.0f; }

// Four INT8 weights of a row from two words of head.weight, in the byte order of the table.
DS41_G16_HD uint32_t int8x4_from_bf16(uint32_t w01, uint32_t w23, float inv_scale) noexcept {
    if (!(inv_scale > 0.0f)) return 0u;
    const auto q = [inv_scale](uint32_t bits) { return static_cast<uint32_t>(int8_weight(g16::bits_f32(bits), inv_scale)) & 0xFFu; };
    return q(w01 << 16) | (q(w01 & 0xFFFF0000u) << 8) | (q(w23 << 16) << 16) | (q(w23 & 0xFFFF0000u) << 24);
}

// Supports TP1 (129,280), TP2 (64,640), TP3 (43,104/43,072), and TP4 (32,320) vocab shards.
inline constexpr bool can_launch(int rows, int vocab_local, int hidden) noexcept {
    return rows >= 1 && rows <= kMaxRows && g16::shard_supported(vocab_local) && hidden == g16::kHidden;
}

inline constexpr bool use_for_draft(int rows, int vocab_local, int hidden, bool save_draft_logits) noexcept {
    return !save_draft_logits && can_launch(rows, vocab_local, hidden);
}

// Rows of X per CTA of the scan: 8, 16, or a multiple of 16.
inline constexpr int tile_rows(int rows) noexcept { return rows <= 8 ? 8 : (rows + 15) / 16 * 16; }
// Above 16 rows X does not fit into shared memory at once. It is staged in parts of 1,024 columns up to
// 48 rows and of 512 columns at 64, so that a part never takes more than 96 KiB.
DS41_G16_HD constexpr int wide_parts(int tile) noexcept { return tile <= 48 ? 5 : 10; }
DS41_G16_HD constexpr size_t scan_smem(int tile) noexcept {
    constexpr size_t row = static_cast<size_t>(g16::kHidden) * 2; // BF16
    return tile <= 16 ? row * 8 : row / static_cast<size_t>(wide_parts(tile)) * static_cast<size_t>(tile);
}
static_assert(scan_smem(8) == 80 * 1024 && scan_smem(16) == 80 * 1024 && scan_smem(32) == 64 * 1024 && scan_smem(48) == 96 * 1024);
static_assert(tile_rows(kMaxRows) == 64 && scan_smem(64) == 64 * 1024 && scan_smem(48) <= kMaxSmem);
static_assert(g16::kSupers % wide_parts(48) == 0 && g16::kSupers % wide_parts(64) == 0);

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
inline constexpr size_t plane_bytes(int vocab_local) noexcept {
    return static_cast<size_t>(vocab_local) * g16::kRowBytes;
}
inline constexpr size_t kCandBytes      = static_cast<size_t>(kMaxRows) * kMaxCap * sizeof(int32_t);
inline constexpr size_t kPlaneBytes     = plane_bytes(g16::kVocabLocal);
inline constexpr size_t kPacked5Bytes   = static_cast<size_t>(g16::kVocabLocal) * 10 * 320;
inline constexpr size_t kPacked7RowMin  = 10 * (96 * 4 + 32 * 2 + 8); // without its patches
static_assert(kPlaneBytes == 93'081'600 && kPacked5Bytes == 103'424'000);
static_assert(plane_bytes(g16::kVocabRows2) == 186'163'200);

} // namespace ds41::dspark_g16
