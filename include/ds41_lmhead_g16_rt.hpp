#pragma once

// ============================================================================
// include/ds41_lmhead_g16_rt.hpp - how the runtime uses the two-plane g16 LM
// head of ds41_lmhead_g16.hpp (DS41_LMHEAD_G16, default 1): which head a pass takes, what
// the ranks exchange, where the intermediate results live. No CUDA types, so
// tests/test_lmhead_g16_host.cpp covers every decision made here.
//
// Threshold exchange. Every rank scores its 8 best stage-1 rows exactly and
// sends the best score of each row of X, rounded down to FP32 (one float per row).
// The maximum over the ranks is the score of a real vocabulary row, hence a
// lower bound of the winning score: a row whose upper bound is below it cannot
// win on any rank. Ties survive on every rank because the test is ">=".
// A rank may lose all its rows. It then reports kNoScore, which loses against
// the rank that owns the winner and is not a fault.
// ============================================================================

#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_lmhead_g16.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::lmhead_g16 {

inline constexpr int kRanks      = kWorldSize;
inline constexpr int kVocabLocal = kVocabSize / kWorldSize; // head shard of each of four ranks
inline constexpr double kNoScore = -1e300; // start value of every score reduction of the LM head
static_assert(kHidden == kHiddenSize && kVocabLocal % kTileRows == 0);

// Rows of the head shard of one of three ranks: 43,104, 43,104 and 43,072.
constexpr int vocab_rows3(int rank) noexcept { return static_cast<int>(tp::vocab_range(rank, 3).size()); }
static_assert(vocab_rows3(0) % kTileRows == 0 && vocab_rows3(1) == vocab_rows3(0) && vocab_rows3(2) % kTileRows == 0);
// Rows of the head shard of one of two ranks: 64,640 on both ranks (exact multiple of kTileRows = 8 and 32).
inline constexpr int kVocabRows2 = static_cast<int>(tp::vocab_range(0, 2).size());
static_assert(kVocabRows2 == 64640 && kVocabRows2 % kTileRows == 0 &&
              static_cast<int>(tp::vocab_range(1, 2).size()) == kVocabRows2);

// Shards the head has kernels for: those of a cluster of four or of three ranks.
constexpr bool shard_supported(int vocab_rows) noexcept {
    return vocab_rows == kVocabLocal || vocab_rows == vocab_rows3(0) || vocab_rows == vocab_rows3(2);
}
// Extended check including TP2 (64,640 rows/rank) for integration and direct W=2 launchers.
constexpr bool shard_supported_tp2(int vocab_rows) noexcept {
    return shard_supported(vocab_rows) || vocab_rows == kVocabRows2;
}
// Is this the shard of this rank? One or two ranks have larger shards and keep the INT8 path.
constexpr bool shard_fits(int rank, int world_size, int vocab_rows) noexcept {
    return vocab_rows == kVocabLocal || (world_size == 3 && rank >= 0 && rank < 3 && vocab_rows == vocab_rows3(rank));
}
constexpr bool shard_fits_tp2(int rank, int world_size, int vocab_rows) noexcept {
    return shard_fits(rank, world_size, vocab_rows) ||
           (world_size == 2 && (rank == 0 || rank == 1) && vocab_rows == kVocabRows2);
}

// DS41_LMHEAD_G16: on by default since v0.13.0. Unset, empty or "1" is on, anything else is off. Same
// value on all ranks (startup agreement).
inline constexpr bool parse_enabled(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || conc_unify::parse_strict_opt_in(v);
}
inline bool env_enabled() noexcept { return parse_enabled(std::getenv("DS41_LMHEAD_G16")); }

// The planes exist only for the head shard of a cluster of three or four ranks (shard_fits). By default any
// other head (one or two ranks, small test packs) keeps the INT8 path. An explicit "1" is taken literally:
// startup then fails.
inline constexpr bool wants_planes(const char* v, bool head_fits) noexcept {
    return conc_unify::parse_strict_opt_in(v) || (parse_enabled(v) && head_fits);
}

// DS41_LMHEAD_G16_WARPS: shape of the stage-1 scan, 16 (default), 24 or 8 warps per CTA. Speed only.
inline constexpr int kMaxScanWarps = 24;
inline int parse_scan_warps(const char* v) noexcept {
    if (v != nullptr && std::strcmp(v, "24") == 0) return 24;
    if (v != nullptr && std::strcmp(v, "8") == 0) return 8;
    return 16;
}
inline int env_scan_warps() noexcept { return parse_scan_warps(std::getenv("DS41_LMHEAD_G16_WARPS")); }

// DS41_LMHEAD_G16_MAX_M: largest pass that takes the g16 head. Unset or empty: 64, the default. A number
// from 17 to 64: that many rows. "0" or anything else: 16, the rows of one tile. Wider passes read each
// plane once for 2 to 4 tiles of X.
inline constexpr int kMaxWideRows = 64;
inline int parse_max_rows(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kMaxWideRows;
    if (v[0] < '0' || v[0] > '9') return kMaxRows;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return (*end == '\0' && n > kMaxRows && n <= kMaxWideRows) ? static_cast<int>(n) : kMaxRows;
}
inline int env_max_rows() noexcept { return parse_max_rows(std::getenv("DS41_LMHEAD_G16_MAX_M")); }

// certified (HeadCaps) decides whether a rank joins the threshold exchange, so it counts too, and so does
// a raised row limit. Without the exchange a rank may differ in both: all heads give the same bits.
inline constexpr uint64_t fold_startup_agreement(uint64_t digest, bool enabled, bool certified, int max_rows = kMaxRows) noexcept {
    if (!enabled) return digest;
    const uint64_t tag = certified ? 0x4C4D484731363031ULL : 0x4C4D484731363030ULL; // "LMHG1601", "LMHG1600"
    digest = (digest ^ tag) * 1099511628211ULL;
    if (max_rows == kMaxRows) return digest;
    return (digest ^ (0x4C4D484D41580000ULL | static_cast<uint64_t>(max_rows))) * 1099511628211ULL; // "LMHMAX", rows
}

// ------------------------------------------------------------------ head choice
enum class HeadPath : uint8_t { kDense, kInt8, kG16 };

struct HeadCaps {
    bool bf16_head     = false; // the certified heads need the BF16 matrix of this rank
    bool certified     = false; // allowed by the batch-invariance settings
    bool g16           = false; // both 4-bit planes are resident
    int  g16_max_rows  = kMaxRows; // DS41_LMHEAD_G16_MAX_M
    int  g16_parts_max = 0;     // DS41_DECODE_M192_FAST bit 64: up to that many rows in parts of g16_max_rows
    bool int8          = false; // the raw INT8 table is resident
    int  int8_max_m    = 0;
};

// needs_all_logits: logprobs, block verification or a grammar mask read logits of rows that a
// screen skips.
constexpr HeadPath select_head_path(int rows, bool needs_all_logits, const HeadCaps& c) noexcept {
    if (rows < 1 || needs_all_logits || !c.bf16_head || !c.certified) return HeadPath::kDense;
    // Before INT8: that table may be resident on some ranks only, and they would miss the exchange.
    if (c.g16 && (rows <= c.g16_max_rows || rows <= c.g16_parts_max)) return HeadPath::kG16;
    if (c.int8 && rows <= c.int8_max_m) return HeadPath::kInt8;
    return HeadPath::kDense;
}

// g16 replaces the INT8 table at startup. True if this pass is the first one that wants it back.
constexpr bool wants_int8_fallback(int rows, bool needs_all_logits, HeadCaps c) noexcept {
    if (!c.g16 || c.int8) return false;
    c.int8 = true;
    return select_head_path(rows, needs_all_logits, c) == HeadPath::kInt8;
}

// ----------------------------------------------------------- threshold exchange
constexpr size_t threshold_bytes(int rows) noexcept { return static_cast<size_t>(rows) * sizeof(float); }

DS41_G16_HD float wire_threshold(double score) noexcept {
    constexpr float kMax = 3.402823466e+38f; // FLT_MAX
    if (!(score >= -static_cast<double>(kMax))) return bits_f32(0xFF800000u); // no score: -inf
    return score > static_cast<double>(kMax) ? kMax : cert_p17c::d2f_rd(score);
}

// gathered = [RANKS, rows]. -inf (and NaN) of a rank without a finite seed never wins. RANKS must be the size of
// the cluster: nobody writes the fourth row of three ranks, and a stale value there could cut the winner.
template <int RANKS = kRanks>
DS41_G16_HD double merge_threshold(double own, const float* gathered, int rows, int m) noexcept {
    for (int r = 0; r < RANKS; ++r) {
        const double t = static_cast<double>(gathered[r * rows + m]);
        if (t > own) own = t;
    }
    return own;
}

// ---------------------------------------------------------------------- memory
// vocab_rows is the head shard of this rank everywhere below.
constexpr size_t table_bytes(int vocab_rows) noexcept { return static_cast<size_t>(vocab_rows) * (2 * kRowBytes + 2 * sizeof(float)); }
constexpr size_t int8_table_bytes(int vocab_rows) noexcept { return static_cast<size_t>(vocab_rows) * (kHidden + 3 * sizeof(float)); }
// The drafter packs its own INT8 head, but it can no longer borrow the scales and bounds of the table.
constexpr size_t draft_scale_bytes(int vocab_rows) noexcept { return static_cast<size_t>(vocab_rows) * 3 * sizeof(float); }

// Intermediate results share the scratch of the INT8 head: at most one head runs per pass.
struct ScratchLayout { // byte offsets
    size_t scores = 0; // double   [vocab_rows][kMaxRows]
    size_t cand   = 0; // uint64_t [kMaxRows][scan warps]
    size_t y1     = 0; // float    [kMaxRows][vocab_rows]
    size_t ub1    = 0; // float    [kMaxRows][vocab_rows]
    size_t bytes  = 0;
};
constexpr ScratchLayout scratch_layout(int vocab_rows, int sm_count) noexcept {
    const size_t cells = static_cast<size_t>(kMaxRows) * static_cast<size_t>(vocab_rows);
    ScratchLayout s;
    s.cand  = s.scores + cells * sizeof(double);
    s.y1    = s.cand + static_cast<size_t>(kMaxRows) * static_cast<size_t>(sm_count) * kMaxScanWarps * sizeof(uint64_t);
    s.ub1   = s.y1 + cells * sizeof(float);
    s.bytes = s.ub1 + cells * sizeof(float);
    return s;
}
constexpr size_t survivor_ints(int vocab_rows) noexcept { return 4u * static_cast<size_t>(vocab_rows); } // ids and masks after both stages

// Passes of 17 to 64 rows. 64 rows of y1 and ub1 fill the smallest scratch of the INT8 head to the last byte,
// so scores lies on top of them: the exact stage writes it after stage 2, their last reader, has finished.
// cand moves to the survivor buffer, which has 16 int32 per row of the head.
struct WideLayout { // byte offsets
    // scratch
    size_t scores = 0;        // double [vocab_rows][kMaxWideRows]
    size_t y1     = 0;        // float  [rows][vocab_rows]
    size_t ub1    = 0;        // float  [rows][vocab_rows]
    size_t scratch_bytes = 0;
    // survivor buffer
    size_t masks1 = 0, masks2 = 0; // uint64_t [vocab_rows]
    size_t cand   = 0;             // uint64_t [kMaxWideRows][scan warps]
    size_t ids1   = 0, ids2 = 0;   // int32_t  [vocab_rows]
    size_t survivor_bytes = 0;
};
constexpr WideLayout wide_layout(int vocab_rows, int sm_count) noexcept {
    const size_t v = static_cast<size_t>(vocab_rows), cells = v * kMaxWideRows;
    WideLayout s;
    s.ub1            = cells * sizeof(float);
    s.scratch_bytes  = s.ub1 + cells * sizeof(float);
    s.masks2         = v * sizeof(uint64_t);
    s.cand           = s.masks2 + v * sizeof(uint64_t);
    s.ids1           = s.cand + static_cast<size_t>(kMaxWideRows) * static_cast<size_t>(sm_count) * kMaxScanWarps * sizeof(uint64_t);
    s.ids2           = s.ids1 + v * sizeof(int32_t);
    s.survivor_bytes = s.ids2 + v * sizeof(int32_t);
    return s;
}
static_assert(sizeof(double) == 2 * sizeof(float)); // scores fits exactly on y1 and ub1

// Do both buffers hold every pass of up to max_rows rows?
constexpr bool buffers_fit(int vocab_rows, int sm_count, int max_rows, size_t scratch_bytes, size_t survivor_bytes) noexcept {
    if (scratch_layout(vocab_rows, sm_count).bytes > scratch_bytes || survivor_ints(vocab_rows) * sizeof(int32_t) > survivor_bytes) return false;
    const WideLayout w = wide_layout(vocab_rows, sm_count);
    return max_rows <= kMaxRows || (w.scratch_bytes <= scratch_bytes && w.survivor_bytes <= survivor_bytes);
}

} // namespace ds41::lmhead_g16
