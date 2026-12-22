#pragma once

// ============================================================================
// include/ds41_lmhead_g16_rt.hpp - how the runtime uses the two-plane g16 LM
// head of ds41_lmhead_g16.hpp (DS41_LMHEAD_G16, default 1): which head a pass takes, what
// the ranks exchange, where the intermediate results live. No CUDA types, so
// tests/test_lmhead_g16_host.cpp covers every decision made here.
//
// Threshold exchange. Every rank scores its 8 best stage-1 rows exactly and
// sends the best score of each row of X, rounded down to FP32 (M <= 16 floats).
// The maximum over the ranks is the score of a real vocabulary row, hence a
// lower bound of the winning score: a row whose upper bound is below it cannot
// win on any rank. Ties survive on every rank because the test is ">=".
// A rank may lose all its rows. It then reports kNoScore, which loses against
// the rank that owns the winner and is not a fault.
// ============================================================================

#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_lmhead_g16.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::lmhead_g16 {

inline constexpr int kRanks      = kWorldSize;
inline constexpr int kVocabLocal = kVocabSize / kWorldSize;
inline constexpr double kNoScore = -1e300; // start value of every score reduction of the LM head
static_assert(kHidden == kHiddenSize && kVocabLocal % kTileRows == 0);

// DS41_LMHEAD_G16: on by default since v0.13.0. Unset, empty or "1" is on, anything else is off. Same
// value on all ranks (startup agreement).
inline constexpr bool parse_enabled(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || conc_unify::parse_strict_opt_in(v);
}
inline bool env_enabled() noexcept { return parse_enabled(std::getenv("DS41_LMHEAD_G16")); }

// The planes exist only for the head shard of a 4-rank cluster. By default any other head (one or two
// ranks, small test packs) keeps the INT8 path. An explicit "1" is taken literally: startup then fails.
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

// certified (HeadCaps) decides whether a rank joins the threshold exchange, so it counts too. Without
// the exchange a rank may differ in it: both heads give the same bits.
inline constexpr uint64_t fold_startup_agreement(uint64_t digest, bool enabled, bool certified) noexcept {
    if (!enabled) return digest;
    const uint64_t tag = certified ? 0x4C4D484731363031ULL : 0x4C4D484731363030ULL; // "LMHG1601", "LMHG1600"
    return (digest ^ tag) * 1099511628211ULL;
}

// ------------------------------------------------------------------ head choice
enum class HeadPath : uint8_t { kDense, kInt8, kG16 };

struct HeadCaps {
    bool bf16_head     = false; // the certified heads need the BF16 matrix of this rank
    bool certified     = false; // allowed by the batch-invariance settings
    bool g16           = false; // both 4-bit planes are resident
    bool int8          = false; // the raw INT8 table is resident
    int  int8_max_m    = 0;
};

// needs_all_logits: logprobs, block verification or a grammar mask read logits of rows that a
// screen skips.
constexpr HeadPath select_head_path(int rows, bool needs_all_logits, const HeadCaps& c) noexcept {
    if (rows < 1 || needs_all_logits || !c.bf16_head || !c.certified) return HeadPath::kDense;
    if (c.g16 && rows <= kMaxRows) return HeadPath::kG16;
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

// gathered = [ranks, rows]. -inf (and NaN) of a rank without a finite seed never wins.
DS41_G16_HD double merge_threshold(double own, const float* gathered, int rows, int m) noexcept {
    for (int r = 0; r < kRanks; ++r) {
        const double t = static_cast<double>(gathered[r * rows + m]);
        if (t > own) own = t;
    }
    return own;
}

// ---------------------------------------------------------------------- memory
inline constexpr size_t kTableBytes     = static_cast<size_t>(kVocabLocal) * (2 * kRowBytes + 2 * sizeof(float));
inline constexpr size_t kInt8TableBytes = static_cast<size_t>(kVocabLocal) * (kHidden + 3 * sizeof(float));
// The drafter packs its own INT8 head, but it can no longer borrow the scales and bounds of the table.
inline constexpr size_t kDraftScaleBytes = static_cast<size_t>(kVocabLocal) * 3 * sizeof(float);

// Intermediate results share the scratch of the INT8 head: at most one head runs per pass.
struct ScratchLayout { // byte offsets
    size_t scores = 0; // double   [kVocabLocal][kMaxRows]
    size_t cand   = 0; // uint64_t [kMaxRows][scan warps]
    size_t y1     = 0; // float    [kMaxRows][kVocabLocal]
    size_t ub1    = 0; // float    [kMaxRows][kVocabLocal]
    size_t bytes  = 0;
};
constexpr ScratchLayout scratch_layout(int sm_count) noexcept {
    constexpr size_t cells = static_cast<size_t>(kMaxRows) * kVocabLocal;
    ScratchLayout s;
    s.cand  = s.scores + cells * sizeof(double);
    s.y1    = s.cand + static_cast<size_t>(kMaxRows) * static_cast<size_t>(sm_count) * kMaxScanWarps * sizeof(uint64_t);
    s.ub1   = s.y1 + cells * sizeof(float);
    s.bytes = s.ub1 + cells * sizeof(float);
    return s;
}
inline constexpr size_t kSurvivorInts = 4u * static_cast<size_t>(kVocabLocal); // ids and masks after both stages

} // namespace ds41::lmhead_g16
