#pragma once
// ============================================================================
// include/ds41_l20_ckpt.hpp: dense Layer-20 checkpoints (DS41_L20_CKPT, default 0).
//
// DS41_PREFIX_MICRO_CONT continues a cached prompt from its prompt-end checkpoint. A prompt that
// diverges before that end has no usable checkpoint and replays at least 5.1K rows: a thinking chat
// without tools (the final <think> of the old prompt becomes </think>), an edited last message, a side
// request. These checkpoints cover that case. A boundary c is a position inside the last prefill chunk:
//
//   window(c):  sliding-window KV of layers 0..19 for the rows [c - 128, c);
//   frontier:   the residual streams on entry to layer 20 (after the GLP fold of direction 19) for the
//               last rows of the prompt, stored once per slot and shared by all its boundaries.
//
// A new prompt of P tokens that agrees with the donor on [0, c) then
//   1. shares the compressed KV and index pages of [0, c) (c is a multiple of 128: whole pages),
//   2. restores window(c), with empty 2:1 carries (c is even),
//   3. runs layers 20..39 on the frontier rows [P - 2541, c), if there are any,
//   4. prefills [c, P) as an ordinary checkpoint continuation.
// Step 3 is the part of the CED trapezoid that a cold prefill of P computes below c. Its rows run in the
// prefill kernel class, like the cold ones; step 4 is admitted by checkpoint_gate(), so this file adds no
// exactness rule of its own.
//
// Pure C++17 (no CUDA). Rank 0 plans, every rank executes the same plan.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::l20_ckpt {

inline constexpr int32_t kEncLayers = ds41::kNumEncoderLayers;
inline constexpr int32_t kGranule = ds41::prefix_resume::kGranule;            // whole pages, even
inline constexpr int32_t kTrapRows = ds41::prefix_resume::kCedExactTrapRows;  // 2541
inline constexpr int32_t kDefaultStep = 2048;
inline constexpr int32_t kMaxBoundaries = 8;
// Boundaries reach at most this far below the prompt end. Memory is mostly frontier rows (40 KB each, a
// quarter per rank), and a divergence further back replays little more with DS41_PREFIX_RESUME.
inline constexpr int32_t kMaxReach = 4096;

inline constexpr size_t kH4RowBytes = static_cast<size_t>(ds41::kHcMult) * ds41::kHiddenSize * sizeof(uint16_t);
inline constexpr size_t kPreMixRowBytes = static_cast<size_t>(ds41::kHcMult) * sizeof(float);
inline constexpr size_t kFrontierRowBytes = kH4RowBytes + kPreMixRowBytes;
inline constexpr size_t kWindowBytes =
    static_cast<size_t>(kEncLayers) * ds41::kSwaWindow * ds41::kHeadDim * sizeof(uint16_t);

static_assert(kEncLayers == 20, "the frontier is the entry of layer 20");
static_assert(kGranule == ds41::kSwaWindow, "a boundary window is one granule");
static_assert(kGranule % 2 == 0, "2:1 pairs stay whole, so the carries of a boundary are empty");

// DS41_L20_CKPT: only "1" turns it on.
inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT");
    return e && std::strcmp(e, "1") == 0;
}
// DS41_L20_CKPT_STEP: distance of the boundaries, 128..8192, rounded down to a multiple of 128.
inline int32_t step_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT_STEP");
    if (!e || !*e) return kDefaultStep;
    const long v = std::strtol(e, nullptr, 10);
    if (v <= 0) return kDefaultStep;
    return static_cast<int32_t>(std::min<long>(8192, std::max<long>(kGranule, v))) / kGranule * kGranule;
}
// DS41_L20_CKPT_MIB: host memory per rank for all of them, 64..8192 MiB.
inline uint64_t budget_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT_MIB");
    long v = 512;
    if (e && *e) v = std::strtol(e, nullptr, 10);
    return static_cast<uint64_t>(std::min<long>(8192, std::max<long>(64, v))) << 20;
}

// Startup agreement: ranks with another setting or format refuse to start. 0 when off.
inline constexpr uint64_t kFormatVersion = 1;
inline constexpr uint64_t startup_tag(bool enabled, int32_t step, uint64_t budget) noexcept {
    return !enabled ? 0ULL
                    : (0x4C3230ULL << 40) | (kFormatVersion << 32) |
                          (static_cast<uint64_t>(step / kGranule) << 16) | ((budget >> 20) & 0xFFFFULL);
}

// Boundaries to capture in the chunk [start, start + rows) that ends a prompt of `prompt_len` tokens,
// newest first. The first is the last page boundary below the prompt end (a divergence in the final
// tokens costs at most 128 rows more); the others are the multiples of `step` below it. The window
// [c - 128, c) must lie inside the chunk. Other chunks get none: a later prompt end supersedes them.
inline std::vector<int32_t> capture_boundaries(int32_t start, int32_t rows, int32_t prompt_len, int32_t step,
                                               int32_t max_count = kMaxBoundaries) {
    std::vector<int32_t> out;
    if (start < 0 || rows <= 0 || step < kGranule || step % kGranule != 0 || start + rows != prompt_len) return out;
    const int32_t lowest = std::max(start + kGranule, prompt_len - kMaxReach);
    const int32_t newest = (prompt_len - 1) / kGranule * kGranule;
    if (newest < lowest) return out;
    out.push_back(newest);
    for (int32_t c = (newest - 1) / step * step; c >= lowest && static_cast<int32_t>(out.size()) < max_count; c -= step) {
        out.push_back(c);
    }
    return out;
}

// First frontier row to keep, so that every boundary >= `oldest` serves any longer prompt: a prompt of
// c + 1 tokens needs the rows from c + 1 - 2541 on.
inline constexpr int32_t frontier_start(int32_t oldest, int32_t available_from) noexcept {
    return std::max({0, available_from, oldest + 1 - kTrapRows});
}

// Rows of [lo, hi) that `rank` stores: contiguous quarters, the last ones may be shorter.
struct RowRange {
    int32_t lo = 0;
    int32_t hi = 0;
    int32_t rows() const noexcept { return hi > lo ? hi - lo : 0; }
};
inline constexpr RowRange rank_rows(int32_t lo, int32_t hi, int32_t rank, int32_t world) noexcept {
    if (hi <= lo || world <= 0 || rank < 0 || rank >= world) return {};
    const int32_t stride = (hi - lo + world - 1) / world;
    const int32_t a = std::min(hi, lo + rank * stride);
    return {a, std::min(hi, a + stride)};
}

// What a slot offers. Rank 0 keeps one per slot next to the data.
struct Meta {
    int32_t prompt_len = 0;
    int32_t frontier_lo = 0;  // frontier rows [frontier_lo, prompt_len)
    std::vector<int32_t> boundaries;

    bool valid() const noexcept { return prompt_len > 0 && !boundaries.empty(); }
    void clear() noexcept { prompt_len = 0; frontier_lo = 0; boundaries.clear(); }
};

struct Plan {
    bool found = false;
    int32_t boundary = 0;       // c
    int32_t frontier_from = 0;  // step 3 runs rows [frontier_from, c); equal to c: no such rows
    int32_t prompt_len = 0;
    ds41::prefix_resume::CkptGateResult gate{};  // first chunk of step 4 and its kernel class

    int32_t frontier_rows() const noexcept { return found ? boundary - frontier_from : 0; }
    int32_t new_rows() const noexcept { return found ? prompt_len - boundary : 0; }
};

// Latest boundary of `m` that a prompt sharing `lcp` tokens can start from.
inline Plan plan(const Meta& m, int32_t lcp, int32_t prompt_len, int32_t chunk,
                 const ds41::prefix_resume::Provenance& prov,
                 const ds41::prefix_resume::DispatchThresholds& th) noexcept {
    Plan best;
    if (!m.valid() || prompt_len <= 0 || lcp <= 0 || lcp > prompt_len) return best;
    for (const int32_t c : m.boundaries) {
        if (c <= best.boundary || c < kGranule || c % kGranule != 0 || c > lcp || c > m.prompt_len || c >= prompt_len) continue;
        const int32_t from = std::min(c, std::max(0, prompt_len - kTrapRows));
        if (from < c && from < m.frontier_lo) continue;
        const auto g = ds41::prefix_resume::checkpoint_gate(0, c, prompt_len, chunk, prov, th, /*micro_cont_enabled=*/true);
        if (!g.allowed()) continue;
        best.found = true;
        best.boundary = c;
        best.frontier_from = from;
        best.prompt_len = prompt_len;
        best.gate = g;
    }
    return best;
}

// Layer-rows of a plan, comparable with prefix_resume::prefill_cost_rows(): encoder layers on the new
// rows, the whole trapezoid in the decoder layers.
inline constexpr int64_t cost_rows(int32_t boundary, int32_t prompt_len) noexcept {
    const int64_t n = prompt_len - boundary;
    if (n <= 0) return 0;
    const int64_t reach = std::max<int64_t>(n, std::min<int64_t>(prompt_len, kTrapRows));
    return ds41::prefix_resume::prefill_cost_rows(reach) - static_cast<int64_t>(kEncLayers) * (reach - n);
}

// Use the plan instead of what the parked slots offer otherwise? `other_rows`: rows that path prefills
// (prompt_len for a cold prefill). An exact hit or a longer checkpoint always costs less.
inline bool beats(const Plan& p, int32_t other_rows) noexcept {
    return p.found && cost_rows(p.boundary, p.prompt_len) < ds41::prefix_resume::prefill_cost_rows(other_rows);
}

// Host bytes of one rank.
inline constexpr uint64_t host_bytes(int32_t frontier_rows_on_rank, int32_t boundaries) noexcept {
    return static_cast<uint64_t>(std::max(0, frontier_rows_on_rank)) * kFrontierRowBytes +
           static_cast<uint64_t>(std::max(0, boundaries)) * kWindowBytes;
}

} // namespace ds41::l20_ckpt
