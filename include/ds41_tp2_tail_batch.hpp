#pragma once
// Two offloading ranks: which waiting prompts may run their CED tail (L20..L39) behind one pass over the experts.
//
// Every tail of a cold prompt reads the same cold experts of L20..L36 from the NVMe. Prompts whose encoders have
// finished can therefore share the reads. Each prompt keeps its own kernels, its own row lists and its own output
// (Ds41Tp4Runtime::Tp2PrefillChunk), so its bits are those of a run on its own. The rows are never packed into one
// forward: that is exact only up to kPrefillBatchMaxRows rows, and one full tail is longer.

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"

#include <cstdint>
#include <vector>

namespace ds41::tp2_tail {

inline constexpr int     kMaxPrompts = 4;
inline constexpr int32_t kMaxRows    = 16384;
inline constexpr int     kFirstLayer = 20;

// Rows that the tail of a prompt computes in `layer`, for a final chunk of `chunk_rows` rows.
constexpr int32_t rows_at(int layer, int32_t chunk_rows) noexcept {
    const int32_t keep = kSwaWindow + (kSwaWindow - 1) * (kNumLayers - 1 - layer);
    return chunk_rows < keep ? chunk_rows : keep;
}
static_assert(rows_at(kFirstLayer, kMaxRows) == prefix_resume::kCedExactTrapRows);
static_assert(kMaxPrompts * prefix_resume::kCedExactTrapRows <= kMaxRows);
static_assert(prefix_resume::kCedExactTrapRows > kPrefillBatchMaxRows);

struct Prompt {
    int32_t rows  = 0;     // at L20
    bool    alone = false; // images, steering or diagnostics: its forward does not match the others
};

struct Batch {
    int     first = 0; // index of the first prompt; the batch is a run of the queue, nobody overtakes
    int     count = 0;
    int32_t rows  = 0;
};

// Splits the queue in arrival order. All inputs are the same on both ranks, so the batches are too. Empty if a
// prompt has no rows or more than fit.
inline std::vector<Batch> plan(const std::vector<Prompt>& queue) {
    std::vector<Batch> out;
    bool open = false;
    for (int i = 0; i < static_cast<int>(queue.size()); ++i) {
        const Prompt& p = queue[static_cast<size_t>(i)];
        if (p.rows <= 0 || p.rows > kMaxRows) return {};
        if (!open || p.alone || out.back().count == kMaxPrompts || out.back().rows + p.rows > kMaxRows) {
            out.push_back({i, 0, 0});
        }
        ++out.back().count;
        out.back().rows += p.rows;
        open = !p.alone;
    }
    return out;
}

// Costs in milliseconds. The GPU runs one prompt at a time, so a tail that waits for company waits for the whole
// encoder of the next prompt.
struct HoldCosts {
    double encoder = 0.0; // L0..L19 of the next prompt, its reads included
    double compute = 0.0; // tail of one prompt without reads
    double reads   = 0.0; // one pass over the cold experts of the tail
};

// Does holding `ready` finished encoders for the next prompt lower the mean time to first token? Running them now
// ends at reads + ready * compute, and the next prompt pays a second pass. Holding ends all of them together at
// encoder + reads + (ready + 1) * compute. The difference of the sums is this inequality.
constexpr bool hold_lowers_mean_ttft(int ready, const HoldCosts& c) noexcept {
    return ready > 0 && ready < kMaxPrompts && ready * (c.encoder + c.compute) < c.reads;
}

} // namespace ds41::tp2_tail
