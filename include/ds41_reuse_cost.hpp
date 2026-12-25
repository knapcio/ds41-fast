#pragma once
// ============================================================================
// include/ds41_reuse_cost.hpp: does a partly cached prompt come out ahead of a cold one? (DS41_PREFIX_PASS_COST,
// default 1, only where prefill chunks share a pass over the experts)
//
// With the experts on the SSD, a prefill chunk spends most of its time on reading them, whatever its row count. Cold
// chunks share these reads: those of one prompt (DS41_TP1_LAYER_MAJOR) and those of several prompts
// (DS41_PREFILL_SHARED). The first chunk behind a reused prefix shares them with nothing. So a prompt that reuses 13,824
// of 20,886 tokens needed two passes and 16.9 s where the cold one took 13.4 s, and four prompts of 6,000 tokens that
// each reused 896 took 46 s instead of 14.6 s.
//
// Costs are in rows: the time of a pass over the experts of the encoder or decoder layers, divided by the time that one
// more row takes. Without shared passes every reuse pays, as before.
//
// Pure C++17 (no CUDA). Rank 0 only. Both answers give the same bits, a wrong one only takes longer.
// ============================================================================

#include "ds41_tp1_layer_major.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ds41::reuse_cost {

inline bool enabled(const char* v) noexcept { return !v || v[0] == '\0' || std::atoi(v) != 0; }
inline bool enabled_from_env() noexcept { return enabled(std::getenv("DS41_PREFIX_PASS_COST")); }

// One rank: about 0.25 ms per row, 5 s for the experts of L0..L19 and 4 s for those of L20..L39.
inline constexpr int64_t kEncoderPass = 20000;
inline constexpr int64_t kDecoderPass = 16000;
// What a reuse has to save, about one second. Prompts often arrive together, and only cold ones share a pass.
inline constexpr int64_t kMargin = 4096;

struct Passes {
    int  chunk = 0;      // rows of a full chunk
    int  own = 0;        // chunks of one prompt in one pass over the encoder, below 2: none
    bool own_tail = false; // a short last chunk goes along (tp1_lm::plan_group)
    int  prompts = 0;    // prompts in one pass, below 2: none
    int  waiting = 0;    // other prompts that wait and can share a pass
    bool shared() const noexcept { return chunk > 0 && (own >= 2 || prompts >= 2); }
};

// Passes over the encoder experts for `rows` rows in full chunks.
inline int64_t encoder_passes(int64_t rows, const Passes& p) noexcept {
    int64_t n = 0;
    for (; rows > 0; ++n) {
        const int64_t group = tp1_lm::plan_group(static_cast<int>(std::min<int64_t>(rows, INT32_MAX)), p.chunk, p.own, p.own_tail).rows();
        rows -= group > 0 ? group : p.chunk;
    }
    return n;
}

// A prompt whose first chunk of `first` rows runs alone (0: no such chunk) and that computes `rows` rows in all.
inline int64_t cost(int64_t rows, int64_t first, const Passes& p) noexcept {
    first = std::min(first, rows);
    return rows + kDecoderPass + kEncoderPass * ((first > 0 ? 1 : 0) + encoder_passes(rows - first, p));
}

// The same prompt without its cached prefix.
inline int64_t cold_cost(int64_t rows, const Passes& p) noexcept {
    const int64_t chunks = (rows + p.chunk - 1) / p.chunk;
    int64_t c = cost(rows, 0, p);
    // The scheduler lets it share with other prompts if more of them wait than it has chunks for one pass itself.
    if (p.prompts >= 2 && std::min(p.prompts, 1 + p.waiting) > std::min<int64_t>(chunks, std::max(1, p.own))) {
        c -= kEncoderPass + (chunks == 1 ? kDecoderPass : 0);
    }
    return c;
}

// `prompt` tokens, the first `start` of them cached. `first`: rows of the next chunk if it has to end on a cold chunk
// boundary, else 0.
inline bool pays(int32_t prompt, int32_t start, int32_t first, const Passes& p) noexcept {
    if (!p.shared() || start <= 0 || start >= prompt) return true;
    return cost(static_cast<int64_t>(prompt) - start, first, p) + kMargin <= cold_cost(prompt, p);
}

} // namespace ds41::reuse_cost
