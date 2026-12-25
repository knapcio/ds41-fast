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

#include "ds41_shared_prefill.hpp"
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
// What the replay of a shared beginning has to save, about one second: new conversations often arrive together, and only cold
// ones share a pass. The next turn of a conversation needs no margin: equal cost is enough, and fewer rows read fewer experts.
inline constexpr int64_t kMargin = 4096;

struct Passes {
    int  chunk = 0;      // rows of a full chunk
    int  own = 0;        // chunks of one prompt in one pass over the encoder, below 2: none
    bool own_tail = false; // a short last chunk goes along (tp1_lm::plan_group)
    int  prompts = 0;    // prompts in one pass, below 2: none
    int  short_rows = 0; // prompts up to this length have a queue of their own and share no pass
    int  waiting = 0;    // other prompts that wait for a pass that they can share
    bool blocked = false; // one waits that shares none. The scheduler stops looking for partners when it comes to it
    int  even_rows = 0;  // next_long_chunk()
    bool shared() const noexcept { return chunk > 0 && (own >= 2 || prompts >= 2); }
    // Another prompt in the queue, with `left` rows to compute.
    void note_waiting(int prompt, int left, bool can_share) noexcept {
        if (prompt <= short_rows || left < shared_prefill::kMinRows) return;
        if (can_share) ++waiting;
        else blocked = true;
    }
};

// The same for one request. With a grammar its chunks run one by one, so its cached prefix always pays. An internal request
// (DS41_PREFIX_SPLIT) shares no pass with other prompts.
inline Passes for_request(Passes p, bool grammar, bool internal) noexcept {
    if (grammar) return {};
    if (internal) p.prompts = 0;
    return p;
}

// Passes over the encoder experts for `rows` rows in the chunks of the scheduler. Only full ones go together.
inline int64_t encoder_passes(int64_t rows, const Passes& p) noexcept {
    int64_t n = 0;
    for (; rows > 0; ++n) {
        const int left = static_cast<int>(std::min<int64_t>(rows, INT32_MAX));
        const int next = next_long_chunk(left, p.chunk, p.even_rows);
        const int group = next == p.chunk ? tp1_lm::plan_group(left, p.chunk, p.own, p.own_tail).rows() : 0;
        rows -= group > 0 ? group : next;
    }
    return n;
}

// A prompt whose first chunk of `first` rows runs alone (0: no such chunk) and that computes `rows` rows in all.
inline int64_t cost(int64_t rows, int64_t first, const Passes& p) noexcept {
    first = std::min(first, rows);
    // The decoder layers see the last kDecoderTailRows rows, the last of these layers fewer. If some of them are in the
    // first chunk, both chunks read experts there.
    constexpr int64_t tail = tp1_lm::kDecoderTailRows;
    const int64_t rest = rows - first;
    const int64_t twice = first > 0 && rest > 0 && rest < tail ? kDecoderPass * (tail - rest) / tail : 0;
    return rows + kDecoderPass + twice + kEncoderPass * ((first > 0 ? 1 : 0) + encoder_passes(rest, p));
}

// The same prompt without its cached prefix.
inline int64_t cold_cost(int64_t rows, const Passes& p) noexcept {
    const int64_t chunks = (rows + p.chunk - 1) / p.chunk;
    // Its next chunk goes along with prompts that wait already if it is a full one or the last, if the pass has room, and if
    // more of them wait than it has chunks for one pass itself. With more prompts than room, or with one among them that
    // shares no pass, the order decides who goes together, and nobody knows it yet: then it counts alone.
    const bool full = rows <= p.chunk || next_long_chunk(static_cast<int>(rows), p.chunk, p.even_rows) == p.chunk;
    const bool joins = full && !p.blocked && rows > p.short_rows && p.waiting < p.prompts &&
                       1 + p.waiting > std::min<int64_t>(chunks, std::max(1, p.own));
    if (!joins) return cost(rows, 0, p);
    return chunks == 1 ? rows : p.chunk + cost(rows - p.chunk, 0, p);
}

// `prompt` tokens, the first `start` of them cached. `first`: rows of the next chunk if it has to end on a cold chunk
// boundary, else 0. `margin`: kMargin, or 0 behind a checkpoint.
inline bool pays(int32_t prompt, int32_t start, int32_t first, const Passes& p, int64_t margin = kMargin) noexcept {
    if (!p.shared() || start <= 0 || start >= prompt) return true;
    return cost(static_cast<int64_t>(prompt) - start, first, p) + margin <= cold_cost(prompt, p);
}

} // namespace ds41::reuse_cost
