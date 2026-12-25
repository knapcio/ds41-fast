#pragma once
// One or two offloading ranks: the share of the time that running answers get while prompts wait (DS41_DECODE_SHARE).
//
// A step of the engine runs one unit of prefill (a chunk, chunks that go together, a batch of short prompts, a slice of an
// image) and then one decode step. On one rank such a unit takes 5 to 30 s and a decode step 0.13 s, so an answer stands
// still for as long as prompts keep coming. Two rules change that:
//
//   * Meter: a unit that ran for P ms while an answer waited is followed by P * share / (1 - share) ms of decode steps.
//     Answers get `share` of the time, prompts keep the rest, so neither starves. Without an answer nothing is owed.
//   * next_cut(): chunks that can stop between layers do so after about kPauseMs. One rank only: it runs them through
//     Ds41Tp4Runtime::forward_tokens_shared(), which stops in front of any layer. Two ranks already stop after every
//     second or third layer (ds41_prefill_slice.hpp).
//
// Neither rule changes the rows of a chunk, so output bits and prefix reuse stay the same. Rank 0 alone decides. The other
// rank gets commands and never reads a clock.
//
// Plain C++17: the engine and tests/test_decode_share_host.cpp use the same code.

#include "ds41_shared_prefill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace ds41::decode_share {

inline constexpr int kDefaultPercent = 33; // one rank
inline constexpr int kMaxPercent     = 90; // prompts always go on

// An answer should not stop for longer at a time.
inline constexpr double kPauseMs = 5000.0;
// Up to this many rows a chunk runs whole. It takes about as long: 4.7 s for 60 rows.
inline constexpr int kWholeRows = 512;
// Most rows for a batch of short prompts. A batch cannot stop between two layers, so next to an answer it has no more rows
// than a chunk that runs whole. Larger prompts then go through passes, which can stop.
inline constexpr int batch_rows(int cap, bool beside_answer) noexcept {
    return beside_answer && cap > kWholeRows ? kWholeRows : cap;
}

// DS41_DECODE_SHARE: percent of the time, 0 = off, which is one decode step per unit of prefill. Unset: 33 on one rank. On
// two ranks 0, because they stop often enough to give answers about a quarter of the time without it. Three and four ranks
// hold all experts in memory, cut chunks by the clients' reserve of tokens (DS41_PREFILL_SLICE) and ignore it.
inline int percent(int world_size, const char* v) noexcept {
    if (world_size < 1 || world_size > 2) return 0;
    if (!v || v[0] == '\0') return world_size == 1 ? kDefaultPercent : 0;
    return std::clamp(std::atoi(v), 0, kMaxPercent);
}
inline int percent_from_env(int world_size) noexcept { return percent(world_size, std::getenv("DS41_DECODE_SHARE")); }

// What prefill owes the running answers.
class Meter {
public:
    Meter() = default;
    explicit Meter(int percent) noexcept : factor_(percent > 0 ? percent / (100.0 - percent) : 0.0) {}

    bool on() const noexcept { return factor_ > 0.0; }
    // `ms` of prefill or image work while an answer could have gone on.
    void note_prefill(double ms) noexcept { owed_ms_ += std::max(0.0, ms) * factor_; }
    // At least 1 ms, so that a debt always ends.
    void note_decode(double ms) noexcept { owed_ms_ = std::max(0.0, owed_ms_ - std::max(1.0, ms)); }
    // Does this step only decode? `answers`: how many can take a decode step now. The debt ends with the last of them.
    bool hold(int answers) noexcept {
        if (answers <= 0) owed_ms_ = 0.0;
        return owed_ms_ > 0.0;
    }
    double owed_ms() const noexcept { return owed_ms_; }

private:
    double factor_  = 0.0;
    double owed_ms_ = 0.0;
};

// What a layer of a pass on one rank costs: a part for the experts from the drive, which from about 1,000 rows on hardly
// depends on the rows, and a part for the GPU. Fitted to natural text (60 tokens alone take 4.7 s, 1,200 take 9.4 s and
// 16,384 take 15.2 s). The ratio to that is measured at every stop, for a slower drive or GPU. It never goes below 1: text
// whose experts are in memory takes a fifth, but the next prompt may be natural text again, and a chunk that is expected to
// end in time runs whole and measures nothing.
class LayerClock {
public:
    static double expected_ms(int rows) noexcept {
        return 240.0 * std::min(1.0, 0.45 + 0.55 * rows / 1024.0) + 265.0 * rows / 16384.0;
    }

    double layer_ms(int rows, bool tail) const noexcept { return ratio_[tail ? 1 : 0] * expected_ms(rows); }
    void   note(int rows, bool tail, int layers, double ms) noexcept {
        if (rows <= 0 || layers <= 0 || !(ms > 0.0)) return;
        double& r = ratio_[tail ? 1 : 0];
        r = 0.5 * (r + std::clamp(ms / (layers * expected_ms(rows)), 1.0, 10.0));
    }

private:
    double ratio_[2] = {1.0, 1.0};
};

// Rows of a pass. The decoder layers only see the last `window` rows of a prompt. They can begin in the chunk before the last.
struct PassRows {
    int all   = 0;
    int tail  = 0;
    int tails = 0; // chunks with rows for the decoder layers

    // `left`: rows of the prompt behind this chunk.
    void add(int rows, int left, int window = tp1_lm::kDecoderTailRows) noexcept {
        all += rows;
        const int seen = std::min(rows, window - left);
        if (seen <= 0) return;
        tail += seen;
        ++tails;
    }
};

// Layers of the next piece when `left` layers of `layer_ms` each are left: at most kPauseMs, in pieces of about equal
// length. A single layer cannot be divided.
inline int piece_layers(int left, double layer_ms) noexcept {
    const int most   = std::max(1, static_cast<int>(kPauseMs / std::max(1.0, layer_ms)));
    const int pieces = (left + most - 1) / most;
    return pieces <= 1 ? left : (left + pieces - 1) / pieces;
}

// The next stop of a pass that stands in front of `layer`, in the bits of shared_prefill::cut_at(), 0 = run to the end.
inline uint32_t next_cut(int layer, const PassRows& rows, const LayerClock& clock) noexcept {
    const bool   in_tail = layer >= kNumEncoderLayers;
    const double tail_ms = rows.tails > 0 ? clock.layer_ms(rows.tail, true) : 0.0;
    const int    left    = (in_tail ? kNumLayers : kNumEncoderLayers) - layer;
    const double ms      = in_tail ? tail_ms : clock.layer_ms(rows.all, false);
    if (left * ms + (in_tail ? 0 : kNumLayers - kNumEncoderLayers) * tail_ms <= kPauseMs) return 0u;
    return shared_prefill::cut_at(layer, piece_layers(left, ms), rows.tails);
}

} // namespace ds41::decode_share
