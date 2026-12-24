#pragma once
// One offloading rank: cold prefill of several chunks with one pass over the encoder experts.
//
// Chunk after chunk, every chunk reads the cold experts of L0..L19 from the NVMe again. Here up to eight chunks of
// one prompt go through the encoder layer by layer, and their MoE shares one wave sweep
// (Ds41Tp4Runtime::run_tp2_prefill_wave_sweep). Each chunk keeps its rows, its kernels and its place in the order, so
// all bits are those of the run chunk by chunk. After L19 every chunk goes on through forward_tokens() alone.
//
// What a chunk must keep while the others run lies in a frame. The frames are borrowed from the resident expert slots
// of the last decoder layers, which no encoder layer reads. They go back before the first decoder layer computes.
//
// Plain C++17: the runtime and tests/test_tp1_layer_major_host.cpp run the same plan and the same order.

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::tp1_lm {

inline constexpr int kEncoderLayers     = 20;
inline constexpr int kMaxSubchunks      = 8;
inline constexpr int kDefaultSubchunks  = 4;
inline constexpr int kFirstLender       = 35; // L35..L39 lend, the last layer first
inline constexpr int kLowestLender      = 28; // down to L28 if they have too little room
// A chunk with this many rows or fewer at the end of the prompt leaves decoder rows to the chunk before it. Then that
// chunk has to be the last one of its group, because only the last one runs decoder layers.
inline constexpr int kDecoderTailRows   = prefix_resume::kCedExactTrapRows;

// ---------------------------------------------------------------------------------------------------------------------
// Switches

// DS41_TP1_LAYER_MAJOR (default 1) and DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS (2..8, default 4). 0 = off, which is the
// only answer for more than one rank.
inline int max_subchunks(int world_size, const char* enable, const char* max_subs) noexcept {
    if (world_size != 1) return 0;
    if (enable && enable[0] != '\0' && std::atoi(enable) == 0) return 0;
    if (!max_subs || max_subs[0] == '\0') return kDefaultSubchunks;
    char* end = nullptr;
    const long v = std::strtol(max_subs, &end, 10);
    if (end == max_subs || *end != '\0') return kDefaultSubchunks;
    return static_cast<int>(std::clamp<long>(v, 2, kMaxSubchunks));
}

inline int max_subchunks_from_env(int world_size) noexcept {
    return max_subchunks(world_size, std::getenv("DS41_TP1_LAYER_MAJOR"),
                         std::getenv("DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS"));
}

// DS41_TP1_ENGRAM_AHEAD (default 0), one rank: 1 = the GPU decodes the Engram rows of a prefill chunk, 2 = also reads
// them for all chunks of a group while the layers in front of them run.
inline int engram_ahead(const char* v) noexcept { return v ? std::clamp(std::atoi(v), 0, 2) : 0; }
inline int engram_ahead_from_env() noexcept { return engram_ahead(std::getenv("DS41_TP1_ENGRAM_AHEAD")); }

// ---------------------------------------------------------------------------------------------------------------------
// Which chunks go together

struct Group {
    int count      = 0; // 0: run the next chunk alone
    int chunk_rows = 0; // rows of every chunk but the last
    int last_rows  = 0;

    int rows() const noexcept { return count > 0 ? (count - 1) * chunk_rows + last_rows : 0; }
    int first(int s) const noexcept { return s * chunk_rows; }
    int size(int s) const noexcept { return s + 1 == count ? last_rows : chunk_rows; }
};

// The next chunks of a prompt with `remaining` rows left. They end where the run chunk by chunk ends them, because the
// kernels depend on the row count of a chunk. They may start at any position, also inside a page of compressed KV: the
// writer then encodes the index keys of the chunk before it again, but an encoder layer that reads those keys also
// writes them, so that chunk has read them already.
inline Group plan_group(int remaining, int chunk_rows, int max_subs) noexcept {
    if (max_subs < 2 || chunk_rows <= kDecoderTailRows || remaining <= chunk_rows) return {};
    const int full = std::min({remaining / chunk_rows, max_subs, kMaxSubchunks});
    const int rest = remaining - full * chunk_rows;
    Group g{full, chunk_rows, chunk_rows};
    if (full < std::min(max_subs, kMaxSubchunks) && rest > kDecoderTailRows) {
        g.count     = full + 1;
        g.last_rows = rest;
    }
    return g.count >= 2 ? g : Group{};
}

// ---------------------------------------------------------------------------------------------------------------------
// Frames

enum Buffer : int {
    kH4b,    // mHC streams after attention, BF16 [rows, 4, H]
    kMoeOut, // shared expert, then the sum of the routed ones, FP32 [rows, H]
    kActFp8, // input of the experts, MXFP8 [rows, H]
    kActScale,
    kTopk,   // blocks of the compressed KV that the last index layer picked, [rows, kIndexTopK]
    kTopkN,
    kRoutedEids,
    kRoutedWeights,
    kHcPost, // mHC coefficients
    kHcComb,
    kPreMix,
    kSlotIds,
    kPositions,
    kEngramRaw, // rows of an Engram layer as they lie on the drive, for the chunk before this frame's
    kNumBuffers,
};

inline constexpr size_t kBufferAlign = 4096u;

inline constexpr size_t kEngramRawTokenBytes = 24u * 264u; // 3 n-gram orders x 8 heads, 256 FP8 values and 8 scales each

constexpr size_t row_bytes(int buffer) noexcept {
    constexpr size_t h = kHiddenSize;
    switch (buffer) {
        case kH4b:           return h * kHcMult * 2u;
        case kMoeOut:        return h * sizeof(float);
        case kActFp8:        return h;
        case kActScale:      return h / 32u;
        case kTopk:          return kIndexTopK * sizeof(int32_t);
        case kRoutedEids:    return kTopK * sizeof(int32_t);
        case kRoutedWeights: return kTopK * sizeof(float);
        case kHcPost:        return kHcMult * sizeof(float);
        case kHcComb:        return 16u * sizeof(float);
        case kPreMix:        return kHcMult * sizeof(float);
        case kEngramRaw:     return kEngramRawTokenBytes;
        default:             return sizeof(int32_t);
    }
}

constexpr size_t buffer_bytes(int buffer, int rows) noexcept {
    const size_t padded = (static_cast<size_t>(rows) + 3u) / 4u * 4u;
    return (padded * row_bytes(buffer) + kBufferAlign - 1u) / kBufferAlign * kBufferAlign;
}

// The first frame uses the buffers of the runtime for the two that nothing else touches between its layers. `engram`:
// the Engram rows of all chunks are read ahead. Those of the last chunk stay in the buffer of the reader.
constexpr bool borrowed(int frame, int buffer, bool engram) noexcept {
    if (buffer == kEngramRaw) return engram && frame > 0;
    return frame > 0 || (buffer != kH4b && buffer != kTopk && buffer != kTopkN);
}

struct Place {
    int    layer  = -1; // -1: a buffer of the runtime
    size_t offset = 0;  // from the first slot that the layer lends
};

struct Loan {
    int                                                          frames = 0; // 0: no room
    int                                                          rows   = 0;
    std::array<uint32_t, kNumLayers>                             slots{};    // the last slots of each layer
    std::array<std::array<Place, kNumBuffers>, kMaxSubchunks>    at{};

    uint32_t total_slots() const noexcept {
        uint32_t n = 0u;
        for (const uint32_t s : slots) n += s;
        return n;
    }
};

// How many slots a layer may lend: never a pinned one, never more than half of the layer.
constexpr uint32_t lendable_slots(uint32_t cap, uint32_t pinned) noexcept {
    const uint32_t free = cap > pinned ? cap - pinned : 0u;
    return free < cap / 2u ? free : cap / 2u;
}

// Places `frames` frames of `rows` rows. `lendable[l]` is the limit of layer l, 0 if it cannot lend. The layers from
// kFirstLender on give about the same number of slots each: the last slots of a layer hold its coldest experts at boot,
// so a small loan from each layer costs less than a large one from few. An earlier layer joins only if they have too
// little room, because it computes more rows after the loan. No plan if the frames do not fit.
inline Loan plan_loan(int frames, int rows, uint64_t slot_bytes, const std::array<uint32_t, kNumLayers>& lendable,
                      bool engram = false) {
    if (frames < 1 || frames > kMaxSubchunks || rows <= 0 || slot_bytes == 0u) return {};
    struct Piece { int frame, buffer; size_t bytes; };
    std::vector<Piece> pieces;
    size_t total = 0u;
    for (int f = 0; f < frames; ++f) {
        for (int b = 0; b < kNumBuffers; ++b) {
            if (!borrowed(f, b, engram)) continue;
            pieces.push_back({f, b, buffer_bytes(b, rows)});
            total += pieces.back().bytes;
        }
    }
    std::stable_sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.bytes > b.bytes; });

    for (int lowest = kFirstLender; lowest >= kLowestLender; --lowest) {
        uint32_t most = 0u;
        for (int l = lowest; l < kNumLayers; ++l) most = std::max(most, lendable[static_cast<size_t>(l)]);
        const uint64_t lenders = static_cast<uint64_t>(kNumLayers - lowest);
        for (uint32_t quota = static_cast<uint32_t>(total / (slot_bytes * lenders)) + 1u; quota <= most; ++quota) {
            Loan loan{};
            loan.frames = frames;
            loan.rows   = rows;
            std::array<size_t, kNumLayers> used{};
            bool ok = true;
            for (const Piece& p : pieces) {
                int l = kNumLayers - 1;
                while (l >= lowest && used[static_cast<size_t>(l)] + p.bytes >
                                          std::min(quota, lendable[static_cast<size_t>(l)]) * slot_bytes) --l;
                if (l < lowest) {
                    ok = false;
                    break;
                }
                loan.at[static_cast<size_t>(p.frame)][static_cast<size_t>(p.buffer)] = {l, used[static_cast<size_t>(l)]};
                used[static_cast<size_t>(l)] += p.bytes;
            }
            if (!ok) continue;
            for (int l = lowest; l < kNumLayers; ++l) {
                loan.slots[static_cast<size_t>(l)] =
                    static_cast<uint32_t>((used[static_cast<size_t>(l)] + slot_bytes - 1u) / slot_bytes);
            }
            return loan;
        }
    }
    return {};
}

// The largest loan of at most `max_subs` frames, empty below two.
inline Loan plan_largest_loan(int max_subs, int rows, uint64_t slot_bytes,
                              const std::array<uint32_t, kNumLayers>& lendable, bool engram = false) {
    for (int n = std::min(max_subs, kMaxSubchunks); n >= 2; --n) {
        Loan loan = plan_loan(n, rows, slot_bytes, lendable, engram);
        if (loan.frames == n) return loan;
    }
    return {};
}

// ---------------------------------------------------------------------------------------------------------------------
// Order of the work

// `Ops` launches it: the runtime on the GPU, the host test on a small model.
//   embed(s)              rows of chunk s -> state at the start of L0
//   finish_ffn(s, layer)  frame s -> state behind `layer`, in the buffers that all chunks share
//   attention(s, layer)   shared state -> frame s: attention, router and shared expert
//   moe(layer)            routed experts of all frames, one sweep
//   release()             every frame is dead: give the slots back
//   decoder(s)            shared state behind L19 -> KV of L20, and the decoder rows of the last chunk
template <class Ops>
bool run_layer_major(Ops& ops, int chunks) {
    for (int layer = 0; layer < kEncoderLayers; ++layer) {
        for (int s = 0; s < chunks; ++s) {
            if (!(layer == 0 ? ops.embed(s) : ops.finish_ffn(s, layer - 1)) || !ops.attention(s, layer)) return false;
        }
        if (!ops.moe(layer)) return false;
    }
    for (int s = 0; s < chunks; ++s) {
        if (!ops.finish_ffn(s, kEncoderLayers - 1)) return false;
        if (s + 1 == chunks && !ops.release()) return false;
        if (!ops.decoder(s)) return false;
    }
    return true;
}

} // namespace ds41::tp1_lm
