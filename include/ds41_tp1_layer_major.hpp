#pragma once
// One or two offloading ranks: cold prefill of several chunks with one pass over the encoder experts.
//
// Chunk after chunk, every chunk reads the cold experts of L0..L19 from the NVMe again. Here up to eight chunks of
// one prompt go through the encoder layer by layer, and their MoE shares one wave sweep
// (Ds41Tp4Runtime::run_tp2_prefill_wave_sweep). Each chunk keeps its rows, its kernels and its place in the order, so
// all bits are those of the run chunk by chunk. After L19 every chunk goes on through forward_tokens() alone.
//
// What a chunk must keep while the others run lies in a frame. The frames are borrowed from the resident expert slots
// of the last decoder layers, which no encoder layer reads. They go back before the first decoder layer computes.
//
// Two ranks split the rows of a chunk as forward_tokens() does (block sequence-parallel). A frame then holds the mHC
// streams of the rows of its rank alone, and the experts of a chunk end in the same reduce-scatter as before, one
// chunk after the other. Both ranks lend the same slots, because their caches hold the same experts.
//
// Plain C++17: the runtime and tests/test_tp1_layer_major_host.cpp run the same plan and the same order.

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <climits>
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

inline constexpr int kMaxRanks = 2;

// DS41_TP1_LAYER_MAJOR (one rank, default 1) or DS41_TP2_LAYER_MAJOR (two ranks, default 0), and for both
// DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS (2..8, default 4). 0 = off, which is the only answer for more ranks.
inline int max_subchunks(int world_size, const char* enable, const char* max_subs) noexcept {
    if (world_size < 1 || world_size > kMaxRanks) return 0;
    if (enable && enable[0] != '\0' ? std::atoi(enable) == 0 : world_size != 1) return 0;
    if (!max_subs || max_subs[0] == '\0') return kDefaultSubchunks;
    char* end = nullptr;
    const long v = std::strtol(max_subs, &end, 10);
    if (end == max_subs || *end != '\0') return kDefaultSubchunks;
    return static_cast<int>(std::clamp<long>(v, 2, kMaxSubchunks));
}

inline int max_subchunks_from_env(int world_size) noexcept {
    return max_subchunks(world_size, std::getenv(world_size == 1 ? "DS41_TP1_LAYER_MAJOR" : "DS41_TP2_LAYER_MAJOR"),
                         std::getenv("DS41_TP1_LAYER_MAJOR_MAX_SUBCHUNKS"));
}

// DS41_TP1_ENGRAM_AHEAD (default 0), one rank: 1 = the GPU decodes the Engram rows of a prefill chunk, 2 = also reads
// them for all chunks of a group while the layers in front of them run.
inline int engram_ahead(const char* v) noexcept { return v ? std::clamp(std::atoi(v), 0, 2) : 0; }
inline int engram_ahead_from_env() noexcept { return engram_ahead(std::getenv("DS41_TP1_ENGRAM_AHEAD")); }

// Chunks of M rows then leave the Engram rows as they are on disk. `direct`: the drive reads straight into pinned memory.
inline constexpr bool engram_own_rows(int ahead, bool one_rank, bool gpu_dequant, bool direct, int M, int min_rows) noexcept {
    return ahead != 0 && one_rank && gpu_dequant && direct && M >= min_rows;
}

// DS41_TP1_LAYER_MAJOR_TAIL (default 1), one rank: a last chunk of 2 to kDecoderTailRows rows goes along too.
inline bool short_tail(int world_size, const char* v) noexcept {
    return world_size == 1 && (!v || v[0] == '\0' || std::atoi(v) != 0);
}
inline bool short_tail_from_env(int world_size) noexcept {
    return short_tail(world_size, std::getenv("DS41_TP1_LAYER_MAJOR_TAIL"));
}

// DS41_PREFILL_COPY_COLD (one rank, default 1): so many cold experts of a wave go to device memory before the matrix
// kernels of a joined launch (DS41_PREFILL_JOIN_CHUNKS) read them. The bank is pinned host memory, which the GPU never
// keeps in its L2 cache, so every tile reads the weights from DRAM again. `1` = kCopySlots: of the up to 18 cold experts
// of a wave, 16 at most had enough rows (tma::kCopyMinRows) in captured routings of 64K rows.
inline constexpr int kCopySlots    = 16;
inline constexpr int kMaxCopySlots = 24;
inline int copy_slots(int world_size, const char* v) noexcept {
    const long n = world_size != 1 ? 0 : v && v[0] != '\0' ? std::strtol(v, nullptr, 10) : 1; // too large: LONG_MAX
    return n == 1 ? kCopySlots : static_cast<int>(std::clamp<long>(n, 0, kMaxCopySlots));
}
inline int copy_slots_from_env(int world_size) noexcept { return copy_slots(world_size, std::getenv("DS41_PREFILL_COPY_COLD")); }

// ---------------------------------------------------------------------------------------------------------------------
// Which chunks go together

struct Group {
    int count      = 0; // 0: run the next chunk alone
    int chunk_rows = 0; // rows of every chunk but the last
    int last_rows  = 0;

    int rows() const noexcept { return count > 0 ? (count - 1) * chunk_rows + last_rows : 0; }
    int first(int s) const noexcept { return s * chunk_rows; }
    int size(int s) const noexcept { return s + 1 == count ? last_rows : chunk_rows; }
    // The last two chunks both compute decoder rows, so the chunks share the sweeps of all 40 layers
    // (ds41_shared_prefill.hpp) instead of those of the encoder.
    bool two_tails() const noexcept { return count > 0 && last_rows <= kDecoderTailRows; }
};

// The next chunks of a prompt with `remaining` rows left. They end where the run chunk by chunk ends them, because the
// kernels depend on the row count of a chunk. They may start at any position, also inside a page of compressed KV: the
// writer then encodes the index keys of the chunk before it again, but an encoder layer that reads those keys also
// writes them, so that chunk has read them already.
//
// No group depends on the number of ranks: kDecoderTailRows also keeps every chunk above the 1,024 rows per rank from
// which on the sequence-parallel layers of two ranks use one set of mHC kernels.
//
// `tail`: a short rest goes along with up to `max_subs` full chunks (Group::two_tails). A single row does not, because
// forward_tokens() treats it like a decode step.
inline Group plan_group(int remaining, int chunk_rows, int max_subs, bool tail = false) noexcept {
    static_assert(kDecoderTailRows >= 1024 * kMaxRanks);
    if (max_subs < 2 || chunk_rows <= kDecoderTailRows || remaining <= chunk_rows) return {};
    const int full = std::min({remaining / chunk_rows, max_subs, kMaxSubchunks});
    const int rest = remaining - full * chunk_rows;
    Group g{full, chunk_rows, chunk_rows};
    if (full < std::min(max_subs, kMaxSubchunks) && rest > kDecoderTailRows) {
        g.count     = full + 1;
        g.last_rows = rest;
    } else if (tail && full < kMaxSubchunks && rest >= 2 && rest <= kDecoderTailRows) {
        g.count     = full + 1;
        g.last_rows = rest;
    }
    return g.count >= 2 ? g : Group{};
}

// Only the last `fit` chunks of a Group::two_tails() have room together: the full chunks before them go first, as one
// group or alone. With fit < 2 the short rest runs alone as well.
inline Group leave_last(const Group& g, int fit) noexcept {
    if (fit >= g.count) return g;
    const int first = g.count - std::max(fit, 1);
    return first >= 2 ? Group{first, g.chunk_rows, g.chunk_rows} : Group{};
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

// Rows of a chunk that a buffer holds on each of `ranks` ranks.
constexpr int buffer_rows(int buffer, int rows, int ranks) noexcept {
    return buffer == kH4b ? static_cast<int>(tp::sp_stride(rows, ranks)) : rows;
}

constexpr size_t buffer_bytes(int buffer, int rows, int ranks = 1) noexcept {
    const size_t padded = (static_cast<size_t>(buffer_rows(buffer, rows, ranks)) + 3u) / 4u * 4u;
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
    std::array<uint32_t, kNumLayers>                             whole{};    // the last ones of them hold no buffer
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

// Places byte ranges into the slots that the lenders give. `lendable[l]` is the limit of layer l, 0 if it cannot lend.
// Every lender gives about the same number of slots: the last slots of a layer hold its coldest experts at boot, so a
// small loan from each layer costs less than a large one from few. Layers before `first_lender` do not lend. False if the
// ranges do not fit.
inline bool place_ranges(const std::vector<size_t>& bytes, uint64_t slot_bytes,
                         const std::array<uint32_t, kNumLayers>& lendable, int first_lender,
                         std::array<uint32_t, kNumLayers>& slots, std::vector<Place>& at) {
    slots.fill(0u);
    at.assign(bytes.size(), Place{});
    if (bytes.empty() || slot_bytes == 0u) return false;
    std::vector<size_t> order(bytes.size());
    size_t total = 0u;
    for (size_t i = 0u; i < bytes.size(); ++i) {
        order[i] = i;
        total += bytes[i];
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return bytes[a] > bytes[b]; });

    uint32_t most = 0u;
    for (int l = first_lender; l < kNumLayers; ++l) most = std::max(most, lendable[static_cast<size_t>(l)]);
    const uint64_t lenders = static_cast<uint64_t>(kNumLayers - first_lender);
    for (uint32_t quota = static_cast<uint32_t>(total / (slot_bytes * lenders)) + 1u; quota <= most; ++quota) {
        std::array<size_t, kNumLayers> used{};
        bool ok = true;
        for (const size_t i : order) {
            int l = kNumLayers - 1;
            while (l >= first_lender && used[static_cast<size_t>(l)] + bytes[i] >
                                            std::min(quota, lendable[static_cast<size_t>(l)]) * slot_bytes) --l;
            if (l < first_lender) {
                ok = false;
                break;
            }
            at[i] = {l, used[static_cast<size_t>(l)]};
            used[static_cast<size_t>(l)] += bytes[i];
        }
        if (!ok) continue;
        for (int l = first_lender; l < kNumLayers; ++l) {
            slots[static_cast<size_t>(l)] =
                static_cast<uint32_t>((used[static_cast<size_t>(l)] + slot_bytes - 1u) / slot_bytes);
        }
        return true;
    }
    return false;
}

// Places `frames` frames of `rows` rows. A layer before kFirstLender joins only if those behind it have too little room,
// because it computes more rows after the loan. No plan if the frames do not fit.
inline Loan plan_loan(int frames, int rows, uint64_t slot_bytes, const std::array<uint32_t, kNumLayers>& lendable,
                      int ranks = 1, bool engram = false) {
    if (frames < 1 || frames > kMaxSubchunks || rows <= 0 || ranks < 1) return {};
    std::vector<size_t> bytes;
    std::vector<std::array<int, 2>> piece; // frame, buffer
    for (int f = 0; f < frames; ++f) {
        for (int b = 0; b < kNumBuffers; ++b) {
            if (!borrowed(f, b, engram)) continue;
            bytes.push_back(buffer_bytes(b, rows, ranks));
            piece.push_back({f, b});
        }
    }
    Loan loan{};
    std::vector<Place> at;
    int lowest = kFirstLender;
    while (!place_ranges(bytes, slot_bytes, lendable, lowest, loan.slots, at)) {
        if (--lowest < kLowestLender) return {};
    }
    loan.frames = frames;
    loan.rows   = rows;
    for (size_t i = 0u; i < piece.size(); ++i) {
        loan.at[static_cast<size_t>(piece[i][0])][static_cast<size_t>(piece[i][1])] = at[i];
    }
    return loan;
}

// The largest loan of at most `max_subs` frames, empty below two.
inline Loan plan_largest_loan(int max_subs, int rows, uint64_t slot_bytes,
                              const std::array<uint32_t, kNumLayers>& lendable, int ranks = 1, bool engram = false) {
    for (int n = std::min(max_subs, kMaxSubchunks); n >= 2; --n) {
        Loan loan = plan_loan(n, rows, slot_bytes, lendable, ranks, engram);
        if (loan.frames == n) return loan;
    }
    return {};
}

// Adds up to `want` whole slots to a loan that has frames, one by one from the layer that lends the least so far. Layers
// before kFirstLender only give more if they lend already. The number of slots added.
inline uint32_t add_whole_slots(Loan& loan, uint32_t want, const std::array<uint32_t, kNumLayers>& lendable) noexcept {
    uint32_t added = 0u;
    for (; loan.frames > 0 && added < want; ++added) {
        int best = -1;
        for (int l = kNumLayers - 1; l >= kLowestLender; --l) {
            const auto i = static_cast<size_t>(l);
            if (loan.slots[i] >= lendable[i] || (l < kFirstLender && loan.slots[i] == 0u)) continue;
            if (best < 0 || loan.slots[i] < loan.slots[static_cast<size_t>(best)]) best = l;
        }
        if (best < 0) break;
        ++loan.slots[static_cast<size_t>(best)];
        ++loan.whole[static_cast<size_t>(best)];
    }
    return added;
}

// What the ranks compare before they start: `work` and the slots that every layer lends for it. Never 0.
template <class Work>
uint64_t agreement_tag(const Work& work, const std::array<uint32_t, kNumLayers>& slots) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    const auto add = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
    for (const int v : work) add(static_cast<uint64_t>(v));
    for (const uint32_t n : slots) add(n);
    return h | 1u;
}
inline uint64_t agreement_tag(const Group& g, int first_position, const Loan& loan) noexcept {
    return agreement_tag(std::array<int, 4>{g.count, g.chunk_rows, g.last_rows, first_position}, loan.slots);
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
