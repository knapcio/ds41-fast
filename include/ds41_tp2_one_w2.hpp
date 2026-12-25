#pragma once
// DS41_TP2_PREFILL_ONE_W2: one W2 pass per layer for a prefill chunk of two nodes.
//
// The cold experts of a layer arrive in several waves (ds41_tp2_prefill_wave_lm.cuh). Without this, every wave adds its
// W2 products to the full output in DRAM, the shared expert has an output of its own, and the reduce-scatter starts
// behind the last wave. With it the waves run W1/W3 only. Then W2 goes once over all experts of the layer, one band of
// output columns after the other: the band stays in the L2 cache, the shared expert is part of it, and the half of the
// other node goes straight into the send buffer. This is the band loop of three and four nodes (src/runtime/26_moe.cuh).
//
// W2 needs its weights when the waves are over. A resident expert is in its slot. A cold one has to give its slot back
// to the drive, so the part of the slot that W2 reads moves to the stash: the shared expert's output buffer, which this
// path does not write, and the end of the FP32 output, of which a node keeps only its own half. Some experts stay in
// their slots instead (hold_budget): those that become resident behind W2, and the last ones to arrive.
//
// The sums do not change. W2 adds the slots 0..5 of a row in the same order, behind the same shared value, and the sum
// of two nodes has two terms.
//
// Host-only code.

#include "ds41_config.h"
#include "ds41_tp2_compact_slot.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ds41::tp2_one_w2 {

// DS41_TP2_PREFILL_ONE_W2: the fewest rows of a chunk that takes this path. 0 = off, 1 = the default. It is on where
// TpFeaturePolicy::one_w2 allows the path, with two nodes. Measured on new text: 4K to 11K rows took 0.2 to 0.9 %
// longer with it, 12K rows and more were faster.
inline constexpr int kMinRowsDefault = 12288;
inline constexpr int kMinRowsFloor   = 1024; // the tensor-core waves and the band plan are sure to apply
inline constexpr int parse_min_rows(const char* raw, int unset) noexcept {
    if (!raw || raw[0] == '\0') return unset;
    int v = 0;
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || v > 1000000) return unset;
        v = v * 10 + (*p - '0');
    }
    return v == 0 ? 0 : v == 1 ? kMinRowsDefault : std::max(v, kMinRowsFloor);
}
inline int env_min_rows() noexcept { return parse_min_rows(std::getenv("DS41_TP2_PREFILL_ONE_W2"), kMinRowsDefault); }

// DS41_TP2_PREFILL_W2_HINTS: 1 (default) = this pass tells the L2 cache which weights and activations nobody reads again,
// 0 = not.
inline constexpr bool parse_hints(const char* raw) noexcept { return !raw || !(raw[0] == '0' && raw[1] == '\0'); }
inline bool env_hints() noexcept { return parse_hints(std::getenv("DS41_TP2_PREFILL_W2_HINTS")); }

// The part of an expert that W2 reads. It is one block in both slot layouts: [W2, S2] of a raw slot and
// [S2, wide rows, W2] of a compact one. The distance from S2 to its wide rows stays the same.
struct W2Part {
    size_t from   = 0u; // offset in the slot
    size_t bytes  = 0u;
    size_t stride = 0u; // of the copies in the stash
};
inline constexpr size_t kStashAlign = 256u;
constexpr W2Part w2_part(const ds41::tp::OffloadBlobOffsets& raw, bool compact) noexcept {
    const auto l = ds41::tp::compact_slot_layout(raw);
    W2Part p{};
    p.from   = static_cast<size_t>(compact ? l.off_s2 : raw.off_w2);
    p.bytes  = static_cast<size_t>(compact ? l.stride_bytes : raw.payload_bytes) - p.from;
    p.stride = (p.bytes + kStashAlign - 1u) & ~(kStashAlign - 1u);
    return p;
}

// Where W2 finds the weights and the scales of one expert. `s2` carries the layout tag of the slot, as in WaveTable.
struct W2Refs {
    const uint8_t* w2 = nullptr;
    const uint8_t* s2 = nullptr;
};
inline W2Refs refs_in_slot(const uint8_t* slot_ref, const ds41::tp::OffloadBlobOffsets& raw) noexcept {
    const ds41::tp2::Tp2SlotView v = ds41::tp2::view_expert_slot(slot_ref, raw);
    return {v.w2, v.s2 + (v.compact ? 1 : 0)};
}
// `copy` holds w2_part() of a slot with the layout of `slot_ref`.
inline W2Refs refs_in_copy(const uint8_t* copy, const uint8_t* slot_ref, const ds41::tp::OffloadBlobOffsets& raw) noexcept {
    const uint8_t* const slot = ds41::tp2::slot_ref_address(slot_ref);
    const size_t from = w2_part(raw, ds41::tp2::slot_ref_is_compact(slot_ref)).from;
    const W2Refs r = refs_in_slot(slot_ref, raw);
    return {copy + (static_cast<size_t>(r.w2 - slot) - from), copy + (static_cast<size_t>(r.s2 - slot) - from)};
}

// Free memory for the copies: at most two ranges, cut into pieces of one stride.
struct Stash {
    struct Range {
        uint8_t* first  = nullptr;
        int      pieces = 0;
    };
    std::array<Range, 2> ranges{};
    size_t               stride = 0u;

    int capacity() const noexcept { return ranges[0].pieces + ranges[1].pieces; }
    uint8_t* at(int i) const noexcept {
        if (i < 0 || i >= capacity()) return nullptr;
        const bool second = i >= ranges[0].pieces;
        const Range& r = ranges[second ? 1u : 0u];
        return r.first + static_cast<size_t>(second ? i - ranges[0].pieces : i) * stride;
    }
};

// `shared_out` and `out` are FP32 buffers of `max_rows` rows. This node keeps the first `own_rows` rows of `out`, as
// many as it has rows of the chunk, padding included.
inline Stash plan_stash(uint8_t* shared_out, uint8_t* out, int max_rows, int own_rows, size_t stride) noexcept {
    Stash s{};
    s.stride = stride;
    if (!shared_out || !out || max_rows <= 0 || own_rows < 0 || own_rows > max_rows || stride == 0u) return s;
    constexpr size_t kRow = static_cast<size_t>(ds41::kHiddenSize) * sizeof(float);
    const auto cut = [&](uint8_t* first, size_t bytes) noexcept {
        const size_t skip = (kStashAlign - (reinterpret_cast<uintptr_t>(first) & (kStashAlign - 1u))) & (kStashAlign - 1u);
        return bytes <= skip ? Stash::Range{} : Stash::Range{first + skip, static_cast<int>((bytes - skip) / stride)};
    };
    s.ranges[0] = cut(shared_out, static_cast<size_t>(max_rows) * kRow);
    s.ranges[1] = cut(out + static_cast<size_t>(own_rows) * kRow, static_cast<size_t>(max_rows - own_rows) * kRow);
    return s;
}

// How many cold experts may keep their slot until W2 is over. The others are for the next layer meanwhile.
inline constexpr int hold_budget(int stream_slots) noexcept { return stream_slots * 3 / 8; }

// Is there room for the copies of every layer, as long as no layer has lent slots? `min_residents`: resident experts of the
// layer with the fewest, all of them loaded at startup. A layer needs at most the others at once.
// Slots that were lent come back empty (ds41_shared_prefill.hpp), so a layer can have more cold experts later. Its waves
// then run W2 as well, and the bands only send their rows: the other rank gets the same bytes and need not know.
inline constexpr bool room_for_all(int stash_pieces, int min_residents) noexcept {
    return stash_pieces >= ds41::kNumRoutedExperts - min_residents;
}

// DS41_TEST_ONE_W2_ROOM=<rank>,<copies>: a test. That rank has room for so few copies.
inline int room(int rank, int stash_pieces) noexcept {
    const char* const raw = std::getenv("DS41_TEST_ONE_W2_ROOM");
    int want = -1, copies = 0;
    if (!raw || std::sscanf(raw, "%d,%d", &want, &copies) != 2 || want != rank) return stash_pieces;
    return std::min(stash_pieces, std::max(copies, 0));
}

} // namespace ds41::tp2_one_w2
