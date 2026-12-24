#pragma once

// ============================================================================
// include/ds41_tp2_compact_slot.hpp: resident (RAM) layout of one routed expert
//   with losslessly packed UE8M0 scales, for both widths that stream experts from
//   NVMe: 1,152 columns (W=2) and 2,304 columns (W=1).
//
// On disk and in every staging buffer an expert is the raw DS41EXPB blob (9 MiB at
// W=2, 18 MiB at W=1): [W1, W3, S1, S3, pad | W2, S2, pad]. A resident slot can
// instead hold
//
//   [W1, W3, W2 | S1, S3, S2 | wide rows]      MXFP4 weights byte for byte, scales packed
//
// Each packed row becomes one base byte (the row minimum) plus one 2-bit delta
// per 32-weight block, so a row packs exactly when max - min <= 3. The row
// stride is fixed, so no offset table is needed:
//   S1 / S3: one row per column of the expert, 1 + 160/4 = 41 B
//   S2:      36 blocks per packed row, 1 + 36/4 = 10 B. A 72-block row of W=1 is two
//            packed rows with a base each, so both widths pack the same 36-block rows.
// A wider row (about 1 in 2,300 of the 1214 weights) is kept raw in a pool that S1, S3
// and S2 share, and its packed row says where:
//   [0xFF, 1, u16 (byte offset from the start of the pool) / 4]
// No packed row looks like that: base + delta <= 255, so base 0xFF has only zero
// deltas. All 256 scale values stay usable, and a normal row costs its reader one
// compare of the base byte.
// Boot adds up the wide rows of every expert (`expb_scales_are_packable`) before this
// layout is chosen; if one expert needs more than the pool, all slots stay raw.
//
// A slot reference is the slot address with bit 0 set for a compact slot. Slots
// are at least 128 B aligned, so the bit is free, and hot, cold and mixed kernel
// launches share one pointer table without a separate layout argument.
// ============================================================================

#include "ds41_tp2_experts_format.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__CUDACC__)
#define DS41_CSLOT_HD __host__ __device__ __forceinline__
#else
#define DS41_CSLOT_HD inline
#endif

namespace ds41::tp2 {

// ----------------------------------------------------------------------------
// 1. Layout
// ----------------------------------------------------------------------------
inline constexpr uint32_t kScaleBlksW13       = kExpbTp2HiddenSize / 32u; // 160 blocks per S1 or S3 row
inline constexpr uint32_t kScaleBlksW2        = kExpbTp2InterRank / 32u;  // 36 blocks per packed S2 row, at any width
inline constexpr uint32_t kPackedScaleMaxSpan = 3u;                       // 2-bit deltas
inline constexpr uint64_t kSlotPartAlign      = 128ULL;                   // TMA base alignment

DS41_CSLOT_HD constexpr uint32_t packed_scale_row_bytes(uint32_t blocks) noexcept { return 1u + blocks / 4u; }
DS41_CSLOT_HD constexpr uint64_t align_slot_part(uint64_t v, uint64_t align) noexcept {
    return (v + align - 1ULL) / align * align;
}

inline constexpr uint32_t kPackedRowBytesW13 = packed_scale_row_bytes(kScaleBlksW13); // 41
inline constexpr uint32_t kPackedRowBytesW2  = packed_scale_row_bytes(kScaleBlksW2);  // 10

// Does this expert width have a compact layout at all? W >= 3 keeps every expert in RAM and has none.
DS41_CSLOT_HD constexpr bool has_compact_slots(int inter_per_rank) noexcept {
    return inter_per_rank == static_cast<int>(kExpbTp2InterRank) || inter_per_rank == 2 * static_cast<int>(kExpbTp2InterRank);
}

// The compact slot of one expert width, next to the raw blob it is packed from.
struct CompactSlotLayout {
    ds41::tp::OffloadBlobOffsets raw{};
    uint32_t w2_split     = 0u;   // packed rows per S2 row: 1 (W=2), 2 (W=1). 0: this width has no compact slots
    uint32_t rows_w13     = 0u;   // packed rows in S1 and in S3
    uint32_t rows_w2      = 0u;   // packed rows in S2
    uint64_t off_w1       = 0ULL;
    uint64_t off_w3       = 0ULL;
    uint64_t off_w2       = 0ULL;
    uint64_t off_s1       = 0ULL; // start of the scale region
    uint64_t off_s3       = 0ULL;
    uint64_t off_s2       = 0ULL;
    uint64_t off_wide     = 0ULL; // pool of raw wide rows
    uint32_t pool_bytes   = 0u;
    uint64_t stride_bytes = 0ULL;

    DS41_CSLOT_HD constexpr bool     valid() const noexcept { return w2_split != 0u; }
    DS41_CSLOT_HD constexpr uint32_t scale_rows() const noexcept { return 2u * rows_w13 + rows_w2; }
    DS41_CSLOT_HD constexpr uint64_t scale_bytes() const noexcept { return stride_bytes - off_s1; }
};

DS41_CSLOT_HD constexpr CompactSlotLayout compact_slot_layout(const ds41::tp::OffloadBlobOffsets& raw) noexcept {
    CompactSlotLayout l{};
    if (!has_compact_slots(raw.inter_per_rank)) return l;
    l.raw      = raw;
    l.w2_split = static_cast<uint32_t>(raw.inter_per_rank) / kExpbTp2InterRank;
    l.rows_w13 = static_cast<uint32_t>(raw.inter_per_rank);
    l.rows_w2  = static_cast<uint32_t>(raw.hidden) * l.w2_split;
    l.off_w1   = raw.off_w1;
    l.off_w3   = raw.off_w3; // W1 and W3 keep their raw offsets, so they copy as one block
    l.off_w2   = l.off_w3 + raw.w3_bytes;
    l.off_s1   = l.off_w2 + raw.w2_bytes;
    l.off_s3   = l.off_s1 + align_slot_part(static_cast<uint64_t>(l.rows_w13) * kPackedRowBytesW13, kSlotPartAlign);
    l.off_s2   = l.off_s3 + align_slot_part(static_cast<uint64_t>(l.rows_w13) * kPackedRowBytesW13, kSlotPartAlign);
    l.off_wide = l.off_s2 + align_slot_part(static_cast<uint64_t>(l.rows_w2) * kPackedRowBytesW2, kSlotPartAlign);
    // The wide rows of the real 1214 experts need at most 47,196 B at W=2 and 94,104 B at W=1 (both L39 E7). The pool
    // holds at least 52 KiB or 108 KiB, then whole pages per slot, as the residency directory requires.
    const uint64_t pool_min = (l.w2_split == 1u ? 52ULL : 108ULL) * 1024ULL;
    l.stride_bytes = align_slot_part(l.off_wide + pool_min, kExpbPageBytes);
    l.pool_bytes   = static_cast<uint32_t>(l.stride_bytes - l.off_wide);
    return l;
}

DS41_CSLOT_HD constexpr CompactSlotLayout compact_slot_layout(int inter_per_rank) noexcept {
    return compact_slot_layout(ds41::tp::make_offload_blob_offsets(inter_per_rank));
}

// Distance from the S1 or S3 table of a compact slot to its pool, for readers that hold only the table.
DS41_CSLOT_HD constexpr uint32_t s13_to_wide_rows(int inter_per_rank, bool is_s1) noexcept {
    const CompactSlotLayout l = compact_slot_layout(inter_per_rank);
    return static_cast<uint32_t>(l.off_wide - (is_s1 ? l.off_s1 : l.off_s3));
}

namespace compact_slot_checks {
constexpr bool well_formed(const CompactSlotLayout& l) {
    return l.valid() && l.off_w3 == l.raw.w1_bytes && l.off_w2 == l.raw.off_s1 && l.off_s3 % kSlotPartAlign == 0ULL &&
           l.off_w3 % kSlotPartAlign == 0ULL && l.off_w2 % kSlotPartAlign == 0ULL && l.off_s1 % kSlotPartAlign == 0ULL &&
           l.off_s2 % kSlotPartAlign == 0ULL && l.off_wide % kSlotPartAlign == 0ULL &&
           l.stride_bytes % kExpbPageBytes == 0ULL && l.pool_bytes / 4u <= 0xFFFFu; // every pool word has a u16 offset
}
inline constexpr CompactSlotLayout kW1 = compact_slot_layout(ds41::tp::NvmeOffloadSpec::for_world(1).inter_per_rank);
inline constexpr CompactSlotLayout kW2 = compact_slot_layout(ds41::tp::NvmeOffloadSpec::for_world(2).inter_per_rank);
static_assert(kScaleBlksW13 % 4u == 0u && kScaleBlksW2 % 4u == 0u, "a packed row holds whole delta bytes");
static_assert(kPackedRowBytesW13 == 41u && kPackedRowBytesW2 == 10u);
static_assert(well_formed(kW1) && well_formed(kW2));
static_assert(kW2.stride_bytes == 9048064ULL && kW2.pool_bytes == 55040u && kW2.scale_rows() == 7424u);
static_assert(kW1.stride_bytes == 18100224ULL && kW1.pool_bytes == 114176u && kW1.scale_rows() == 14848u);
static_assert(!compact_slot_layout(768).valid() && !compact_slot_layout(576).valid());
} // namespace compact_slot_checks

// ----------------------------------------------------------------------------
// 2. Slot references
// ----------------------------------------------------------------------------
DS41_CSLOT_HD bool slot_ref_is_compact(const uint8_t* ref) noexcept {
    return (reinterpret_cast<uintptr_t>(ref) & 1u) != 0u;
}
DS41_CSLOT_HD const uint8_t* slot_ref_address(const uint8_t* ref) noexcept {
    return ref - (reinterpret_cast<uintptr_t>(ref) & 1u);
}
DS41_CSLOT_HD uint8_t* slot_ref_address(uint8_t* ref) noexcept {
    return ref - (reinterpret_cast<uintptr_t>(ref) & 1u);
}
DS41_CSLOT_HD uint8_t* make_slot_ref(uint8_t* address, bool compact) noexcept {
    return address + (compact ? 1 : 0);
}

struct Tp2SlotView {
    const uint8_t* w1;
    const uint8_t* w3;
    const uint8_t* w2;
    const uint8_t* s1;
    const uint8_t* s3;
    const uint8_t* s2;
    const uint8_t* wide;    // pool of wide rows
    bool           compact; // s1/s3/s2 are packed rows, and `wide` is set
};

// `raw` is the geometry of a raw slot of this rank's width. The compact layout follows from it.
DS41_CSLOT_HD Tp2SlotView view_expert_slot(
    const uint8_t* ref, ds41::tp::OffloadBlobOffsets raw = kExpbTp2Geometry
) noexcept {
    const bool              compact = slot_ref_is_compact(ref);
    const uint8_t*          p       = slot_ref_address(ref);
    const CompactSlotLayout l       = compact_slot_layout(raw);
    return Tp2SlotView{
        p + raw.off_w1,
        p + raw.off_w3,
        p + (compact ? l.off_w2 : raw.off_w2),
        p + (compact ? l.off_s1 : raw.off_s1),
        p + (compact ? l.off_s3 : raw.off_s3),
        p + (compact ? l.off_s2 : raw.off_s2),
        p + l.off_wide,
        compact};
}

// The W2 half alone. The prefill stash keeps just the W2 tail and S2 of a raw slot, so the caller names both offsets.
struct Tp2SlotViewW2 {
    const uint8_t* w2;
    const uint8_t* s2;
    const uint8_t* wide;
    bool           compact;
};
DS41_CSLOT_HD Tp2SlotViewW2 view_expert_slot_w2(
    const uint8_t* ref, uint64_t raw_off_w2, uint64_t raw_off_s2, int inter_per_rank
) noexcept {
    const bool              compact = slot_ref_is_compact(ref);
    const uint8_t*          p       = slot_ref_address(ref);
    const CompactSlotLayout l       = compact_slot_layout(inter_per_rank);
    return Tp2SlotViewW2{p + (compact ? l.off_w2 : raw_off_w2), p + (compact ? l.off_s2 : raw_off_s2), p + l.off_wide,
                         compact};
}

// ----------------------------------------------------------------------------
// 3. Packed scale rows
// ----------------------------------------------------------------------------
DS41_CSLOT_HD uint32_t load_scale_u8(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

DS41_CSLOT_HD uint32_t load_scale_u32(const uint8_t* p) noexcept { // p is 4 B aligned
#if defined(__CUDA_ARCH__)
    return *reinterpret_cast<const uint32_t*>(p);
#else
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

DS41_CSLOT_HD void store_scale_u32(uint8_t* p, uint32_t v) noexcept { // p is 4 B aligned
#if defined(__CUDA_ARCH__)
    *reinterpret_cast<uint32_t*>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

// Four 2-bit deltas (one byte) plus the row base, as four packed UE8M0 bytes. A stored scale is
// base + delta <= 255, so no byte carries into the next one.
DS41_CSLOT_HD uint32_t unpack_scales4(uint32_t base, uint32_t deltas) noexcept {
    uint32_t d = deltas & 0xFFu;
    d = (d | (d << 12)) & 0x000F000Fu;
    d = (d | (d << 6)) & 0x03030303u;
    return d + base * 0x01010101u;
}

// The raw scales of the packed row at `row`, or nullptr if it holds deltas. `base` is row[0], `wide` the pool.
DS41_CSLOT_HD const uint8_t* wide_scale_row(const uint8_t* row, uint32_t base, const uint8_t* wide) noexcept {
    if (base != 0xFFu || load_scale_u8(row + 1) == 0u) return nullptr;
    return wide + 4u * (load_scale_u8(row + 2) | (load_scale_u8(row + 3) << 8));
}

// One scale row in the terms of the kernels that also read hybrid scales. `kScaleRowRaw`: the scales start at `row`.
// Mode 2: 2-bit deltas from `row + 2` on, to add to `base`. A hybrid mode-2 row is a packed row behind a mode byte,
// so a packed row starts one byte early here and `row[0]` must not be read.
inline constexpr uint32_t kScaleRowRaw = 255u;
struct ScaleRowRef {
    const uint8_t* row;
    uint32_t       mode;
    uint32_t       base;
};

// Packed row `row` of an S table of a compact slot. `table` is a plain address, `wide` the slot's pool.
DS41_CSLOT_HD ScaleRowRef open_packed_scale_row(
    const uint8_t* table, uint32_t row, uint32_t blocks, const uint8_t* wide
) noexcept {
    const uint8_t* const p    = table + static_cast<size_t>(row) * packed_scale_row_bytes(blocks);
    const uint32_t       base = load_scale_u8(p);
    if (const uint8_t* raw = wide_scale_row(p, base, wide)) return ScaleRowRef{raw, kScaleRowRaw, 0u};
    return ScaleRowRef{p - 1, 2u, base};
}

// Row `row` of an S table of any slot. `table` is tagged like the slot reference: bit 0 is set if its rows are packed.
// `to_wide` is the distance from the table to the pool in a compact slot (`off_wide - off_s1`, ...).
DS41_CSLOT_HD ScaleRowRef open_slot_scale_row(
    const uint8_t* table, uint32_t row, uint32_t blocks, uint32_t to_wide
) noexcept {
    if (slot_ref_is_compact(table)) {
        const uint8_t* const t = slot_ref_address(table);
        return open_packed_scale_row(t, row, blocks, t + to_wide);
    }
    return ScaleRowRef{table + static_cast<size_t>(row) * blocks, kScaleRowRaw, 0u};
}

// max - min of one raw row; `lo` receives the minimum.
DS41_CSLOT_HD uint32_t scale_row_span(const uint8_t* raw, uint32_t blocks, uint32_t& lo) noexcept {
    uint32_t hi = 0u;
    lo = 255u;
    for (uint32_t i = 0u; i < blocks / 4u; ++i) {
        const uint32_t w = load_scale_u32(raw + 4u * i);
        for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
            const uint32_t v = (w >> sh) & 0xFFu;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    return hi - lo;
}

// Packs one raw row of `blocks` scales into `row_out` (`packed_scale_row_bytes(blocks)` bytes).
// Returns false, writing nothing, when the row spans more than `kPackedScaleMaxSpan`.
DS41_CSLOT_HD bool pack_scale_row(const uint8_t* raw, uint32_t blocks, uint8_t* row_out) noexcept {
    const uint32_t words = blocks / 4u;
    uint32_t lo;
    if (scale_row_span(raw, blocks, lo) > kPackedScaleMaxSpan) return false;
    row_out[0] = static_cast<uint8_t>(lo);
    for (uint32_t i = 0u; i < words; ++i) {
        const uint32_t d = load_scale_u32(raw + 4u * i) - lo * 0x01010101u; // every byte >= lo: no borrow
        row_out[1u + i] = static_cast<uint8_t>(d | (d >> 6) | (d >> 12) | (d >> 18));
    }
    return true;
}

// Blocks [18 * kc, 18 * kc + 17] of S2 row `row` of a compact slot, in the word layout of
// `decode_row_scales_36_chunk` (w4 holds blocks 16 and 17, its upper half is scale 1.0). `w2_split`: packed rows per
// S2 row, each two chunks long. Rows at or past `n_rows` read as scale 1.0.
DS41_CSLOT_HD void unpack_w2_scale_chunk(
    const uint8_t* s2, const uint8_t* pool, uint32_t w2_split, int row, int n_rows, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) noexcept {
    w0 = w1 = w2 = w3 = w4 = 0x7F7F7F7Fu;
    if (row >= n_rows) return;
    const uint8_t* p = s2 + (static_cast<size_t>(row) * w2_split + static_cast<size_t>(kc >> 1)) * kPackedRowBytesW2;
    kc &= 1; // chunk of the packed row
    const uint32_t base = load_scale_u8(p);
    if (const uint8_t* wide = wide_scale_row(p, base, pool)) {
        // Block 18 starts in the middle of an aligned word: read from block 16 on and shift by two bytes.
        const uint32_t sh = 16u * static_cast<uint32_t>(kc);
        const uint32_t a0 = load_scale_u32(wide + sh), a1 = load_scale_u32(wide + sh + 4u);
        const uint32_t a2 = load_scale_u32(wide + sh + 8u), a3 = load_scale_u32(wide + sh + 12u);
        const uint32_t a4 = load_scale_u32(wide + sh + 16u);
        w0 = static_cast<uint32_t>(((static_cast<uint64_t>(a1) << 32) | a0) >> sh);
        w1 = static_cast<uint32_t>(((static_cast<uint64_t>(a2) << 32) | a1) >> sh);
        w2 = static_cast<uint32_t>(((static_cast<uint64_t>(a3) << 32) | a2) >> sh);
        w3 = static_cast<uint32_t>(((static_cast<uint64_t>(a4) << 32) | a3) >> sh);
        w4 = ((a4 >> sh) & 0xFFFFu) | 0x7F7F0000u;
        return;
    }
    // 18 blocks are 36 bits: chunk 0 starts at bit 0, chunk 1 at bit 36 (upper half of delta byte 4).
    p += 1 + 4 * kc;
    const uint32_t lo32 = load_scale_u8(p) | (load_scale_u8(p + 1) << 8) |
                          (load_scale_u8(p + 2) << 16) | (load_scale_u8(p + 3) << 24);
    const uint64_t bits = ((static_cast<uint64_t>(load_scale_u8(p + 4)) << 32) | lo32) >> (4 * kc);
    const uint32_t b    = static_cast<uint32_t>(bits);
    w0 = unpack_scales4(base, b);
    w1 = unpack_scales4(base, b >> 8);
    w2 = unpack_scales4(base, b >> 16);
    w3 = unpack_scales4(base, b >> 24);
    w4 = (unpack_scales4(base, static_cast<uint32_t>(bits >> 32)) & 0xFFFFu) | 0x7F7F0000u;
}

// ----------------------------------------------------------------------------
// 4. Raw blob -> compact slot
// ----------------------------------------------------------------------------
// Scale row `row` of a compact slot, numbered S1, S3, then S2 (`CompactSlotLayout::scale_rows` in all). The slot offset
// counts from the scale region (slot address + `off_s1`, `scale_bytes()` long), which the functions below call `scales`.
struct SlotScaleRow {
    size_t   raw;    // offset of the raw row in the blob
    uint32_t packed; // offset of the packed row in the scale region
    uint32_t blocks; // scales in the row
};

DS41_CSLOT_HD constexpr SlotScaleRow locate_slot_scale_row(const CompactSlotLayout& l, uint32_t row) noexcept {
    if (row >= 2u * l.rows_w13) {
        const uint32_t r = row - 2u * l.rows_w13;
        return {static_cast<size_t>(l.raw.off_s2) + static_cast<size_t>(r) * kScaleBlksW2,
                static_cast<uint32_t>(l.off_s2 - l.off_s1) + r * kPackedRowBytesW2, kScaleBlksW2};
    }
    const bool     s3 = row >= l.rows_w13;
    const uint32_t r  = s3 ? row - l.rows_w13 : row;
    return {static_cast<size_t>(s3 ? l.raw.off_s3 : l.raw.off_s1) + static_cast<size_t>(r) * kScaleBlksW13,
            (s3 ? static_cast<uint32_t>(l.off_s3 - l.off_s1) : 0u) + r * kPackedRowBytesW13, kScaleBlksW13};
}

// Packs row `row` of the raw blob into `scales`. Returns 0, or for a wide row the pool bytes it needs: reserve
// them and call `store_wide_slot_row`.
DS41_CSLOT_HD uint32_t pack_slot_scale_row(
    const CompactSlotLayout& l, const uint8_t* raw_blob, uint32_t row, uint8_t* scales
) noexcept {
    const SlotScaleRow at  = locate_slot_scale_row(l, row);
    const uint8_t*     raw = raw_blob + at.raw;
    uint8_t*           out = scales + at.packed;
    // Constant row lengths, so that nvcc unrolls the loads from staging memory.
    if (at.blocks == kScaleBlksW2) return pack_scale_row(raw, kScaleBlksW2, out) ? 0u : kScaleBlksW2;
    return pack_scale_row(raw, kScaleBlksW13, out) ? 0u : kScaleBlksW13;
}

// Stores wide row `row` at byte `pool_off` of the pool and points its packed row there. Returns false, writing
// nothing, if it would end past the pool. Rows may reserve in any order: whether they all fit depends on the sum only.
DS41_CSLOT_HD bool store_wide_slot_row(
    const CompactSlotLayout& l, const uint8_t* raw_blob, uint32_t row, uint8_t* scales, uint32_t pool_off
) noexcept {
    const SlotScaleRow at = locate_slot_scale_row(l, row);
    if (pool_off > l.pool_bytes - at.blocks) return false;
    uint8_t* const dst = scales + static_cast<size_t>(l.off_wide - l.off_s1) + pool_off;
    for (uint32_t i = 0u; i < at.blocks; i += 4u) {
        store_scale_u32(dst + i, load_scale_u32(raw_blob + at.raw + i));
    }
    const uint32_t words = pool_off / 4u;
    uint8_t* const out   = scales + at.packed;
    out[0] = uint8_t{0xFF};
    out[1] = uint8_t{1};
    out[2] = static_cast<uint8_t>(words);
    out[3] = static_cast<uint8_t>(words >> 8);
    return true;
}

// The drive delivers the W13 block of a blob before its W2 block. `kW13` is the part of a resident slot that comes from
// the first block, `kW2` the part from the second. Both together, in this order, write the bytes that `kAll` writes; the
// pool counter of the wide rows carries over from one to the other.
enum class SlotPart : uint32_t { kAll, kW13, kW2 };

struct SlotWritePlan {
    struct Range { uint64_t dst, src, bytes; };
    CompactSlotLayout l{};           // of a compact slot
    Range             copy[2]{};     // byte for byte; `bytes` may be 0
    uint32_t          row_begin = 0u; // scale rows to pack, none for a raw slot
    uint32_t          row_end   = 0u;
    bool              valid     = false;
};

DS41_CSLOT_HD constexpr SlotWritePlan slot_write_plan(size_t raw_bytes, bool compact, SlotPart part) noexcept {
    SlotWritePlan p{};
    if (!compact && part == SlotPart::kAll) {
        p.copy[0] = {0ULL, 0ULL, raw_bytes};
        p.valid   = true;
        return p;
    }
    const ds41::tp::OffloadBlobOffsets raw = ds41::tp::offload_blob_offsets_for_slot_bytes(raw_bytes);
    p.l     = compact_slot_layout(raw);
    p.valid = p.l.valid();
    if (!p.valid) return p;
    const bool w13 = part != SlotPart::kW2, w2 = part != SlotPart::kW13;
    if (!compact) {
        const uint64_t begin = w13 ? 0ULL : raw.off_w2;
        p.copy[0] = {begin, begin, (w2 ? static_cast<uint64_t>(raw_bytes) : raw.off_w2) - begin};
        return p;
    }
    if (w13) p.copy[0] = {0ULL, 0ULL, p.l.off_w2}; // W1, W3
    if (w2)  p.copy[1] = {p.l.off_w2, raw.off_w2, raw.w2_bytes};
    p.row_begin = w13 ? 0u : 2u * p.l.rows_w13;
    p.row_end   = w2 ? p.l.scale_rows() : 2u * p.l.rows_w13;
    return p;
}

// Host twin of the device writer, for memory the CPU may write. `pool_used`: 0 before the first part.
inline bool write_resident_slot_part(
    uint8_t* ref, const uint8_t* raw, size_t raw_bytes, SlotPart part, uint32_t& pool_used
) {
    const SlotWritePlan p = slot_write_plan(raw_bytes, slot_ref_is_compact(ref), part);
    if (!p.valid) return false;
    uint8_t* const dst = slot_ref_address(ref);
    for (const auto& c : p.copy) std::memcpy(dst + c.dst, raw + c.src, static_cast<size_t>(c.bytes));
    for (uint32_t r = p.row_begin; r < p.row_end; ++r) {
        const uint32_t need = pack_slot_scale_row(p.l, raw, r, dst + p.l.off_s1);
        if (need == 0u) continue;
        if (!store_wide_slot_row(p.l, raw, r, dst + p.l.off_s1, pool_used)) return false;
        pool_used += need;
    }
    return true;
}

// Writes the raw blob `raw` (`raw_bytes` long, which names its width) into the resident slot `ref`, in the layout the
// reference names. `copy(dst, src, bytes) -> bool` moves the bytes (memcpy, cudaMemcpy, ...); the scales of a compact
// slot are packed on the host first. Returns false when a copy fails, the wide rows exceed the pool, or a compact slot
// is asked of a blob of another size.
template <typename CopyFn>
inline bool write_resident_slot(uint8_t* ref, const uint8_t* raw, size_t raw_bytes, CopyFn&& copy) {
    uint8_t* const dst = slot_ref_address(ref);
    if (!slot_ref_is_compact(ref)) return copy(dst, raw, raw_bytes);
    const CompactSlotLayout l = compact_slot_layout(ds41::tp::offload_blob_offsets_for_slot_bytes(raw_bytes));
    if (!l.valid()) return false;
    std::vector<uint8_t> scales(static_cast<size_t>(l.scale_bytes()), uint8_t{0});
    uint32_t pool_used = 0u;
    for (uint32_t r = 0u; r < l.scale_rows(); ++r) {
        const uint32_t need = pack_slot_scale_row(l, raw, r, scales.data());
        if (need == 0u) continue;
        if (!store_wide_slot_row(l, raw, r, scales.data(), pool_used)) return false;
        pool_used += need;
    }
    return copy(dst, raw, static_cast<size_t>(l.off_w2)) &&
           copy(dst + l.off_w2, raw + l.raw.off_w2, static_cast<size_t>(l.raw.w2_bytes)) &&
           copy(dst + l.off_s1, scales.data(), scales.size());
}

// ----------------------------------------------------------------------------
// 5. Boot check: do the scales of every expert in the file fit a compact slot?
// ----------------------------------------------------------------------------
// Reads only the scale regions (0.55 MB of each 9.44 MB blob, 1.1 of 18.9 MB at W=1) with `n_threads` parallel readers.
// `fd` may be O_DIRECT: both regions are whole 4 KiB pages. On false, `why` says which expert or read failed.
// `max_pool_used` receives the most wide-row pool bytes that one of the checked experts needs.
inline bool expb_scales_are_packable(
    int fd, const Ds41ExpbIndex& index, unsigned n_threads = 8u, std::string* why = nullptr,
    uint32_t* max_pool_used = nullptr
) {
    if (why) why->clear();
    if (max_pool_used) *max_pool_used = 0u;
    const CompactSlotLayout l =
        compact_slot_layout(ds41::tp::offload_blob_offsets_for_slot_bytes(index.hdr.blob_stride_bytes));
    if (fd < 0 || !index.valid() || !l.valid() ||
        index.hdr.inter_rank != static_cast<uint32_t>(l.raw.inter_per_rank) ||
        index.hdr.hidden_size != static_cast<uint32_t>(l.raw.hidden)) {
        if (why) *why = "not a 9 MiB (W=2) or 18 MiB (W=1) experts file";
        return false;
    }
    const size_t s13_bytes = static_cast<size_t>(l.raw.s1_bytes + l.raw.s3_bytes); // S3 follows S1
    const size_t s2_bytes  = static_cast<size_t>(l.raw.s2_bytes);

    enum : int { kOk = 0, kNoMemory = 1, kReadFailed = 2, kPoolFull = 3 };
    const size_t          n_experts = index.entries.size();
    std::atomic<size_t>   next{0u};
    std::atomic<int>      status{kOk};
    std::atomic<size_t>   bad{0u};
    std::atomic<uint32_t> max_pool{0u};
    auto worker = [&]() {
        auto fail = [&](int s, size_t i) {
            int expected = kOk;
            if (status.compare_exchange_strong(expected, s)) bad.store(i);
        };
        expb_detail::AlignedBuf buf;
        if (!buf.alloc(kExpbTmaAlignBytes, s13_bytes + s2_bytes)) return fail(kNoMemory, 0u);
        auto* const s13 = static_cast<uint8_t*>(buf.ptr);
        auto* const s2  = s13 + s13_bytes;
        while (status.load(std::memory_order_relaxed) == kOk) {
            const size_t i = next.fetch_add(1u);
            if (i >= n_experts) return;
            const uint64_t off = index.entries[i].byte_offset;
            if (!expb_detail::pread_exact(fd, s13, s13_bytes, off + l.raw.off_s1) ||
                !expb_detail::pread_exact(fd, s2, s2_bytes, off + l.raw.off_s2)) {
                return fail(kReadFailed, i);
            }
            uint32_t need = 0u;
            auto add_wide_rows = [&need](const uint8_t* table, uint32_t rows, uint32_t blocks) {
                uint32_t lo;
                for (uint32_t r = 0u; r < rows; ++r) {
                    if (scale_row_span(table + static_cast<size_t>(r) * blocks, blocks, lo) > kPackedScaleMaxSpan) {
                        need += blocks;
                    }
                }
            };
            add_wide_rows(s13, 2u * l.rows_w13, kScaleBlksW13);
            add_wide_rows(s2, l.rows_w2, kScaleBlksW2);
            uint32_t seen = max_pool.load(std::memory_order_relaxed);
            while (need > seen && !max_pool.compare_exchange_weak(seen, need)) {}
            if (need > l.pool_bytes) return fail(kPoolFull, i);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1u; t < std::max(1u, n_threads); ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();

    if (max_pool_used) *max_pool_used = max_pool.load();
    const int s = status.load();
    if (s == kOk) return true;
    if (why) {
        const Ds41ExpbEntry& e = index.entries[bad.load()];
        const std::string at = " at layer " + std::to_string(e.layer_id) + " expert " + std::to_string(e.expert_id);
        *why = s == kPoolFull ? "wide scale rows need over " + std::to_string(l.pool_bytes) + " B" + at
             : s == kReadFailed ? "scale read failed" + at
                                : std::string("no memory for the scale check");
    }
    return false;
}

} // namespace ds41::tp2
