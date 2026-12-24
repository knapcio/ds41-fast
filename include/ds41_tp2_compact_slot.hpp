#pragma once

// ============================================================================
// include/ds41_tp2_compact_slot.hpp: resident (RAM) layout of one TP=2 routed
//   expert with losslessly packed UE8M0 scales.
//
// Only experts of 1,152 columns (W=2) have this layout. The 18 MiB slots of W=1 are
// always raw, see `has_compact_slots`.
//
// On disk and in every staging buffer an expert is the raw 9.000 MiB DS41EXPB
// blob: [W1, W3, S1, S3, pad | W2, S2, pad]. A resident slot can instead hold
//
//   [W1, W3, W2 | S1, S3, S2 | wide rows]      MXFP4 weights byte for byte, scales packed
//
// Each scale row becomes one base byte (the row minimum) plus one 2-bit delta
// per 32-weight block, so a row packs exactly when max - min <= 3. The row
// stride is fixed, so no offset table is needed:
//   S1 / S3: 1152 rows x (1 + 160/4) = 41 B     S2: 5120 rows x (1 + 36/4) = 10 B
// A wider row (about 1 in 2,300 of the 1214 weights) is kept raw in a pool that S1, S3
// and S2 share, and its packed row says where:
//   [0xFF, 1, u16 (byte offset from the start of its S table) / 4]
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
inline constexpr uint32_t kScaleRowsW13     = kExpbTp2InterRank;          // 1152 rows in S1 and in S3
inline constexpr uint32_t kScaleBlksW13     = kExpbTp2HiddenSize / 32u;   // 160 blocks per row
inline constexpr uint32_t kScaleRowsW2      = kExpbTp2HiddenSize;         // 5120 rows in S2
inline constexpr uint32_t kScaleBlksW2      = kExpbTp2InterRank / 32u;    // 36 blocks per row
inline constexpr uint32_t kPackedScaleMaxSpan = 3u;                       // 2-bit deltas

DS41_CSLOT_HD constexpr uint32_t packed_scale_row_bytes(uint32_t blocks) noexcept { return 1u + blocks / 4u; }
constexpr uint64_t align_slot_part(uint64_t v, uint64_t align) noexcept { return (v + align - 1ULL) / align * align; }

inline constexpr uint32_t kPackedRowBytesW13 = packed_scale_row_bytes(kScaleBlksW13); // 41
inline constexpr uint32_t kPackedRowBytesW2  = packed_scale_row_bytes(kScaleBlksW2);  // 10
inline constexpr uint64_t kSlotPartAlign     = 128ULL;                                // TMA base alignment

inline constexpr uint64_t kCompactOffW1 = 0ULL;
inline constexpr uint64_t kCompactOffW3 = kCompactOffW1 + kExpbTp2W1Bytes;            // 2,949,120
inline constexpr uint64_t kCompactOffW2 = kCompactOffW3 + kExpbTp2W3Bytes;            // 5,898,240
inline constexpr uint64_t kCompactOffS1 = kCompactOffW2 + kExpbTp2W2Bytes;            // 8,847,360
inline constexpr uint64_t kCompactOffS3 =
    kCompactOffS1 + align_slot_part(uint64_t(kScaleRowsW13) * kPackedRowBytesW13, kSlotPartAlign); // 8,894,592
inline constexpr uint64_t kCompactOffS2 =
    kCompactOffS3 + align_slot_part(uint64_t(kScaleRowsW13) * kPackedRowBytesW13, kSlotPartAlign); // 8,941,824
inline constexpr uint64_t kCompactOffWide =
    kCompactOffS2 + align_slot_part(uint64_t(kScaleRowsW2) * kPackedRowBytesW2, kSlotPartAlign);   // 8,993,024
// At least 52 KiB for wide rows (fits 100% of real 1214 experts: max 47,196 B at L39 E7 with +16% headroom),
// then whole pages per slot, as the residency directory requires of every slot size.
inline constexpr uint64_t kCompactSlotStrideBytes =
    align_slot_part(kCompactOffWide + 52ULL * 1024ULL, kExpbPageBytes);                            // 9,048,064
inline constexpr uint32_t kWideRowPoolBytes =
    static_cast<uint32_t>(kCompactSlotStrideBytes - kCompactOffWide);           // 55,040: 344 S1/S3 or 1528 S2 rows
inline constexpr uint64_t kCompactScaleBytes = kCompactSlotStrideBytes - kCompactOffS1;            // 200,704

static_assert(kScaleBlksW13 % 4u == 0u && kScaleBlksW2 % 4u == 0u, "a packed row holds whole delta bytes");
static_assert(kPackedRowBytesW13 == 41u && kPackedRowBytesW2 == 10u);
static_assert(kCompactOffW3 % kSlotPartAlign == 0ULL && kCompactOffW2 % kSlotPartAlign == 0ULL &&
              kCompactOffS1 % kSlotPartAlign == 0ULL && kCompactOffS3 % kSlotPartAlign == 0ULL &&
              kCompactOffS2 % kSlotPartAlign == 0ULL && kCompactOffWide % kSlotPartAlign == 0ULL &&
              kCompactSlotStrideBytes % kSlotPartAlign == 0ULL,
              "every part of a compact slot must be TMA aligned");
static_assert(kCompactSlotStrideBytes == 9048064ULL && kWideRowPoolBytes == 55040u);
static_assert(kCompactScaleBytes / 4ULL <= 0xFFFFULL, "a 16-bit word offset from any S table reaches every wide row");
static_assert(kCompactOffW1 == kExpbTp2OffW1Weight && kCompactOffW3 == kExpbTp2OffW3Weight && kCompactOffW2 == kExpbTp2OffW1Scale,
              "W1 and W3 keep their raw offsets, so they copy as one block");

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

// Does this expert width have a compact layout at all? W=1 (2,304 columns) does not.
DS41_CSLOT_HD constexpr bool has_compact_slots(int inter_per_rank) noexcept {
    return inter_per_rank == static_cast<int>(kExpbTp2InterRank);
}

struct Tp2SlotView {
    const uint8_t* w1;
    const uint8_t* w3;
    const uint8_t* w2;
    const uint8_t* s1;
    const uint8_t* s3;
    const uint8_t* s2;
    bool           compact; // s1/s3/s2 are packed rows
};

// `raw` is the geometry of a raw slot of this rank's width. The compact layout has only one.
DS41_CSLOT_HD Tp2SlotView view_expert_slot(
    const uint8_t* ref, ds41::tp::OffloadBlobOffsets raw = kExpbTp2Geometry
) noexcept {
    const bool     compact = slot_ref_is_compact(ref);
    const uint8_t* p       = slot_ref_address(ref);
    return Tp2SlotView{
        p + raw.off_w1,
        p + (compact ? kCompactOffW3 : raw.off_w3),
        p + (compact ? kCompactOffW2 : raw.off_w2),
        p + (compact ? kCompactOffS1 : raw.off_s1),
        p + (compact ? kCompactOffS3 : raw.off_s3),
        p + (compact ? kCompactOffS2 : raw.off_s2),
        compact};
}

// The W2 half alone. The prefill stash keeps just the W2 tail and S2 of a raw slot, so the caller names both offsets.
struct Tp2SlotViewW2 {
    const uint8_t* w2;
    const uint8_t* s2;
    bool           compact;
};
DS41_CSLOT_HD Tp2SlotViewW2 view_expert_slot_w2(const uint8_t* ref, uint64_t raw_off_w2, uint64_t raw_off_s2) noexcept {
    const bool     compact = slot_ref_is_compact(ref);
    const uint8_t* p       = slot_ref_address(ref);
    return Tp2SlotViewW2{p + (compact ? kCompactOffW2 : raw_off_w2), p + (compact ? kCompactOffS2 : raw_off_s2), compact};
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

// The raw scales of packed row `row` of table `table`, or nullptr if the row holds deltas. `base` is row[0].
DS41_CSLOT_HD const uint8_t* wide_scale_row(const uint8_t* table, const uint8_t* row, uint32_t base) noexcept {
    if (base != 0xFFu || load_scale_u8(row + 1) == 0u) return nullptr;
    return table + 4u * (load_scale_u8(row + 2) | (load_scale_u8(row + 3) << 8));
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

// Row `row` of an S table of a compact slot. `table` is a plain address.
DS41_CSLOT_HD ScaleRowRef open_packed_scale_row(const uint8_t* table, uint32_t row, uint32_t blocks) noexcept {
    const uint8_t* const p    = table + static_cast<size_t>(row) * packed_scale_row_bytes(blocks);
    const uint32_t       base = load_scale_u8(p);
    if (const uint8_t* wide = wide_scale_row(table, p, base)) return ScaleRowRef{wide, kScaleRowRaw, 0u};
    return ScaleRowRef{p - 1, 2u, base};
}

// Row `row` of an S table of any slot. `table` is tagged like the slot reference: bit 0 is set if its rows are packed.
DS41_CSLOT_HD ScaleRowRef open_slot_scale_row(const uint8_t* table, uint32_t row, uint32_t blocks) noexcept {
    if (slot_ref_is_compact(table)) return open_packed_scale_row(slot_ref_address(table), row, blocks);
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

// Blocks [18 * kc, 18 * kc + 17] of packed S2 row `row`, in the word layout of
// `decode_row_scales_36_chunk` (w4 holds blocks 16 and 17, its upper half is scale 1.0).
// Rows at or past `n_rows` read as scale 1.0.
DS41_CSLOT_HD void unpack_w2_scale_chunk(
    const uint8_t* s2, int row, int n_rows, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) noexcept {
    w0 = w1 = w2 = w3 = w4 = 0x7F7F7F7Fu;
    if (row >= n_rows) return;
    const uint8_t* p    = s2 + static_cast<size_t>(row) * kPackedRowBytesW2;
    const uint32_t base = load_scale_u8(p);
    if (const uint8_t* wide = wide_scale_row(s2, p, base)) {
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
inline constexpr uint32_t kSlotScaleRows = 2u * kScaleRowsW13 + kScaleRowsW2; // 7424: S1, S3, then S2

// Where scale row `row` (numbered S1, S3, S2) lives. The slot offsets count from the compact slot's scale region
// (`kCompactScaleBytes`, i.e. slot address + kCompactOffS1), which the functions below call `scales`.
struct SlotScaleRow {
    size_t   raw;    // offset of the raw row in the blob
    uint32_t table;  // slot offset of the row's S table
    uint32_t packed; // slot offset of the packed row
    uint32_t blocks; // scales in the row
};

DS41_CSLOT_HD SlotScaleRow locate_slot_scale_row(uint32_t row) noexcept {
    if (row >= 2u * kScaleRowsW13) {
        const uint32_t r = row - 2u * kScaleRowsW13;
        const uint32_t t = static_cast<uint32_t>(kCompactOffS2 - kCompactOffS1);
        return {static_cast<size_t>(kExpbTp2OffW2Scale) + static_cast<size_t>(r) * kScaleBlksW2, t,
                t + r * kPackedRowBytesW2, kScaleBlksW2};
    }
    const bool     s3 = row >= kScaleRowsW13;
    const uint32_t r  = s3 ? row - kScaleRowsW13 : row;
    const uint32_t t  = s3 ? static_cast<uint32_t>(kCompactOffS3 - kCompactOffS1) : 0u;
    return {static_cast<size_t>(s3 ? kExpbTp2OffW3Scale : kExpbTp2OffW1Scale) + static_cast<size_t>(r) * kScaleBlksW13,
            t, t + r * kPackedRowBytesW13, kScaleBlksW13};
}

// Packs row `row` of the raw blob into `scales`. Returns 0, or for a wide row the pool bytes it needs: reserve
// them and call `store_wide_slot_row`.
DS41_CSLOT_HD uint32_t pack_slot_scale_row(const uint8_t* raw_blob, uint32_t row, uint8_t* scales) noexcept {
    const SlotScaleRow at  = locate_slot_scale_row(row);
    const uint8_t*     raw = raw_blob + at.raw;
    uint8_t*           out = scales + at.packed;
    // Constant row lengths, so that nvcc unrolls the loads from staging memory.
    if (row >= 2u * kScaleRowsW13) return pack_scale_row(raw, kScaleBlksW2, out) ? 0u : kScaleBlksW2;
    return pack_scale_row(raw, kScaleBlksW13, out) ? 0u : kScaleBlksW13;
}

// Stores wide row `row` at byte `pool_off` of the pool and points its packed row there. Returns false, writing
// nothing, if it would end past the pool. Rows may reserve in any order: whether they all fit depends on the sum only.
DS41_CSLOT_HD bool store_wide_slot_row(
    const uint8_t* raw_blob, uint32_t row, uint8_t* scales, uint32_t pool_off
) noexcept {
    const SlotScaleRow at = locate_slot_scale_row(row);
    if (pool_off > kWideRowPoolBytes - at.blocks) return false;
    const uint32_t dst = static_cast<uint32_t>(kCompactOffWide - kCompactOffS1) + pool_off;
    for (uint32_t i = 0u; i < at.blocks; i += 4u) {
        store_scale_u32(scales + dst + i, load_scale_u32(raw_blob + at.raw + i));
    }
    const uint32_t words = (dst - at.table) / 4u;
    uint8_t* const out   = scales + at.packed;
    out[0] = uint8_t{0xFF};
    out[1] = uint8_t{1};
    out[2] = static_cast<uint8_t>(words);
    out[3] = static_cast<uint8_t>(words >> 8);
    return true;
}

// Writes the raw blob `raw` (`raw_bytes` long) into the resident slot `ref`, in the layout the reference
// names. `copy(dst, src, bytes) -> bool` moves the bytes (memcpy, cudaMemcpy, ...); the scales of a compact
// slot are packed on the host first. Returns false when a copy fails or the wide rows exceed the pool.
template <typename CopyFn>
inline bool write_resident_slot(uint8_t* ref, const uint8_t* raw, size_t raw_bytes, CopyFn&& copy) {
    uint8_t* const dst = slot_ref_address(ref);
    if (!slot_ref_is_compact(ref)) return copy(dst, raw, raw_bytes);
    if (raw_bytes < kExpbTp2PayloadBytes) return false;
    std::vector<uint8_t> scales(static_cast<size_t>(kCompactScaleBytes), uint8_t{0});
    uint32_t pool_used = 0u;
    for (uint32_t r = 0u; r < kSlotScaleRows; ++r) {
        const uint32_t need = pack_slot_scale_row(raw, r, scales.data());
        if (need == 0u) continue;
        if (!store_wide_slot_row(raw, r, scales.data(), pool_used)) return false;
        pool_used += need;
    }
    return copy(dst, raw, static_cast<size_t>(kCompactOffW2)) &&
           copy(dst + kCompactOffW2, raw + kExpbTp2OffW2Weight, static_cast<size_t>(kExpbTp2W2Bytes)) &&
           copy(dst + kCompactOffS1, scales.data(), scales.size());
}

// ----------------------------------------------------------------------------
// 5. Boot check: do the scales of every expert in the file fit a compact slot?
// ----------------------------------------------------------------------------
// Reads only the scale regions (0.55 MB of each 9.44 MB blob) with `n_threads` parallel readers.
// `fd` may be O_DIRECT: both regions are whole 4 KiB pages. On false, `why` says which expert or read failed.
// `max_pool_used` receives the most wide-row pool bytes that one of the checked experts needs.
inline bool expb_scales_are_packable(
    int fd, const Ds41ExpbIndex& index, unsigned n_threads = 8u, std::string* why = nullptr,
    uint32_t* max_pool_used = nullptr
) {
    if (why) why->clear();
    if (max_pool_used) *max_pool_used = 0u;
    if (fd < 0 || !index.valid() || index.hdr.blob_stride_bytes != kExpbTp2BlobStrideBytes ||
        index.hdr.inter_rank != kExpbTp2InterRank || index.hdr.hidden_size != kExpbTp2HiddenSize) {
        if (why) *why = "not a 9.000 MiB TP=2 experts file";
        return false;
    }
    constexpr size_t kS13Bytes = static_cast<size_t>(kExpbTp2S1Bytes + kExpbTp2S3Bytes);
    constexpr size_t kS2Bytes  = static_cast<size_t>(kExpbTp2S2Bytes);
    static_assert(kExpbTp2OffW3Scale == kExpbTp2OffW1Scale + kExpbTp2S1Bytes);
    static_assert(kS13Bytes % kExpbPageBytes == 0u && kS2Bytes % kExpbPageBytes == 0u);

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
        if (!buf.alloc(kExpbTmaAlignBytes, kS13Bytes + kS2Bytes)) return fail(kNoMemory, 0u);
        auto* const s13 = static_cast<uint8_t*>(buf.ptr);
        auto* const s2  = s13 + kS13Bytes;
        while (status.load(std::memory_order_relaxed) == kOk) {
            const size_t i = next.fetch_add(1u);
            if (i >= n_experts) return;
            const uint64_t off = index.entries[i].byte_offset;
            if (!expb_detail::pread_exact(fd, s13, kS13Bytes, off + kExpbTp2OffW1Scale) ||
                !expb_detail::pread_exact(fd, s2, kS2Bytes, off + kExpbTp2OffW2Scale)) {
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
            add_wide_rows(s13, 2u * kScaleRowsW13, kScaleBlksW13);
            add_wide_rows(s2, kScaleRowsW2, kScaleBlksW2);
            uint32_t seen = max_pool.load(std::memory_order_relaxed);
            while (need > seen && !max_pool.compare_exchange_weak(seen, need)) {}
            if (need > kWideRowPoolBytes) return fail(kPoolFull, i);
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
        *why = s == kPoolFull ? "wide scale rows need over " + std::to_string(kWideRowPoolBytes) + " B" + at
             : s == kReadFailed ? "scale read failed" + at
                                : std::string("no memory for the scale check");
    }
    return false;
}

} // namespace ds41::tp2
