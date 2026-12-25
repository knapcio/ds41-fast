#pragma once

// ============================================================================
// include/ds41_nvme_offload_spec.hpp — Canonical Single Source of Truth for
//   NVMe Expert Offload Geometry & Policy across W in {1, 2, 3, 4}
//
// Host + device constexpr geometry, zero CUDA dependency, zero allocation.
//
// Active for W <= 2 (single-rank TP=1 and dual-rank TP=2):
//   - W = 1 (I_rank = 2304): 18.000 MiB Role-Major DS41EXPB stride
//       W13 block = 12.000 MiB (96 x 128 KiB = 12 x 8 mod-8 SQEs)
//       W2  block =  6.000 MiB (48 x 128 KiB =  6 x 8 mod-8 SQEs)
//       min_layer_cap = 72 (M <= 12 x top-6), default_avg_cap = 130,
//       default_prefill_chunk = 16384
//   - W = 2 (I_rank = 1152):  9.000 MiB Role-Major DS41EXPB stride
//       W13 block =  6.000 MiB (48 x 128 KiB =  6 x 8 mod-8 SQEs)
//       W2  block =  3.000 MiB (24 x 128 KiB =  3 x 8 mod-8 SQEs)
//       min_layer_cap = 192 (M <= 32 x top-6), default_avg_cap = 267,
//       default_prefill_chunk = 16384
//   - Both have a second, compact form with packed scales: 18,100,224 B and 9,048,064 B (`compact_slot_layout`).
//   - W >= 3: inactive (all 40L x 384 experts stay RAM-resident).
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define DS41_OFFLOAD_HD __host__ __device__
#define DS41_OFFLOAD_HD_INLINE __host__ __device__ __forceinline__
#else
#define DS41_OFFLOAD_HD
#define DS41_OFFLOAD_HD_INLINE
#endif

namespace ds41::tp {

inline constexpr uint64_t kOffloadPageBytes      = 4096ULL;
inline constexpr uint64_t kOffloadTmaAlignBytes  = 65536ULL;
inline constexpr uint64_t kOffloadMdtsBytes      = 131072ULL;          // 128 KiB NVMe MDTS
inline constexpr uint32_t kOffloadIrqModulus     = 8u;                 // mod-8 IRQ coalescing
inline constexpr uint64_t kOffloadMod8BlockBytes = 8ULL * kOffloadMdtsBytes; // 1 MiB

DS41_OFFLOAD_HD constexpr uint64_t offload_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : (((v + align - 1ULL) / align) * align);
}

DS41_OFFLOAD_HD constexpr bool uses_nvme_offload(int world_size) noexcept {
    return world_size == 1 || world_size == 2;
}

// Physical VMM slab split of one layer's 384 resident slots. A slab stays below 1 GiB, because
// IORING_REGISTER_BUFFERS rejects larger iovecs: 4 x 112 slots at 9 MiB, 7 x 56 slots at 18 MiB.
inline constexpr uint64_t kOffloadSlabCapBytes      = 1008ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kOffloadMaxSlabSplitSlots = 112u;
inline constexpr uint32_t kOffloadMaxSlabsPerLayer  = 7u; // storage bound of the per-layer slab tables

struct ExpertSlabLayout {
    uint32_t split_slots     = 0u;   // slots per full slab
    uint32_t slabs_per_layer = 0u;   // slabs that cover all routed experts of a layer
    uint64_t max_slab_bytes  = 0ULL; // split_slots * slot_bytes

    DS41_OFFLOAD_HD constexpr bool valid() const noexcept {
        return split_slots > 0u && slabs_per_layer > 0u && slabs_per_layer <= kOffloadMaxSlabsPerLayer;
    }
    DS41_OFFLOAD_HD constexpr uint32_t sub_slab(uint32_t slot) const noexcept {
        return split_slots > 0u ? slot / split_slots : 0u;
    }
    DS41_OFFLOAD_HD constexpr uint32_t slot_in_slab(uint32_t slot) const noexcept {
        return split_slots > 0u ? slot % split_slots : 0u;
    }
};

DS41_OFFLOAD_HD constexpr ExpertSlabLayout expert_slab_layout(uint64_t slot_bytes) noexcept {
    ExpertSlabLayout l{};
    if (slot_bytes == 0ULL || slot_bytes > kOffloadSlabCapBytes) return l;
    const uint64_t fit = kOffloadSlabCapBytes / slot_bytes;
    l.split_slots      = fit < kOffloadMaxSlabSplitSlots ? static_cast<uint32_t>(fit) : kOffloadMaxSlabSplitSlots;
    l.slabs_per_layer  = (static_cast<uint32_t>(kNumRoutedExperts) + l.split_slots - 1u) / l.split_slots;
    l.max_slab_bytes   = static_cast<uint64_t>(l.split_slots) * slot_bytes;
    return l;
}

// Role-Major raw-UE8M0 expert slot: [W1, W3, S1, S3, pad | W2, S2, pad]. The only definition of the layout. The
// packer's file format, the NVMe reads, the residency cache and the CUDA kernels (by value) all use this struct.
struct OffloadBlobOffsets {
    int      hidden            = 0;
    int      inter_per_rank    = 0;    // 2304 (W=1), 1152 (W=2)
    int      k_blks_h          = 0;    // hidden / 32
    int      k_blks_i          = 0;    // inter_per_rank / 32
    uint64_t w1_bytes          = 0ULL; // inter_per_rank * (H / 2)
    uint64_t w3_bytes          = 0ULL; // inter_per_rank * (H / 2)
    uint64_t w2_bytes          = 0ULL; // H * (inter_per_rank / 2)
    uint64_t s1_bytes          = 0ULL; // inter_per_rank * (H / 32)
    uint64_t s3_bytes          = 0ULL; // inter_per_rank * (H / 32)
    uint64_t s2_bytes          = 0ULL; // H * (inter_per_rank / 32)
    uint64_t off_w1            = 0ULL;
    uint64_t off_w3            = 0ULL;
    uint64_t off_s1            = 0ULL;
    uint64_t off_s3            = 0ULL;
    uint64_t w13_raw_bytes     = 0ULL;
    uint64_t w13_pad_bytes     = 0ULL;
    uint64_t w13_block_bytes   = 0ULL; // 12 MiB (W=1), 6 MiB (W=2)
    uint64_t off_w2            = 0ULL; // == w13_block_bytes
    uint64_t off_s2            = 0ULL;
    uint64_t payload_bytes     = 0ULL;
    uint64_t w2_block_bytes    = 0ULL; // 6 MiB (W=1), 3 MiB (W=2)
    uint64_t tail_pad_bytes    = 0ULL;
    uint64_t slot_bytes        = 0ULL; // 18 MiB (W=1), 9 MiB (W=2): the DS41EXPB blob stride
    uint32_t mdts_w13_chunks   = 0u;   // 96 (W=1), 48 (W=2)
    uint32_t mdts_w2_chunks    = 0u;   // 48 (W=1), 24 (W=2)
    uint32_t mdts_total_chunks = 0u;   // 144 (W=1), 72 (W=2)

    DS41_OFFLOAD_HD constexpr ExpertSlabLayout slab_layout() const noexcept { return expert_slab_layout(slot_bytes); }
};

// The only builder of that layout. `w2_align` differs from 1 MiB only when the header check of a DS41EXPB file also
// accepts the 64 KiB and 4 KiB alignments of narrow test packs; the real widths come out the same with 64 KiB.
DS41_OFFLOAD_HD constexpr OffloadBlobOffsets make_offload_blob_offsets(
    int inter_per_rank,
    int hidden        = kHiddenSize,
    uint64_t w2_align = kOffloadMod8BlockBytes
) noexcept {
    OffloadBlobOffsets b{};
    if (inter_per_rank <= 0 || hidden <= 0 || w2_align == 0ULL) return b;
    const uint64_t h  = static_cast<uint64_t>(hidden);
    const uint64_t iu = static_cast<uint64_t>(inter_per_rank);
    b.hidden            = hidden;
    b.inter_per_rank    = inter_per_rank;
    b.k_blks_h          = hidden / 32;
    b.k_blks_i          = inter_per_rank / 32;
    b.w1_bytes          = iu * (h / 2ULL);
    b.w3_bytes          = b.w1_bytes;
    b.w2_bytes          = h * (iu / 2ULL);
    b.s1_bytes          = iu * (h / 32ULL);
    b.s3_bytes          = b.s1_bytes;
    b.s2_bytes          = h * (iu / 32ULL);
    b.off_w1            = 0ULL;
    b.off_w3            = b.off_w1 + b.w1_bytes;
    b.off_s1            = b.off_w3 + b.w3_bytes;
    b.off_s3            = b.off_s1 + b.s1_bytes;
    b.w13_raw_bytes     = b.off_s3 + b.s3_bytes;
    b.w13_block_bytes   = offload_align_up(b.w13_raw_bytes, w2_align);
    b.w13_pad_bytes     = b.w13_block_bytes - b.w13_raw_bytes;
    b.off_w2            = b.w13_block_bytes;
    b.off_s2            = b.off_w2 + b.w2_bytes;
    b.payload_bytes     = b.off_s2 + b.s2_bytes;
    b.slot_bytes        = offload_align_up(b.payload_bytes, kOffloadMod8BlockBytes);
    b.w2_block_bytes    = b.slot_bytes - b.w13_block_bytes;
    b.tail_pad_bytes    = b.slot_bytes - b.payload_bytes;
    b.mdts_w13_chunks   = static_cast<uint32_t>(b.w13_block_bytes / kOffloadMdtsBytes);
    b.mdts_w2_chunks    = static_cast<uint32_t>(b.w2_block_bytes / kOffloadMdtsBytes);
    b.mdts_total_chunks = static_cast<uint32_t>(b.slot_bytes / kOffloadMdtsBytes);
    return b;
}

// Role-major geometry of a raw full-width slot, looked up by its stride (18 MiB or 9 MiB). Any other stride, such as a
// compact slot or a small test pack, gives slot_bytes 0.
DS41_OFFLOAD_HD constexpr OffloadBlobOffsets offload_blob_offsets_for_slot_bytes(uint64_t slot_bytes) noexcept {
    const OffloadBlobOffsets w1 = make_offload_blob_offsets(kInter1);
    const OffloadBlobOffsets w2 = make_offload_blob_offsets(kInter2);
    return slot_bytes == w1.slot_bytes ? w1 : slot_bytes == w2.slot_bytes ? w2 : OffloadBlobOffsets{};
}

// ----------------------------------------------------------------------------
// Compact form of one expert (ds41_tp2_compact_slot.hpp describes the packed rows), in RAM and in a DS41EXPB file with
// the flag COMPACT:
//
//   [W1, W3 | S1, S3, S2, wide rows | W2]
//
// The first two groups are the first block that the drive delivers, W2 is the second one. Each group is a whole number
// of 4 KiB pages, so an O_DIRECT read of one block fetches nothing else.
// ----------------------------------------------------------------------------
inline constexpr uint32_t kScaleBlksW13  = static_cast<uint32_t>(kHiddenSize) / 32u; // 160 blocks per S1 or S3 row
inline constexpr uint32_t kScaleBlksW2   = static_cast<uint32_t>(kInter2) / 32u;     // 36 blocks per packed S2 row, at any width
inline constexpr uint64_t kSlotPartAlign = 128ULL;                                   // TMA base alignment

DS41_OFFLOAD_HD_INLINE constexpr uint32_t packed_scale_row_bytes(uint32_t blocks) noexcept { return 1u + blocks / 4u; }

inline constexpr uint32_t kPackedRowBytesW13 = packed_scale_row_bytes(kScaleBlksW13); // 41
inline constexpr uint32_t kPackedRowBytesW2  = packed_scale_row_bytes(kScaleBlksW2);  // 10

// Does this expert width have a compact layout at all? W >= 3 keeps every expert in RAM and has none.
DS41_OFFLOAD_HD_INLINE constexpr bool has_compact_slots(int inter_per_rank) noexcept {
    return inter_per_rank == kInter1 || inter_per_rank == kInter2;
}

// The compact slot of one expert width, next to the raw blob it is packed from.
struct CompactSlotLayout {
    OffloadBlobOffsets raw{};
    uint32_t w2_split     = 0u;   // packed rows per S2 row: 1 (W=2), 2 (W=1). 0: this width has no compact slots
    uint32_t rows_w13     = 0u;   // packed rows in S1 and in S3
    uint32_t rows_w2      = 0u;   // packed rows in S2
    uint64_t off_w1       = 0ULL;
    uint64_t off_w3       = 0ULL;
    uint64_t off_s1       = 0ULL; // start of the scale region
    uint64_t off_s3       = 0ULL;
    uint64_t off_s2       = 0ULL;
    uint64_t off_wide     = 0ULL; // pool of raw wide rows
    uint64_t off_w2       = 0ULL; // end of the scale region and of the first block
    uint32_t pool_bytes   = 0u;
    uint64_t stride_bytes = 0ULL;

    DS41_OFFLOAD_HD constexpr bool     valid() const noexcept { return w2_split != 0u; }
    DS41_OFFLOAD_HD constexpr uint32_t scale_rows() const noexcept { return 2u * rows_w13 + rows_w2; }
    DS41_OFFLOAD_HD constexpr uint64_t scale_bytes() const noexcept { return off_w2 - off_s1; }
};

DS41_OFFLOAD_HD_INLINE constexpr CompactSlotLayout compact_slot_layout(const OffloadBlobOffsets& raw) noexcept {
    CompactSlotLayout l{};
    if (raw.hidden != kHiddenSize || !has_compact_slots(raw.inter_per_rank)) return l;
    l.raw      = raw;
    l.w2_split = static_cast<uint32_t>(raw.inter_per_rank / kInter2);
    l.rows_w13 = static_cast<uint32_t>(raw.inter_per_rank);
    l.rows_w2  = static_cast<uint32_t>(raw.hidden) * l.w2_split;
    l.off_w1   = raw.off_w1;
    l.off_w3   = raw.off_w3; // W1 and W3 keep their raw offsets, so they copy as one block
    l.off_s1   = l.off_w3 + raw.w3_bytes;
    l.off_s3   = l.off_s1 + offload_align_up(static_cast<uint64_t>(l.rows_w13) * kPackedRowBytesW13, kSlotPartAlign);
    l.off_s2   = l.off_s3 + offload_align_up(static_cast<uint64_t>(l.rows_w13) * kPackedRowBytesW13, kSlotPartAlign);
    l.off_wide = l.off_s2 + offload_align_up(static_cast<uint64_t>(l.rows_w2) * kPackedRowBytesW2, kSlotPartAlign);
    // The wide rows of the real 1214 experts need at most 47,196 B at W=2 and 94,104 B at W=1 (both L39 E7). The pool
    // holds at least 52 KiB or 108 KiB and ends at a page.
    const uint64_t pool_min = (l.w2_split == 1u ? 52ULL : 108ULL) * 1024ULL;
    l.off_w2       = offload_align_up(l.off_wide + pool_min, kOffloadPageBytes);
    l.pool_bytes   = static_cast<uint32_t>(l.off_w2 - l.off_wide);
    l.stride_bytes = l.off_w2 + raw.w2_bytes;
    return l;
}

DS41_OFFLOAD_HD_INLINE constexpr CompactSlotLayout compact_slot_layout(int inter_per_rank) noexcept {
    return compact_slot_layout(make_offload_blob_offsets(inter_per_rank));
}

static_assert(kInter1 == 2 * kInter2);

// One expert as the file, the staging ring, the read-ahead slots and the prefill banks hold it. The strides of the four
// full-width forms differ, so the stride of a file names its form.
struct ExpertBlobForm {
    uint64_t slot_bytes      = 0ULL; // 0: unknown stride (small test packs), read as a whole
    uint64_t w13_block_bytes = 0ULL; // first block: W1 and W3 with all that computing them needs
    uint64_t w2_block_bytes  = 0ULL; // second block, right behind it
    bool     compact         = false;

    DS41_OFFLOAD_HD constexpr bool valid() const noexcept { return slot_bytes != 0ULL; }
};

DS41_OFFLOAD_HD_INLINE constexpr ExpertBlobForm expert_blob_form(uint64_t slot_bytes) noexcept {
    for (int inter = kInter1; inter >= kInter2; inter /= 2) {
        const CompactSlotLayout l = compact_slot_layout(inter);
        if (slot_bytes == l.raw.slot_bytes) return {slot_bytes, l.raw.w13_block_bytes, l.raw.w2_block_bytes, false};
        if (slot_bytes == l.stride_bytes) return {slot_bytes, l.off_w2, l.raw.w2_bytes, true};
    }
    return {};
}

// Geometry (from the builder above) plus the runtime defaults of one world size.
//
// default_avg_cap is what the library plans with when DS41_TP2_AVG_CAP is not set. scripts/cluster_start.sh and
// cluster<N>.conf.example set DS41_TP2_AVG_CAP themselves: a deployment choice for a tuned node, not a second default.
struct NvmeOffloadSpec : OffloadBlobOffsets {
    bool     active                = false; // true iff W in {1, 2}
    int      world_size            = 0;
    uint32_t min_layer_cap         = 0u;    // 72 (W=1), 192 (W=2), 384 (W=3,4)
    uint32_t default_avg_cap       = 0u;    // 130 (W=1), 267 (W=2), 384 (W=3,4)
    uint32_t default_staging_slots = 0u;    // 32 (W=1: 576 MiB), 64 (W=2: 576 MiB)
    int      default_prefill_chunk = 16384;
    bool     default_offload_embed = false; // DS41_OFFLOAD_EMBED when unset: on (W=1), opt-in (W=2)
    uint32_t engram_floor_mib      = 0u;    // DS41_ENGRAM_SAFETY_FLOOR_MIB when unset; 0 = default of the RAM-only worlds

    // By value: callers use it on a temporary spec, where a reference would dangle.
    DS41_OFFLOAD_HD constexpr OffloadBlobOffsets blob_offsets() const noexcept { return *this; }

    DS41_OFFLOAD_HD static constexpr NvmeOffloadSpec for_world(int W) noexcept {
        NvmeOffloadSpec s{};
        s.world_size = W;
        if (W == 3 || W == 4) {
            s.min_layer_cap         = static_cast<uint32_t>(kNumRoutedExperts);
            s.default_avg_cap       = static_cast<uint32_t>(kNumRoutedExperts);
            s.default_prefill_chunk = 16384;
            return s;
        }
        if (!uses_nvme_offload(W)) {
            return s;
        }

        static_cast<OffloadBlobOffsets&>(s) = make_offload_blob_offsets(W == 1 ? kInter1 : kInter2);
        s.active = true;
        // The resident experts take nearly all RAM on purpose. The 9 GiB that W >= 3 keeps free before it sizes the
        // Engram cache are never left here, and the cache came out as 0 MiB.
        s.engram_floor_mib = 3072u;

        if (W == 1) {
            s.min_layer_cap         = 72u;   // M <= 12 x top-6
            s.default_avg_cap       = 130u;  // ~33.9% residency on 121.6 GiB GB10
            s.default_staging_slots = 32u;   // 32 x 18 MiB = 576 MiB
            s.default_prefill_chunk = 16384; // every chunk reads the cold experts again: 8192 halves the speed
            s.default_offload_embed = true;  // Frees 1,102.5 MiB (ds41_embed_nvme_cache.hpp)
        } else {
            s.min_layer_cap         = 192u;  // M <= 32 x top-6
            s.default_avg_cap       = 267u;  // ~69.5% residency on 2x GB10
            s.default_staging_slots = 64u;   // 64 x 9 MiB = 576 MiB
            s.default_prefill_chunk = 16384;
        }
        return s;
    }
};

// Compile-time verification of W=1 (18 MiB, 96+48 mod-8) and W=2 (9 MiB, 48+24 mod-8) invariants.
namespace offload_checks {
inline constexpr NvmeOffloadSpec kW1 = NvmeOffloadSpec::for_world(1);
inline constexpr NvmeOffloadSpec kW2 = NvmeOffloadSpec::for_world(2);
inline constexpr NvmeOffloadSpec kW3 = NvmeOffloadSpec::for_world(3);
inline constexpr NvmeOffloadSpec kW4 = NvmeOffloadSpec::for_world(4);

static_assert(kW1.active && kW1.inter_per_rank == 2304);
static_assert(kW1.w1_bytes == 5898240ULL && kW1.w3_bytes == 5898240ULL && kW1.w2_bytes == 5898240ULL);
static_assert(kW1.s1_bytes == 368640ULL && kW1.s3_bytes == 368640ULL && kW1.s2_bytes == 368640ULL);
static_assert(kW1.off_w1 == 0ULL && kW1.off_w3 == 5898240ULL && kW1.off_s1 == 11796480ULL &&
              kW1.off_s3 == 12165120ULL && kW1.w13_pad_bytes == 49152ULL &&
              kW1.w13_block_bytes == 12582912ULL && kW1.off_w2 == 12582912ULL &&
              kW1.off_s2 == 18481152ULL && kW1.payload_bytes == 18849792ULL &&
              kW1.w2_block_bytes == 6291456ULL && kW1.tail_pad_bytes == 24576ULL &&
              kW1.slot_bytes == 18874368ULL);
static_assert(kW1.mdts_w13_chunks == 96u && kW1.mdts_w2_chunks == 48u && kW1.mdts_total_chunks == 144u);
static_assert((kW1.mdts_w13_chunks % kOffloadIrqModulus) == 0u &&
              (kW1.mdts_w2_chunks % kOffloadIrqModulus) == 0u &&
              (kW1.mdts_total_chunks % kOffloadIrqModulus) == 0u);
static_assert((kW1.off_w1 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW1.off_w3 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW1.off_w2 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW1.off_s1 % kOffloadPageBytes) == 0ULL &&
              (kW1.off_s3 % kOffloadPageBytes) == 0ULL &&
              (kW1.off_s2 % kOffloadPageBytes) == 0ULL);
static_assert(kW1.min_layer_cap == 72u && kW1.default_avg_cap == 130u && kW1.default_prefill_chunk == 16384);
static_assert(kW1.engram_floor_mib == 3072u && kW2.engram_floor_mib == 3072u && kW3.engram_floor_mib == 0u &&
              kW4.engram_floor_mib == 0u);
static_assert(kW1.default_offload_embed && !kW2.default_offload_embed && !kW3.default_offload_embed &&
              !kW4.default_offload_embed);

static_assert(kW2.active && kW2.inter_per_rank == 1152);
static_assert(kW2.w1_bytes == 2949120ULL && kW2.w3_bytes == 2949120ULL && kW2.w2_bytes == 2949120ULL);
static_assert(kW2.s1_bytes == 184320ULL && kW2.s3_bytes == 184320ULL && kW2.s2_bytes == 184320ULL);
static_assert(kW2.off_w1 == 0ULL && kW2.off_w3 == 2949120ULL && kW2.off_s1 == 5898240ULL &&
              kW2.off_s3 == 6082560ULL && kW2.w13_pad_bytes == 24576ULL &&
              kW2.w13_block_bytes == 6291456ULL && kW2.off_w2 == 6291456ULL &&
              kW2.off_s2 == 9240576ULL && kW2.payload_bytes == 9424896ULL &&
              kW2.w2_block_bytes == 3145728ULL && kW2.tail_pad_bytes == 12288ULL &&
              kW2.slot_bytes == 9437184ULL);
static_assert(kW2.mdts_w13_chunks == 48u && kW2.mdts_w2_chunks == 24u && kW2.mdts_total_chunks == 72u);
static_assert((kW2.mdts_w13_chunks % kOffloadIrqModulus) == 0u &&
              (kW2.mdts_w2_chunks % kOffloadIrqModulus) == 0u &&
              (kW2.mdts_total_chunks % kOffloadIrqModulus) == 0u);
static_assert((kW2.off_w1 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW2.off_w3 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW2.off_w2 % kOffloadTmaAlignBytes) == 0ULL &&
              (kW2.off_s1 % kOffloadPageBytes) == 0ULL &&
              (kW2.off_s3 % kOffloadPageBytes) == 0ULL &&
              (kW2.off_s2 % kOffloadPageBytes) == 0ULL);
static_assert(kW2.min_layer_cap == 192u && kW2.default_avg_cap == 267u && kW2.default_prefill_chunk == 16384);

static_assert(kW1.slab_layout().split_slots == 56u && kW1.slab_layout().slabs_per_layer == 7u &&
              kW1.slab_layout().max_slab_bytes == kOffloadSlabCapBytes);
static_assert(kW2.slab_layout().split_slots == 112u && kW2.slab_layout().slabs_per_layer == 4u &&
              kW2.slab_layout().max_slab_bytes == kOffloadSlabCapBytes);
static_assert(offload_blob_offsets_for_slot_bytes(kW1.slot_bytes).off_s2 == kW1.off_s2 &&
              offload_blob_offsets_for_slot_bytes(kW2.slot_bytes).off_s2 == kW2.off_s2 &&
              offload_blob_offsets_for_slot_bytes(kW2.slot_bytes - kOffloadTmaAlignBytes).slot_bytes == 0ULL);

// Compact form: W=1 18,100,224 B = 2,979 + 1,440 pages, W=2 9,048,064 B = 1,489 + 720 pages.
constexpr bool compact_well_formed(const CompactSlotLayout& l) {
    return l.valid() && l.off_w3 == l.raw.w1_bytes && l.off_s1 == l.raw.off_s1 && l.off_w3 % kSlotPartAlign == 0ULL &&
           l.off_s3 % kSlotPartAlign == 0ULL && l.off_s2 % kSlotPartAlign == 0ULL && l.off_wide % kSlotPartAlign == 0ULL &&
           l.off_s1 % kOffloadPageBytes == 0ULL && l.off_w2 % kOffloadPageBytes == 0ULL &&
           l.stride_bytes % kOffloadPageBytes == 0ULL && l.pool_bytes / 4u <= 0xFFFFu; // every pool word has a u16 offset
}
inline constexpr CompactSlotLayout kC1 = compact_slot_layout(kW1);
inline constexpr CompactSlotLayout kC2 = compact_slot_layout(kW2);
static_assert(kScaleBlksW13 % 4u == 0u && kScaleBlksW2 % 4u == 0u, "a packed row holds whole delta bytes");
static_assert(kPackedRowBytesW13 == 41u && kPackedRowBytesW2 == 10u);
static_assert(compact_well_formed(kC1) && compact_well_formed(kC2));
static_assert(kC1.stride_bytes == 18100224ULL && kC1.off_w2 == 12201984ULL && kC1.off_wide == 12087808ULL &&
              kC1.pool_bytes == 114176u && kC1.scale_rows() == 14848u);
static_assert(kC2.stride_bytes == 9048064ULL && kC2.off_w2 == 6098944ULL && kC2.off_wide == 6043904ULL &&
              kC2.pool_bytes == 55040u && kC2.scale_rows() == 7424u);
static_assert(!compact_slot_layout(768).valid() && !compact_slot_layout(576).valid());
static_assert(!expert_blob_form(kW1.slot_bytes).compact && expert_blob_form(kW1.slot_bytes).w13_block_bytes == kW1.off_w2 &&
              !expert_blob_form(kW2.slot_bytes).compact && expert_blob_form(kW2.slot_bytes).w2_block_bytes == 3145728ULL &&
              expert_blob_form(kC1.stride_bytes).compact && expert_blob_form(kC1.stride_bytes).w2_block_bytes == 5898240ULL &&
              expert_blob_form(kC2.stride_bytes).compact && expert_blob_form(kC2.stride_bytes).w13_block_bytes == kC2.off_w2 &&
              !expert_blob_form(kOffloadMod8BlockBytes).valid());

static_assert(!kW3.active && kW3.slot_bytes == 0ULL && kW3.min_layer_cap == 384u && kW3.default_prefill_chunk == 16384);
static_assert(!kW4.active && kW4.slot_bytes == 0ULL && kW4.min_layer_cap == 384u && kW4.default_prefill_chunk == 16384);
} // namespace offload_checks

} // namespace ds41::tp

#undef DS41_OFFLOAD_HD
#undef DS41_OFFLOAD_HD_INLINE
