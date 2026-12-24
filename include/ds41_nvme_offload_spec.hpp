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
//       default_prefill_chunk = 8192
//   - W = 2 (I_rank = 1152):  9.000 MiB Role-Major DS41EXPB stride
//       W13 block =  6.000 MiB (48 x 128 KiB =  6 x 8 mod-8 SQEs)
//       W2  block =  3.000 MiB (24 x 128 KiB =  3 x 8 mod-8 SQEs)
//       min_layer_cap = 192 (M <= 32 x top-6), default_avg_cap = 267,
//       default_prefill_chunk = 16384
//   - W >= 3: inactive (all 40L x 384 experts stay RAM-resident).
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define DS41_OFFLOAD_HD __host__ __device__
#else
#define DS41_OFFLOAD_HD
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

// Role-major geometry of a full-width slot, looked up by its stride (18 MiB or 9 MiB). Any other stride, such as a
// compact hot slot or a small test pack, has no split: slot_bytes is 0 and the reader must fetch the whole blob.
DS41_OFFLOAD_HD constexpr OffloadBlobOffsets offload_blob_offsets_for_slot_bytes(uint64_t slot_bytes) noexcept {
    const OffloadBlobOffsets w1 = make_offload_blob_offsets(kInter1);
    const OffloadBlobOffsets w2 = make_offload_blob_offsets(kInter2);
    return slot_bytes == w1.slot_bytes ? w1 : slot_bytes == w2.slot_bytes ? w2 : OffloadBlobOffsets{};
}

// Geometry (from the builder above) plus the runtime defaults of one world size.
//
// default_avg_cap is what the library plans with when DS41_TP2_AVG_CAP is not set. scripts/cluster_start.sh and
// cluster<N>.conf.example set DS41_TP2_AVG_CAP themselves: a deployment choice for a tuned node, not a second default.
struct NvmeOffloadSpec : OffloadBlobOffsets {
    bool     active                  = false; // true iff W in {1, 2}
    int      world_size              = 0;
    uint64_t compact_slot_bytes      = 0ULL;  // 64 KiB-aligned SCALE_HYB hot slot
    uint64_t compact_slot_ceil_bytes = 0ULL;  // Zero-overflow 2-bit worst-case ceiling
    uint32_t min_layer_cap           = 0u;    // 72 (W=1), 192 (W=2), 384 (W=3,4)
    uint32_t default_avg_cap         = 0u;    // 130 (W=1), 267 (W=2), 384 (W=3,4)
    uint32_t default_staging_slots   = 0u;    // 32 (W=1: 576 MiB), 64 (W=2: 576 MiB)
    int      default_prefill_chunk   = 16384; // 8192 (W=1), 16384 (W>=2)

    DS41_OFFLOAD_HD constexpr const OffloadBlobOffsets& blob_offsets() const noexcept { return *this; }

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

        const uint64_t h       = static_cast<uint64_t>(s.hidden);
        const uint64_t iu      = static_cast<uint64_t>(s.inter_per_rank);
        const uint64_t nibbles = s.w1_bytes + s.w3_bytes + s.w2_bytes;
        // Worst-case 2-bit hybrid scales: 2 * I * (2 + H/128) + H * (2 + I/128)
        const uint64_t hyb_ceil_scales =
            2ULL * iu * (2ULL + (h / 32ULL + 3ULL) / 4ULL) +
            h * (2ULL + (iu / 32ULL + 3ULL) / 4ULL);
        s.compact_slot_ceil_bytes = offload_align_up(nibbles + hyb_ceil_scales, kOffloadTmaAlignBytes);
        s.compact_slot_bytes      = (W == 1) ? (274ULL * kOffloadTmaAlignBytes)  // 17.125 MiB
                                             : (137ULL * kOffloadTmaAlignBytes); //  8.5625 MiB

        if (W == 1) {
            s.min_layer_cap         = 72u;   // M <= 12 x top-6
            s.default_avg_cap       = 130u;  // ~33.9% residency on 121.6 GiB GB10
            s.default_staging_slots = 32u;   // 32 x 18 MiB = 576 MiB
            s.default_prefill_chunk = 8192;  // Reclaims ~2.90 GiB scratch on H_local=64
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
static_assert(kW1.min_layer_cap == 72u && kW1.default_avg_cap == 130u && kW1.default_prefill_chunk == 8192);
static_assert(kW1.compact_slot_bytes == 17956864ULL && kW1.compact_slot_ceil_bytes == 18022400ULL);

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
static_assert(kW2.compact_slot_bytes == 8978432ULL);

static_assert(kW1.slab_layout().split_slots == 56u && kW1.slab_layout().slabs_per_layer == 7u &&
              kW1.slab_layout().max_slab_bytes == kOffloadSlabCapBytes);
static_assert(kW2.slab_layout().split_slots == 112u && kW2.slab_layout().slabs_per_layer == 4u &&
              kW2.slab_layout().max_slab_bytes == kOffloadSlabCapBytes);
static_assert(offload_blob_offsets_for_slot_bytes(kW1.slot_bytes).off_s2 == kW1.off_s2 &&
              offload_blob_offsets_for_slot_bytes(kW2.slot_bytes).off_s2 == kW2.off_s2 &&
              offload_blob_offsets_for_slot_bytes(kW1.compact_slot_bytes).slot_bytes == 0ULL);

static_assert(!kW3.active && kW3.slot_bytes == 0ULL && kW3.min_layer_cap == 384u && kW3.default_prefill_chunk == 16384);
static_assert(!kW4.active && kW4.slot_bytes == 0ULL && kW4.min_layer_cap == 384u && kW4.default_prefill_chunk == 16384);
} // namespace offload_checks

} // namespace ds41::tp

#undef DS41_OFFLOAD_HD
