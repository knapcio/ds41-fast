#pragma once

// ============================================================================
// include/ds41_tp2_experts_format.hpp — Canonical Single Source of Truth for
//   `rank{r}.experts.bin` (`DS41EXPB` v1)
//
// Matches `pack/pack_model_1214.py` (`SplitExpertsBinWriter`) byte-for-byte:
//   - 256-byte little-endian `Ds41ExpbHeader`:
//       magic="DS41EXPB", ver=1, rank, world_size, flags (bit0=SORTED, bit1=ROLE_MAJOR, bit2=COMPACT),
//       num_layers, experts_per_layer, hidden_size=5120, inter_rank=1152,
//       blob_stride_bytes=9,437,184 (9.000 MiB = 72 x 128 KiB mod-8 MDTS),
//       payload_bytes=9,424,896 (Role-Major: [w1, w3, s1, s3, 24 KiB pad | w2, s2], 12 KiB tail pad),
//       sub-offsets [w1, w3, w2, s1, s3, s2],
//       table_offset=256, data_offset=align_up(256 + N*64, 131072),
//       total_file_bytes, checkpoint_sha256[32], order_sha256[32], reserved[64].
//   - With the flag COMPACT a blob is a compact slot (`compact_slot_layout`, packed scales): [w1, w3, s1, s3, s2, wide
//     rows | w2], 9,048,064 B at W=2 and 18,100,224 B at W=1. Stride and payload_bytes are the same: there is no padding.
//     An engine that does not know the flag refuses the file.
//   - N x 64-byte `Ds41ExpbEntry` table at byte 256:
//       (layer_id, expert_id, disk_slot, flags, byte_offset, payload_bytes,
//        sha256[32] computed over exact `payload_bytes`, with zero tail pad).
//   - `Ds41ExpbIndex` exposes `disk_slot_of[L][eid]`, `eid_of_disk_slot[L][slot]`,
//     and `byte_offset_of[L][eid]` for both `PackVmmLoader` and the NVMe offload
//     runtime / prefill sweep controllers.
//
// Security & fail-closed invariants:
//   - Strict checked 64-bit arithmetic (zero unsigned wraparound).
//   - Hard 16 MiB cap on table_bytes & data_offset enforced BEFORE allocation.
//   - Opens with `O_NOFOLLOW | O_CLOEXEC` and verifies `fstat` `S_ISREG`.
//   - Atomic writes use PID-unique temp files with `O_CREAT | O_EXCL | O_NOFOLLOW`
//     (zero predictable `.tmp` symlink clobber).
//   - Boot SHA-256 verification checks exact `payload_bytes` SHA-256 AND
//     verifies every tail-padding byte in `[payload_bytes, blob_stride)` is 0x00.
// ============================================================================

#include "ds41_config.h"
#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// Canonical DS41EXPB v1 Constants & 9.000 MiB Raw-UE8M0 Expert Blob Geometry
// ============================================================================

inline constexpr char     kExpbMagic[8]           = {'D', 'S', '4', '1', 'E', 'X', 'P', 'B'};
inline constexpr uint32_t kExpbVersion            = 1u;
inline constexpr uint32_t kExpbFlagSorted         = 1u << 0;
inline constexpr uint32_t kExpbFlagRoleMajor      = 1u << 1; // Role-Major [W1, W3, S1, S3, pad | W2, S2, pad]
inline constexpr uint32_t kExpbFlagCompact        = 1u << 2; // blobs are compact slots, `ds41_tp2_compact_slot.hpp`
inline constexpr uint32_t kExpbValidFlagsMask     = kExpbFlagSorted | kExpbFlagRoleMajor | kExpbFlagCompact;
inline constexpr uint32_t kExpbAnyRank            = 0xFFFFFFFFu;
inline constexpr uint16_t kExpbInvalidSlot        = 0xFFFFu;

inline constexpr uint32_t kExpbMaxLayers          = static_cast<uint32_t>(ds41::kNumLayers);        // 40
inline constexpr uint32_t kExpbMaxExperts         = static_cast<uint32_t>(ds41::kNumRoutedExperts); // 384
inline constexpr uint32_t kExpbTp2HiddenSize      = static_cast<uint32_t>(ds41::kHiddenSize);       // 5120
inline constexpr uint32_t kExpbTp2InterRank       = static_cast<uint32_t>(ds41::kMoeInterSize) / 2u; // 1152

inline constexpr uint32_t kExpbPageBytes          = 4096u;
inline constexpr uint32_t kExpbTmaAlignBytes      = 65536u;
inline constexpr uint32_t kExpbMdtsBytes          = 131072u;           // 128 KiB NVMe MDTS
inline constexpr uint32_t kExpbIrqModulus         = 8u;                // mod-8 IRQ coalescing
inline constexpr uint64_t kExpbMod8BlockBytes     = 8ULL * kExpbMdtsBytes; // 1,048,576 B (1 MiB)

// Exact TP=2 raw-UE8M0 Role-Major W13/W2 expert blob layout (H=5120, I_rank=1152):
//   W13 block (6.000 MiB = 48 x 128 KiB = 6 x 8 SQEs): [W1, W3, S1, S3, 24 KiB zero pad]
//   W2  block (3.000 MiB = 24 x 128 KiB = 3 x 8 SQEs): [W2, S2, 12 KiB zero tail pad]
inline constexpr ds41::tp::OffloadBlobOffsets kExpbTp2Geometry =
    ds41::tp::make_offload_blob_offsets(static_cast<int>(kExpbTp2InterRank));
inline constexpr uint64_t kExpbTp2W1Bytes         = kExpbTp2Geometry.w1_bytes;        // [1152, 2560] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpbTp2W3Bytes         = kExpbTp2Geometry.w3_bytes;        // [1152, 2560] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpbTp2W2Bytes         = kExpbTp2Geometry.w2_bytes;        // [5120,  576] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpbTp2S1Bytes         = kExpbTp2Geometry.s1_bytes;        // [1152,  160] UE8M0 (45 * 4 KiB)
inline constexpr uint64_t kExpbTp2S3Bytes         = kExpbTp2Geometry.s3_bytes;        // [1152,  160] UE8M0 (45 * 4 KiB)
inline constexpr uint64_t kExpbTp2S2Bytes         = kExpbTp2Geometry.s2_bytes;        // [5120,   36] UE8M0 (45 * 4 KiB)

inline constexpr uint64_t kExpbTp2OffW1Weight     = kExpbTp2Geometry.off_w1;          // 0
inline constexpr uint64_t kExpbTp2OffW3Weight     = kExpbTp2Geometry.off_w3;          // 2,949,120 (64 KiB TMA)
inline constexpr uint64_t kExpbTp2OffW1Scale      = kExpbTp2Geometry.off_s1;          // 5,898,240 (64 KiB / 4 KiB)
inline constexpr uint64_t kExpbTp2OffW3Scale      = kExpbTp2Geometry.off_s3;          // 6,082,560 (4 KiB)
inline constexpr uint64_t kExpbTp2W13RawBytes     = kExpbTp2Geometry.w13_raw_bytes;   // 6,266,880
inline constexpr uint64_t kExpbTp2W13BlockBytes   = kExpbTp2Geometry.w13_block_bytes; // 6,291,456 (6.000 MiB = 48 x 128 KiB)
inline constexpr uint64_t kExpbTp2W13PadBytes     = kExpbTp2Geometry.w13_pad_bytes;   // 24,576 (24 KiB zero pad)
inline constexpr uint64_t kExpbTp2OffW2Weight     = kExpbTp2Geometry.off_w2;          // 6,291,456 (1 MiB / 64 KiB TMA)
inline constexpr uint64_t kExpbTp2OffW2Scale      = kExpbTp2Geometry.off_s2;          // 9,240,576 (64 KiB / 4 KiB)
inline constexpr uint64_t kExpbTp2PayloadBytes    = kExpbTp2Geometry.payload_bytes;   // 9,424,896 (W13 + 24 KiB pad + W2 + S2)
inline constexpr uint64_t kExpbTp2W2BlockBytes    = kExpbTp2Geometry.w2_block_bytes;  // 3,145,728 (3.000 MiB = 24 x 128 KiB)
inline constexpr uint64_t kExpbTp2BlobStrideBytes = kExpbTp2Geometry.slot_bytes;      // 9,437,184 (9.000 MiB = 72 x 128 KiB)
inline constexpr uint64_t kExpbTp2TailPadBytes    = kExpbTp2Geometry.tail_pad_bytes;  // 12,288 (12 KiB zero pad)

inline constexpr uint64_t kExpbHeaderBytes        = 256ULL;
inline constexpr uint64_t kExpbEntryBytes         = 64ULL;
inline constexpr uint64_t kExpbMaxTableBytes      = 16ULL << 20; // 16 MiB pre-allocation cap (kills sparse-file DoS!)
inline constexpr uint64_t kExpbMaxDataOffset      = 16ULL << 20; // 16 MiB cap (canonical 40x384 data_offset = 1 MiB)
inline constexpr uint64_t kExpbMaxBlobStrideBytes = 64ULL << 20; // 64 MiB sanity cap per expert blob

static_assert(kExpbTp2OffW1Weight == 0ULL && kExpbTp2OffW3Weight == 2949120ULL &&
              kExpbTp2OffW1Scale == 5898240ULL && kExpbTp2OffW3Scale == 6082560ULL &&
              kExpbTp2OffW2Weight == 6291456ULL && kExpbTp2OffW2Scale == 9240576ULL,
              "Canonical TP=2 Role-Major sub-offsets mismatch");
static_assert(kExpbTp2W13PadBytes == 24576ULL, "Canonical TP=2 W13 inter-pad must be 24,576 B");
static_assert(kExpbTp2PayloadBytes == 9424896ULL, "Canonical TP=2 Role-Major payload must be 9,424,896 B");
static_assert(kExpbTp2BlobStrideBytes == 9437184ULL, "Canonical TP=2 expert stride must be 9,437,184 B (9.000 MiB)");
static_assert(kExpbTp2TailPadBytes == 12288ULL, "Canonical TP=2 tail pad must be 12,288 B");
static_assert(kExpbTp2W13BlockBytes + kExpbTp2W2BlockBytes == kExpbTp2BlobStrideBytes,
              "Role-Major W13 (6 MiB) + W2 (3 MiB) must equal 9 MiB stride");
static_assert(kExpbTp2OffW2Weight % kExpbMod8BlockBytes == 0ULL,
              "W2 role block must start on an exact 1 MiB (8 x 128 KiB mod-8) boundary");
static_assert(kExpbTp2OffW1Weight % kExpbTmaAlignBytes == 0ULL &&
              kExpbTp2OffW3Weight % kExpbTmaAlignBytes == 0ULL &&
              kExpbTp2OffW2Weight % kExpbTmaAlignBytes == 0ULL,
              "All MXFP4 weight sub-tensors must be 64 KiB TMA-aligned");
static_assert(kExpbTp2OffW1Scale % kExpbPageBytes == 0ULL &&
              kExpbTp2OffW3Scale % kExpbPageBytes == 0ULL &&
              kExpbTp2OffW2Scale % kExpbPageBytes == 0ULL,
              "All UE8M0 scale sub-tensors must be 4 KiB aligned");

// ============================================================================
// Exact Packed On-Disk Structs (Mirror pack/pack_model_1214.py Byte-for-Byte)
// ============================================================================

#pragma pack(push, 1)
struct Ds41ExpbHeader {
    char     magic[8];             //   0..7   "DS41EXPB"
    uint32_t version;              //   8..11  1
    uint32_t rank;                 //  12..15  TP rank [0..world_size-1]
    uint32_t world_size;           //  16..19  TP world size (2 for TP=2)
    uint32_t flags;                //  20..23  bit0 = kExpbFlagSorted, bit1 = kExpbFlagRoleMajor, bit2 = kExpbFlagCompact
    uint32_t num_layers;           //  24..27  number of MoE layers in file (40)
    uint32_t experts_per_layer;    //  28..31  routed experts per layer (384)
    uint32_t hidden_size;          //  32..35  5120
    uint32_t inter_rank;           //  36..39  1152 (TP=2)
    uint64_t blob_stride_bytes;    //  40..47  9,437,184 (9.000 MiB)
    uint64_t payload_bytes;        //  48..55  9,424,896 (Role-Major W13+pad+W2+S2)
    uint64_t off_w1_weight;        //  56..63  0
    uint64_t off_w3_weight;        //  64..71  2,949,120
    uint64_t off_w2_weight;        //  72..79  6,291,456 (6.000 MiB)
    uint64_t off_w1_scale;         //  80..87  5,898,240
    uint64_t off_w3_scale;         //  88..95  6,082,560
    uint64_t off_w2_scale;         //  96..103 9,240,576
    uint64_t table_offset;         // 104..111 256
    uint64_t data_offset;          // 112..119 align_up(256 + N*64, 131072) = 1,048,576 for 40x384
    uint64_t total_file_bytes;     // 120..127 data_offset + N * blob_stride_bytes
    uint8_t  checkpoint_sha256[32];// 128..159 SHA-256 of model.safetensors.index.json
    uint8_t  order_sha256[32];     // 160..191 SHA-256 of per-layer (u32 lid, u32 eid[0..E-1])
    uint8_t  reserved[64];         // 192..255 zero-filled in v1
};

struct Ds41ExpbEntry {
    uint32_t layer_id;             //  0..3
    uint32_t expert_id;            //  4..7
    uint32_t disk_slot;            //  8..11
    uint32_t flags;                // 12..15  0 in v1
    uint64_t byte_offset;          // 16..23  data_offset + gidx * blob_stride_bytes
    uint64_t payload_bytes;        // 24..31  hdr.payload_bytes
    uint8_t  sha256[32];           // 32..63  SHA-256 over [byte_offset, byte_offset + payload_bytes)
};
#pragma pack(pop)

static_assert(sizeof(Ds41ExpbHeader) == kExpbHeaderBytes, "Ds41ExpbHeader must be 256 bytes");
static_assert(sizeof(Ds41ExpbEntry) == kExpbEntryBytes, "Ds41ExpbEntry must be 64 bytes");
static_assert(std::is_trivially_copyable_v<Ds41ExpbHeader>, "Ds41ExpbHeader must be trivially copyable");
static_assert(std::is_trivially_copyable_v<Ds41ExpbEntry>, "Ds41ExpbEntry must be trivially copyable");
static_assert(offsetof(Ds41ExpbHeader, version)           == 8u,   "version offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, rank)              == 12u,  "rank offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, world_size)        == 16u,  "world_size offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, flags)             == 20u,  "flags offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, num_layers)        == 24u,  "num_layers offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, experts_per_layer) == 28u,  "experts_per_layer offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, hidden_size)       == 32u,  "hidden_size offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, inter_rank)        == 36u,  "inter_rank offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, blob_stride_bytes) == 40u,  "blob_stride_bytes offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, payload_bytes)     == 48u,  "payload_bytes offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w1_weight)     == 56u,  "off_w1_weight offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w3_weight)     == 64u,  "off_w3_weight offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w2_weight)     == 72u,  "off_w2_weight offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w1_scale)      == 80u,  "off_w1_scale offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w3_scale)      == 88u,  "off_w3_scale offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, off_w2_scale)      == 96u,  "off_w2_scale offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, table_offset)      == 104u, "table_offset offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, data_offset)       == 112u, "data_offset offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, total_file_bytes)  == 120u, "total_file_bytes offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, checkpoint_sha256) == 128u, "checkpoint_sha256 offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, order_sha256)      == 160u, "order_sha256 offset mismatch");
static_assert(offsetof(Ds41ExpbHeader, reserved)          == 192u, "reserved offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  layer_id)          == 0u,   "entry.layer_id offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  expert_id)         == 4u,   "entry.expert_id offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  disk_slot)         == 8u,   "entry.disk_slot offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  flags)             == 12u,  "entry.flags offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  byte_offset)       == 16u,  "entry.byte_offset offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  payload_bytes)     == 24u,  "entry.payload_bytes offset mismatch");
static_assert(offsetof(Ds41ExpbEntry,  sha256)            == 32u,  "entry.sha256 offset mismatch");

// ============================================================================
// Checked 64-Bit Arithmetic & Internal FIPS 180-4 SHA-256
// ============================================================================

namespace expb_detail {

inline constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) return false;
    out = a * b;
    return true;
}

inline constexpr bool checked_align_up_u64(uint64_t v, uint64_t align, uint64_t& out) noexcept {
    if (align == 0ULL) return false;
    const uint64_t rem = v % align;
    if (rem == 0ULL) {
        out = v;
        return true;
    }
    return checked_add_u64(v, align - rem, out);
}

struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0ULL;
    uint8_t  buf[64]{};
    size_t   buflen = 0u;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24u) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8u)  |
                   (static_cast<uint32_t>(block[4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u)  ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0  = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        size_t i = 0u;
        if (buflen > 0u) {
            while (i < len && buflen < 64u) buf[buflen++] = data[i++];
            if (buflen == 64u) {
                transform(buf);
                bitlen += 512ULL;
                buflen = 0u;
            }
        }
        while (i + 64u <= len) {
            transform(data + i);
            bitlen += 512ULL;
            i += 64u;
        }
        while (i < len) buf[buflen++] = data[i++];
    }

    void update_le32(uint32_t v) noexcept {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8u) & 0xFFu),
            static_cast<uint8_t>((v >> 16u) & 0xFFu),
            static_cast<uint8_t>((v >> 24u) & 0xFFu),
        };
        update(b, 4u);
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0u;
            transform(buf);
            buflen = 0u;
        }
        while (buflen < 56u) buf[buflen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8u)  & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>((state[i] >> 0u)  & 0xFFu);
        }
    }
};

inline bool pread_exact(int fd, void* dst, size_t len, uint64_t off) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline bool write_exact(int fd, const void* src, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline bool all_bytes_zero(const uint8_t* p, size_t len) noexcept {
    size_t i = 0u;
    while (i + sizeof(uint64_t) <= len) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, sizeof(uint64_t));
        if (w != 0ULL) return false;
        i += sizeof(uint64_t);
    }
    while (i < len) {
        if (p[i] != 0u) return false;
        ++i;
    }
    return true;
}

inline void fsync_parent_dir(const std::string& path) noexcept {
    const size_t slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos)
                                ? std::string(".")
                                : (slash == 0u ? std::string("/") : path.substr(0u, slash));
    int dflags = O_RDONLY;
#if defined(O_DIRECTORY)
    dflags |= O_DIRECTORY;
#endif
#if defined(O_CLOEXEC)
    dflags |= O_CLOEXEC;
#endif
    const int dfd = ::open(dir.c_str(), dflags);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

struct AlignedBuf {
    void* ptr = nullptr;
    ~AlignedBuf() { reset(); }
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    bool alloc(size_t align, size_t bytes) noexcept {
        reset();
        if (bytes == 0u) return true;
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0 || !p) return false;
        ptr = p;
        return true;
    }
    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

// Creates a unique PID-based temp file in the destination directory with O_EXCL | O_NOFOLLOW | O_CLOEXEC.
// Prevents predictable `.tmp` symlink clobber attacks.
inline int open_unique_temp_file_excl(const std::string& target_path, std::string& out_tmp_path) {
    static std::atomic<uint64_t> g_seq{0ULL};
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());

    int flags = O_WRONLY | O_CREAT | O_EXCL;
#if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#endif
#if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
#endif

    for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
        const uint64_t seq = g_seq.fetch_add(1ULL, std::memory_order_relaxed);
        char suffix[96];
        std::snprintf(suffix, sizeof(suffix), ".tmp.%lu.%llu.%llx",
                      pid,
                      static_cast<unsigned long long>(seq),
                      static_cast<unsigned long long>(ts ^ (uint64_t(attempt) * 0x9E3779B97F4A7C15ULL)));
        out_tmp_path = target_path + suffix;
        const int fd = ::open(out_tmp_path.c_str(), flags, 0600);
        if (fd >= 0) return fd;
        if (errno != EEXIST) break;
    }
    out_tmp_path.clear();
    return -1;
}

} // namespace expb_detail

// ============================================================================
// Parsed DS41EXPB v1 Index (Shared by PackVmmLoader, Offload Engine & Proxy)
// ============================================================================

struct Ds41ExpbIndex {
    Ds41ExpbHeader             hdr{};
    std::vector<Ds41ExpbEntry> entries;   // Disk-order table [num_layers * experts_per_layer]
    std::vector<uint32_t>      layer_ids; // Sorted layer IDs present in this file

    // O(1) lookup tables indexed by logical [layer_id][eid] and [layer_id][disk_slot]:
    std::array<std::array<uint16_t, kExpbMaxExperts>, kExpbMaxLayers> disk_slot_of{};
    std::array<std::array<uint16_t, kExpbMaxExperts>, kExpbMaxLayers> eid_of_disk_slot{};
    std::array<std::array<uint64_t, kExpbMaxExperts>, kExpbMaxLayers> byte_offset_of{};
    std::array<uint32_t, kExpbMaxLayers>                              entry_index_base{};
    std::array<bool, kExpbMaxLayers>                                  has_layer{};

    Ds41ExpbIndex() { clear(); }

    void clear() noexcept {
        hdr = Ds41ExpbHeader{};
        entries.clear();
        layer_ids.clear();
        for (uint32_t l = 0u; l < kExpbMaxLayers; ++l) {
            disk_slot_of[l].fill(kExpbInvalidSlot);
            eid_of_disk_slot[l].fill(kExpbInvalidSlot);
            byte_offset_of[l].fill(0ULL);
            entry_index_base[l] = 0xFFFFFFFFu;
            has_layer[l] = false;
        }
    }

    bool valid() const noexcept {
        return !entries.empty() && hdr.version == kExpbVersion &&
               std::memcmp(hdr.magic, kExpbMagic, sizeof(kExpbMagic)) == 0;
    }

    uint16_t disk_slot(uint32_t layer_id, uint16_t eid) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || eid >= hdr.experts_per_layer) {
            return kExpbInvalidSlot;
        }
        return disk_slot_of[layer_id][eid];
    }

    uint16_t expert_id(uint32_t layer_id, uint16_t slot) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || slot >= hdr.experts_per_layer) {
            return kExpbInvalidSlot;
        }
        return eid_of_disk_slot[layer_id][slot];
    }

    uint64_t byte_offset(uint32_t layer_id, uint16_t eid) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || eid >= hdr.experts_per_layer) {
            return 0ULL;
        }
        return byte_offset_of[layer_id][eid];
    }

    const Ds41ExpbEntry* find_entry(uint32_t layer_id, uint16_t eid) const noexcept {
        const uint16_t slot = disk_slot(layer_id, eid);
        if (slot == kExpbInvalidSlot) return nullptr;
        const uint32_t base = entry_index_base[layer_id];
        const size_t idx = static_cast<size_t>(base) + static_cast<size_t>(slot);
        return (idx < entries.size()) ? &entries[idx] : nullptr;
    }

    const Ds41ExpbEntry* entry_at_disk_slot(uint32_t layer_id, uint32_t slot) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || slot >= hdr.experts_per_layer) {
            return nullptr;
        }
        const size_t idx = static_cast<size_t>(entry_index_base[layer_id]) + static_cast<size_t>(slot);
        return (idx < entries.size()) ? &entries[idx] : nullptr;
    }

    uint64_t layer_cold_tail_offset(uint32_t layer_id, uint32_t hot_count) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || hot_count > hdr.experts_per_layer) {
            return 0ULL;
        }
        const uint64_t gidx = static_cast<uint64_t>(entry_index_base[layer_id]) +
                              static_cast<uint64_t>(hot_count);
        return hdr.data_offset + gidx * hdr.blob_stride_bytes;
    }

    uint64_t layer_cold_tail_bytes(uint32_t layer_id, uint32_t hot_count) const noexcept {
        if (layer_id >= kExpbMaxLayers || !has_layer[layer_id] || hot_count > hdr.experts_per_layer) {
            return 0ULL;
        }
        return static_cast<uint64_t>(hdr.experts_per_layer - hot_count) * hdr.blob_stride_bytes;
    }
};

// ============================================================================
// Hardened File Open, Header Validation, Index Loader, Boot SHA-256 & Writer
// ============================================================================

struct ExpbValidateOptions {
    uint32_t       expected_rank                      = kExpbAnyRank; // kExpbAnyRank = accept any rank < world_size
    uint32_t       expected_world_size                = 0u;           // 0 = accept any valid world_size in [1..4]
    const uint8_t* expected_checkpoint_sha256         = nullptr;      // optional 32-byte checkpoint binding
    bool           require_mod8_align                 = true;         // true: 1 MiB blob_stride & 128 KiB data_offset
    bool           require_tp2_9mib_geometry          = false;        // true: require H=5120, I=1152, 9.000 MiB stride
    bool           require_canonical_offload_geometry = false;        // true: match NvmeOffloadSpec::for_world(world_size), raw or compact
    bool           use_o_direct                       = true;
    bool           allow_buffered_fallback            = true;
};

// Opens an experts.bin file read-only with O_NOFOLLOW | O_CLOEXEC and verifies S_ISREG.
inline int open_expb_fd_readonly(
    const std::string& path,
    bool use_o_direct,
    bool allow_buffered_fallback = true,
    bool* out_o_direct_active = nullptr,
    std::string* err_out = nullptr
) noexcept {
    if (out_o_direct_active) *out_o_direct_active = false;
    if (err_out) err_out->clear();

    int base_flags = O_RDONLY;
#if defined(O_CLOEXEC)
    base_flags |= O_CLOEXEC;
#endif
#if defined(O_NOFOLLOW)
    base_flags |= O_NOFOLLOW;
#endif

    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_o_direct) {
        fd = ::open(path.c_str(), base_flags | O_DIRECT);
        if (fd >= 0) {
            if (out_o_direct_active) *out_o_direct_active = true;
        } else if (!allow_buffered_fallback || (errno != EINVAL && errno != EOPNOTSUPP)) {
            if (err_out) *err_out = "failed to open DS41EXPB with O_DIRECT | O_NOFOLLOW";
            return -1;
        }
    }
#else
    (void)use_o_direct;
    (void)allow_buffered_fallback;
#endif

    if (fd < 0) {
        fd = ::open(path.c_str(), base_flags);
        if (fd < 0) {
            if (err_out) *err_out = "failed to open DS41EXPB (missing, unreadable, or symlink)";
            return -1;
        }
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        if (err_out) *err_out = "DS41EXPB path is not a regular file";
        return -1;
    }
    return fd;
}

// Validates Ds41ExpbHeader using strictly checked 64-bit arithmetic and pre-allocation bounds.
inline bool validate_expb_header(
    const Ds41ExpbHeader& hdr,
    uint64_t actual_file_bytes,
    const ExpbValidateOptions& opts,
    uint64_t* out_num_entries = nullptr,
    uint64_t* out_table_bytes = nullptr,
    std::string* err_out = nullptr
) {
    if (err_out) err_out->clear();
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };

    if (std::memcmp(hdr.magic, kExpbMagic, sizeof(kExpbMagic)) != 0 || hdr.version != kExpbVersion) {
        return fail("invalid DS41EXPB magic or version");
    }
    if (hdr.world_size == 0u || hdr.world_size > 4u || hdr.rank >= hdr.world_size) {
        return fail("invalid DS41EXPB rank/world_size");
    }
    if (opts.expected_world_size != 0u && hdr.world_size != opts.expected_world_size) {
        return fail("DS41EXPB world_size mismatch");
    }
    if (opts.expected_rank != kExpbAnyRank && hdr.rank != opts.expected_rank) {
        return fail("DS41EXPB rank mismatch");
    }
    if ((hdr.flags & ~kExpbValidFlagsMask) != 0u) {
        return fail("unsupported DS41EXPB header flags");
    }
    if ((hdr.flags & kExpbFlagRoleMajor) == 0u) {
        return fail("DS41EXPB missing required kExpbFlagRoleMajor (repack with Role-Major W13/W2 layout)");
    }
    if (!expb_detail::all_bytes_zero(hdr.reserved, sizeof(hdr.reserved))) {
        return fail("non-zero reserved bytes in DS41EXPB header");
    }
    if (hdr.num_layers == 0u || hdr.num_layers > kExpbMaxLayers ||
        hdr.experts_per_layer == 0u || hdr.experts_per_layer > kExpbMaxExperts) {
        return fail("invalid DS41EXPB layer/expert dimensions");
    }
    if (hdr.hidden_size == 0u || (hdr.hidden_size % 32u) != 0u || hdr.hidden_size > 65536u ||
        hdr.inter_rank == 0u || (hdr.inter_rank % 32u) != 0u || hdr.inter_rank > 65536u) {
        return fail("invalid DS41EXPB hidden_size or inter_rank");
    }
    if (opts.require_tp2_9mib_geometry) {
        if (hdr.hidden_size != kExpbTp2HiddenSize || hdr.inter_rank != kExpbTp2InterRank ||
            hdr.payload_bytes != kExpbTp2PayloadBytes || hdr.blob_stride_bytes != kExpbTp2BlobStrideBytes) {
            return fail("DS41EXPB does not match canonical TP=2 9.000 MiB geometry");
        }
    }
    const bool compact = (hdr.flags & kExpbFlagCompact) != 0u;
    if (opts.require_canonical_offload_geometry) {
        const auto spec = ds41::tp::NvmeOffloadSpec::for_world(static_cast<int>(hdr.world_size));
        const auto slot = ds41::tp::compact_slot_layout(spec.blob_offsets());
        if (!spec.active ||
            hdr.hidden_size != static_cast<uint32_t>(ds41::kHiddenSize) ||
            hdr.inter_rank != static_cast<uint32_t>(spec.inter_per_rank) ||
            hdr.payload_bytes != (compact ? slot.stride_bytes : spec.payload_bytes) ||
            hdr.blob_stride_bytes != (compact ? slot.stride_bytes : spec.slot_bytes)) {
            return fail("DS41EXPB does not match canonical NVMe offload geometry for world_size");
        }
    }

    // Verify the internal Role-Major W13/W2 blob geometry against the canonical builder. Dimensions are at most 65536
    // (checked above), so its 64-bit sums cannot overflow.
    using ds41::tp::make_offload_blob_offsets;
    const int ir = static_cast<int>(hdr.inter_rank);
    const int h  = static_cast<int>(hdr.hidden_size);
    const auto offsets_match = [&hdr](const auto& exp, uint64_t payload_bytes) {
        return hdr.off_w1_weight == exp.off_w1 && hdr.off_w3_weight == exp.off_w3 &&
               hdr.off_w1_scale  == exp.off_s1 && hdr.off_w3_scale  == exp.off_s3 &&
               hdr.off_w2_scale  == exp.off_s2 && hdr.payload_bytes == payload_bytes;
    };
    if (compact) {
        const ds41::tp::CompactSlotLayout exp = ds41::tp::compact_slot_layout(make_offload_blob_offsets(ir, h));
        if (!exp.valid()) return fail("DS41EXPB compact flag with an expert width that has no compact form");
        if (hdr.off_w2_weight != exp.off_w2 || !offsets_match(exp, exp.stride_bytes) ||
            hdr.blob_stride_bytes != exp.stride_bytes) {
            return fail("DS41EXPB compact blob sub-offsets, payload_bytes or blob_stride_bytes mismatch");
        }
    } else {
        // Narrow test packs align W2 to 64 KiB or, without mod-8, to 4 KiB; both real widths give the canonical 1 MiB
        // offset either way.
        ds41::tp::OffloadBlobOffsets exp = make_offload_blob_offsets(ir, h, kExpbTmaAlignBytes);
        if (hdr.off_w2_weight != exp.off_w2 && !opts.require_mod8_align) {
            exp = make_offload_blob_offsets(ir, h, kExpbPageBytes);
        }
        if (hdr.off_w2_weight != exp.off_w2) {
            return fail("DS41EXPB internal blob Role-Major off_w2_weight mismatch");
        }
        if (!offsets_match(exp, exp.payload_bytes)) {
            return fail("DS41EXPB internal blob sub-offsets or payload_bytes mismatch");
        }
    }

    if (hdr.blob_stride_bytes < hdr.payload_bytes ||
        hdr.blob_stride_bytes > kExpbMaxBlobStrideBytes ||
        (hdr.blob_stride_bytes % kExpbPageBytes) != 0ULL) {
        return fail("DS41EXPB blob_stride_bytes out of bounds or unaligned");
    }
    if (opts.require_mod8_align && !compact) {
        uint64_t exp_stride = 0ULL;
        if (!expb_detail::checked_align_up_u64(hdr.payload_bytes, kExpbMod8BlockBytes, exp_stride) ||
            hdr.blob_stride_bytes != exp_stride) {
            return fail("DS41EXPB blob_stride_bytes not canonical 1 MiB mod-8 aligned");
        }
    }

    if (opts.expected_checkpoint_sha256 != nullptr &&
        std::memcmp(hdr.checkpoint_sha256, opts.expected_checkpoint_sha256, 32u) != 0) {
        return fail("DS41EXPB checkpoint_sha256 mismatch");
    }

    // Checked 64-bit table/data/total size validation & 16 MiB pre-allocation cap!
    uint64_t num_entries = 0ULL;
    uint64_t table_bytes = 0ULL;
    uint64_t table_end   = 0ULL;
    if (!expb_detail::checked_mul_u64(hdr.num_layers, hdr.experts_per_layer, num_entries) ||
        !expb_detail::checked_mul_u64(num_entries, kExpbEntryBytes, table_bytes)) {
        return fail("DS41EXPB entry table size overflow");
    }
    if (table_bytes > kExpbMaxTableBytes) {
        return fail("DS41EXPB entry table exceeds 16 MiB safety cap");
    }
    if (hdr.table_offset != kExpbHeaderBytes) {
        return fail("DS41EXPB table_offset must equal 256");
    }
    if (!expb_detail::checked_add_u64(hdr.table_offset, table_bytes, table_end)) {
        return fail("DS41EXPB table_end overflow");
    }
    if (hdr.data_offset > kExpbMaxDataOffset || hdr.data_offset < table_end) {
        return fail("DS41EXPB data_offset out of bounds (exceeds 16 MiB safety cap or overlaps table)");
    }

    const uint64_t data_align = opts.require_mod8_align
                                    ? static_cast<uint64_t>(kExpbMdtsBytes)
                                    : static_cast<uint64_t>(kExpbPageBytes);
    uint64_t exp_data_offset = 0ULL;
    if (!expb_detail::checked_align_up_u64(table_end, data_align, exp_data_offset) ||
        hdr.data_offset != exp_data_offset) {
        return fail("DS41EXPB data_offset mismatch or unaligned");
    }

    uint64_t all_blobs_bytes = 0ULL;
    uint64_t exp_total_bytes = 0ULL;
    if (!expb_detail::checked_mul_u64(num_entries, hdr.blob_stride_bytes, all_blobs_bytes) ||
        !expb_detail::checked_add_u64(hdr.data_offset, all_blobs_bytes, exp_total_bytes)) {
        return fail("DS41EXPB total file size 64-bit overflow");
    }
    if (hdr.total_file_bytes != exp_total_bytes || actual_file_bytes != exp_total_bytes) {
        return fail("DS41EXPB total_file_bytes mismatch or truncated file");
    }

    if (out_num_entries) *out_num_entries = num_entries;
    if (out_table_bytes) *out_table_bytes = table_bytes;
    return true;
}

// Parses and strictly validates a canonical `rank{r}.experts.bin` (`DS41EXPB` v1)
// into `out_index` (atomic: `out_index` is only replaced on 100% success).
inline bool load_expb_index(
    const std::string& path,
    Ds41ExpbIndex& out_index,
    const ExpbValidateOptions& opts = ExpbValidateOptions{},
    std::string* err_out = nullptr
) {
    if (err_out) err_out->clear();

    const int fd = open_expb_fd_readonly(
        path, opts.use_o_direct, opts.allow_buffered_fallback, nullptr, err_out);
    if (fd < 0) return false;

    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } closer{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kExpbHeaderBytes)) {
        if (err_out) *err_out = "DS41EXPB file truncated or not a regular file";
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);

    // Read initial 4 KiB-aligned header block (O_DIRECT safe when fsz >= 4096)
    const size_t hdr_read_sz = (fsz >= kExpbPageBytes) ? static_cast<size_t>(kExpbPageBytes)
                                                       : static_cast<size_t>(kExpbHeaderBytes);
    expb_detail::AlignedBuf hdr_buf;
    if (!hdr_buf.alloc(kExpbPageBytes, hdr_read_sz)) {
        if (err_out) *err_out = "failed to allocate aligned header buffer";
        return false;
    }
    if (!expb_detail::pread_exact(fd, hdr_buf.ptr, hdr_read_sz, 0ULL)) {
        if (err_out) *err_out = "failed reading DS41EXPB header";
        return false;
    }

    Ds41ExpbHeader hdr{};
    std::memcpy(&hdr, hdr_buf.ptr, sizeof(hdr));
    hdr_buf.reset();

    uint64_t num_entries = 0ULL;
    uint64_t table_bytes = 0ULL;
    if (!validate_expb_header(hdr, fsz, opts, &num_entries, &table_bytes, err_out)) {
        return false;
    }

    // Bounded allocation (<= kExpbMaxDataOffset = 16 MiB already verified!)
    expb_detail::AlignedBuf prefix_buf;
    if (!prefix_buf.alloc(kExpbTmaAlignBytes, static_cast<size_t>(hdr.data_offset))) {
        if (err_out) *err_out = "failed to allocate DS41EXPB table buffer";
        return false;
    }
    if (!expb_detail::pread_exact(fd, prefix_buf.ptr, static_cast<size_t>(hdr.data_offset), 0ULL)) {
        if (err_out) *err_out = "failed reading DS41EXPB entry table";
        return false;
    }

    Ds41ExpbIndex tmp;
    tmp.hdr = hdr;
    tmp.entries.resize(static_cast<size_t>(num_entries));
    std::memcpy(tmp.entries.data(),
                static_cast<const uint8_t*>(prefix_buf.ptr) + hdr.table_offset,
                static_cast<size_t>(table_bytes));
    prefix_buf.reset();

    tmp.layer_ids.reserve(hdr.num_layers);
    expb_detail::Sha256 order_hash;
    std::array<uint8_t, kExpbMaxExperts> seen{};

    for (uint32_t li = 0u; li < hdr.num_layers; ++li) {
        seen.fill(0u);
        const uint32_t base = li * hdr.experts_per_layer;
        const uint32_t lid = tmp.entries[base].layer_id;
        if (lid >= kExpbMaxLayers) {
            if (err_out) *err_out = "DS41EXPB entry layer_id out of range";
            return false;
        }
        if (li > 0u && lid <= tmp.layer_ids.back()) {
            if (err_out) *err_out = "DS41EXPB layer_ids are not strictly ascending";
            return false;
        }
        if (tmp.has_layer[lid]) {
            if (err_out) *err_out = "DS41EXPB duplicate layer_id";
            return false;
        }

        tmp.layer_ids.push_back(lid);
        tmp.has_layer[lid] = true;
        tmp.entry_index_base[lid] = base;
        order_hash.update_le32(lid);

        for (uint32_t slot = 0u; slot < hdr.experts_per_layer; ++slot) {
            const uint64_t gidx = static_cast<uint64_t>(base) + static_cast<uint64_t>(slot);
            const Ds41ExpbEntry& e = tmp.entries[static_cast<size_t>(gidx)];

            if (e.layer_id != lid || e.disk_slot != slot || e.flags != 0u) {
                if (err_out) *err_out = "DS41EXPB entry layer_id/disk_slot/flags mismatch";
                return false;
            }
            if (e.expert_id >= hdr.experts_per_layer || seen[e.expert_id] != 0u) {
                if (err_out) *err_out = "DS41EXPB expert_id out of range or duplicate (not a bijection)";
                return false;
            }
            seen[e.expert_id] = 1u;

            uint64_t exp_off = 0ULL;
            uint64_t prod = 0ULL;
            if (!expb_detail::checked_mul_u64(gidx, hdr.blob_stride_bytes, prod) ||
                !expb_detail::checked_add_u64(hdr.data_offset, prod, exp_off) ||
                e.byte_offset != exp_off ||
                e.payload_bytes != hdr.payload_bytes) {
                if (err_out) *err_out = "DS41EXPB entry byte_offset or payload_bytes mismatch";
                return false;
            }

            tmp.disk_slot_of[lid][e.expert_id]   = static_cast<uint16_t>(slot);
            tmp.eid_of_disk_slot[lid][slot]      = static_cast<uint16_t>(e.expert_id);
            tmp.byte_offset_of[lid][e.expert_id] = e.byte_offset;
            order_hash.update_le32(e.expert_id);
        }
    }

    uint8_t got_order_sha[32]{};
    order_hash.finish(got_order_sha);
    if (std::memcmp(got_order_sha, hdr.order_sha256, 32u) != 0) {
        if (err_out) *err_out = "DS41EXPB order_sha256 mismatch";
        return false;
    }

    out_index = std::move(tmp);
    return true;
}

// Stream-verifies EVERY expert in `DS41EXPB` v1 using a bounded 1 MiB aligned bounce buffer:
//   1. SHA-256 over exact `entry.payload_bytes` MUST match `entry.sha256[32]`.
//   2. Every tail-padding byte in `[entry.payload_bytes, hdr.blob_stride_bytes)` MUST be 0x00.
inline bool verify_expb_boot_sha256(
    const std::string& path,
    const Ds41ExpbIndex& index,
    uint64_t* out_verified_experts = nullptr,
    std::string* err_out = nullptr,
    bool use_o_direct = true
) {
    if (out_verified_experts) *out_verified_experts = 0ULL;
    if (err_out) err_out->clear();
    if (!index.valid()) {
        if (err_out) *err_out = "invalid Ds41ExpbIndex";
        return false;
    }

    const int fd = open_expb_fd_readonly(path, use_o_direct, /*allow_buffered_fallback=*/true, nullptr, err_out);
    if (fd < 0) return false;

    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } closer{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        static_cast<uint64_t>(st.st_size) != index.hdr.total_file_bytes) {
        if (err_out) *err_out = "DS41EXPB file size changed or not regular during SHA-256 verification";
        return false;
    }

    const uint64_t stride = index.hdr.blob_stride_bytes;
    const uint64_t s3_b = static_cast<uint64_t>(index.hdr.inter_rank) *
                          (static_cast<uint64_t>(index.hdr.hidden_size) / 32ULL);
    const bool     compact       = (index.hdr.flags & kExpbFlagCompact) != 0u; // no padding, the hash covers every byte
    const uint64_t w13_pad_begin = compact ? 0ULL : index.hdr.off_w3_scale + s3_b;
    const uint64_t w13_pad_end   = compact ? 0ULL : index.hdr.off_w2_weight;
    const size_t chunk_cap = static_cast<size_t>(std::min<uint64_t>(stride, kExpbMod8BlockBytes));
    expb_detail::AlignedBuf bounce;
    if (!bounce.alloc(kExpbTmaAlignBytes, chunk_cap)) {
        if (err_out) *err_out = "failed allocating aligned bounce buffer for DS41EXPB verification";
        return false;
    }
    auto* bptr = static_cast<uint8_t*>(bounce.ptr);

    uint64_t verified = 0ULL;
    for (const Ds41ExpbEntry& e : index.entries) {
        expb_detail::Sha256 hasher;
        uint64_t pos = 0ULL;
        while (pos < stride) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(stride - pos, chunk_cap));
            if (!expb_detail::pread_exact(fd, bptr, take, e.byte_offset + pos)) {
                if (err_out) *err_out = "short read during DS41EXPB boot SHA-256 verification";
                return false;
            }
            const uint64_t chunk_end = pos + static_cast<uint64_t>(take);
            if (w13_pad_end > w13_pad_begin && pos < w13_pad_end && chunk_end > w13_pad_begin) {
                const uint64_t z0 = std::max(pos, w13_pad_begin);
                const uint64_t z1 = std::min(chunk_end, w13_pad_end);
                if (!expb_detail::all_bytes_zero(bptr + static_cast<size_t>(z0 - pos),
                                                 static_cast<size_t>(z1 - z0))) {
                    if (err_out) {
                        char msg[128];
                        std::snprintf(msg, sizeof(msg),
                                      "DS41EXPB non-zero W13 inter-pad at layer %u expert %u",
                                      e.layer_id, e.expert_id);
                        *err_out = msg;
                    }
                    return false;
                }
            }
            if (pos < e.payload_bytes) {
                const size_t pay_take = static_cast<size_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(take), e.payload_bytes - pos));
                hasher.update(bptr, pay_take);
                if (pay_take < take) {
                    if (!expb_detail::all_bytes_zero(bptr + pay_take, take - pay_take)) {
                        if (err_out) {
                            char msg[128];
                            std::snprintf(msg, sizeof(msg),
                                          "DS41EXPB non-zero tail pad at layer %u expert %u",
                                          e.layer_id, e.expert_id);
                            *err_out = msg;
                        }
                        return false;
                    }
                }
            } else {
                if (!expb_detail::all_bytes_zero(bptr, take)) {
                    if (err_out) {
                        char msg[128];
                        std::snprintf(msg, sizeof(msg),
                                      "DS41EXPB non-zero tail pad at layer %u expert %u",
                                      e.layer_id, e.expert_id);
                        *err_out = msg;
                    }
                    return false;
                }
            }
            pos += static_cast<uint64_t>(take);
        }

        uint8_t digest[32]{};
        hasher.finish(digest);
        if (std::memcmp(digest, e.sha256, 32u) != 0) {
            if (err_out) {
                char msg[128];
                std::snprintf(msg, sizeof(msg),
                              "boot SHA-256 mismatch at layer %u expert %u",
                              e.layer_id, e.expert_id);
                *err_out = msg;
            }
            return false;
        }
        ++verified;
    }

    if (out_verified_experts) *out_verified_experts = verified;
    return true;
}

// Writes a canonical `rank{r}.experts.bin` (`DS41EXPB` v1) atomically using a PID-unique
// temporary file opened with `O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC` -> fsync -> rename -> dir fsync.
// `order_per_layer` (optional): `[num_layers][experts_per_layer]` mapping `disk_slot -> eid`;
// if empty, uses identity ordering `0..experts_per_layer-1`.
// `fill_fn(layer_id, eid, dst_payload, payload_bytes)` populates the exact unpadded payload;
// tail padding `[payload_bytes, blob_stride_bytes)` is guaranteed zeroed.
// `compact`: the payload is a compact slot (`write_resident_slot` makes one), for the two real widths only.
inline bool write_expb_file_atomic(
    const std::string& path,
    uint32_t rank,
    uint32_t world_size,
    uint32_t num_layers,
    uint32_t experts_per_layer,
    uint32_t hidden_size,
    uint32_t inter_rank,
    const uint8_t checkpoint_sha256[32],
    const std::vector<std::vector<uint16_t>>& order_per_layer,
    const std::function<void(uint32_t layer_id, uint32_t eid, uint8_t* dst, size_t payload_bytes)>& fill_fn,
    bool mod8_align = true,
    std::string* err_out = nullptr,
    bool compact = false
) {
    if (err_out) err_out->clear();
    if (world_size == 0u || world_size > 4u || rank >= world_size ||
        num_layers == 0u || num_layers > kExpbMaxLayers ||
        experts_per_layer == 0u || experts_per_layer > kExpbMaxExperts ||
        hidden_size == 0u || (hidden_size % 32u) != 0u || hidden_size > 65536u ||
        inter_rank == 0u || (inter_rank % 32u) != 0u || inter_rank > 65536u ||
        !checkpoint_sha256 || !fill_fn) {
        if (err_out) *err_out = "invalid write_expb_file_atomic arguments";
        return false;
    }

    const bool custom_sorted = !order_per_layer.empty();
    if (custom_sorted && order_per_layer.size() != num_layers) {
        if (err_out) *err_out = "order_per_layer layer count mismatch";
        return false;
    }

    // Validate bijection and compute deterministic order_sha256
    std::vector<std::vector<uint16_t>> resolved_order(num_layers);
    expb_detail::Sha256 order_hash;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        resolved_order[l].resize(experts_per_layer);
        std::array<uint8_t, kExpbMaxExperts> seen{};
        order_hash.update_le32(l);
        for (uint32_t s = 0u; s < experts_per_layer; ++s) {
            const uint16_t eid = custom_sorted
                                     ? ((s < order_per_layer[l].size()) ? order_per_layer[l][s] : kExpbInvalidSlot)
                                     : static_cast<uint16_t>(s);
            if (eid >= experts_per_layer || seen[eid] != 0u) {
                if (err_out) *err_out = "order_per_layer is not a valid bijection";
                return false;
            }
            seen[eid] = 1u;
            resolved_order[l][s] = eid;
            order_hash.update_le32(eid);
        }
    }
    uint8_t order_sha[32]{};
    order_hash.finish(order_sha);

    const uint64_t w2_align     = mod8_align ? static_cast<uint64_t>(kExpbTmaAlignBytes) : static_cast<uint64_t>(kExpbPageBytes);
    const uint64_t stride_align = mod8_align && !compact ? kExpbMod8BlockBytes : static_cast<uint64_t>(kExpbPageBytes);
    const uint64_t data_align   = mod8_align ? static_cast<uint64_t>(kExpbMdtsBytes) : static_cast<uint64_t>(kExpbPageBytes);

    const ds41::tp::OffloadBlobOffsets geo = ds41::tp::make_offload_blob_offsets(
        static_cast<int>(inter_rank), static_cast<int>(hidden_size), w2_align);
    const ds41::tp::CompactSlotLayout slot = ds41::tp::compact_slot_layout(geo);
    if (compact && !slot.valid()) {
        if (err_out) *err_out = "this expert width has no compact form";
        return false;
    }
    const uint64_t payload_bytes = compact ? slot.stride_bytes : geo.payload_bytes;
    uint64_t blob_stride   = 0ULL;
    uint64_t num_entries   = 0ULL;
    uint64_t table_bytes   = 0ULL;
    uint64_t table_end     = 0ULL;
    uint64_t data_offset   = 0ULL;
    uint64_t blobs_bytes   = 0ULL;
    uint64_t total_bytes   = 0ULL;
    if (!expb_detail::checked_align_up_u64(payload_bytes, stride_align, blob_stride) ||
        blob_stride > kExpbMaxBlobStrideBytes ||
        !expb_detail::checked_mul_u64(num_layers, experts_per_layer, num_entries) ||
        !expb_detail::checked_mul_u64(num_entries, kExpbEntryBytes, table_bytes) ||
        table_bytes > kExpbMaxTableBytes ||
        !expb_detail::checked_add_u64(kExpbHeaderBytes, table_bytes, table_end) ||
        !expb_detail::checked_align_up_u64(table_end, data_align, data_offset) ||
        data_offset > kExpbMaxDataOffset ||
        !expb_detail::checked_mul_u64(num_entries, blob_stride, blobs_bytes) ||
        !expb_detail::checked_add_u64(data_offset, blobs_bytes, total_bytes)) {
        if (err_out) *err_out = "DS41EXPB geometry/size overflow";
        return false;
    }

    std::string tmp_path;
    const int fd = expb_detail::open_unique_temp_file_excl(path, tmp_path);
    if (fd < 0) {
        if (err_out) *err_out = "failed to create unique temporary DS41EXPB file";
        return false;
    }

    auto cleanup_fail = [&](const char* msg) -> bool {
        ::close(fd);
        if (!tmp_path.empty()) (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = msg;
        return false;
    };

    // Reserve prefix [0 .. data_offset) with zeros first, stream blobs sequentially, then rewrite header + table.
    std::vector<uint8_t> prefix(static_cast<size_t>(data_offset), 0u);
    if (!expb_detail::write_exact(fd, prefix.data(), prefix.size())) {
        return cleanup_fail("failed writing DS41EXPB header prefix");
    }

    std::vector<Ds41ExpbEntry> entries;
    entries.reserve(static_cast<size_t>(num_entries));
    std::vector<uint8_t> blob(static_cast<size_t>(blob_stride), 0u);

    for (uint32_t l = 0u; l < num_layers; ++l) {
        for (uint32_t slot = 0u; slot < experts_per_layer; ++slot) {
            const uint16_t eid = resolved_order[l][slot];
            const uint64_t gidx = static_cast<uint64_t>(l) * experts_per_layer + slot;
            const uint64_t byte_off = data_offset + gidx * blob_stride;

            std::memset(blob.data(), 0, blob.size());
            fill_fn(l, eid, blob.data(), static_cast<size_t>(payload_bytes));
            if (!compact && geo.w13_pad_bytes > 0ULL) {
                std::memset(blob.data() + static_cast<size_t>(geo.w13_raw_bytes), 0,
                            static_cast<size_t>(geo.w13_pad_bytes));
            }

            Ds41ExpbEntry ent{};
            ent.layer_id      = l;
            ent.expert_id     = eid;
            ent.disk_slot     = slot;
            ent.flags         = 0u;
            ent.byte_offset   = byte_off;
            ent.payload_bytes = payload_bytes;
            expb_detail::Sha256 hsh;
            hsh.update(blob.data(), static_cast<size_t>(payload_bytes));
            hsh.finish(ent.sha256);
            entries.push_back(ent);

            if (!expb_detail::write_exact(fd, blob.data(), blob.size())) {
                return cleanup_fail("failed writing DS41EXPB expert blob");
            }
        }
    }

    Ds41ExpbHeader hdr{};
    std::memcpy(hdr.magic, kExpbMagic, sizeof(kExpbMagic));
    hdr.version           = kExpbVersion;
    hdr.rank              = rank;
    hdr.world_size        = world_size;
    hdr.flags             = kExpbFlagRoleMajor | (custom_sorted ? kExpbFlagSorted : 0u) | (compact ? kExpbFlagCompact : 0u);
    hdr.num_layers        = num_layers;
    hdr.experts_per_layer = experts_per_layer;
    hdr.hidden_size       = hidden_size;
    hdr.inter_rank        = inter_rank;
    hdr.blob_stride_bytes = blob_stride;
    hdr.payload_bytes     = payload_bytes;
    hdr.off_w1_weight     = geo.off_w1;
    hdr.off_w3_weight     = geo.off_w3;
    hdr.off_w2_weight     = compact ? slot.off_w2 : geo.off_w2;
    hdr.off_w1_scale      = geo.off_s1;
    hdr.off_w3_scale      = compact ? slot.off_s3 : geo.off_s3;
    hdr.off_w2_scale      = compact ? slot.off_s2 : geo.off_s2;
    hdr.table_offset      = kExpbHeaderBytes;
    hdr.data_offset       = data_offset;
    hdr.total_file_bytes  = total_bytes;
    std::memcpy(hdr.checkpoint_sha256, checkpoint_sha256, 32u);
    std::memcpy(hdr.order_sha256, order_sha, 32u);

    std::memcpy(prefix.data(), &hdr, sizeof(hdr));
    std::memcpy(prefix.data() + kExpbHeaderBytes, entries.data(), static_cast<size_t>(table_bytes));
    if (::lseek(fd, 0, SEEK_SET) != 0 || !expb_detail::write_exact(fd, prefix.data(), prefix.size())) {
        return cleanup_fail("failed finalizing DS41EXPB header/table");
    }
    if (::fsync(fd) != 0) {
        return cleanup_fail("fsync failed on temporary DS41EXPB file");
    }
    ::close(fd);

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "atomic rename failed for DS41EXPB file";
        return false;
    }
    expb_detail::fsync_parent_dir(path);
    return true;
}

} // namespace ds41::tp2
