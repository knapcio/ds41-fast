#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string_view>

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

namespace ds41::pack {

// ============================================================================
// rank{r}.ds41 — 64 KiB O_DIRECT VMM Weight Pack Format (v1)
//
// Designed for DeepSeek-V4.1-Flash-1214 on 4x DGX Spark (GB10):
//  - Eliminates 0.5 GB/s Linux mmap page-fault boot bottleneck via 64 KiB aligned
//    O_DIRECT streaming into pre-allocated VMM slabs.
//  - Explicitly tracks 1214 co-sharded ViT tensors (vision.blocks.0..31 moved
//    from shard #01 to shards #03..#34 in 1214) via dynamic weight_map lookup.
//  - Supports exact hybrid 1-bit / 2-bit UE8M0 scale codes ({b,b+1} or {b..b+3}
//    per row + raw fallback) for MXFP4 routed experts. Empirically measured on
//    real 1214 tensors (L00/L19/L20/L39): 100.00% of rows have span <= 3!
//  - Stores per-tensor SHA-256 checksums for exact round-trip verification vs HF.
// ============================================================================

inline constexpr char     kPackMagic[8]      = {'D','S','4','1','P','A','C','K'};
inline constexpr uint32_t kPackVersion       = 1;
inline constexpr uint64_t kPackAlign         = 65536; // 64 KiB O_DIRECT

enum PackFlags : uint32_t {
    PACK_FLAG_NONE                = 0,
    PACK_FLAG_SCALE_CODES_HYBRID  = 1u << 0, // exact hybrid 1-bit/2-bit UE8M0 codes
    PACK_FLAG_COSHARDED_VIT_1214  = 1u << 1, // source checkpoint uses 1214 ViT layout
    PACK_FLAG_ENGRAM_EXTERNAL     = 1u << 2, // 203 GB Engram kept on NVMe store
    PACK_FLAG_DSPARK_BUNDLED      = 1u << 3, // mtp.0/1/2 bundled in rank pack
};

enum TensorDType : uint32_t {
    DTYPE_F32       = 0,
    DTYPE_BF16      = 1,
    DTYPE_F8_E4M3   = 2,
    DTYPE_F8_E8M0   = 3,
    DTYPE_MXFP4_I8  = 4, // packed 2x E2M1 per byte
    DTYPE_SCALE_HYB = 5, // exact hybrid 1-bit/2-bit/raw UE8M0 row-coded scales
};

enum SectionKind : uint32_t {
    SEC_EMBED_HEAD  = 0,
    SEC_DENSE_ATTN  = 1,
    SEC_SHARED_FFN  = 2,
    SEC_MOE_EXPERTS = 3,
    SEC_MHC_NORMS   = 4,
    SEC_DSPARK_MTP  = 5,
    SEC_VISION_VIT  = 6,
    SEC_ENGRAM_PROJ = 7,
};

#pragma pack(push, 1)
struct PackHeader {
    char     magic[8];
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;
    uint32_t flags;
    uint64_t num_tensors;
    uint64_t table_offset;     // byte offset to TensorEntry[num_tensors]
    uint64_t data_offset;      // 64 KiB aligned start of tensor payload region
    uint64_t total_file_bytes;
    uint8_t  checkpoint_sha256[32]; // SHA-256 of source model.safetensors.index.json
    uint8_t  reserved[24];
};
static_assert(sizeof(PackHeader) == 112, "PackHeader layout mismatch");

struct TensorEntry {
    char     name[128];        // null-terminated HF tensor name
    uint32_t dtype;            // TensorDType
    uint32_t section;          // SectionKind
    uint32_t ndim;
    uint32_t flags;
    uint64_t shape[4];
    uint64_t data_offset;      // absolute file offset (aligned within payload)
    uint64_t data_nbytes;      // stored byte length
    uint64_t logical_nbytes;   // exact uncompressed byte length
    uint8_t  sha256[32];       // SHA-256 of exact reconstructed logical bytes
};
static_assert(sizeof(TensorEntry) == 232, "TensorEntry layout mismatch");
#pragma pack(pop)

// Do the packs of all ranks hold this tensor in full? The counterpart of tp4_shard_policy() in pack/pack_model_1214.py.
// What an option of the packer can split is told by its size. Vision is left out: --shard-vision splits it. The engine
// refuses a pack with a part of engram.wkv. Only names and sizes count: packers before v0.7.0 put the image_* tensors
// into another section, and a pack of theirs is as good as a new one.
inline bool held_in_full(const TensorEntry& e, std::string_view name) noexcept {
    const auto has = [&](std::string_view part) { return name.find(part) != std::string_view::npos; };
    const bool vision = name.rfind("vision.", 0) == 0 || name.rfind("aligner.", 0) == 0;
    const uint64_t block = has(".scale") ? uint64_t{ds41::tp::kScaleBlock} : 1u; // a scale stands for 32 weights
    const auto rows = [&](int full) { return e.shape[0] * block == static_cast<uint64_t>(full); };
    const auto cols = [&](int full) { return e.ndim == 2u && e.shape[1] * block == static_cast<uint64_t>(full); };
    if (vision || has(".ffn.experts.") || name == "head.weight") return false;
    if (name == "embed.weight") return rows(ds41::kVocabSize);
    if (has(".attn.wq_b.")) return rows(ds41::kNumHeads * ds41::kHeadDim);
    if (has(".attn.wo_a.")) return rows(ds41::tp::kOMidDim);
    if (has(".attn.wo_b.")) return cols(ds41::tp::kOMidDim);
    if (has(".attn.attn_sink")) return rows(ds41::kNumHeads);
    if (has(".ffn.shared_experts.")) return has(".w2.") ? cols(ds41::kMoeInterSize) : rows(ds41::kMoeInterSize);
    return true;
}

// Digest of all tensors that every rank has in full, from their SHA-256 in the table. Packs of other weights differ
// here, also if the index and the number of tensors are the same. The order of the table doesn't matter.
inline uint64_t replicated_weights_digest(const TensorEntry* entries, size_t n) noexcept {
    uint64_t sum = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const TensorEntry& e = entries[i];
        const std::string_view name(e.name, ::strnlen(e.name, sizeof(e.name)));
        if (!held_in_full(e, name)) continue;
        uint64_t h = 14695981039346656037ULL;
        const auto add = [&h](const void* data, size_t len) {
            for (size_t b = 0u; b < len; ++b) h = (h ^ static_cast<const uint8_t*>(data)[b]) * 1099511628211ULL;
        };
        add(name.data(), name.size());
        add(e.sha256, sizeof(e.sha256));
        sum += h;
    }
    return sum;
}

// ============================================================================
// Exact Hybrid 1-bit / 2-bit / Raw UE8M0 Scale Coding
//
// Measured empirically on real DeepSeek-V4.1-Flash-1214 routed experts (L00, L19,
// L20, L39, 2304 rows):
//   - span <= 1 (1-bit): 70.4% .. 94.6% of rows -> 22 B/row (vs 160 B -> 7.27x)
//   - span <= 3 (2-bit): 100.00% of rows        -> 42 B/row (vs 160 B -> 3.81x)
//   - span >  3 (raw):     0.00% of rows        -> 161 B/row (exact lossless fallback)
// Reduces L00 expert scales from 39.5% (1-bit-only) to 17.5% of raw size with
// guaranteed 0-bit reconstruction loss for ALL possible UE8M0 inputs [0..255].
// ============================================================================

inline constexpr uint8_t kScaleRowRaw   = 0;
inline constexpr uint8_t kScaleRow1Bit  = 1;
inline constexpr uint8_t kScaleRow2Bit  = 2;

} // namespace ds41::pack
