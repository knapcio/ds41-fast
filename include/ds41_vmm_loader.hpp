#pragma once
#include "ds41_pack.h"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41::pack {

// ============================================================================
// PackVmmLoader — 64 KiB Aligned O_DIRECT Streaming Weight Loader
//
// Avoids the Linux 0.5 GB/s mmap page-fault boot trap by reading 64 KiB
// aligned chunks directly into pre-allocated 64 KiB aligned host/unified
// slabs via O_DIRECT (falls back cleanly to standard pread on macOS/tmpfs).
//
// Extended for TP=2 split-expert packs:
//   - Optional `PackLoadOptions::skip_section_mask` skips allocating/copying
//     selected sections (e.g. `1u << SEC_MOE_EXPERTS`) into `slab_` while still
//     loading static non-MoE sections + pinned `3.2 GiB` DSpark experts, and
//     stream-verifying SHA-256 of skipped sections at boot (fail-closed).
//   - `load_and_validate_experts_bin_meta()` strictly validates `DS41ORD1`
//     `rank{r}.experts.bin` headers, 9.000 MiB alignment, permutation bijections,
//     SHA-256 table checksums, checkpoint binding, and file bounds.
//   - Zero behavior change when `skip_section_mask == 0` (TP=4 and TP=3 untouched).
// ============================================================================

inline constexpr char     kExpertsOrdMagic[8]   = {'D','S','4','1','O','R','D','1'};
inline constexpr uint32_t kExpertsOrdVersion    = 1u;
inline constexpr uint64_t kTp2ExpertSlotBytes   = 9437184ULL; // 9.000 MiB = 72 x 128 KiB (mod-8 MDTS aligned)

#pragma pack(push, 1)
struct ExpertsOrdHeader {
    char     magic[8];
    uint32_t version;
    uint32_t world_size;
    uint32_t rank;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t reserved0;
    uint64_t expert_stride_bytes;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_file_bytes;
    uint8_t  checkpoint_sha256[32];
    uint8_t  table_sha256[32];
};
static_assert(sizeof(ExpertsOrdHeader) == 128, "ExpertsOrdHeader layout mismatch");
#pragma pack(pop)

struct ExpertsBinMeta {
    ExpertsOrdHeader      hdr{};
    std::vector<uint32_t> hot_count;        // [num_moe_layers]
    std::vector<uint16_t> disk_slot_of;     // [num_moe_layers * num_experts]
    std::vector<uint16_t> eid_of_disk_slot; // [num_moe_layers * num_experts]

    uint16_t disk_slot(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= hdr.num_moe_layers || eid >= hdr.num_experts) return 0u;
        return disk_slot_of[static_cast<size_t>(layer) * hdr.num_experts + eid];
    }

    uint16_t expert_id(uint32_t layer, uint16_t slot) const noexcept {
        if (layer >= hdr.num_moe_layers || slot >= hdr.num_experts) return 0u;
        return eid_of_disk_slot[static_cast<size_t>(layer) * hdr.num_experts + slot];
    }

    uint64_t expert_file_offset(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= hdr.num_moe_layers || eid >= hdr.num_experts) return 0ULL;
        const uint64_t slot = static_cast<uint64_t>(disk_slot(layer, eid));
        const uint64_t idx  = static_cast<uint64_t>(layer) * hdr.num_experts + slot;
        return hdr.data_offset + idx * hdr.expert_stride_bytes;
    }

    uint64_t layer_cold_tail_offset(uint32_t layer) const noexcept {
        if (layer >= hdr.num_moe_layers) return 0ULL;
        const uint64_t hot = static_cast<uint64_t>(hot_count[layer]);
        const uint64_t idx = static_cast<uint64_t>(layer) * hdr.num_experts + hot;
        return hdr.data_offset + idx * hdr.expert_stride_bytes;
    }

    uint64_t layer_cold_tail_bytes(uint32_t layer) const noexcept {
        if (layer >= hdr.num_moe_layers) return 0ULL;
        const uint64_t cold = static_cast<uint64_t>(hdr.num_experts - hot_count[layer]);
        return cold * hdr.expert_stride_bytes;
    }
};

struct PackLoadOptions {
    bool     use_o_direct          = true;
    uint32_t skip_section_mask     = 0u;   // bit (1u << SectionKind) to skip from slab_
    bool     verify_skipped_sha256 = true; // stream-verify SHA-256 of skipped sections at boot
};

struct SectionSummary {
    uint64_t total_tensors   = 0u;
    uint64_t loaded_tensors  = 0u;
    uint64_t skipped_tensors = 0u;
    uint64_t total_bytes     = 0u;
    uint64_t loaded_bytes    = 0u;
    uint64_t skipped_bytes   = 0u;
};

class PackVmmLoader {
public:
    PackVmmLoader() = default;
    ~PackVmmLoader();

    PackVmmLoader(const PackVmmLoader&) = delete;
    PackVmmLoader& operator=(const PackVmmLoader&) = delete;

    // Opens a rank{r}.ds41 pack file, validates magic/alignment, and streams
    // the entire payload slab into 64 KiB aligned memory via O_DIRECT.
    bool load_file(const std::string& path, bool use_o_direct = true);

    // Extended loader supporting TP=2 section skipping (`skip_section_mask`) with
    // fail-closed streaming SHA-256 verification of skipped sections at boot.
    bool load_file(const std::string& path, const PackLoadOptions& opts);

    const PackHeader& header() const { return hdr_; }
    const TensorEntry* find(const std::string& name) const;
    const uint8_t* tensor_data(const TensorEntry* e) const;
    bool slab_is_device() const { return slab_is_device_; }
    bool copy_tensor_to_host(const TensorEntry* e, std::vector<uint8_t>& out) const;
    size_t payload_bytes() const { return payload_bytes_; }
    double last_load_gb_s() const { return last_gb_s_; }
    size_t num_tensors() const { return entries_.size(); }

    uint32_t skip_section_mask() const { return skip_section_mask_; }
    bool is_tensor_skipped(const TensorEntry* e) const;
    uint64_t skipped_payload_bytes() const { return skipped_payload_bytes_; }
    uint64_t skipped_verified_tensors() const { return skipped_verified_tensors_; }
    SectionSummary section_summary(SectionKind sec) const;
    const std::vector<TensorEntry>& entries() const { return entries_; }

    // Validates a companion DS41ORD1 `rank{r}.experts.bin` file against this pack's
    // `checkpoint_sha256` (if loaded) and strict 9.000 MiB alignment / bounds invariants.
    bool validate_experts_bin(
        const std::string& experts_bin_path,
        ExpertsBinMeta& out,
        bool require_9mib_align = true
    ) const;

    static bool load_and_validate_experts_bin_meta(
        const std::string& experts_bin_path,
        const uint8_t* expected_checkpoint_sha256,
        ExpertsBinMeta& out,
        bool require_9mib_align = true,
        bool use_o_direct = true
    );

private:
    PackHeader hdr_{};
    std::vector<TensorEntry> entries_;
    std::vector<size_t> slab_offsets_; // size == entries_.size() when skip_section_mask_ != 0; SIZE_MAX = skipped
    std::unordered_map<std::string, size_t> name_map_;
    uint8_t* slab_ = nullptr;
    bool slab_is_device_ = false;
    size_t payload_bytes_ = 0;
    double last_gb_s_ = 0.0;
    uint32_t skip_section_mask_ = 0u;
    uint64_t skipped_payload_bytes_ = 0u;
    uint64_t skipped_verified_tensors_ = 0u;
};

} // namespace ds41::pack
