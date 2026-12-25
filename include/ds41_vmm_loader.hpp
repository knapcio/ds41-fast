#pragma once
#include "ds41_pack.h"
#include "ds41_tp2_experts_format.hpp"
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
//   - `load_and_validate_experts_bin_meta()` parses and strictly validates the
//     canonical `DS41EXPB` v1 `rank{r}.experts.bin` format (defined in
//     `ds41_tp2_experts_format.hpp`), checking 9.000 MiB / mod-8 alignment,
//     per-layer bijection, `order_sha256`, checkpoint binding, 16 MiB table cap,
//     `O_NOFOLLOW` + `S_ISREG`, and optional streaming boot SHA-256 + zero-pad
//     verification.
//   - Optional `PackLoadOptions::external_sink` keeps single tensors out of `slab_` and hands their verified bytes
//     to an owner that reads them on demand later (embed.weight, `ds41_embed_nvme_cache.hpp`).
//   - Zero behavior change without either option (TP=4 and TP=3 untouched).
// ============================================================================

inline constexpr uint64_t kTp2ExpertSlotBytes = ds41::tp2::kExpbTp2BlobStrideBytes; // 9,437,184 B (9.000 MiB)

struct ExpertsBinMeta {
    ds41::tp2::Ds41ExpbIndex index{};

    const ds41::tp2::Ds41ExpbHeader& hdr() const noexcept { return index.hdr; }
    bool valid() const noexcept { return index.valid(); }

    uint16_t disk_slot(uint32_t layer, uint16_t eid) const noexcept {
        return index.disk_slot(layer, eid);
    }

    uint16_t expert_id(uint32_t layer, uint16_t slot) const noexcept {
        return index.expert_id(layer, slot);
    }

    uint64_t expert_file_offset(uint32_t layer, uint16_t eid) const noexcept {
        return index.byte_offset(layer, eid);
    }

    uint64_t layer_cold_tail_offset(uint32_t layer, uint32_t hot_count) const noexcept {
        return index.layer_cold_tail_offset(layer, hot_count);
    }

    uint64_t layer_cold_tail_bytes(uint32_t layer, uint32_t hot_count) const noexcept {
        return index.layer_cold_tail_bytes(layer, hot_count);
    }
};

// Takes tensors that shall not occupy the weight slab. The loader asks once per tensor, then streams the bytes
// of each one it wants, in file order. They are verified only when load_file() has returned true.
class ExternalTensorSink {
public:
    virtual bool wants(const TensorEntry& e) const noexcept = 0;
    virtual bool absorb(const TensorEntry& e, uint64_t off, const uint8_t* src, size_t n) = 0; // false: load fails

protected:
    ~ExternalTensorSink() = default;
};

// Two sinks behind one. A tensor goes to the first one that wants it.
class ExternalTensorSinks final : public ExternalTensorSink {
public:
    void add(ExternalTensorSink* sink) noexcept { (a_ ? b_ : a_) = sink; }
    bool empty() const noexcept { return a_ == nullptr; }
    bool wants(const TensorEntry& e) const noexcept override { return pick(e) != nullptr; }
    bool absorb(const TensorEntry& e, uint64_t off, const uint8_t* src, size_t n) override {
        ExternalTensorSink* const s = pick(e);
        return s != nullptr && s->absorb(e, off, src, n);
    }

private:
    ExternalTensorSink* pick(const TensorEntry& e) const noexcept {
        return a_ && a_->wants(e) ? a_ : b_ && b_->wants(e) ? b_ : nullptr;
    }
    ExternalTensorSink* a_ = nullptr;
    ExternalTensorSink* b_ = nullptr;
};

struct PackLoadOptions {
    bool     use_o_direct          = true;
    uint32_t skip_section_mask     = 0u;   // bit (1u << SectionKind) to skip from slab_
    bool     verify_skipped_sha256 = true; // stream-verify SHA-256 of skipped sections at boot
    ExternalTensorSink* external_sink = nullptr; // single tensors to keep out of slab_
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
    const uint8_t* slab_data() const noexcept { return slab_; }
    bool slab_is_device() const { return slab_is_device_; }
    bool copy_tensor_to_host(const TensorEntry* e, std::vector<uint8_t>& out) const;
    size_t payload_bytes() const { return payload_bytes_; }
    double last_load_gb_s() const { return last_gb_s_; }
    size_t num_tensors() const { return entries_.size(); }

    uint32_t skip_section_mask() const { return skip_section_mask_; }
    const std::string& loaded_path() const noexcept { return loaded_path_; }
    bool is_tensor_skipped(const TensorEntry* e) const;
    uint64_t skipped_payload_bytes() const { return skipped_payload_bytes_; }
    uint64_t external_payload_bytes() const { return external_payload_bytes_; } // part of skipped_payload_bytes()
    uint64_t skipped_verified_tensors() const { return skipped_verified_tensors_; }
    SectionSummary section_summary(SectionKind sec) const;
    const std::vector<TensorEntry>& entries() const { return entries_; }

    // Validates a companion canonical `DS41EXPB` v1 `rank{r}.experts.bin` file against this pack's
    // `checkpoint_sha256`, `rank`, and `world_size` (if loaded) plus strict alignment & bounds invariants.
    bool validate_experts_bin(
        const std::string& experts_bin_path,
        ExpertsBinMeta& out,
        bool require_tp2_9mib_geometry = false,
        bool verify_boot_sha256 = false,
        std::string* err_out = nullptr
    ) const;

    static bool load_and_validate_experts_bin_meta(
        const std::string& experts_bin_path,
        const uint8_t* expected_checkpoint_sha256,
        ExpertsBinMeta& out,
        bool require_tp2_9mib_geometry = false,
        bool use_o_direct = true,
        bool require_mod8_align = true,
        bool verify_boot_sha256 = false,
        uint32_t expected_rank = ds41::tp2::kExpbAnyRank,
        uint32_t expected_world_size = 0u,
        std::string* err_out = nullptr
    );

private:
    PackHeader hdr_{};
    std::vector<TensorEntry> entries_;
    std::vector<size_t> slab_offsets_; // empty: slab_ mirrors the file; else one per entry, SIZE_MAX = skipped
    std::unordered_map<std::string, size_t> name_map_;
    uint8_t* slab_ = nullptr;
    bool slab_is_device_ = false;
    size_t payload_bytes_ = 0;
    double last_gb_s_ = 0.0;
    uint32_t skip_section_mask_ = 0u;
    uint64_t skipped_payload_bytes_ = 0u;
    uint64_t external_payload_bytes_ = 0u;
    uint64_t skipped_verified_tensors_ = 0u;
    std::string loaded_path_;
};

} // namespace ds41::pack
