// ============================================================================
// vision/ds41_vision_loader.cpp — Fail-closed DS41PACK v1 Vision Pack Verifier
//                                 & Single-Slab CUDA Weight Loader
// ============================================================================

#include "ds41_vision.hpp"
#include "../include/ds41_pack.h"
#include "../include/ds41_engram_prewarm.hpp" // NIST-verified SHA-256
#if defined(__CUDACC__) || defined(DS41_USE_CUDART)
#include "../include/ds41_vision_nvme_offload.hpp"
#endif

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ds41::vision {

namespace {

struct TensorSpec {
    std::string name;
    uint32_t    ndim;
    uint64_t    shape[4];
    uint64_t    nbytes;
    ds41::vision_tp::VisionTensorShardKind shard_kind;
};

std::vector<TensorSpec> build_expected_specs(uint32_t tp_size = 1u) {
    using C = VisionConfig1214;
    using K = ds41::vision_tp::VisionTensorShardKind;
    const uint64_t div = (tp_size > 1u) ? static_cast<uint64_t>(tp_size) : 1ULL;
    std::vector<TensorSpec> s;
    s.reserve(C::kExpectedTensors);
    auto add1 = [&](const std::string& n, uint64_t d0, K k = K::Replicated) {
        s.push_back({n, 1u, {d0, 0, 0, 0}, d0 * 2ULL, k});
    };
    auto add2 = [&](const std::string& n, uint64_t d0, uint64_t d1, K k = K::Replicated) {
        s.push_back({n, 2u, {d0, d1, 0, 0}, d0 * d1 * 2ULL, k});
    };

    add2("vision.patch_embed.proj.weight", C::kHidden, C::kPatchDim);
    add1("vision.patch_embed.proj.bias", C::kHidden);
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        add1(b + "norm1.weight", C::kHidden);
        add2(b + "attn.wqkv.weight", (3ULL * C::kHidden) / div, C::kHidden, K::Row3);
        add1(b + "attn.wqkv.bias", (3ULL * C::kHidden) / div, K::Row3);
        add2(b + "attn.wo.weight", C::kHidden, C::kHidden / div, K::Col);
        add1(b + "attn.wo.bias", C::kHidden);
        add1(b + "norm2.weight", C::kHidden);
        add2(b + "mlp.w1.weight", (2ULL * C::kMlpInter) / div, C::kHidden, K::Row2);
        add2(b + "mlp.w2.weight", C::kHidden, C::kMlpInter / div, K::Col);
    }
    add1("vision.norm.weight", C::kHidden);
    add2("aligner.w1.weight", C::kTextHidden / div, C::kAlignerInDim, K::Row);
    add1("aligner.w1.bias", C::kTextHidden / div, K::Row);
    add2("aligner.w2.weight", C::kTextHidden, C::kTextHidden / div, K::Col);
    add1("aligner.w2.bias", C::kTextHidden);
    add1("image_start", C::kTextHidden);
    add1("image_newline", C::kTextHidden);
    add1("image_end", C::kTextHidden);
    return s;
}

inline bool set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

struct ParsedPack {
    ds41::pack::PackHeader header{};
    uint64_t file_size = 0ULL;
    std::vector<ds41::pack::TensorEntry> entries;
    std::unordered_map<std::string, size_t> name_to_idx;
};

bool parse_and_validate_index(const char* pack_path, ParsedPack& out, std::string* err_out) {
    if (!pack_path || !pack_path[0]) {
        return set_err(err_out, "empty vision pack path");
    }
    std::ifstream ifs(pack_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return set_err(err_out, std::string("failed to open vision pack: ") + pack_path);
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz < static_cast<std::streamoff>(sizeof(ds41::pack::PackHeader))) {
        return set_err(err_out, "vision pack truncated before header");
    }
    out.file_size = static_cast<uint64_t>(fsz);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(&out.header), sizeof(out.header))) {
        return set_err(err_out, "failed to read vision pack header");
    }
    if (std::memcmp(out.header.magic, ds41::pack::kPackMagic, 8) != 0) {
        return set_err(err_out, "invalid DS41PACK magic in vision pack");
    }
    if (out.header.version != ds41::pack::kPackVersion) {
        return set_err(err_out, "unsupported vision pack version");
    }
    if (out.header.num_tensors != VisionConfig1214::kExpectedTensors) {
        return set_err(err_out, "vision pack num_tensors != 266");
    }
    if (out.header.data_offset % ds41::pack::kPackAlign != 0ULL) {
        return set_err(err_out, "vision pack data_offset not 64 KiB aligned");
    }
    if (out.header.total_file_bytes != out.file_size) {
        return set_err(err_out, "vision pack file size mismatch vs header");
    }
    const uint64_t table_bytes = out.header.num_tensors * sizeof(ds41::pack::TensorEntry);
    if (out.header.table_offset + table_bytes > out.header.data_offset ||
        out.header.data_offset > out.file_size) {
        return set_err(err_out, "vision pack table/data offsets out of bounds");
    }

    out.entries.resize(static_cast<size_t>(out.header.num_tensors));
    ifs.seekg(static_cast<std::streamoff>(out.header.table_offset), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.entries.data()), static_cast<std::streamsize>(table_bytes))) {
        return set_err(err_out, "failed to read vision pack tensor table");
    }

    const auto specs = build_expected_specs();
    std::unordered_map<std::string, const TensorSpec*> spec_map;
    spec_map.reserve(specs.size());
    for (const auto& sp : specs) spec_map.emplace(sp.name, &sp);

    out.name_to_idx.clear();
    out.name_to_idx.reserve(out.entries.size());
    uint64_t total_logical = 0ULL;

    for (size_t i = 0u; i < out.entries.size(); ++i) {
        const auto& e = out.entries[i];
        const size_t nlen = ::strnlen(e.name, sizeof(e.name));
        if (nlen == 0u || nlen == sizeof(e.name)) {
            return set_err(err_out, "invalid tensor name in vision pack");
        }
        const std::string name(e.name, nlen);
        auto sit = spec_map.find(name);
        if (sit == spec_map.end()) {
            return set_err(err_out, "unexpected tensor in vision pack: " + name);
        }
        if (!out.name_to_idx.emplace(name, i).second) {
            return set_err(err_out, "duplicate tensor in vision pack: " + name);
        }
        const TensorSpec& sp = *sit->second;
        if (e.dtype != ds41::pack::DTYPE_BF16) {
            return set_err(err_out, "non-BF16 tensor in vision pack: " + name);
        }
        if (e.section != ds41::pack::SEC_VISION_VIT) {
            return set_err(err_out, "tensor not in SEC_VISION_VIT: " + name);
        }
        if (e.ndim != sp.ndim) {
            return set_err(err_out, "ndim mismatch for tensor: " + name);
        }
        for (uint32_t d = 0u; d < sp.ndim; ++d) {
            if (e.shape[d] != sp.shape[d]) {
                return set_err(err_out, "shape mismatch for tensor: " + name);
            }
        }
        if (e.data_nbytes != sp.nbytes || e.logical_nbytes != sp.nbytes) {
            return set_err(err_out, "byte length mismatch for tensor: " + name);
        }
        if (e.data_offset % 256ULL != 0ULL ||
            e.data_offset < out.header.data_offset ||
            e.data_offset + e.data_nbytes > out.file_size) {
            return set_err(err_out, "out-of-bounds or unaligned data_offset for tensor: " + name);
        }
        total_logical += e.logical_nbytes;
    }

    if (out.name_to_idx.size() != VisionConfig1214::kExpectedTensors ||
        total_logical != VisionConfig1214::kExpectedBytes) {
        return set_err(err_out, "vision pack tensor set or total byte count incomplete");
    }
    return true;
}

} // namespace

bool verify_vision_pack_host(
    const char* pack_path,
    VisionPackSummary* out_summary,
    std::string* err_out
) {
    ParsedPack parsed;
    if (!parse_and_validate_index(pack_path, parsed, err_out)) return false;

    std::ifstream ifs(pack_path, std::ios::binary);
    if (!ifs) return set_err(err_out, "failed to reopen vision pack for SHA-256 verification");

    std::vector<uint8_t> buf;
    uint64_t total_logical = 0ULL;
    for (const auto& e : parsed.entries) {
        buf.resize(static_cast<size_t>(e.data_nbytes));
        ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(e.data_nbytes))) {
            return set_err(err_out, std::string("short read verifying tensor: ") + e.name);
        }
        const auto got = ds41::engram_pw::detail::sha256_bytes(buf.data(), buf.size());
        if (std::memcmp(got.data(), e.sha256, 32) != 0) {
            return set_err(err_out, std::string("SHA-256 mismatch for vision tensor: ") + e.name);
        }
        total_logical += e.logical_nbytes;
    }

    if (out_summary) {
        out_summary->num_tensors = static_cast<uint32_t>(parsed.entries.size());
        out_summary->logical_bytes = total_logical;
        out_summary->file_bytes = parsed.file_size;
        out_summary->cosharded_vit = (parsed.header.flags & ds41::pack::PACK_FLAG_COSHARDED_VIT_1214) != 0u;
        std::memcpy(out_summary->checkpoint_sha256, parsed.header.checkpoint_sha256, 32);
    }
    return true;
}

static bool pack_matches_vision_specs(
    const ds41::pack::PackVmmLoader& loader,
    uint32_t tp_size,
    std::string* err_out,
    bool require_mapped = true
) {
    const auto specs = build_expected_specs(tp_size);
    for (const auto& sp : specs) {
        const ds41::pack::TensorEntry* e = loader.find(sp.name);
        if (!e) {
            return set_err(err_out, "pack missing vision tensor: " + sp.name);
        }
        if (e->dtype != ds41::pack::DTYPE_BF16) {
            return set_err(err_out, "pack vision tensor is not BF16: " + sp.name);
        }
        if (e->ndim != sp.ndim) {
            return set_err(err_out, "pack vision tensor ndim mismatch: " + sp.name);
        }
        for (uint32_t d = 0u; d < sp.ndim; ++d) {
            if (e->shape[d] != sp.shape[d]) {
                return set_err(err_out, "pack vision tensor shape mismatch: " + sp.name);
            }
        }
        if (e->data_nbytes != sp.nbytes || e->logical_nbytes != sp.nbytes) {
            return set_err(err_out, "pack vision tensor byte count mismatch: " + sp.name);
        }
        if (require_mapped && loader.tensor_data(e) == nullptr) {
            return set_err(err_out, "pack vision tensor data pointer is null: " + sp.name);
        }
    }
    return true;
}

static ds41::vision_tp::VisionWeightLayout detect_pack_vision_layout_impl(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out,
    bool require_mapped
) {
    using ds41::vision_tp::VisionWeightLayout;
    const ds41::pack::TensorEntry* probe = loader.find("vision.blocks.0.attn.wqkv.weight");
    if (!probe) {
        (void)set_err(err_out, "pack missing vision tensor: vision.blocks.0.attn.wqkv.weight");
        return VisionWeightLayout::None;
    }
    if (probe->ndim == 2u && probe->shape[0] == 3ULL * VisionConfig1214::kHidden &&
        probe->shape[1] == VisionConfig1214::kHidden) {
        if (pack_matches_vision_specs(loader, 1u, err_out, require_mapped)) {
            return VisionWeightLayout::Replicated;
        }
        return VisionWeightLayout::None;
    }
    if (probe->ndim == 2u &&
        probe->shape[0] == (3ULL * VisionConfig1214::kHidden) / ds41::vision_tp::kVisionTpWorldSize &&
        probe->shape[1] == VisionConfig1214::kHidden) {
        if (pack_matches_vision_specs(loader, ds41::vision_tp::kVisionTpWorldSize, err_out, require_mapped)) {
            return VisionWeightLayout::ShardedTp4;
        }
        return VisionWeightLayout::None;
    }
    (void)set_err(err_out, "pack vision.blocks.0.attn.wqkv.weight has unsupported shape for TP1/TP4");
    return VisionWeightLayout::None;
}

ds41::vision_tp::VisionWeightLayout detect_pack_vision_layout(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out
) {
    return detect_pack_vision_layout_impl(loader, err_out, /*require_mapped=*/true);
}

ds41::vision_tp::VisionWeightLayout detect_pack_vision_layout_metadata(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out
) {
    return detect_pack_vision_layout_impl(loader, err_out, /*require_mapped=*/false);
}

bool pack_has_all_vision_tensors(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out
) {
    return pack_matches_vision_specs(loader, 1u, err_out);
}

bool verify_vision_checkpoint_match(
    const uint8_t vision_ckpt_sha256[32],
    const uint8_t lm_ckpt_sha256[32],
    bool allow_synthetic,
    std::string* err_out
) {
    if (!vision_ckpt_sha256 || !lm_ckpt_sha256) {
        return set_err(err_out, "null checkpoint_sha256 pointer");
    }
    bool all_zero = true;
    for (size_t i = 0u; i < 32u; ++i) {
        if (vision_ckpt_sha256[i] != 0u) {
            all_zero = false;
            break;
        }
    }
    if (all_zero && !allow_synthetic) {
        return set_err(err_out, "vision pack has all-zero checkpoint_sha256 (synthetic packs disallowed in production)");
    }
    static constexpr const char kDefaultSynthTag[] = "synthetic-vision-1214-seed-1214";
    const auto synth_sha = ds41::engram_pw::detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(kDefaultSynthTag), sizeof(kDefaultSynthTag) - 1u);
    if (!allow_synthetic && std::memcmp(vision_ckpt_sha256, synth_sha.data(), 32u) == 0) {
        return set_err(err_out, "synthetic vision pack rejected in production (set DS41_ALLOW_SYNTHETIC_VISION_PACK=1 for test mode)");
    }
    if (!allow_synthetic && std::memcmp(vision_ckpt_sha256, lm_ckpt_sha256, 32u) != 0) {
        return set_err(err_out, "vision pack checkpoint_sha256 does not match loaded LM pack");
    }
    return true;
}

#if defined(__CUDACC__) || defined(DS41_USE_CUDART)

static inline uint64_t align256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

void free_vision_weights(VisionWeights1214& w) noexcept {
    if (w.d_slab != nullptr && !w.zero_copy) {
        cudaFree(w.d_slab);
    }
    w = VisionWeights1214{};
}

bool bind_vision_weights_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    VisionWeights1214& out,
    std::string* err_out,
    uint32_t tp_rank,
    uint32_t tp_size
) {
    free_vision_weights(out);
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp_geometry(tp_rank, tp_size, geom)) {
        return set_err(err_out, "invalid vision TP geometry");
    }
    const ds41::vision_tp::VisionWeightLayout layout = detect_pack_vision_layout(loader, err_out);
    if (layout == ds41::vision_tp::VisionWeightLayout::None) {
        return false;
    }
    const bool pack_sharded = (layout == ds41::vision_tp::VisionWeightLayout::ShardedTp4);
    if (pack_sharded && tp_size != ds41::vision_tp::kVisionTpWorldSize) {
        return set_err(err_out, "TP4-sharded vision pack requires tp_size == 4");
    }

    auto ptr_of = [&](const std::string& name) -> const __nv_bfloat16* {
        const ds41::pack::TensorEntry* e = loader.find(name);
        return e ? reinterpret_cast<const __nv_bfloat16*>(loader.tensor_data(e)) : nullptr;
    };

    using C = VisionConfig1214;
    VisionWeights1214 tmp{};
    tmp.d_slab        = nullptr;
    tmp.slab_bytes    = 0u;
    tmp.zero_copy     = true;
    tmp.tp_rank       = tp_rank;
    tmp.tp_size       = tp_size;
    tmp.pack_sharded  = pack_sharded;
    tmp.patch_proj_w  = ptr_of("vision.patch_embed.proj.weight");
    tmp.patch_proj_b  = ptr_of("vision.patch_embed.proj.bias");
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        auto& dst = tmp.blocks[i];
        dst.norm1_w = ptr_of(b + "norm1.weight");
        dst.wo_b    = ptr_of(b + "attn.wo.bias");
        dst.norm2_w = ptr_of(b + "norm2.weight");
        const __nv_bfloat16* wqkv_base = ptr_of(b + "attn.wqkv.weight");
        const __nv_bfloat16* wqkv_b_base = ptr_of(b + "attn.wqkv.bias");
        const __nv_bfloat16* wo_base = ptr_of(b + "attn.wo.weight");
        const __nv_bfloat16* mlp_w1_base = ptr_of(b + "mlp.w1.weight");
        const __nv_bfloat16* mlp_w2_base = ptr_of(b + "mlp.w2.weight");
        if (!wqkv_base || !wqkv_b_base || !wo_base || !mlp_w1_base || !mlp_w2_base) {
            return set_err(err_out, "zero-copy vision block tensor pointer null");
        }
        if (tp_size == 1u || pack_sharded) {
            dst.wqkv_contiguous = true;
            dst.wqkv_w = wqkv_base;
            dst.wqkv_b = wqkv_b_base;
            const size_t qkv_step = static_cast<size_t>(geom.local_qkv_dim) * C::kHidden;
            dst.wqkv_q_w = wqkv_base;
            dst.wqkv_k_w = wqkv_base + qkv_step;
            dst.wqkv_v_w = wqkv_base + 2u * qkv_step;
            dst.wqkv_q_b = wqkv_b_base;
            dst.wqkv_k_b = wqkv_b_base + geom.local_qkv_dim;
            dst.wqkv_v_b = wqkv_b_base + 2u * geom.local_qkv_dim;

            dst.wo_w  = wo_base;
            dst.wo_ld = geom.local_qkv_dim;

            dst.mlp_w1_contiguous = true;
            dst.mlp_w1      = mlp_w1_base;
            const size_t mlp_step = static_cast<size_t>(geom.local_mlp_inter) * C::kHidden;
            dst.mlp_w1_gate = mlp_w1_base;
            dst.mlp_w1_up   = mlp_w1_base + mlp_step;

            dst.mlp_w2    = mlp_w2_base;
            dst.mlp_w2_ld = geom.local_mlp_inter;
        } else {
            // Zero-copy TP4 slice directly inside an existing replicated rank{r}.ds41 pack!
            const size_t qkv_col_off = static_cast<size_t>(tp_rank) * geom.local_qkv_dim;
            dst.wqkv_contiguous = false;
            dst.wqkv_q_w = wqkv_base + (0ULL * C::kHidden + qkv_col_off) * C::kHidden;
            dst.wqkv_k_w = wqkv_base + (1ULL * C::kHidden + qkv_col_off) * C::kHidden;
            dst.wqkv_v_w = wqkv_base + (2ULL * C::kHidden + qkv_col_off) * C::kHidden;
            dst.wqkv_q_b = wqkv_b_base + (0ULL * C::kHidden + qkv_col_off);
            dst.wqkv_k_b = wqkv_b_base + (1ULL * C::kHidden + qkv_col_off);
            dst.wqkv_v_b = wqkv_b_base + (2ULL * C::kHidden + qkv_col_off);
            dst.wqkv_w   = dst.wqkv_q_w;
            dst.wqkv_b   = dst.wqkv_q_b;

            dst.wo_w  = wo_base + qkv_col_off;
            dst.wo_ld = C::kHidden;

            const size_t mlp_col_off = static_cast<size_t>(tp_rank) * geom.local_mlp_inter;
            dst.mlp_w1_contiguous = false;
            dst.mlp_w1_gate = mlp_w1_base + (0ULL * C::kMlpInter + mlp_col_off) * C::kHidden;
            dst.mlp_w1_up   = mlp_w1_base + (1ULL * C::kMlpInter + mlp_col_off) * C::kHidden;
            dst.mlp_w1      = dst.mlp_w1_gate;

            dst.mlp_w2    = mlp_w2_base + mlp_col_off;
            dst.mlp_w2_ld = C::kMlpInter;
        }
    }
    tmp.final_norm_w  = ptr_of("vision.norm.weight");
    const __nv_bfloat16* al1_w = ptr_of("aligner.w1.weight");
    const __nv_bfloat16* al1_b = ptr_of("aligner.w1.bias");
    const __nv_bfloat16* al2_w = ptr_of("aligner.w2.weight");
    if (!al1_w || !al1_b || !al2_w) {
        return set_err(err_out, "zero-copy vision aligner tensor pointer null");
    }
    if (tp_size == 1u || pack_sharded) {
        tmp.aligner_w1_w  = al1_w;
        tmp.aligner_w1_b  = al1_b;
        tmp.aligner_w2_w  = al2_w;
        tmp.aligner_w2_ld = geom.local_aligner_dim;
    } else {
        const size_t al_off = static_cast<size_t>(tp_rank) * geom.local_aligner_dim;
        tmp.aligner_w1_w  = al1_w + al_off * C::kAlignerInDim;
        tmp.aligner_w1_b  = al1_b + al_off;
        tmp.aligner_w2_w  = al2_w + al_off;
        tmp.aligner_w2_ld = C::kTextHidden;
    }
    tmp.aligner_w2_b  = ptr_of("aligner.w2.bias");
    tmp.image_start   = ptr_of("image_start");
    tmp.image_newline = ptr_of("image_newline");
    tmp.image_end     = ptr_of("image_end");
    if (!tmp.valid()) {
        return set_err(err_out, "zero-copy vision binding incomplete");
    }
    out = tmp;
    return true;
}

static void slice_bf16_for_tp_pack(
    const std::vector<uint8_t>& full_raw,
    const TensorSpec& full_spec,
    uint32_t tp_rank,
    uint32_t tp_size,
    std::vector<uint8_t>& out_shard
) {
    using K = ds41::vision_tp::VisionTensorShardKind;
    if (tp_size <= 1u || full_spec.shard_kind == K::Replicated) {
        out_shard = full_raw;
        return;
    }
    constexpr size_t kElemB = 2u;
    if (full_spec.shard_kind == K::Row) {
        const size_t total = full_raw.size();
        const size_t part = total / tp_size;
        out_shard.assign(full_raw.begin() + static_cast<std::ptrdiff_t>(tp_rank * part),
                         full_raw.begin() + static_cast<std::ptrdiff_t>((tp_rank + 1u) * part));
        return;
    }
    if (full_spec.shard_kind == K::Row2 || full_spec.shard_kind == K::Row3) {
        const size_t parts = (full_spec.shard_kind == K::Row3) ? 3u : 2u;
        const size_t part_bytes = full_raw.size() / parts;
        const size_t slice_bytes = part_bytes / tp_size;
        out_shard.resize(parts * slice_bytes);
        for (size_t p = 0u; p < parts; ++p) {
            const size_t src_off = p * part_bytes + static_cast<size_t>(tp_rank) * slice_bytes;
            std::memcpy(out_shard.data() + p * slice_bytes, full_raw.data() + src_off, slice_bytes);
        }
        return;
    }
    // K::Col: 2D [rows, cols] -> [rows, cols / tp_size]
    const size_t rows = static_cast<size_t>(full_spec.shape[0]);
    const size_t cols = static_cast<size_t>(full_spec.shape[1]);
    const size_t c_per = cols / tp_size;
    const size_t src_stride = cols * kElemB;
    const size_t dst_stride = c_per * kElemB;
    const size_t col_byte_off = static_cast<size_t>(tp_rank) * dst_stride;
    out_shard.resize(rows * dst_stride);
    for (size_t r = 0u; r < rows; ++r) {
        std::memcpy(out_shard.data() + r * dst_stride,
                    full_raw.data() + r * src_stride + col_byte_off,
                    dst_stride);
    }
}

bool load_vision_pack_cuda(
    const char* pack_path,
    VisionWeights1214& out,
    cudaStream_t stream,
    std::string* err_out,
    const uint8_t* expected_checkpoint_sha256,
    bool allow_synthetic,
    uint32_t tp_rank,
    uint32_t tp_size
) {
    free_vision_weights(out);
    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp_geometry(tp_rank, tp_size, geom)) {
        return set_err(err_out, "invalid vision TP geometry");
    }
    ParsedPack parsed;
    if (!parse_and_validate_index(pack_path, parsed, err_out)) return false;

    if (expected_checkpoint_sha256 != nullptr) {
        if (!verify_vision_checkpoint_match(
                parsed.header.checkpoint_sha256, expected_checkpoint_sha256, allow_synthetic, err_out)) {
            return false;
        }
    } else if (!allow_synthetic) {
        // Standalone load without LM reference still rejects all-zero/default synthetic packs unless opted in.
        if (!verify_vision_checkpoint_match(
                parsed.header.checkpoint_sha256, parsed.header.checkpoint_sha256, false, err_out)) {
            return false;
        }
    }

    std::ifstream ifs(pack_path, std::ios::binary);
    if (!ifs) return set_err(err_out, "failed to open vision pack for CUDA upload");

    const auto full_specs = build_expected_specs(1u);
    std::unordered_map<std::string, const TensorSpec*> spec_by_name;
    spec_by_name.reserve(full_specs.size());
    for (const auto& sp : full_specs) spec_by_name[sp.name] = &sp;

    // Compute single 256B-aligned contiguous slab layout (TP4 slices to 232.43 MiB/rank!).
    uint64_t slab_bytes = 0ULL;
    std::vector<uint64_t> slab_offs(parsed.entries.size(), 0ULL);
    for (size_t i = 0u; i < parsed.entries.size(); ++i) {
        const auto& e = parsed.entries[i];
        const TensorSpec* sp = spec_by_name.at(e.name);
        const uint64_t upload_bytes =
            (tp_size > 1u && sp->shard_kind != ds41::vision_tp::VisionTensorShardKind::Replicated)
            ? (e.data_nbytes / tp_size)
            : e.data_nbytes;
        slab_offs[i] = slab_bytes;
        slab_bytes = align256(slab_bytes + upload_bytes);
    }

    struct ScopedCudaMem {
        void* p = nullptr;
        ~ScopedCudaMem() noexcept {
            if (p) (void)cudaFree(p);
        }
        ScopedCudaMem(const ScopedCudaMem&) = delete;
        ScopedCudaMem& operator=(const ScopedCudaMem&) = delete;
        explicit ScopedCudaMem(void* ptr = nullptr) noexcept : p(ptr) {}
        void* release() noexcept {
            void* q = p;
            p = nullptr;
            return q;
        }
    };

    void* d_slab_raw = nullptr;
    const cudaError_t cerr = cudaMalloc(&d_slab_raw, static_cast<size_t>(slab_bytes));
    if (cerr != cudaSuccess || !d_slab_raw) {
        return set_err(err_out, std::string("cudaMalloc for vision slab failed: ") + cudaGetErrorString(cerr));
    }
    ScopedCudaMem slab_guard(d_slab_raw);

    std::vector<uint8_t> h_buf;
    std::vector<uint8_t> h_shard;
    for (size_t i = 0u; i < parsed.entries.size(); ++i) {
        const auto& e = parsed.entries[i];
        h_buf.resize(static_cast<size_t>(e.data_nbytes));
        ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(h_buf.data()), static_cast<std::streamsize>(e.data_nbytes))) {
            return set_err(err_out, std::string("short read loading vision tensor: ") + e.name);
        }
        const auto got = ds41::engram_pw::detail::sha256_bytes(h_buf.data(), h_buf.size());
        if (std::memcmp(got.data(), e.sha256, 32) != 0) {
            return set_err(err_out, std::string("SHA-256 mismatch loading vision tensor: ") + e.name);
        }
        const TensorSpec* sp = spec_by_name.at(e.name);
        const void* upload_ptr = h_buf.data();
        size_t upload_len = h_buf.size();
        if (tp_size > 1u && sp->shard_kind != ds41::vision_tp::VisionTensorShardKind::Replicated) {
            slice_bf16_for_tp_pack(h_buf, *sp, tp_rank, tp_size, h_shard);
            upload_ptr = h_shard.data();
            upload_len = h_shard.size();
        }
        void* dst = static_cast<uint8_t*>(slab_guard.p) + slab_offs[i];
        const cudaError_t mc = cudaMemcpyAsync(dst, upload_ptr, upload_len, cudaMemcpyHostToDevice, stream);
        if (mc != cudaSuccess) {
            return set_err(err_out, std::string("cudaMemcpyAsync vision tensor failed: ") + cudaGetErrorString(mc));
        }
        // Sync before reusing h_buf/h_shard for next tensor
        const cudaError_t sc = cudaStreamSynchronize(stream);
        if (sc != cudaSuccess) {
            return set_err(err_out, std::string("cudaStreamSynchronize vision upload failed: ") + cudaGetErrorString(sc));
        }
    }

    auto ptr_of = [&](const std::string& name) -> const __nv_bfloat16* {
        const size_t idx = parsed.name_to_idx.at(name);
        return reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(slab_guard.p) + slab_offs[idx]);
    };

    using C = VisionConfig1214;
    VisionWeights1214 tmp{};
    tmp.d_slab        = slab_guard.p;
    tmp.slab_bytes    = static_cast<size_t>(slab_bytes);
    tmp.zero_copy     = false;
    tmp.tp_rank       = tp_rank;
    tmp.tp_size       = tp_size;
    tmp.pack_sharded  = (tp_size > 1u);
    tmp.patch_proj_w  = ptr_of("vision.patch_embed.proj.weight");
    tmp.patch_proj_b  = ptr_of("vision.patch_embed.proj.bias");
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        auto& dst = tmp.blocks[i];
        dst.norm1_w         = ptr_of(b + "norm1.weight");
        dst.wqkv_contiguous = true;
        dst.wqkv_w          = ptr_of(b + "attn.wqkv.weight");
        dst.wqkv_b          = ptr_of(b + "attn.wqkv.bias");
        dst.wo_w            = ptr_of(b + "attn.wo.weight");
        dst.wo_ld           = geom.local_qkv_dim;
        dst.wo_b            = ptr_of(b + "attn.wo.bias");
        dst.norm2_w         = ptr_of(b + "norm2.weight");
        dst.mlp_w1_contiguous = true;
        dst.mlp_w1          = ptr_of(b + "mlp.w1.weight");
        dst.mlp_w2          = ptr_of(b + "mlp.w2.weight");
        dst.mlp_w2_ld       = geom.local_mlp_inter;
    }
    tmp.final_norm_w  = ptr_of("vision.norm.weight");
    tmp.aligner_w1_w  = ptr_of("aligner.w1.weight");
    tmp.aligner_w1_b  = ptr_of("aligner.w1.bias");
    tmp.aligner_w2_w  = ptr_of("aligner.w2.weight");
    tmp.aligner_w2_ld = geom.local_aligner_dim;
    tmp.aligner_w2_b  = ptr_of("aligner.w2.bias");
    tmp.image_start   = ptr_of("image_start");
    tmp.image_newline = ptr_of("image_newline");
    tmp.image_end     = ptr_of("image_end");
    tmp.populate_part_views();
    if (!tmp.valid()) {
        return set_err(err_out, "vision weights binding incomplete");
    }
    tmp.d_slab = slab_guard.release();
    out = tmp;
    return true;
}

bool load_vision_weights_from_offload_manager(
    ds41::vision_offload::VisionNvmeOffloadManager& mgr,
    VisionWeights1214& out,
    cudaStream_t stream,
    std::string* err_out,
    uint32_t tp_rank,
    uint32_t tp_size,
    bool* out_oom
) {
    if (out_oom) *out_oom = false;
    free_vision_weights(out);

    ds41::vision_tp::VisionTpGeometry geom{};
    if (!ds41::vision_tp::make_vision_tp_geometry(tp_rank, tp_size, geom)) {
        return set_err(err_out, "invalid vision TP geometry for offload reload");
    }
    if (tp_size != 1u || tp_rank != 0u) {
        return set_err(err_out, "lazy vision offload reload requires replicated TP1 geometry");
    }
    if (!mgr.is_initialized()) {
        return set_err(err_out, "VisionNvmeOffloadManager is not initialized");
    }

    const auto& descs = mgr.descs();
    const auto specs = build_expected_specs(1u);
    if (descs.size() != specs.size()) {
        return set_err(err_out, "vision offload manager tensor count mismatch");
    }

    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(descs.size());
    for (size_t i = 0u; i < descs.size(); ++i) {
        const auto& d = descs[i];
        std::string nm(d.name, ::strnlen(d.name, sizeof(d.name)));
        if (nm.empty() || !name_to_idx.emplace(std::move(nm), i).second) {
            return set_err(err_out, "vision offload manager has empty or duplicate tensor name");
        }
    }

    // Validate all 266 expected full replicated BF16 vision tensor specs before allocating VRAM.
    uint64_t expected_total_bytes = 0ULL;
    for (const auto& sp : specs) {
        auto it = name_to_idx.find(sp.name);
        if (it == name_to_idx.end()) {
            return set_err(err_out, "vision offload manager missing tensor: " + sp.name);
        }
        const auto& d = descs[it->second];
        if (d.dtype != ds41::pack::DTYPE_BF16) {
            return set_err(err_out, "vision offload tensor is not BF16: " + sp.name);
        }
        if (d.ndim != sp.ndim) {
            return set_err(err_out, "vision offload tensor ndim mismatch: " + sp.name);
        }
        for (uint32_t ax = 0u; ax < sp.ndim; ++ax) {
            if (d.shape[ax] != sp.shape[ax]) {
                return set_err(err_out, "vision offload tensor shape mismatch: " + sp.name);
            }
        }
        if (d.nbytes != sp.nbytes) {
            return set_err(err_out, "vision offload tensor byte count mismatch: " + sp.name);
        }
        expected_total_bytes += d.nbytes;
    }

    uint64_t slab_bytes = 0ULL;
    std::vector<uint64_t> slab_offs(descs.size(), 0ULL);
    for (size_t i = 0u; i < descs.size(); ++i) {
        slab_offs[i] = slab_bytes;
        slab_bytes = align256(slab_bytes + descs[i].nbytes);
    }

    struct ScopedCudaMem {
        void* p = nullptr;
        ~ScopedCudaMem() noexcept {
            if (p) (void)cudaFree(p);
        }
        ScopedCudaMem(const ScopedCudaMem&) = delete;
        ScopedCudaMem& operator=(const ScopedCudaMem&) = delete;
        explicit ScopedCudaMem(void* ptr = nullptr) noexcept : p(ptr) {}
        void* release() noexcept {
            void* q = p;
            p = nullptr;
            return q;
        }
    };

    void* d_slab_raw = nullptr;
    const cudaError_t cerr = cudaMalloc(&d_slab_raw, static_cast<size_t>(slab_bytes));
    if (cerr != cudaSuccess || !d_slab_raw) {
        if (cerr == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            if (out_oom) *out_oom = true;
        }
        return set_err(err_out, std::string("cudaMalloc for lazy vision slab failed: ") + cudaGetErrorString(cerr));
    }
    ScopedCudaMem slab_guard(d_slab_raw);

    struct StreamCopyCtx {
        uint8_t* d_slab = nullptr;
        const std::unordered_map<std::string, size_t>* name_to_idx = nullptr;
        const std::vector<ds41::vision_offload::Ds41Vis1TensorDesc>* descs = nullptr;
        const std::vector<uint64_t>* slab_offs = nullptr;
        cudaStream_t stream = nullptr;
        uint64_t copied_bytes = 0ULL;
    } sctx{static_cast<uint8_t*>(slab_guard.p), &name_to_idx, &descs, &slab_offs, stream, 0ULL};

    auto sink = [](void* raw_ctx,
                   const ds41::vision_offload::Ds41Vis1TensorDesc& desc,
                   uint64_t tensor_byte_off,
                   const uint8_t* host_ptr,
                   size_t chunk_bytes,
                   std::string* serr) noexcept -> bool {
        auto* c = static_cast<StreamCopyCtx*>(raw_ctx);
        try {
            const std::string nm(desc.name, ::strnlen(desc.name, sizeof(desc.name)));
            const auto it = c->name_to_idx->find(nm);
            if (it == c->name_to_idx->end()) {
                return set_err(serr, "unexpected tensor in vision offload stream: " + nm);
            }
            const size_t idx = it->second;
            const auto& exp = (*c->descs)[idx];
            if (tensor_byte_off > exp.nbytes || chunk_bytes > exp.nbytes - tensor_byte_off) {
                return set_err(serr, "vision offload chunk out of bounds for: " + nm);
            }
            uint8_t* dst = c->d_slab + (*c->slab_offs)[idx] + tensor_byte_off;
            const cudaError_t mc = cudaMemcpyAsync(dst, host_ptr, chunk_bytes, cudaMemcpyHostToDevice, c->stream);
            if (mc != cudaSuccess) {
                return set_err(serr, std::string("cudaMemcpyAsync lazy vision chunk failed: ") + cudaGetErrorString(mc));
            }
            const cudaError_t sc = cudaStreamSynchronize(c->stream);
            if (sc != cudaSuccess) {
                return set_err(serr, std::string("cudaStreamSynchronize lazy vision chunk failed: ") + cudaGetErrorString(sc));
            }
            c->copied_bytes += static_cast<uint64_t>(chunk_bytes);
            return true;
        } catch (...) {
            return set_err(serr, "exception copying lazy vision chunk to device");
        }
    };

    uint64_t streamed_bytes = 0ULL;
    if (!mgr.stream_verified_slices(
            &streamed_bytes, sink, &sctx,
            ds41::vision_offload::VisionNvmeOffloadManager::Clock::now(), err_out)) {
        return false;
    }
    if (streamed_bytes != expected_total_bytes || sctx.copied_bytes != expected_total_bytes) {
        return set_err(err_out, "vision offload streamed byte count mismatch");
    }

    auto ptr_of = [&](const std::string& name) -> const __nv_bfloat16* {
        const size_t idx = name_to_idx.at(name);
        return reinterpret_cast<const __nv_bfloat16*>(static_cast<const uint8_t*>(slab_guard.p) + slab_offs[idx]);
    };

    using C = VisionConfig1214;
    VisionWeights1214 tmp{};
    tmp.d_slab        = slab_guard.p;
    tmp.slab_bytes    = static_cast<size_t>(slab_bytes);
    tmp.zero_copy     = false;
    tmp.tp_rank       = tp_rank;
    tmp.tp_size       = tp_size;
    tmp.pack_sharded  = false;
    tmp.patch_proj_w  = ptr_of("vision.patch_embed.proj.weight");
    tmp.patch_proj_b  = ptr_of("vision.patch_embed.proj.bias");
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        auto& dst = tmp.blocks[i];
        dst.norm1_w         = ptr_of(b + "norm1.weight");
        dst.wqkv_contiguous = true;
        dst.wqkv_w          = ptr_of(b + "attn.wqkv.weight");
        dst.wqkv_b          = ptr_of(b + "attn.wqkv.bias");
        dst.wo_w            = ptr_of(b + "attn.wo.weight");
        dst.wo_ld           = geom.local_qkv_dim;
        dst.wo_b            = ptr_of(b + "attn.wo.bias");
        dst.norm2_w         = ptr_of(b + "norm2.weight");
        dst.mlp_w1_contiguous = true;
        dst.mlp_w1          = ptr_of(b + "mlp.w1.weight");
        dst.mlp_w2          = ptr_of(b + "mlp.w2.weight");
        dst.mlp_w2_ld       = geom.local_mlp_inter;
    }
    tmp.final_norm_w  = ptr_of("vision.norm.weight");
    tmp.aligner_w1_w  = ptr_of("aligner.w1.weight");
    tmp.aligner_w1_b  = ptr_of("aligner.w1.bias");
    tmp.aligner_w2_w  = ptr_of("aligner.w2.weight");
    tmp.aligner_w2_ld = geom.local_aligner_dim;
    tmp.aligner_w2_b  = ptr_of("aligner.w2.bias");
    tmp.image_start   = ptr_of("image_start");
    tmp.image_newline = ptr_of("image_newline");
    tmp.image_end     = ptr_of("image_end");
    tmp.populate_part_views();
    if (!tmp.valid()) {
        return set_err(err_out, "lazy vision weights binding incomplete");
    }
    tmp.d_slab = slab_guard.release();
    out = tmp;
    return true;
}

#endif // defined(__CUDACC__) || defined(DS41_USE_CUDART)

} // namespace ds41::vision
