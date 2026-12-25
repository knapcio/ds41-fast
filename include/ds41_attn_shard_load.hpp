#pragma once

// ============================================================================
// include/ds41_attn_shard_load.hpp: two nodes keep only their own heads of the decoder attention
//
// The pack of two ranks holds wq_b, wo_a and wo_b whole on both. The encoder layers 0..19 need them whole: CQSP-64
// prefill computes all 64 heads for a rank's rows. Layers 20..39 and the draft layers split the heads in every pass, so
// a rank reads the rows (wq_b, wo_a, attn_sink) or the columns (wo_b) of its 32 heads and nothing else. The loader then
// places only those: 56 MiB less per layer and rank, 1,288 MiB together, which DS41_TP2_AVG_CAP=auto gives to experts.
//
// The layers then look like those of a pack written with --shard-attn-decoder, which the runtime knows
// (`attn_sharded_in_pack`). The pack file does not change. Host only, no CUDA dependency.
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_tp_layout.hpp"
#include "ds41_vmm_loader.hpp"

#include <cstdlib>
#include <cstring>
#include <string_view>

namespace ds41::attn_shard_load {

inline constexpr bool kDefaultOn = false; // with two ranks

// Two ranks run CQSP-64 in the decoder layers on request only.
inline bool dec_cqsp64_requested() noexcept {
    const char* v = std::getenv("DS41_DEC_CQSP64");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                 std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0);
}

struct Decision {
    bool        on   = false;
    const char* note = nullptr; // why an explicit request has no effect
};

// `env` is DS41_SHARD_ATTN_DECODER. `dec_cqsp64`: DS41_DEC_CQSP64 is on for these ranks, which computes all heads of the
// decoder layers on every rank.
inline constexpr Decision decide(int world_size, const char* env, bool dec_cqsp64) noexcept {
    const bool asked = env_is_explicitly_set(env) && parse_bool_with_default(env, false);
    if (world_size != 2) return {false, asked ? "DS41_SHARD_ATTN_DECODER applies to two nodes only" : nullptr};
    if (!parse_bool_with_default(env, kDefaultOn)) return {};
    if (dec_cqsp64) return {false, asked ? "DS41_DEC_CQSP64=1 needs the whole attention matrices" : nullptr};
    return {true, nullptr};
}

// PackLoadOptions::block_of. A tensor with another shape, for example of a pack that is sharded already, stays as it is.
inline pack::TensorBlock block_of(const pack::TensorEntry& e, int rank, int world) noexcept {
    std::string_view name(e.name, strnlen(e.name, sizeof(e.name)));
    const auto take = [&name](std::string_view prefix) noexcept {
        if (name.substr(0, prefix.size()) != prefix) return false;
        name.remove_prefix(prefix.size());
        return true;
    };
    const bool draft = take("mtp.");
    if (!draft && !take("layers.")) return {};
    int layer = 0;
    size_t digits = 0;
    for (; digits < name.size() && digits < 3u && name[digits] >= '0' && name[digits] <= '9'; ++digits) {
        layer = layer * 10 + (name[digits] - '0');
    }
    name.remove_prefix(digits);
    if (digits == 0u || (!draft && layer < kNumEncoderLayers) || !take(".attn.")) return {};

    const tp::AttnShard s = tp::attn_shard(rank, world);
    const auto is = [&e](uint32_t dtype, uint64_t rows, uint64_t cols) noexcept {
        return e.dtype == dtype && e.shape[0] == rows && (cols == 0u ? e.ndim == 1u : e.ndim == 2u && e.shape[1] == cols);
    };
    const auto rows = [](int first, int n, uint64_t cols) noexcept {
        return pack::TensorBlock{static_cast<uint64_t>(first), static_cast<uint64_t>(n), 0u, cols};
    };
    if (name == "wq_b.weight" && is(pack::DTYPE_F8_E4M3, uint64_t{kNumHeads} * kHeadDim, kQLoraRank)) {
        return rows(s.q_first, s.q_rows, kQLoraRank);
    }
    if (name == "wo_a.weight" && is(pack::DTYPE_F8_E4M3, tp::kOMidDim, tp::kGroupInDim)) {
        return rows(s.o_mid_first, s.o_mid, tp::kGroupInDim);
    }
    if (name == "attn_sink" && (is(pack::DTYPE_F32, kNumHeads, 0u) || is(pack::DTYPE_BF16, kNumHeads, 0u))) {
        return rows(s.head_first, s.heads, 1u);
    }
    if (name == "wo_b.weight" && is(pack::DTYPE_F8_E4M3, kHiddenSize, tp::kOMidDim)) {
        return {0u, static_cast<uint64_t>(kHiddenSize), static_cast<uint64_t>(s.o_mid_first), static_cast<uint64_t>(s.o_mid)};
    }
    return {};
}

} // namespace ds41::attn_shard_load
