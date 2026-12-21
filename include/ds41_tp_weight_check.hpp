#pragma once

// ============================================================================
// ds41_tp_weight_check.hpp: does a pack hold the slice this rank will read?
//
// With uneven shards a wrong slice still has a plausible shape, and the kernels would read
// the wrong rows or run past the tensor. These checks run once at bind time. Host only, no
// CUDA dependency. Every check returns nullptr when the tensor is fine, else what is wrong.
//
// Only world_size 3 is checked this strictly: world sizes 1, 2 and 4 also load partial
// bring-up packs, and their behaviour is unchanged.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <cstdint>

namespace ds41::tp {

// First global vocabulary row of a head shard with `rows` rows, or -1 if `rows` is not this
// rank's shard. `rank * rows` is wrong at world_size 3: 2 * 43072 = 86144, not 86208.
constexpr int head_vocab_offset(int64_t rows, int rank, int world) noexcept {
    if (!valid_rank(rank, world) || rows <= 0 || rows > kVocabSize) return -1;
    if (rows == kVocabSize) return 0;
    if (world != 3) return static_cast<int>(rank * rows);
    const Range v = vocab_range(rank, world);
    return rows == v.size() ? static_cast<int>(v.first) : -1;
}

// True if the shard is exactly this rank's part of a head split over all ranks.
constexpr bool head_shard_is_complete(int64_t rows, int64_t offset, int rank, int world) noexcept {
    const Range v = vocab_range(rank, world);
    return v.size() > 0 && rows == v.size() && offset == v.first;
}

struct LayerShardDims {
    int64_t wq_b_rows    = 0;
    int64_t wo_a_rows    = 0;
    int64_t wo_b_cols    = 0;
    int64_t sink_elems   = 0;
    int64_t shared_inter = 0; // rows of shared_experts.w1
    int64_t expert_inter = 0; // rows of a routed expert's w1
};

constexpr const char* check_layer_shards(const LayerShardDims& d, int rank, int world) noexcept {
    if (!valid_rank(rank, world)) return "invalid rank or world_size";
    if (world != 3) return nullptr;
    const AttnShard a   = attn_shard(rank, world);
    const bool full     = d.wq_b_rows == int64_t{kNumHeads} * kHeadDim;
    const int64_t inter = moe_inter_range(rank, world).size();
    if (!full && d.wq_b_rows != a.q_rows) return "attn.wq_b rows are neither full nor this rank's heads";
    if (d.wo_a_rows != (full ? kOMidDim : a.o_mid)) return "attn.wo_a rows do not match attn.wq_b";
    if (d.wo_b_cols != kOMidDim && d.wo_b_cols != a.o_mid) return "attn.wo_b columns are neither full nor this rank's groups";
    if (d.sink_elems < (full ? kNumHeads : a.heads)) return "attn.attn_sink has too few heads";
    if (d.expert_inter != inter) return "ffn.experts width is not this rank's share";
    // Replicated shared experts run on rank 0 only.
    if (d.shared_inter != inter && d.shared_inter != kMoeInterSize) return "ffn.shared_experts width is neither full nor this rank's share";
    return nullptr;
}

// Header of `ds41_cert_int8_head_rank{r}.bin`.
constexpr const char* check_cert_header(int64_t vocab_total, int64_t vocab_local, int64_t vocab_offset,
                                        int64_t file_rank, int64_t file_world, int rank, int world) noexcept {
    if (world != 3) return nullptr;
    if (file_rank != rank || file_world != world) return "written for another rank or world_size";
    if (vocab_total != kVocabSize || !head_shard_is_complete(vocab_local, vocab_offset, rank, world)) {
        return "vocabulary slice is not this rank's";
    }
    return nullptr;
}

} // namespace ds41::tp
