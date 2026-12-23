#pragma once

// ============================================================================
// ds41_tp_weight_check.hpp: does a pack hold the slice this rank will read?
//
// With uneven shards a wrong slice still has a plausible shape, and the kernels would read
// the wrong rows or run past the tensor. These checks run once at bind time. Host only, no
// CUDA dependency. Every check returns nullptr when the tensor is fine, else what is wrong.
//
// Only world_size 3 is checked this strictly: world sizes 1, 2 and 4 also load partial
// bring-up packs, and their behaviour is unchanged. The one exception is a world_size 4 pack
// with 768-wide experts, which would take the world_size 3 kernels and scratch sizes.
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

struct Fp8Dims {
    int64_t rows       = 0;
    int64_t cols       = 0;
    int64_t scale_rows = 0;
    int64_t scale_cols = 0;
    bool    bytes_ok   = false; // dtype, alignment and byte counts (Fp8WeightView::fp8_block32_valid)
};

struct LayerShardDims {
    int64_t wq_b_rows    = 0;
    int64_t wo_a_rows    = 0;
    int64_t wo_b_cols    = 0;
    int64_t sink_elems   = 0;
    int64_t expert_inter = 0; // rows of a routed expert's w1
    Fp8Dims shared_w1;
    Fp8Dims shared_w3;
    Fp8Dims shared_w2;
};

// Does the pack hold the full shared experts? Rank 0 then runs them alone, else every rank runs its
// part. Each layer, DSpark's included, answers from its own weights: a wrong answer leaves the shared
// contribution out or adds it once per rank.
constexpr bool shared_is_replicated(int64_t shared_w1_rows, int world) noexcept {
    return world > 1 && shared_w1_rows == kMoeInterSize;
}

constexpr bool fp8_dims_are(const Fp8Dims& t, int64_t rows, int64_t cols) noexcept {
    return t.bytes_ok && t.rows == rows && t.cols == cols && t.scale_rows == rows / kScaleBlock &&
           t.scale_cols == cols / kScaleBlock;
}

constexpr const char* check_shared_experts(const LayerShardDims& d, int rank, int world) noexcept {
    const int64_t inter = d.shared_w1.rows;
    if (inter != moe_inter_range(rank, world).size() && inter != kMoeInterSize) {
        return "ffn.shared_experts width is neither full nor this rank's share";
    }
    if (!fp8_dims_are(d.shared_w1, inter, kHiddenSize)) return "ffn.shared_experts.w1 has a wrong weight or scale shape";
    if (!fp8_dims_are(d.shared_w3, inter, kHiddenSize)) return "ffn.shared_experts.w3 does not match w1";
    if (!fp8_dims_are(d.shared_w2, kHiddenSize, inter)) return "ffn.shared_experts.w2 does not match w1";
    return nullptr;
}

// The packer shards or replicates the shared experts of all layers alike. A layer that differs from
// the first one comes from another pack.
constexpr const char* check_same_shared_layout(int64_t first_w1_rows, int64_t w1_rows, int world) noexcept {
    return world == 3 && first_w1_rows != w1_rows ? "ffn.shared_experts width differs from the first layer's" : nullptr;
}

constexpr const char* check_layer_shards(const LayerShardDims& d, int rank, int world) noexcept {
    if (!valid_rank(rank, world)) return "invalid rank or world_size";
    if (world == 4 && d.expert_inter == moe_inter_range(0, 3).size()) return "ffn.experts are 768 wide, as in a world_size 3 pack";
    if (world != 3) return nullptr;
    const AttnShard a   = attn_shard(rank, world);
    const bool full     = d.wq_b_rows == int64_t{kNumHeads} * kHeadDim;
    const int64_t inter = moe_inter_range(rank, world).size();
    if (!full && d.wq_b_rows != a.q_rows) return "attn.wq_b rows are neither full nor this rank's heads";
    if (d.wo_a_rows != (full ? kOMidDim : a.o_mid)) return "attn.wo_a rows do not match attn.wq_b";
    if (d.wo_b_cols != kOMidDim && d.wo_b_cols != a.o_mid) return "attn.wo_b columns are neither full nor this rank's groups";
    // The kernels index the sink with the head offset of wq_b. A full sink next to sharded projections
    // would give rank 2 heads 0..15 instead of 48..63.
    if (d.sink_elems != (full ? kNumHeads : a.heads)) return "attn.attn_sink heads do not match attn.wq_b";
    if (d.expert_inter != inter) return "ffn.experts width is not this rank's share";
    return check_shared_experts(d, rank, world);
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
