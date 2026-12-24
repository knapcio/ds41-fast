#pragma once

#include "ds41_dspark_diet.hpp"
#include "ds41_gumbel_top8_switch.hpp"

namespace ds41::gumbel_1ag {
using dspark_diet_p20a::ShortlistCandI8;
inline constexpr int kLocal = 64;
inline constexpr int kUnion = kWorldSize * kLocal; // 4 x 64 = 256 also at two ranks (2 x 2 x 64): intentional TP=4 parity
inline constexpr int kTiles = 16;
inline constexpr int kTileSize = 2048;
inline constexpr int kIdBits = 17;
inline constexpr unsigned kIdMask = (1u << kIdBits) - 1;
// The shortlist is taken per shard of a quarter of the vocabulary, not per rank. Two ranks hold two shards each and
// gather the same 4 x 64 candidates in the same order as four ranks, so everything behind the gather is shared.
inline constexpr int kShardVocab = kVocabSize / kWorldSize;
inline constexpr int kMaxShardsPerRank = 2;
static_assert(kVocabSize <= (1 << kIdBits) && kShardVocab <= kTiles * kTileSize);
// The scratch of the Top-128 shortlist holds this rank's shards and their partial sorts.
static_assert(kMaxShardsPerRank * kLocal <= dspark_diet_p20a::kShortlistTopS);
static_assert(kMaxShardsPerRank * kTiles * sizeof(uint64_t) <= sizeof(ShortlistCandI8));

// Shards of a rank with `vocab` rows. 0: its rows are not whole shards (three ranks) or do not fit the scratch.
inline constexpr int shards_per_rank(int vocab) noexcept {
    const int n = vocab > 0 && vocab % kShardVocab == 0 ? vocab / kShardVocab : 0;
    return n <= kMaxShardsPerRank ? n : 0;
}

inline bool enabled() noexcept {
    return dspark_diet_p20a::env_bool_default("DS41_DSPARK_GUMBEL_1AG", false);
}

// shared_top8 includes the runtime's Gumbel verifier check. BlockVerify
// requires dense, matching q logits and must never take this path.
inline bool eligible(bool ready, bool shared_top8, bool need_logits, bool ring, bool fused,
                     bool refiner, bool history_bias, bool residual, bool hybrid,
                     int batch, int depth, int dim, int vocab) noexcept {
    return ready && shared_top8 && !need_logits && ring && fused && !refiner &&
           !history_bias && !residual && !hybrid && batch == 1 && depth >= 2 &&
           depth <= dspark_diet_p20a::kShortlistMaxDepth &&
           dim == dspark_diet_p20a::kShortlistMaxDim && shards_per_rank(vocab) > 0;
}

// One rank's part of the gather: [shard][depth][kLocal].
inline constexpr size_t rank_bytes(int depth, int vocab) noexcept {
    return size_t(shards_per_rank(vocab)) * size_t(depth) * kLocal * sizeof(ShortlistCandI8);
}

// Descending finite float, ascending token. Canonicalize signed zero.
// Key 0 is reserved for invalid logits and padding, including empty tiles.
#ifdef __CUDACC__
#define DS41_SL_HD __host__ __device__ __forceinline__
#else
#define DS41_SL_HD inline
#endif
DS41_SL_HD uint64_t key(float v, int id) noexcept {
    unsigned bits = dspark_diet_p20a::f32_to_u32_bits(v);
    if ((bits & 0x7fffffffu) >= 0x7f800000u || id < 0) return 0;
    if ((bits << 1) == 0) bits = 0;
    const unsigned ordered = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
    return (uint64_t(ordered) << kIdBits) | (kIdMask - unsigned(id));
}
DS41_SL_HD int token(uint64_t k) noexcept {
    return k ? int(kIdMask - (unsigned(k) & kIdMask)) : -1;
}
DS41_SL_HD float value(uint64_t k) noexcept {
    const unsigned ordered = unsigned(k >> kIdBits);
    return dspark_diet_p20a::u32_bits_to_f32((ordered >> 31) ? ordered ^ 0x80000000u : ~ordered);
}
// P17F consumes 12+2+1+1 slots. Once gathered, these are storage
// positions only. No originating rank can crowd out another's best logits.
DS41_SL_HD int first_slot(int r) noexcept { return r == 0 ? 0 : r == 1 ? 12 : 12 + r; }
DS41_SL_HD gumbel_top8::RankTop12LseCand packet(const uint64_t* top, int r,
                                                  float inv, float mx, float sum) noexcept {
    gumbel_top8::RankTop12LseCand pkt{};
    const int count = gumbel_top8::asym_rank_k_local(r, kWorldSize);
    for (int i = 0; i < count; ++i) {
        const uint64_t v = top[first_slot(r) + i];
        pkt.id[i] = token(v);
        pkt.v[i] = v ? value(v) : -INFINITY;
    }
    pkt.inv_t_used = inv;
    pkt.res_max = r == 0 ? mx : -INFINITY;
    pkt.res_sum = r == 0 ? sum : 0.f;
    pkt.res_lse = gumbel_top8::lse_finalize_scaled(pkt.res_max, pkt.res_sum);
    return pkt;
}
#undef DS41_SL_HD
} // namespace ds41::gumbel_1ag
