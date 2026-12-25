#pragma once

// ============================================================================
// ds41_tp_layout.hpp: tensor-parallel sharding geometry for world_size 1..4.
//
// Single source of truth for "which rank owns which slice". Host + device, no
// allocation, no CUDA dependency.
//
//   world_size == 4: every range equals the historical `rank * (dim / 4)` split
//                    (static_asserts below), so existing packs and kernels are
//                    unaffected.
//   world_size == 3: 64 heads, 8 output groups and 129,280 vocab rows do not divide
//                    by 3, so ranges are uneven and callers must use begin()/size()
//                    instead of `rank * local_size`.
//   world_size == 2: every dimension divides evenly by 2 (32 heads, 4 groups, 1152
//                    MoE inter, 64,640 vocab, 12/24 Engram columns).
//
// Rules that keep the sharded result exact:
//   1. Attention is sharded by output group (8 heads, 4096 -> 1024 in `wo_a`), never
//      by head. `wo_a` is block-diagonal per group and its output is quantized to
//      MXFP8 before `wo_b`; splitting a group would need another reduction ahead of
//      that quantization.
//   2. Every weight split lands on a multiple of 32 (the UE8M0 scale block).
//   3. Partial sums are added in a fixed rank order (canonical_sum). That order is
//      part of the numerics: results are reproducible for a given world_size, but
//      TP3 and TP4 are different FP32 expressions and are not bit-identical.
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define DS41_TP_HD __host__ __device__
#else
#define DS41_TP_HD
#endif

namespace ds41::tp {

inline constexpr int kMaxWorld       = kWorldSize; // 4
inline constexpr int kScaleBlock     = 32;         // MXFP8 / MXFP4 UE8M0 block
inline constexpr int kHeadsPerGroup  = kNumHeads / kOGroups;       // 8
inline constexpr int kGroupInDim     = kHeadsPerGroup * kHeadDim;  // 4096
inline constexpr int kOMidDim        = kOGroups * kOLoraRank;      // 8192
inline constexpr int kEngramWkvRows  = 25600;                      // layers.{1,14}.engram.wkv
inline constexpr int kEngramHashCols = 24;                         // 3 n-gram orders x 8 heads

static_assert(kNumHeads % kOGroups == 0);

// World sizes the ring kernels and the kernels that write its transmit slot are built for. Launchers check it;
// which features run is decided in ds41_tp_policy.hpp.
DS41_TP_HD constexpr bool ring_world(int world) noexcept { return world == 2 || world == 3 || world == 4; }

struct Range {
    int64_t first = 0;
    int64_t last  = 0; // exclusive
    DS41_TP_HD constexpr int64_t begin() const noexcept { return first; }
    DS41_TP_HD constexpr int64_t end() const noexcept { return last; }
    DS41_TP_HD constexpr int64_t size() const noexcept { return last - first; }
    DS41_TP_HD constexpr bool operator==(const Range& o) const noexcept {
        return first == o.first && last == o.last;
    }
};

DS41_TP_HD constexpr bool valid_rank(int rank, int world) noexcept {
    return world >= 1 && world <= kMaxWorld && rank >= 0 && rank < world;
}

// Splits `total` into `world` contiguous ranges whose boundaries are multiples of
// `block`. Spare blocks go to the lowest ranks; a tail shorter than one block goes to
// the last rank. Invalid arguments give an empty range.
DS41_TP_HD constexpr Range split_blocks(int64_t total, int64_t block, int rank, int world) noexcept {
    if (!valid_rank(rank, world) || total <= 0 || block <= 0) return {};
    const int64_t blocks = total / block;
    const int64_t base   = blocks / world;
    const int64_t spare  = blocks % world;
    const int64_t r      = rank;
    const int64_t lo     = r * base + (r < spare ? r : spare);
    const int64_t hi     = lo + base + (r < spare ? 1 : 0);
    return {lo * block, rank == world - 1 ? total : hi * block};
}

// --- Attention ---------------------------------------------------------------
DS41_TP_HD constexpr Range group_range(int rank, int world) noexcept {
    return split_blocks(kOGroups, 1, rank, world);
}
DS41_TP_HD constexpr Range head_range(int rank, int world) noexcept {
    const Range g = group_range(rank, world);
    return {g.first * kHeadsPerGroup, g.last * kHeadsPerGroup};
}
DS41_TP_HD constexpr Range wq_b_rows(int rank, int world) noexcept {
    const Range h = head_range(rank, world);
    return {h.first * kHeadDim, h.last * kHeadDim};
}
// Rows of `wo_a` and columns of `wo_b`.
DS41_TP_HD constexpr Range o_mid_range(int rank, int world) noexcept {
    const Range g = group_range(rank, world);
    return {g.first * kOLoraRank, g.last * kOLoraRank};
}
// Columns of slice `r` when one pass over the whole `wo_b` (`total` columns) forms every rank's partial.
// `full` is the width of slice 0. Four ranks: equal slices. Three ranks: 3072, 3072 and the last 2048.
template <int W>
DS41_TP_HD constexpr int wob_slice_cols(int r, int full, int total) noexcept {
    if constexpr (W == 3) return r == 2 ? total - 2 * full : full;
    else return full;
}
// Largest per-rank head count: sizes symmetric buffers and wire strides.
DS41_TP_HD constexpr int max_heads(int world) noexcept {
    return static_cast<int>(head_range(0, world).size());
}

// Everything the attention call sites need, as ints. `*_first` are global offsets into the
// replicated (full) tensors. A pack that already stores only the rank's heads uses offset 0,
// see the *_off() helpers.
struct AttnShard {
    int heads       = 0; // 24 / 24 / 16 at world_size 3
    int head_first  = 0;
    int groups      = 0; // 3 / 3 / 2
    int group_first = 0;
    int o_mid       = 0; // rows of wo_a and columns of wo_b: 3072 / 3072 / 2048
    int o_mid_first = 0;
    int q_rows      = 0; // rows of wq_b: 12288 / 12288 / 8192
    int q_first     = 0;

    DS41_TP_HD constexpr int wq_b_off(bool sharded_in_pack) const noexcept { return sharded_in_pack ? 0 : q_first; }
    DS41_TP_HD constexpr int head_off(bool sharded_in_pack) const noexcept { return sharded_in_pack ? 0 : head_first; }
    DS41_TP_HD constexpr int group_off(bool sharded_in_pack) const noexcept { return sharded_in_pack ? 0 : group_first; }
    DS41_TP_HD constexpr int wo_a_off(bool sharded_in_pack) const noexcept { return sharded_in_pack ? 0 : o_mid_first; }
    // `wo_b` is column-sharded and its layout is recognised by the column count.
    DS41_TP_HD constexpr int wo_b_col_off(int wo_b_cols) const noexcept { return wo_b_cols == o_mid ? 0 : o_mid_first; }
    DS41_TP_HD constexpr bool has_wo_b(int wo_b_cols) const noexcept {
        return o_mid > 0 && wo_b_col_off(wo_b_cols) + o_mid <= wo_b_cols;
    }
};
DS41_TP_HD constexpr AttnShard attn_shard(int rank, int world) noexcept {
    const Range h = head_range(rank, world);
    const Range g = group_range(rank, world);
    const Range o = o_mid_range(rank, world);
    const Range q = wq_b_rows(rank, world);
    AttnShard s{};
    s.heads       = static_cast<int>(h.size());
    s.head_first  = static_cast<int>(h.first);
    s.groups      = static_cast<int>(g.size());
    s.group_first = static_cast<int>(g.first);
    s.o_mid       = static_cast<int>(o.size());
    s.o_mid_first = static_cast<int>(o.first);
    s.q_rows      = static_cast<int>(q.size());
    s.q_first     = static_cast<int>(q.first);
    return s;
}
// Buffer sizes use the widest rank (rank 0) on every rank, so all ranks report the same
// scratch footprint and the KV/admission agreement at startup cannot diverge.
DS41_TP_HD constexpr AttnShard max_attn_shard(int world) noexcept { return attn_shard(0, world); }

// Kernels that own 16 heads per CTA tile 16, 32 or 64 local heads exactly. 24 heads take two
// launches, a 16-head tile [0, 16) and an 8-head tail tile [16, 24): every head is computed once,
// and no CTA reads or writes past the last head.
struct HeadWindow {
    int first = 0;
    int tiles = 0; // CTAs per row
    int heads = 0; // heads per CTA: 16, or 8 for the tail tile
};
DS41_TP_HD constexpr int num_head16_windows(int heads) noexcept {
    return heads < 16 || (heads & 7) != 0 ? 0 : ((heads & 15) == 0 ? 1 : 2);
}
DS41_TP_HD constexpr HeadWindow head16_window(int heads, int i) noexcept {
    HeadWindow w{};
    if (i < 0 || i >= num_head16_windows(heads)) return w;
    w.first = i == 0 ? 0 : heads & ~15;
    w.tiles = i == 0 ? heads / 16 : 1;
    w.heads = i == 0 ? 16 : heads & 15;
    return w;
}

// --- MoE, vocabulary, replicated projections computed in shards --------------
DS41_TP_HD constexpr Range moe_inter_range(int rank, int world) noexcept {
    return split_blocks(kMoeInterSize, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr Range vocab_range(int rank, int world) noexcept {
    return split_blocks(kVocabSize, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr Range hidden_range(int rank, int world) noexcept {
    return split_blocks(kHiddenSize, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr Range q_lora_range(int rank, int world) noexcept {
    return split_blocks(kQLoraRank, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr Range kv_latent_range(int rank, int world) noexcept {
    return split_blocks(kHeadDim, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr Range engram_wkv_range(int rank, int world) noexcept {
    return split_blocks(kEngramWkvRows, kScaleBlock, rank, world);
}
DS41_TP_HD constexpr int vocab_owner(int64_t token, int world) noexcept {
    for (int r = 0; r < world && r < kMaxWorld; ++r) {
        const Range v = vocab_range(r, world);
        if (token >= v.first && token < v.last) return r;
    }
    return -1;
}
// Engram NVMe shards: hash column h (0..23) lives on rank h % world.
DS41_TP_HD constexpr int engram_owner(int hash_col, int world) noexcept {
    return (hash_col < 0 || hash_col >= kEngramHashCols || world < 1) ? -1 : hash_col % world;
}

// --- Sequence-parallel prefill rows ------------------------------------------
// TP4 keeps the shipped stride (M + 3) / 4. TP3 and TP2 round up to an even stride so that no
// 2:1 KV compression pair straddles two ranks. The last ranks may be short or empty.
DS41_TP_HD constexpr int64_t sp_stride(int64_t rows, int world) noexcept {
    if (rows <= 0 || world < 1 || world > kMaxWorld) return 0;
    const int64_t s = (rows + world - 1) / world;
    return (world == 2 || world == 3) ? ((s + 1) & ~int64_t{1}) : s;
}
DS41_TP_HD constexpr Range sp_rows(int64_t rows, int rank, int world) noexcept {
    if (!valid_rank(rank, world) || rows <= 0) return {};
    const int64_t s  = sp_stride(rows, world);
    const int64_t lo = rank * s < rows ? rank * s : rows;
    const int64_t hi = lo + s < rows ? lo + s : rows;
    return {lo, hi};
}
// Sequence-parallel prefill exists for two, three and four ranks.
DS41_TP_HD constexpr bool sp_capable(int world) noexcept { return ring_world(world); }
// Cyclic rows of the CED tail: which rank owns global row `m`, and where. Four ranks ship with W = 4.
// DS41_TP3_CYCLIC3_CED runs the same kernels with W = 3. The expressions of W = 4 are the shipped ones, so the
// machine code of four ranks does not change.
template <int W>
struct CyclicRows {
    static_assert(W == 2 || W == 3 || W == 4);
    static DS41_TP_HD constexpr int owner(int m) noexcept {
        if constexpr (W == 4) return m & 3;
        else if constexpr (W == 2) return m & 1;
        else return m % 3;
    }
    static DS41_TP_HD constexpr int slot(int m) noexcept {
        if constexpr (W == 4) return m >> 2;
        else if constexpr (W == 2) return m >> 1;
        else return m / 3;
    }
    static DS41_TP_HD constexpr int row(int slot, int rank) noexcept {
        if constexpr (W == 4) return (slot << 2) | rank;
        else if constexpr (W == 2) return (slot << 1) | rank;
        else return slot * 3 + rank;
    }
    // First slot of `rank` whose row is not below `off`.
    static DS41_TP_HD constexpr int first(int off, int rank) noexcept {
        if constexpr (W == 4) return (off <= 0) ? 0 : ((off + 3 - rank) >> 2);
        else if constexpr (W == 2) return (off <= 0) ? 0 : ((off + 1 - rank) >> 1);
        else return (off <= 0) ? 0 : (off + 2 - rank) / 3;
    }
};
// World size that fixes the row strides and buffer capacities of SP prefill. World size 1
// never runs it and keeps the four-rank sizes.
DS41_TP_HD constexpr int sp_layout_world(int world) noexcept {
    return (world == 2 || world == 3) ? world : kMaxWorld;
}
// Rows of an all-gather over `rows`: every rank sends sp_stride() rows. Buffers sized from
// `max_rows` hold any chunk up to `max_rows`, because the value never decreases with `rows`.
DS41_TP_HD constexpr int64_t sp_pad_rows(int64_t rows, int world) noexcept {
    return sp_stride(rows, world) * world;
}
// Rows of the per-row runtime buffers for chunks of up to `max_rows` rows, a multiple of 4. The CED tail drops the
// first `off` rows and gathers the rest in place, so a gather ends at off + sp_pad_rows(rows - off): up to 3 rows
// behind the chunk with four ranks, 5 with three. `max_rows` rounded up plus 4 is one row short of that.
DS41_TP_HD constexpr int64_t sp_alloc_rows(int64_t max_rows, int world) noexcept {
    return ((max_rows + 3) & ~int64_t{3}) + (world == 3 ? 8 : 4);
}
// Half A of a two-half chunk must be a multiple of this. Then sp_pad_rows(A) == A, the padded
// halves never need more rows than the padded chunk, and A splits evenly across the ranks.
DS41_TP_HD constexpr int sp_half_align(int world) noexcept { return world == 3 ? 6 : 4; }

// --- Peers -------------------------------------------------------------------
// TP4: 1-factorization of K4, peer = rank ^ (k + 1).
// TP3: k = 0 is the next rank (cable on port 0), k = 1 the previous rank (port 1).
//      A switchless 3-node ring is K3, so both peers are one hop away.
DS41_TP_HD constexpr int num_peers(int world) noexcept {
    return (world >= 1 && world <= kMaxWorld) ? world - 1 : 0;
}
// The orders without range checks, for device code that already knows its peers.
DS41_TP_HD constexpr int tp4_peer_rank(int self, int k) noexcept { return self ^ (k + 1); }
DS41_TP_HD constexpr int tp4_peer_index(int self, int peer) noexcept { return (self ^ peer) - 1; }
DS41_TP_HD constexpr int tp3_peer_rank(int self, int k) noexcept { return (self + 1 + k) % 3; }
DS41_TP_HD constexpr int tp3_peer_index(int self, int peer) noexcept { return (peer - self + 3) % 3 - 1; }
DS41_TP_HD constexpr int tp2_peer_rank(int self, int k) noexcept { return k == 0 ? (self ^ 1) : -1; }
DS41_TP_HD constexpr int tp2_peer_index(int self, int peer) noexcept { return peer == (self ^ 1) ? 0 : -1; }

DS41_TP_HD constexpr int peer_rank(int self, int k, int world) noexcept {
    if (!valid_rank(self, world) || k < 0 || k >= num_peers(world)) return -1;
    if (world == 2) return tp2_peer_rank(self, k);
    return world == 3 ? tp3_peer_rank(self, k) : tp4_peer_rank(self, k);
}
DS41_TP_HD constexpr int peer_index(int self, int peer, int world) noexcept {
    if (!valid_rank(self, world) || !valid_rank(peer, world) || self == peer) return -1;
    if (world == 2) return tp2_peer_index(self, peer);
    return world == 3 ? tp3_peer_index(self, peer) : tp4_peer_index(self, peer);
}

// --- Canonical FP32 reduction ------------------------------------------------
DS41_TP_HD constexpr float canonical_sum(float r0, float r1, float r2, float r3, int world) noexcept {
    switch (world) {
        case 4:  return (r0 + r1) + (r2 + r3);
        case 3:  return (r0 + r1) + r2;
        case 2:  return r0 + r1;
        default: return r0;
    }
}

// --- Engine readiness --------------------------------------------------------
// world_size 3 is experimental: the engine refuses it unless the operator opts in with
// DS41_ENABLE_TP3=1 on every rank. What runs with three ranks is in ds41_tp_policy.hpp.
inline constexpr const char* kEnableTp3Env = "DS41_ENABLE_TP3";

// Only the exact value "1" opts in. Anything else, including unset, keeps the refusal.
constexpr bool parse_enable_tp3(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
constexpr bool runtime_supports_world(int world, bool tp3_opt_in = false) noexcept {
    return world == 1 || world == 2 || world == 4 || (world == 3 && tp3_opt_in);
}

// --- Weight bytes per rank ---------------------------------------------------
// From the checkpoint tensor shapes. Hybrid scales use the 2-bit row size for every row,
// the upper bound for the audited 1214 experts (span <= 3).
struct RankWeightBytes {
    uint64_t experts        = 0; // 40 x 384 + 3 x 128 routed experts
    uint64_t shared_experts = 0;
    uint64_t attn_sharded   = 0; // wq_b + wo_a + wo_b if only the rank's heads are packed
    uint64_t attn_full      = 0; // the same tensors replicated (current pack format)
    uint64_t lm_head        = 0; // BF16 rows
    uint64_t cert_head      = 0; // INT8 rows
};

constexpr uint64_t hybrid_2bit_row_bytes(uint64_t scale_cols) noexcept {
    return 2u + (scale_cols + 3u) / 4u;
}

constexpr uint64_t routed_expert_bytes(int rank, int world) noexcept {
    const uint64_t inter = static_cast<uint64_t>(moe_inter_range(rank, world).size());
    const uint64_t h     = kHiddenSize;
    const uint64_t fp4   = 3u * inter * h / 2u;
    const uint64_t scale = 2u * inter * hybrid_2bit_row_bytes(h / kScaleBlock) +
                           h * hybrid_2bit_row_bytes(inter / kScaleBlock);
    return fp4 + scale;
}

constexpr uint64_t fp8_bytes(uint64_t rows, uint64_t cols) noexcept {
    return rows * cols + (rows / kScaleBlock) * (cols / kScaleBlock);
}

constexpr RankWeightBytes rank_weight_bytes(int rank, int world) noexcept {
    constexpr uint64_t blocks = kNumLayers + kDsparkLayers; // 43
    const uint64_t inter = static_cast<uint64_t>(moe_inter_range(rank, world).size());
    const uint64_t heads = static_cast<uint64_t>(wq_b_rows(rank, world).size());
    const uint64_t mid   = static_cast<uint64_t>(o_mid_range(rank, world).size());
    const uint64_t vocab = static_cast<uint64_t>(vocab_range(rank, world).size());
    RankWeightBytes b{};
    b.experts = routed_expert_bytes(rank, world) *
                (uint64_t{kNumLayers} * kNumRoutedExperts + uint64_t{kDsparkLayers} * kDsparkRoutedExperts);
    b.shared_experts = blocks * 3u * fp8_bytes(inter, kHiddenSize);
    b.attn_sharded = blocks * (fp8_bytes(heads, kQLoraRank) + fp8_bytes(mid, kGroupInDim) +
                               fp8_bytes(kHiddenSize, mid));
    b.attn_full = blocks * (fp8_bytes(uint64_t{kNumHeads} * kHeadDim, kQLoraRank) +
                            fp8_bytes(kOMidDim, kGroupInDim) + fp8_bytes(kHiddenSize, kOMidDim));
    b.lm_head   = vocab * kHiddenSize * 2u;
    b.cert_head = vocab * (kHiddenSize + 12u);
    return b;
}

// --- TP4 is unchanged --------------------------------------------------------
namespace detail {
constexpr bool tp4_matches_legacy() noexcept {
    for (int r = 0; r < 4; ++r) {
        const auto even = [r](int64_t total) { return Range{r * (total / 4), (r + 1) * (total / 4)}; };
        if (!(head_range(r, 4) == even(kNumHeads)) || !(group_range(r, 4) == even(kOGroups)) ||
            !(moe_inter_range(r, 4) == even(kMoeInterSize)) || !(vocab_range(r, 4) == even(kVocabSize)) ||
            !(hidden_range(r, 4) == even(kHiddenSize)) || !(q_lora_range(r, 4) == even(kQLoraRank)) ||
            !(kv_latent_range(r, 4) == even(kHeadDim)) || !(engram_wkv_range(r, 4) == even(kEngramWkvRows))) {
            return false;
        }
    }
    return true;
}
} // namespace detail
static_assert(detail::tp4_matches_legacy(), "TP4 geometry must stay rank * (dim / 4)");
static_assert(max_heads(4) == kHeadsPerRank);
static_assert(head_range(0, 3).size() == 24 && head_range(1, 3).size() == 24 && head_range(2, 3).size() == 16);
static_assert(attn_shard(2, 3).head_first == 48 && attn_shard(2, 3).group_first == 6 &&
              attn_shard(2, 3).o_mid_first == 6144 && attn_shard(2, 3).q_first == 24576);
static_assert(wob_slice_cols<3>(0, 3072, kOMidDim) == o_mid_range(1, 3).size() &&
              wob_slice_cols<3>(2, 3072, kOMidDim) == o_mid_range(2, 3).size() &&
              wob_slice_cols<4>(3, 2048, kOMidDim) == o_mid_range(3, 4).size());
static_assert(kMoeInterSize % 3 == 0 && (kMoeInterSize / 3) % kScaleBlock == 0);
static_assert(kMoeInterSize % 2 == 0 && (kMoeInterSize / 2) % kScaleBlock == 0);
static_assert(group_range(0, 2).size() == 4 && group_range(1, 2).size() == 4);
static_assert(head_range(0, 2).size() == 32 && head_range(1, 2).size() == 32);
static_assert(moe_inter_range(0, 2).size() == 1152 && moe_inter_range(1, 2).size() == 1152);
static_assert(vocab_range(0, 2).size() == 64640 && vocab_range(1, 2).size() == 64640);
static_assert(q_lora_range(0, 2).size() == 640 && q_lora_range(1, 2).size() == 640);
static_assert(kv_latent_range(0, 2).size() == 256 && kv_latent_range(1, 2).size() == 256);
static_assert(engram_wkv_range(0, 2).size() == 12800 && engram_wkv_range(1, 2).size() == 12800);
static_assert(wob_slice_cols<2>(0, 4096, kOMidDim) == o_mid_range(0, 2).size() &&
              wob_slice_cols<2>(1, 4096, kOMidDim) == o_mid_range(1, 2).size());
namespace detail {
constexpr bool sp_rows_are_sound() noexcept {
    for (int64_t m = 1; m <= 96; ++m) {
        if (sp_stride(m, 4) != (m + 3) / 4 || sp_pad_rows(m, 4) != ((m + 3) / 4) * 4) return false;
        if (sp_stride(m, 3) % 2 != 0 || sp_pad_rows(m, 3) < m || sp_pad_rows(m, 3) > m + 5) return false;
        if (sp_pad_rows(m, 3) > sp_pad_rows(m + 1, 3)) return false;
        if (sp_stride(m, 2) % 2 != 0 || sp_pad_rows(m, 2) < m || sp_pad_rows(m, 2) > m + 3) return false;
        if (sp_pad_rows(m, 2) > sp_pad_rows(m + 1, 2)) return false;
        for (int w = 2; w <= 4; ++w) {
            const int64_t a = (m / (2 * sp_half_align(w))) * sp_half_align(w);
            if (sp_pad_rows(a, w) != a || a + sp_pad_rows(m - a, w) != sp_pad_rows(m, w)) return false;
            if (sp_stride(a, w) + sp_stride(m - a, w) != sp_stride(m, w)) return false;
        }
    }
    return true;
}
} // namespace detail
static_assert(detail::sp_rows_are_sound(), "SP strides: TP4 unchanged, TP3/TP2 even, halves fit the chunk");
static_assert(sp_stride(16384, 3) == 5462 && sp_rows(16384, 2, 3).size() == 5460);
static_assert(sp_stride(8192, 3) == 2732 && sp_rows(8192, 2, 3).size() == 2728);
static_assert(sp_stride(16384, 2) == 8192 && sp_rows(16384, 1, 2).size() == 8192);
static_assert(sp_stride(8193, 2) == 4098 && sp_rows(8193, 1, 2).size() == 4095);

} // namespace ds41::tp
