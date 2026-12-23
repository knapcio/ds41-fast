#pragma once

// ============================================================================
// ds41_tp3_rank2.hpp: DS41_TP3_RANK2_BALANCE, DS41_TP3_ROUTER_RANK2 and DS41_TP3_QTAIL_HEADS
// (all default 0), work for the idle time of rank 2.
//
// Three ranks split 64 heads into 24, 24 and 16, because an attention output group
// of 8 heads cannot be cut. In every layer rank 2 therefore reads one group
// (14.7 MB) less than the others and then waits for them. This switch gives it more
// of the work that can be cut freely:
//
//   - Layer 14 Engram projection. It runs beside the layers before it, so its rows
//     can be split to fill the gap: 3712, 3712 and 18176 of 25600.
//   - Attention mHC: 3, 3 and 4 of its ten sums (WholeSumShape in ds41_mhc_sharded.hpp).
//
// Both only change who computes a value. A row of the projection does not depend on
// the other rows, and no mHC sum is cut, so the bits stay the same.
//
// DS41_TP3_ROUTER_RANK2: rank 2 alone computes the MoE router of a decode pass and sends the six expert
// ids and weights of each row to the others. Ranks 0 and 1 no longer read the gate (3.9 MB per layer).
// Rank 2 runs the router kernel of the default path, so every rank gets the same ids and weights as before.
//
// Three ranks only. The ranks must agree on both (startup tags). Host only.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::tp3_rank2 {

inline constexpr const char* kEnv = "DS41_TP3_RANK2_BALANCE";

// Only "1" turns it on.
constexpr bool parse(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
constexpr bool recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}
constexpr bool applies(int world) noexcept { return world == 3; }
inline bool enabled(int world) noexcept { return applies(world) && parse(std::getenv(kEnv)); }

// --- Layer 14 Engram projection ----------------------------------------------
inline constexpr int kL14Rows   = 5 * kHiddenSize; // 25600 outputs
inline constexpr int kL14Cols   = 6144;            // bytes per row
inline constexpr int kL14Block  = 128;             // rows per block, a multiple of every kernel tile
// Weight bytes of one 8-head group in one layer: wq_b, wo_a and wo_b.
inline constexpr int64_t kHeadGroupBytes = int64_t{tp::kGroupInDim} * kQLoraRank + int64_t{kOLoraRank} * tp::kGroupInDim +
                                           int64_t{kOLoraRank} * kHiddenSize;
// How many layers of that gap the projection may fill. Its rows arrive while layers 1 to 13 run, so not
// all thirteen. An estimate, to be replaced by a measurement on three nodes.
inline constexpr int kL14GapLayers = 6;

// Ranks 0 and 1 get equal shares, rank 2 the same plus what it saves in kL14GapLayers layers.
constexpr int l14_small_share() noexcept {
    const int64_t extra = kL14GapLayers * kHeadGroupBytes / kL14Cols;
    return static_cast<int>((kL14Rows - extra) / 3 / kL14Block * kL14Block);
}
constexpr tp::Range l14_rows(int rank) noexcept {
    const int64_t s = l14_small_share();
    if (rank == 0) return {0, s};
    if (rank == 1) return {s, 2 * s};
    return rank == 2 ? tp::Range{2 * s, kL14Rows} : tp::Range{0, 0};
}
// The host all-gather sends equal slots, so every slot is as large as the largest share.
inline constexpr int kL14SlotRows = static_cast<int>(l14_rows(2).size());

// launch_linear_fp8 takes another kernel for up to 1536 rows. All shares stay above that, so every row
// goes through the kernel of the full projection.
inline constexpr int kL14SameKernelAbove = 1536;
static_assert(kHeadGroupBytes == 14680064);
static_assert(l14_rows(0).size() == 3712 && l14_rows(1).size() == 3712 && l14_rows(2).size() == 18176);
static_assert(l14_small_share() > kL14SameKernelAbove && kL14SlotRows % kL14Block == 0);

// --- Startup agreement -------------------------------------------------------
// The parts that really run, because they decide which exchanges the ranks make. 0 leaves the digest alone.
constexpr uint64_t startup_tag(bool l14, bool mhc) noexcept {
    const uint64_t parts = (l14 ? 1u : 0u) | (mhc ? 2u : 0u);
    return parts != 0u ? (0x5450335232000000ULL | (static_cast<uint64_t>(kL14SlotRows) << 4) | parts) : 0ULL;
}

// --- DS41_TP3_ROUTER_RANK2 ---------------------------------------------------
// Three ranks only, ignored elsewhere. "2" (default): decode passes of 1..32 rows. "1": 1..16 rows. "0": off.
inline constexpr const char* kRouterEnv = "DS41_TP3_ROUTER_RANK2";
inline constexpr int kRouterRank    = 2;
inline constexpr int kRouterRows    = 16;
inline constexpr int kRouterMaxRows = 32; // default ("2"), where the co-scheduled grid takes its last one-wave layout

constexpr bool router_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] >= '0' && v[0] <= '2' && v[1] == '\0');
}
// The most rows a pass may have to be routed on rank 2. 0 is off, also for a value that is not recognised.
constexpr int parse_router_rows(const char* v) noexcept {
    if (!router_recognised(v)) return 0;
    if (v == nullptr || v[0] == '\0' || v[0] == '2') return kRouterMaxRows;
    return v[0] == '1' ? kRouterRows : 0;
}
inline int router_requested_rows(int world) noexcept { return applies(world) ? parse_router_rows(std::getenv(kRouterEnv)) : 0; }
inline bool router_requested(int world) noexcept { return router_requested_rows(world) > 0; }

// What one rank sends for M rows: M x 6 int32 ids, then M x 6 float weights. Rank 2's top-6 kernel writes
// both straight into its packet. The packets of ranks 0 and 1 have the same size and nobody reads them.
inline constexpr size_t kRouterIdsRowBytes = static_cast<size_t>(kTopK) * sizeof(int32_t);
inline constexpr size_t kRouterRowBytes    = kRouterIdsRowBytes + static_cast<size_t>(kTopK) * sizeof(float);
static_assert(kRouterRowBytes == 48u);

constexpr size_t router_packet_bytes(int M) noexcept { return static_cast<size_t>(M) * kRouterRowBytes; }
constexpr size_t router_weights_off(int M) noexcept { return static_cast<size_t>(M) * kRouterIdsRowBytes; }
// Where rank 2's packet starts in the gathered buffer.
constexpr size_t router_gathered_off(int M) noexcept { return static_cast<size_t>(kRouterRank) * router_packet_bytes(M); }
// Buffers for passes of up to `rows` rows: one packet, and the three gathered ones.
constexpr size_t router_tx_bytes(int rows) noexcept { return router_packet_bytes(rows); }
constexpr size_t router_rx_bytes(int rows) noexcept { return 3u * router_packet_bytes(rows); }

// The passes that route on rank 2, `max_rows` from parse_router_rows(). Only terms that are equal on all ranks:
// each such pass has one more exchange.
constexpr bool router_pass(int max_rows, int M, bool sp_active, bool prefill_kernels, bool vision_bias) noexcept {
    return M >= 1 && M <= max_rows && !sp_active && !prefill_kernels && !vision_bias;
}
// A tag of its own, so the digest of DS41_TP3_RANK2_BALANCE alone does not change. 0 leaves the digest alone.
// The row limit is part of it: a rank with "1" and one with "2" would count other exchanges at 17..32 rows.
constexpr uint64_t router_startup_tag(int max_rows) noexcept {
    return max_rows > 0 ? (0x5450335252000000ULL | (static_cast<uint64_t>(max_rows) << 8) | static_cast<uint64_t>(kRouterRowBytes)) : 0ULL;
}

// ============================================================================
// DS41_TP3_QTAIL_HEADS (default 0): rank 2 also computes the last query heads of ranks 0 and 1.
//
// With x heads per rank, ranks 0 and 1 compute their first 24 - x heads of `wq_b`. Rank 2 computes the x
// heads they left out, sends them (GpuDirectRingOp::QTAIL_ROOT2_BF16) and then computes its own 16. Every
// rank holds the whole `wq_b` and the same input after the QKV all-gather, so the pack stays as it is. A
// head does not depend on the other heads of the launch, so the bits stay too. Independent of
// DS41_TP3_RANK2_BALANCE.
// ============================================================================
inline constexpr const char* kQtailEnv = "DS41_TP3_QTAIL_HEADS";
inline constexpr int kQtailRoot     = 2;
inline constexpr int kQtailMinM     = 2;
inline constexpr int kQtailNarrowM  = 12; // `auto` takes 6 heads up to here and 4 above
inline constexpr int kQtailMaxM     = 32;
inline constexpr int kQtailMaxHeads = 6;

struct QtailPolicy {
    int narrow = 0; // heads per rank at 2..12 rows
    int wide   = 0; // at 13..32 rows
    constexpr int heads(int M) const noexcept {
        return M < kQtailMinM || M > kQtailMaxM ? 0 : (M <= kQtailNarrowM ? narrow : wide);
    }
    constexpr bool on() const noexcept { return narrow > 0 || wide > 0; }
    constexpr bool operator==(const QtailPolicy& o) const noexcept { return narrow == o.narrow && wide == o.wide; }
};

constexpr bool qtail_is_auto(const char* v) noexcept {
    return v != nullptr && v[0] == 'a' && v[1] == 'u' && v[2] == 't' && v[3] == 'o' && v[4] == '\0';
}
// Unset, empty or "auto" -> {6, 4}; "2", "4" or "6" -> fixed; "0" or unrecognised -> off.
constexpr QtailPolicy parse_qtail(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0' || qtail_is_auto(v)) return {6, 4};
    if ((v[0] == '2' || v[0] == '4' || v[0] == '6') && v[1] == '\0') return {v[0] - '0', v[0] - '0'};
    return {};
}
constexpr bool qtail_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0') || parse_qtail(v).on();
}
inline QtailPolicy qtail_from_env(int world) noexcept {
    return applies(world) ? parse_qtail(std::getenv(kQtailEnv)) : QtailPolicy{};
}

// Rows of the whole `wq_b`: the heads that rank 2 computes for `owner` (0 or 1), and those that `rank`
// computes for itself.
constexpr tp::Range qtail_foreign_rows(int owner, int heads) noexcept {
    const int64_t end = tp::wq_b_rows(owner, 3).last;
    return {end - int64_t{heads} * kHeadDim, end};
}
constexpr tp::Range qtail_own_rows(int rank, int heads) noexcept {
    const tp::Range r = tp::wq_b_rows(rank, 3);
    return rank == kQtailRoot ? r : tp::Range{r.first, r.last - int64_t{heads} * kHeadDim};
}

// What the L2 prefetch may read ahead, in the order of the launches. The slice for rank 1 ends where the own
// rows of rank 2 begin, so rank 2 reads two ranges: the slice for rank 0, and all the rest.
struct QtailReads {
    tp::Range first;
    tp::Range rest; // empty on ranks 0 and 1
};
constexpr QtailReads qtail_reads(int rank, int heads) noexcept {
    if (rank != kQtailRoot) return {qtail_own_rows(rank, heads), {}};
    return {qtail_foreign_rows(0, heads), {qtail_foreign_rows(1, heads).first, qtail_own_rows(rank, heads).last}};
}

// BF16 values in the staging buffer of rank 2: both slices, for the most rows and heads.
inline constexpr size_t kQtailStageElems = size_t{2} * kQtailMaxHeads * kHeadDim * kQtailMaxM;

static_assert(tp::attn_shard(0, 3).heads == 24 && tp::attn_shard(1, 3).heads == 24 && tp::attn_shard(2, 3).heads == 16);
static_assert(qtail_foreign_rows(0, 6) == tp::Range{9216, 12288} && qtail_foreign_rows(1, 6) == tp::Range{21504, 24576});
static_assert(qtail_foreign_rows(1, 6).last == qtail_own_rows(2, 6).first);

// 0 when off, so the digest is that of a build without the switch.
constexpr uint64_t qtail_startup_tag(QtailPolicy p) noexcept {
    return p.on() ? (0x5450335154000000ULL | (static_cast<uint64_t>(p.narrow) << 8) | static_cast<uint64_t>(p.wide)) : 0ULL;
}

} // namespace ds41::tp3_rank2
