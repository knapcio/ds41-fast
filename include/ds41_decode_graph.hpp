#pragma once

#include "ds41_config.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_ptx_l2_hints.cuh"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DS41_GRAPH_HD __host__ __device__
#else
#define DS41_GRAPH_HD
#endif

namespace ds41::runtime {

// ============================================================================
// Single-Graph 40-Layer TP4 Decode Capture Cache (`DS41_CUDA_GRAPH=1`)
//
// Isolated header so that macOS host unit tests
// can exercise 100% of bucket gating, key differentiation, LRU eviction,
// generation invalidation, and capture-failure fallback without CUDA!
// ============================================================================

inline constexpr int kDecodeGraphMaxM = kMaxVerifyRows;

// 100%-Graphed Multi-User C2..C16 Canonical Decode Buckets (24 entries):
//   - Single-user / small batches: 1..8
//   - Multi-user C2..C16 (`M = 9..64`): 11 buckets `{12,16,20,24,28,32,36,40,48,56,64}`
//     (added M=36 to eliminate the 32->40 forced +7-row snap-up jump at C16!
//      11 x 3 Engram-split segments = 33 entries, comfortably inside 192-entry LRU -> 1st-hit capture!)
//   - Wide decode tail through 192
inline constexpr std::array<int, 24> kCanonicalDecodeBuckets = {
    1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96, 128, 160, 192
};

inline constexpr bool is_canonical_decode_bucket(int M) noexcept {
    for (int b : kCanonicalDecodeBuckets) {
        if (b == M) return true;
    }
    return false;
}

inline constexpr int next_canonical_decode_bucket(int M) noexcept {
    if (M <= 0 || M > kDecodeGraphMaxM) return 0;
    for (int b : kCanonicalDecodeBuckets) {
        if (M <= b) return b;
    }
    return 0;
}

inline constexpr int prev_or_eq_canonical_decode_bucket(int M) noexcept {
    if (M <= 0) return 0;
    int best = 0;
    for (int b : kCanonicalDecodeBuckets) {
        if (b <= M) best = b;
        else break;
    }
    return best;
}

// Complete bit-exactness key for a captured 40-layer (or 3-segment Engram-split) TP4 decode
// (+ optional LM head) graph.
// Every single host-branch inside `forward_tokens` for `M <= 192` is captured in this key:
//   - `M`: exact batch token count (`1..192`)
//   - `short_ctx`: position below 32 unless decode_graph_short_ctx proves the split invariant
//   - `all_same_slot`: `DecodeSlotLayout::one_slot` -> `q4_tc` vs `tc` indexer, contiguous KV writers
//   - `mixed_slots`: `DecodeSlotLayout::mixed_slots` -> long-context tiles without shared page reads
//   - `has_spec_snapshot`: `kv_pool_.has_any_spec_snapshot()` -> controls `rt_csa2_record_spec_even_kernel`
//   - `do_head`: whether final norm + LM head (+ optional local argmax) is included inside the graph
//   - `engram_mask`: bit 0 = L1 pre-staged active, bit 1 = L14 pre-staged active
//   - `keep_full_logits`: 1 => full BF16 LM head into d_logits_local_ (verify=block)
//   - `skip_target_sample`: 1 => skip redundant local argmax inside graph when `keep_full_logits == 1`
//   - `segment`: 3-segment overlapped Engram decode graph ID:
//       0 = full single graph (embed + [start..end) + head) when Engram absent/disabled
//       1 = Segment A (embed + L0, no Engram dependency)
//       2 = Segment B (L1..L13, consumes L1 Engram while L14 NVMe/RoCE overlaps!)
//       3 = Segment C (L14..L39 + last_hidden + optional head, consumes L14 Engram)
//   - `short_idx_skip`: 0-ULP short-context indexer skip mask (`DS41_DECODE_SHORT_IDX_SKIP=1`):
//       bit 0 = ratio-2 indexers (L2, L8, L14) skip when `(max_pos_batch + 1) / 2 <= 512` (pos <= 1024)
//       bit 1 = ratio-1 indexers (L20, L24, L28, L32, L36) skip when `(max_pos_batch + 1) <= 512` (pos <= 511)
//   - `generation`: monotonic invalidation epoch (weights / comm / engram / cert-head changes)
inline constexpr uint8_t kDecodeGraphSegmentFull = 0u;
inline constexpr uint8_t kDecodeGraphSegmentA    = 1u;
inline constexpr uint8_t kDecodeGraphSegmentB    = 2u;
inline constexpr uint8_t kDecodeGraphSegmentC    = 3u;

inline bool env_graph_fold_short() noexcept {
    const char* v = std::getenv("DS41_GRAPH_FOLD_SHORT");
    return v && v[0] == '1' && !v[1];
}

// Graph segments run without SP or forced prefill, M_q == M. Invariant flash
// uses the same hint and split count across 32. Above 128 the contiguous
// KV writer can bake a page prefix into the graph.
inline constexpr bool decode_graph_short_ctx(int pos, int M, bool fold, bool invariant,
                                             bool longctx, bool fp4, bool skip_idx) noexcept {
    static_assert(tp::kHeadsPerGroup % 8 == 0);
    return pos < 32 && !(fold && invariant && longctx && fp4 && skip_idx && M > 0 && M <= 128);
}

inline constexpr uint8_t decode_short_idx_skip_mask(int max_pos_batch, bool enabled) noexcept {
    if (!enabled) return 0u;
    uint8_t mask = 0u;
    if ((max_pos_batch + 1) / 2 <= kIndexTopK) mask |= 0x01u; // ratio-2 layers: L2, L8, L14 (pos <= 1024)
    if ((max_pos_batch + 1)     <= kIndexTopK) mask |= 0x02u; // ratio-1 layers: L20, L24, L28, L32, L36 (pos <= 511)
    return mask;
}

// ============================================================================
// Stage B W4: Exact 0-ULP Short-Context DSA Indexer Skip (`dsv41_iota_vis`),
//             Conditional `ix_wq_b` L2PF Omission, DSA `8q/CTA` & `HB=4` MQA
//
// Credits & Attribution:
//   - MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
//     `patches-upstream/0050` & `0112`, Apache-2.0): exact `n_vis <= top_k`
//     DSA indexer bypass (`dsv41_iota_vis`) and `ix_wq_b` L2PF omission.
//   - Carsen Klock (`metaspartan/RAD`, `rad_dsv41_dsa.cu` &
//     `rad_dsv41_mqa_multi.cu`, MIT): `8q/CTA` DSA indexer widening, modulo
//     removal, and `HB=4` low-CTA multi-user MQA dispatch for 32 heads (W=2).
// ============================================================================
namespace dsa_w4 {

// Exact visible compressed-KV count for token position `pos` at compression `ratio`.
DS41_GRAPH_HD inline constexpr int dsa_visible_keys(int pos, int ratio) noexcept {
    return (pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
}

// 100% 0-ULP exact: when `n_vis <= top_k`, Top-K selects every visible key `{0..n_vis-1}`.
DS41_GRAPH_HD inline constexpr bool dsa_short_ctx_skip_eligible(
    int max_n_vis, int top_k = kIndexTopK
) noexcept {
    return max_n_vis >= 0 && top_k > 0 && max_n_vis <= top_k;
}

// Returns true iff every active query in `[0, M)` satisfies `n_vis <= top_k`.
inline bool dsa_batch_all_short_ctx(
    const int32_t* positions, int M, int ratio, int top_k = kIndexTopK
) noexcept {
    if (!positions || M <= 0 || ratio <= 0 || top_k <= 0) return false;
    int max_vis = 0;
    for (int m = 0; m < M; ++m) {
        const int vis = dsa_visible_keys(positions[m], ratio);
        if (vis > max_vis) max_vis = vis;
    }
    return dsa_short_ctx_skip_eligible(max_vis, top_k);
}

// MiaAI-Lab 0112: omit `idx_wq_b` (`ix_wq_b`) from decode L2 prefetch whenever
// the short-context indexer bypass is active for the layer (`max_n_vis <= top_k`).
DS41_GRAPH_HD inline constexpr bool dsa_should_omit_idx_wqb_l2pf(
    bool is_idx_layer, bool skip_enabled, int max_n_vis, int top_k = kIndexTopK
) noexcept {
    return is_idx_layer && skip_enabled && dsa_short_ctx_skip_eligible(max_n_vis, top_k);
}

DS41_GRAPH_HD inline constexpr bool dsa_should_prefetch_idx_wqb_l2pf(
    bool is_idx_layer, bool skip_enabled, int max_n_vis, int top_k = kIndexTopK
) noexcept {
    return is_idx_layer && !dsa_should_omit_idx_wqb_l2pf(is_idx_layer, skip_enabled, max_n_vis, top_k);
}

// Host twin of `rt_dsv41_iota_vis_kernel`: writes `sel[j] = (j < n_vis) ? j : -1`
// for all `j in [0, top_k)`, `out_topk_n[m] = n_vis`, and zeros `cand_count[m]`
// on `kCandidateSourceLayer`.
inline void dsa_iota_vis_host(
    const int32_t* positions,
    int M,
    int ratio,
    int top_k,
    int layer_id,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_count = nullptr
) noexcept {
    if (!positions || !out_topk || !out_topk_n || M <= 0 || ratio <= 0 || top_k <= 0) return;
    for (int m = 0; m < M; ++m) {
        const int n_vis = std::min(dsa_visible_keys(positions[m], ratio), top_k);
        out_topk_n[m] = n_vis;
        if (cand_count != nullptr && layer_id == kCandidateSourceLayer) {
            cand_count[m] = 0;
        }
        int32_t* row = out_topk + static_cast<size_t>(m) * static_cast<size_t>(top_k);
        for (int j = 0; j < top_k; ++j) {
            row[j] = (j < n_vis) ? j : -1;
        }
    }
}

// RAD `rad_dsv41_dsa.cu`: auto/opt-in `8 queries/CTA` widening for same-slot full-scan TC indexer.
inline bool parse_indexer_q8_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true; // auto ON for eligible M >= 8 batches
    return std::atoi(v) != 0;
}

inline bool env_indexer_q8_enabled() noexcept {
    static const bool on = parse_indexer_q8_env(std::getenv("DS41_DSA_IDX_Q8"));
    return on;
}

DS41_GRAPH_HD inline constexpr bool should_use_indexer_q8(
    int M_q, bool all_same_slot, bool is_full_scan, bool enabled = true
) noexcept {
    return enabled && all_same_slot && is_full_scan && M_q >= 8;
}

// RAD `rad_dsv41_mqa_multi.cu`: `HB=4` low-CTA multi-user MQA dispatch tuned for
// 32 local heads at WORLD=2 on GB10 (48 SMs): when `(H_local / 8) * M < sm_count`,
// `HB=4` doubles CTA parallelism (`32 / 4 = 8` CTAs/user -> saturates 48 SMs by M=6!).
inline bool parse_mqa_hb4_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true; // default ON
    return std::atoi(v) != 0;
}

inline bool env_mqa_hb4_enabled() noexcept {
    static const bool on = parse_mqa_hb4_env(std::getenv("DS41_MQA_HB4"));
    return on;
}

DS41_GRAPH_HD inline constexpr int select_mqa_heads_per_cta(
    int H_local, int M, int sm_count = 48, bool allow_hb4 = true
) noexcept {
    if (H_local <= 0 || M <= 0) return 16;
    if (allow_hb4 && (H_local % 4) == 0 && H_local >= 4 && sm_count > 0 &&
        ((H_local / 8) * M < sm_count)) {
        return 4;
    }
    return ((H_local % 16) == 0) ? 16 : 8;
}

} // namespace dsa_w4

// A radix CTA shares slot_ids[first] across its queries. Keep each run
// intact until it exceeds the workspace, including for non-graph prefills.
template<class Visit>
inline void compute_lctx_slot_runs(const int32_t* slots, int M, Visit visit) {
    for (int first = 0; first < M;) {
        int end = first + 1;
        while (end < M && slots[end] == slots[first]) ++end;
        visit(first, end - first);
        first = end;
    }
}

inline constexpr int pick_lctx_decode_target_qgrp(int rows) noexcept {
    return rows <= 1 ? 1 : rows == 2 ? 2 : rows <= 4 ? 4 :
           rows <= 6 || rows % 6 == 0 ? 6 : 8;
}

// A workspace boundary should not leave a single-query tail in a long
// run. Runtime workspaces hold 16 or 32 rows (or the entire smaller batch).
template<class Launch>
inline void for_each_lctx_tile(int rows, int capacity, Launch launch) {
    if (capacity <= 0) return;
    for (int first = 0; rows > 0;) {
        int count = std::min(capacity, rows);
        if (count > 2 && rows - count == 1) --count;
        launch(first, count, pick_lctx_decode_target_qgrp(count));
        first += count;
        rows -= count;
    }
}
template<class Launch>
inline void for_each_lctx_launch(const int32_t* slots, int M, int capacity, Launch launch) {
    compute_lctx_slot_runs(slots, M, [&](int first, int rows) {
        for_each_lctx_tile(rows, capacity, [&](int off, int count, int qgrp) { launch(first + off, count, qgrp); });
    });
}

// DS41_CSA2_SHARED_BIGM (default 1, 0 disables): decode steps of 9 to 192 rows read each index page
// once per group of rows of one slot, not once per row. The groups are a device input
// (LctxQueryGroups), so one captured graph per row count serves every split of the rows between
// streams.
inline bool csa2_shared_bigm_enabled() noexcept {
    const char* v = std::getenv("DS41_CSA2_SHARED_BIGM");
    return !(v && v[0] == '0' && v[1] == '\0');
}

inline constexpr bool csa2_shared_decode(bool enabled, bool prefill, int rows) noexcept {
    return enabled && !prefill && rows > 8 && rows <= kDecodeGraphMaxM;
}

inline constexpr bool csa2_cert_layer(int layer) noexcept {
    return layer == 2 || layer == 8 || layer == 14;
}

// Row groups of one workspace tile. A group is up to `max_width` adjacent rows of one slot, scored
// by the same CTAs from one read of every page. Rows count from the start of the tile. The host packs
// the groups of every step next to slot_ids, and the score kernel reads them at replay.
// When positions are supplied, the host also packs a compact 32-byte prefix-sum table `split_end`
// (up to kMaxPropCtas CTAs) so mixed long+short context batches devote more CTAs to long groups
// without changing the captured CUDA Graph grid or bloating DecodeMetaSlab (+384 B total).
struct LctxQueryGroups {
    static constexpr int max_rows     = 32; // largest tile of the radix workspace
    static constexpr int max_width    = 8;  // rows one CTA can score
    static constexpr int kMaxPropCtas = 96; // 2 CTAs/SM on 48 SMs
    uint8_t count;
    uint8_t prop_ctas;            // 0 = fall back to uniform grid.splits(count)
    uint8_t first[max_rows + 1];  // group g holds rows [first[g], first[g + 1])
    uint8_t split_end[max_rows];  // inclusive prefix sum of CTAs assigned to groups [0..g]; split_end[count-1] == prop_ctas

    // Map CTA `block` in [0, prop_ctas) to (group, split, splits) via <=5-step binary search on L1-resident split_end.
    DS41_GRAPH_HD inline bool resolve_prop_cta(int block, int& group, int& split, int& splits) const noexcept {
        if (count == 0 || prop_ctas == 0 || block < 0 || block >= static_cast<int>(prop_ctas)) return false;
        int lo = 0, hi = static_cast<int>(count) - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (block < static_cast<int>(split_end[mid])) hi = mid;
            else lo = mid + 1;
        }
        group = lo;
        const int base = (lo > 0) ? static_cast<int>(split_end[lo - 1]) : 0;
        splits = static_cast<int>(split_end[lo]) - base;
        split  = block - base;
        return splits > 0 && split >= 0 && split < splits;
    }
};

// Proportional CTA planner for grouped CSA2 decode indexing.
// Assigns at least min_splits[g] CTAs per group (preventing 16-bit shared-memory histogram overflow),
// caps each group at max_splits[g] when provided (avoiding empty CTAs on short contexts), and
// greedily assigns each remaining CTA to argmax_g (weights[g] / splits[g]) using exact integer
// cross-multiplication (provably minimax-optimal for peak per-CTA work and identical to uniform
// allocation on homogeneous batches whenever count divides total_ctas).
// Writes prefix sums `split_end[0..count-1]` (if non-null) and optional flat per-CTA arrays
// `(cta_group, cta_split, cta_nsplits)` (if all three non-null).
// Returns the total assigned CTAs (<= total_ctas), or 0 on invalid input or sum(min_splits) > total_ctas.
inline int plan_proportional_group_ctas(
    int count,
    const uint64_t* weights,
    const int* min_splits,
    const int* max_splits,
    int total_ctas,
    uint8_t* split_end,
    uint8_t* cta_group = nullptr,
    uint8_t* cta_split = nullptr,
    uint8_t* cta_nsplits = nullptr
) noexcept {
    if (count <= 0 || count > LctxQueryGroups::max_rows ||
        !weights || !min_splits ||
        total_ctas <= 0 || total_ctas > LctxQueryGroups::kMaxPropCtas) {
        return 0;
    }
    const bool want_flat = (cta_group != nullptr && cta_split != nullptr && cta_nsplits != nullptr);
    if (!split_end && !want_flat) return 0;

    int splits[LctxQueryGroups::max_rows]{};
    int sum = 0;
    for (int g = 0; g < count; ++g) {
        const int lo = (min_splits[g] > 1) ? min_splits[g] : 1;
        splits[g] = lo;
        sum += lo;
    }
    if (sum > total_ctas) return 0;

    while (sum < total_ctas) {
        int best = -1;
        uint64_t best_w = 0;
        int best_s = 1;
        for (int g = 0; g < count; ++g) {
            if (max_splits != nullptr) {
                const int hi = (max_splits[g] > splits[g]) ? max_splits[g] : splits[g];
                if (splits[g] >= hi) continue;
            }
            const uint64_t w = (weights[g] > 0u) ? weights[g] : 1u;
            const int s = splits[g];
            if (best < 0) {
                best = g;
                best_w = w;
                best_s = s;
            } else {
#if defined(__SIZEOF_INT128__)
                const unsigned __int128 lhs =
                    static_cast<unsigned __int128>(w) * static_cast<unsigned __int128>(best_s);
                const unsigned __int128 rhs =
                    static_cast<unsigned __int128>(best_w) * static_cast<unsigned __int128>(s);
#else
                const uint64_t lhs = w * static_cast<uint64_t>(best_s);
                const uint64_t rhs = best_w * static_cast<uint64_t>(s);
#endif
                if (lhs > rhs || (lhs == rhs && s < best_s)) {
                    best = g;
                    best_w = w;
                    best_s = s;
                }
            }
        }
        if (best < 0) break;
        ++splits[best];
        ++sum;
    }

    int b = 0;
    for (int g = 0; g < count; ++g) {
        if (want_flat) {
            for (int sp = 0; sp < splits[g]; ++sp) {
                cta_group[b + sp]   = static_cast<uint8_t>(g);
                cta_split[b + sp]   = static_cast<uint8_t>(sp);
                cta_nsplits[b + sp] = static_cast<uint8_t>(splits[g]);
            }
        }
        b += splits[g];
        if (split_end) split_end[g] = static_cast<uint8_t>(b);
    }
    return b;
}

// The workspace holds 16 or 32 rows, or a whole smaller batch.
inline constexpr int kLctxMaxTiles = kDecodeGraphMaxM / 16;

// Tiles start at fixed rows, so their launches depend on the row count and never on the slots.
template<class Visit>
inline void for_each_lctx_group_tile(int rows, int capacity, Visit visit) {
    capacity = std::min(capacity, LctxQueryGroups::max_rows);
    if (capacity <= 0) return;
    for (int tile = 0, first = 0; first < rows; ++tile, first += capacity)
        visit(tile, first, std::min(capacity, rows - first));
}

inline int lctx_group_tiles(int rows, int capacity) noexcept {
    int tiles = 0;
    for_each_lctx_group_tile(rows, capacity, [&](int, int, int) { ++tiles; });
    return tiles;
}

// A run of rows that crosses the edge of a tile is packed as two groups. Returns the number of
// tiles, or 0 (nothing written) if there are none or more than `max_tiles`.
// When `positions` is non-null, also computes the proportional 96-CTA dispatch table per tile.
inline int pack_lctx_query_groups(const int32_t* slots, int rows, int capacity,
                                  LctxQueryGroups* out, int max_tiles,
                                  const int32_t* positions = nullptr) noexcept {
    const int tiles = lctx_group_tiles(rows, capacity);
    if (!slots || !out || tiles > max_tiles) return 0;
    for_each_lctx_group_tile(rows, capacity, [&](int tile, int first, int n) {
        LctxQueryGroups groups{};
        compute_lctx_slot_runs(slots + first, n, [&](int start, int length) {
            for (int i = 0; i < length; i += LctxQueryGroups::max_width)
                groups.first[groups.count++] = static_cast<uint8_t>(start + i);
        });
        groups.first[groups.count] = static_cast<uint8_t>(n);
        if (positions != nullptr && groups.count > 0) {
            uint64_t weights[LctxQueryGroups::max_rows]{};
            int min_splits[LctxQueryGroups::max_rows]{};
            int max_splits[LctxQueryGroups::max_rows]{};
            for (int g = 0; g < static_cast<int>(groups.count); ++g) {
                const int lo = static_cast<int>(groups.first[g]);
                const int hi = static_cast<int>(groups.first[g + 1]);
                int32_t max_pos = 0;
                for (int i = lo; i < hi; ++i) {
                    const int32_t p = positions[first + i];
                    if (p > max_pos) max_pos = p;
                }
                // Conservative ratio=1 page count guarantees 16-bit histogram safety on both
                // ratio=1 (L20) and ratio=2 (L2/L8/L14) while preserving relative group weights.
                const int max_pages = (max_pos + 64) / 64;
                const int g_rows = hi - lo;
                min_splits[g] = std::max(1, (max_pages + 1022) / 1023);
                max_splits[g] = (max_pos + 1 <= kIndexTopK)
                    ? 1
                    : std::min(LctxQueryGroups::kMaxPropCtas, std::max(min_splits[g], max_pages));
                weights[g] = static_cast<uint64_t>(std::max(1, max_pages)) *
                             static_cast<uint64_t>(4 + g_rows);
            }
            groups.prop_ctas = static_cast<uint8_t>(plan_proportional_group_ctas(
                static_cast<int>(groups.count), weights, min_splits, max_splits,
                LctxQueryGroups::kMaxPropCtas, groups.split_end));
        }
        out[tile] = groups;
    });
    return tiles;
}

// Queries per CTA of the score kernel variant that fits a group.
DS41_GRAPH_HD inline constexpr int lctx_group_width(int rows) noexcept {
    return rows <= 2 ? rows : rows <= 4 ? 4 : 8;
}

// Pruning costs a seed pass, a cutoff per row and a check of the scales before every page read. That
// pays off when a page read serves several rows. A row without neighbours of its slot takes the scan
// of the ungrouped launch instead: all pages in the last pass, nothing in the seed and cutoff passes.
// Both ways give the same top keys, so the choice can follow the groups of the replayed step.
DS41_GRAPH_HD inline constexpr bool lctx_group_prunes(int rows) noexcept {
    return rows > 1;
}

// Block grid of a grouped launch. A captured grid cannot follow the number of groups. A grid of one
// row of blocks per possible group would leave most blocks idle: 4 groups in a 32-row tile would run
// on 12 blocks instead of 96. The kernel therefore derives the page splits per group from the
// replayed group count. Block b takes split b % splits of group b / splits, the order of a
// (splits, groups) launch, and blocks behind the last group exit at once.
struct LctxGroupGrid {
    int budget;     // blocks to divide among the groups
    int min_splits; // keeps the 16-bit histogram bins of a split from overflowing
    int max_splits; // 1 page per split

    DS41_GRAPH_HD constexpr int splits(int groups) const noexcept {
        const int n = budget / groups;
        return n < min_splits ? min_splits : n > max_splits ? max_splits : n;
    }
    // Enough for any 1 <= groups <= rows: groups * splits(groups) never exceeds it.
    constexpr int blocks(int rows) const noexcept {
        return std::min(std::max(budget, rows * min_splits), rows * max_splits);
    }
};

// fallback for larger batches. uses one fixed group
// for up to eight decode rows and resolves physical sharing on device.
inline constexpr bool use_independent_lctx_queries(bool prestaged, bool all_same_slot) noexcept {
    return prestaged && !all_same_slot;
}

template<class Launch>
inline void for_each_lctx_decode_launch(const int32_t* slots, int M, int capacity,
                                        bool independent, Launch launch) {
    if (!independent) {
        for_each_lctx_launch(slots, M, capacity, launch);
        return;
    }
    if (capacity <= 0) return;
    for (int first = 0; first < M; first += capacity)
        launch(first, std::min(capacity, M - first), 1);
}

// What a captured graph knows about the slots of its rows. The IDs and the run boundaries are device
// inputs and may change at replay. Two host branches remain:
//   - `one_slot`: the shared-slot prefill indexer from 64 rows on (never with grouped tiles), and
//     above kSwaWindow rows the contiguous writers of the window ring and of the compressed KV;
//   - `mixed_slots`: without grouped tiles, rows of several slots are scored one query per CTA.
struct DecodeSlotLayout {
    uint8_t one_slot    = 0;
    uint8_t mixed_slots = 0;
};

inline constexpr DecodeSlotLayout decode_slot_layout(int M, bool all_same_slot, bool longctx,
                                                     bool grouped, uint8_t skip) noexcept {
    DecodeSlotLayout layout{};
    layout.one_slot = (all_same_slot && (grouped ? M > kSwaWindow : M >= 64)) ? 1u : 0u;
    layout.mixed_slots = (longctx && !grouped && (skip & 3u) != 3u &&
                          use_independent_lctx_queries(true, all_same_slot)) ? 1u : 0u;
    return layout;
}

struct DecodeGraphKey {
    int32_t  M                  = 0;
    uint8_t  short_ctx          = 0;
    uint8_t  all_same_slot      = 0;
    uint8_t  has_spec_snapshot  = 0;
    uint8_t  do_head            = 0;
    uint8_t  engram_mask        = 0;
    uint8_t  kernel_flags       = 0; // bit0=tc_dec, bit1=wide_sh, bit2=l2pf
    uint8_t  keep_full_logits   = 0; // 1 => full BF16 LM head into d_logits_local_ (verify=block)
    uint8_t  skip_target_sample = 0; // 1 => skip redundant target argmax when keep_full_logits=1
    uint8_t  segment            = 0; // 0=full, 1=SegA(embed+L0), 2=SegB(L1..L13), 3=SegC(L14..L39+head)
    uint8_t  longctx_flags      = 0; // bit0=shared index, bit1=certified pruning, bit2=grouped tiles, bit3=ratio2 >16384 keys
    uint8_t  mixed_slots        = 0; // 1 => ungrouped long-context tiles, one query per CTA
    uint8_t  short_idx_skip     = 0; // bit0=ratio2(<=1024), bit1=ratio1(<=511) 0-ULP indexer skip
    uint8_t  glp_active         = 0; // Per-step GLP active bit (0 = unsteered stock, 1 = steered GLP)
    uint8_t  router_guesses     = 0; // 1 => with the kernels that guess the next experts (ds41::router_pred::GuessSwitch)
    uint64_t generation         = 0;

    bool operator==(const DecodeGraphKey& o) const noexcept {
        return M == o.M &&
               short_ctx == o.short_ctx &&
               all_same_slot == o.all_same_slot &&
               has_spec_snapshot == o.has_spec_snapshot &&
               do_head == o.do_head &&
               engram_mask == o.engram_mask &&
               kernel_flags == o.kernel_flags &&
               keep_full_logits == o.keep_full_logits &&
               skip_target_sample == o.skip_target_sample &&
               segment == o.segment &&
               longctx_flags == o.longctx_flags &&
               short_idx_skip == o.short_idx_skip &&
               mixed_slots == o.mixed_slots &&
               glp_active == o.glp_active &&
               router_guesses == o.router_guesses &&
               generation == o.generation;
    }
};

struct DecodeGraphKeyHash {
    size_t operator()(const DecodeGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(static_cast<uint32_t>(k.M)));
        const uint64_t bits =
            (static_cast<uint64_t>(k.short_ctx)          << 0) |
            (static_cast<uint64_t>(k.all_same_slot)      << 1) |
            (static_cast<uint64_t>(k.has_spec_snapshot)  << 32) |
            (static_cast<uint64_t>(k.do_head)            << 3) |
            (static_cast<uint64_t>(k.engram_mask)        << 4) |
            (static_cast<uint64_t>(k.kernel_flags)       << 12) |
            (static_cast<uint64_t>(k.keep_full_logits)   << 20) |
            (static_cast<uint64_t>(k.skip_target_sample) << 21) |
            (static_cast<uint64_t>(k.segment)            << 22) |
            (static_cast<uint64_t>(k.short_idx_skip)     << 24) |
            (static_cast<uint64_t>(k.longctx_flags)      << 40) |
            (static_cast<uint64_t>(k.mixed_slots)        << 48) |
            (static_cast<uint64_t>(k.glp_active)         << 56) |
            (static_cast<uint64_t>(k.router_guesses)     << 57);
        mix(bits);
        mix(k.generation);
        return static_cast<size_t>(h);
    }
};

// Normalize per-segment DecodeGraphKey so Segment A & Segment B share cached
// graphs across head/logits variants and only depend on their own Engram mask & indexer skip bits!
inline DecodeGraphKey make_decode_graph_segment_key(
    const DecodeGraphKey& base_key,
    uint8_t segment,
    uint8_t engram_bits
) noexcept {
    DecodeGraphKey k = base_key;
    k.segment = segment;
    const uint8_t attn_split_bits = static_cast<uint8_t>(base_key.short_idx_skip & 0x30u);
    if (segment == kDecodeGraphSegmentA) {
        k.mixed_slots        = 0u; // No CSA2 indexers in segment A.
        k.longctx_flags     &= static_cast<uint8_t>(~0x08u); // SegA (embed + L0) has no ratio-2 indexer
        k.engram_mask        = 0u;
        k.do_head            = 0u;
        k.keep_full_logits   = 0u;
        k.skip_target_sample = 0u;
        k.short_idx_skip     = attn_split_bits; // SegA (embed + L0) has no CSA2 indexers (preserves attn split mode)
    } else if (segment == kDecodeGraphSegmentB) {
        if (base_key.short_idx_skip & 1u) k.mixed_slots = 0u; // Both ratio-2 indexers skipped.
        // 0x20: layer 1's projection ran ahead on a side stream (DS41_TP2_ENGRAM_IN_WAIT), the graph has the gate only.
        k.engram_mask        = static_cast<uint8_t>(engram_bits & 0x21u);
        k.do_head            = 0u;
        k.keep_full_logits   = 0u;
        k.skip_target_sample = 0u;
        k.short_idx_skip     = static_cast<uint8_t>((base_key.short_idx_skip & 0x01u) | attn_split_bits); // SegB (L1..L13) has only ratio-2 indexers (L2, L8)
    } else if (segment == kDecodeGraphSegmentC) {
        // 0x40: layer 14's projection ran ahead on a side stream (DS41_EARLY_WORK), the graph has the gate only.
        k.engram_mask        = static_cast<uint8_t>(engram_bits & 0x42u);
    } else {
        k.engram_mask        = engram_bits;
    }
    return k;
}

// Accumulate per draft. A partial body graph still counts as eager for
// full-graph telemetry. Times are measured on the launch stream, including
// any waiting for TP peers. The existing output sync makes the stamps visible.
struct DsparkStepProfile {
    double prep_ms = 0, body_ms = 0, head_ms = 0, roll_ms = 0;
    double attn_ms = 0, moe_ms = 0, ar_ms = 0;
    unsigned hits = 0, captures = 0, eager = 0, chunks = 0, host_steps = 0;
    unsigned batch = 0, blk = 0, depth = 0, failures = 0;
    // Keep the five outer stamps. Each layer adds three interior boundaries
    // and shares its end with the next layer or the existing head start.
    enum BodyMark { AttnAr, MoeStart, MoeAr, LayerEnd };
    static constexpr int kStamps = 5 + 4 * kDsparkLayers - 1;
    static constexpr int body_stamp(int layer, BodyMark mark) noexcept {
        return 5 + 4 * layer + mark;
    }

    void add_chunk(const uint64_t* ns, bool first, int layers = 0) noexcept {
        if (first) {
            prep_ms += (ns[1] - ns[0]) * 1e-6;
            body_ms += (ns[2] - ns[1]) * 1e-6;
            uint64_t start = ns[1];
            for (int m = 0; m < layers; ++m) {
                const uint64_t attn_ar = ns[body_stamp(m, AttnAr)];
                const uint64_t moe = ns[body_stamp(m, MoeStart)];
                const uint64_t moe_ar = ns[body_stamp(m, MoeAr)];
                const uint64_t end = m + 1 == layers ? ns[2] : ns[body_stamp(m, LayerEnd)];
                attn_ms += (attn_ar - start) * 1e-6;
                moe_ms += (moe_ar - moe) * 1e-6;
                // Includes exposed ring waits, mHC joins and the fused epilogues.
                ar_ms += ((moe - attn_ar) + (end - moe_ar)) * 1e-6;
                start = end;
            }
        }
        head_ms += (ns[3] - ns[2]) * 1e-6;
        roll_ms += (ns[4] - ns[3]) * 1e-6;
        ++chunks;
    }
    void add(const DsparkStepProfile& p) noexcept {
        prep_ms += p.prep_ms;
        body_ms += p.body_ms;
        attn_ms += p.attn_ms;
        moe_ms += p.moe_ms;
        ar_ms += p.ar_ms;
        head_ms += p.head_ms;
        roll_ms += p.roll_ms;
        hits += p.hits;
        captures += p.captures;
        eager += p.eager;
        chunks += p.chunks;
        host_steps += p.host_steps;
        batch += p.batch;
        blk += p.blk;
        depth += p.depth;
        failures += p.failures;
    }
};

// Single-Graph 0-Sync DSpark Full Capture Key (3L body + proposal head + K Markov/argmax + ring exchange).
struct DsparkFullGraphKey {
    int32_t  B               = 0;
    int32_t  K               = 0;
    int32_t  blk             = 0;
    uint8_t  use_int8        = 0;
    uint8_t  use_int4        = 0;
    uint8_t  use_svd         = 0; // 1 iff L2-resident Rank-256 INT8 SVD drafter head active
    uint16_t svd_rescore_k   = 0; // exact Top-K rescore count (0, 64, 128, 256, 512)
    uint8_t  save_logits     = 0;
    uint8_t  has_conf        = 0;
    uint8_t  has_markov      = 0;
    uint8_t  use_fused_mk    = 0;
    uint8_t  kflags          = 0;
    uint8_t  ring_mode       = 0; // 0 = single-rank zero-sync, 1 = TP4 ring allgather_decode_bytes
    uint8_t  use_gumbel_top8 = 0; // 1 iff clean local top-2 + exact Top-8 switcher active
    uint8_t  commit_bucket   = 0; // graphed prologue commit bucket {0,8,16,32,64,96,128}
    uint8_t  prologue_shard_main = 0; // 1 iff graphed prologue uses sharded main_proj + allgather_bf16
    uint8_t  p17f_fast       = 0; // 1 host-seeded, 2 device-seeded, bit 2 paired continuation
    uint8_t  p20a_flags      = 0; // bit0=mk_int8, bit1=sl_1ag, bit2=dense_fp4, bit3=direct_mr
    uint64_t gcouple_bits    = 0; // exact IEEE-754 double bits of gcouple
    uint32_t base_scale_bits = 0; // exact IEEE-754 float bits of DS41_DSPARK_BASE_SCALE
    uint32_t mk_scale_bits   = 0; // exact IEEE-754 float bits of DS41_DSPARK_MK_SCALE
    uint64_t scratch_gen     = 0; // bumped whenever d_draft_logits_local_ or head buffers change
    uint64_t top8_cfg_digest = 0; // exact digest of Top8SwitchConfig when use_gumbel_top8 == 1

    bool operator==(const DsparkFullGraphKey& o) const noexcept {
        return B == o.B &&
               K == o.K &&
               blk == o.blk &&
               use_int8 == o.use_int8 &&
               use_int4 == o.use_int4 &&
               use_svd == o.use_svd &&
               svd_rescore_k == o.svd_rescore_k &&
               save_logits == o.save_logits &&
               has_conf == o.has_conf &&
               has_markov == o.has_markov &&
               use_fused_mk == o.use_fused_mk &&
               kflags == o.kflags &&
               ring_mode == o.ring_mode &&
               use_gumbel_top8 == o.use_gumbel_top8 &&
               commit_bucket == o.commit_bucket &&
               prologue_shard_main == o.prologue_shard_main &&
               p17f_fast == o.p17f_fast &&
               p20a_flags == o.p20a_flags &&
               gcouple_bits == o.gcouple_bits &&
               base_scale_bits == o.base_scale_bits &&
               mk_scale_bits == o.mk_scale_bits &&
               scratch_gen == o.scratch_gen &&
               top8_cfg_digest == o.top8_cfg_digest;
    }
};

struct DsparkFullGraphKeyHash {
    size_t operator()(const DsparkFullGraphKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix((static_cast<uint64_t>(static_cast<uint32_t>(k.B)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(k.K)));
        mix((static_cast<uint64_t>(static_cast<uint32_t>(k.blk)) << 32) |
            (static_cast<uint64_t>(k.svd_rescore_k) << 16) |
            (static_cast<uint64_t>(k.commit_bucket) << 8) |
            static_cast<uint64_t>(k.kflags));
        mix((static_cast<uint64_t>(k.use_int8)     << 0) |
            (static_cast<uint64_t>(k.use_int4)     << 8) |
            (static_cast<uint64_t>(k.use_svd)      << 16) |
            (static_cast<uint64_t>(k.save_logits)  << 24) |
            (static_cast<uint64_t>(k.has_conf)     << 32) |
            (static_cast<uint64_t>(k.has_markov)   << 40) |
            (static_cast<uint64_t>(k.use_fused_mk) << 48) |
            (static_cast<uint64_t>(k.ring_mode)    << 56));
        mix((static_cast<uint64_t>(k.use_gumbel_top8)     << 0) |
            (static_cast<uint64_t>(k.p17f_fast)           << 8) |
            (static_cast<uint64_t>(k.p20a_flags)          << 16) |
            (static_cast<uint64_t>(k.prologue_shard_main) << 24));
        mix(k.gcouple_bits);
        mix((static_cast<uint64_t>(k.base_scale_bits) << 32) |
            static_cast<uint64_t>(k.mk_scale_bits));
        mix(k.scratch_gen);
        mix(k.top8_cfg_digest);
        return static_cast<size_t>(h);
    }
};

// Exact host+device 4-rank argmax tie-break comparator matching `hypercube_allreduce_argmax`
// bit-for-bit: higher FP64 score wins; exact tie breaks to smaller global `token_id`.
// Preserves `self_rank`'s local `conf` identically to host fallback.
struct DsparkArgmaxPackHost {
    double  score;
    int32_t token_id;
    float   conf;
};
static_assert(sizeof(DsparkArgmaxPackHost) == 16, "DsparkArgmaxPackHost must be 16 bytes");

#ifdef __CUDACC__
__host__ __device__
#endif
inline void dspark_reduce4_argmax_pick(
    double s0, int32_t id0,
    double s1, int32_t id1,
    double s2, int32_t id2,
    double s3, int32_t id3,
    double& best_s, int32_t& best_id
) noexcept {
    struct Cand { double score; int32_t token_id; };
    Cand best = ds41::numeric_guard::sanitize_argmax_cand(Cand{s0, id0});
    best = ds41::numeric_guard::merge_argmax_cand(best, Cand{s1, id1});
    best = ds41::numeric_guard::merge_argmax_cand(best, Cand{s2, id2});
    best = ds41::numeric_guard::merge_argmax_cand(best, Cand{s3, id3});
    best_s  = best.score;
    best_id = best.token_id;
}

// Host twin of dspark_reduce4_argmax_pack_kernel<W>. `gathered` holds W rows of `bc` packets.
template <int W = 4>
inline DsparkArgmaxPackHost dspark_reduce4_argmax_host(
    const DsparkArgmaxPackHost* gathered,
    int bc,
    int bi,
    int self_rank,
    int32_t vocab_size = 0
) noexcept {
    static_assert(W == 4 || W == 3 || W == 2);
    auto load = [&](int r) noexcept -> DsparkArgmaxPackHost {
        DsparkArgmaxPackHost p = gathered[r * bc + bi];
        if (vocab_size > 0) {
            const ds41::tp::Range rng = ds41::tp::split_blocks(vocab_size, ds41::tp::kScaleBlock, r, W);
            return ds41::numeric_guard::sanitize_argmax_cand(
                p, static_cast<int32_t>(rng.begin()), static_cast<int32_t>(rng.end()));
        }
        return ds41::numeric_guard::sanitize_argmax_cand(p);
    };
    const DsparkArgmaxPackHost p0 = load(0);
    const DsparkArgmaxPackHost p1 = load(1);
    // Two/three ranks: repeating the last valid packet never wins, and unwritten rows are never read.
    const DsparkArgmaxPackHost p2 = load(W >= 3 ? 2 : W - 1);
    const DsparkArgmaxPackHost p3 = load(W - 1);
    DsparkArgmaxPackHost out{};
    dspark_reduce4_argmax_pick(
        p0.score, p0.token_id,
        p1.score, p1.token_id,
        p2.score, p2.token_id,
        p3.score, p3.token_id,
        out.score, out.token_id);
    const int sr = (self_rank >= 0 && self_rank < W) ? self_rank : 0;
    out.conf = gathered[sr * bc + bi].conf;
    return out;
}

// True if the ranks can merge their results on the GPU: a single rank always, three and four ranks
// through the ring's byte all-gather, which CUDA graphs can capture. Block verify, its startup
// digest, the LM head argmax and the DSpark draft all ask this one function. If they disagreed, some
// step would skip its all-gather and merge a rank's own result alone.
inline constexpr bool gpu_merge_comm_ready(int world, bool has_allgather, bool graph_capturable) noexcept {
    return world == 1 || (tp::tp_feature_policy(world).gpu_merge && has_allgather && graph_capturable);
}

struct DecodeGraphGateInput {
    int max_m = kDecodeGraphMaxM;
    bool   is_prefill            = false;
    int    M                     = 0;
    bool   cuda_graph_enabled    = true;
    int    world_size            = 1;
    bool   ring_direct_active    = false;
    size_t ring_max_elems        = 0;
    size_t hidden_size           = 5120u;
    bool   profile_step          = false;
    bool   has_custom_init_state = false;
    bool   run_embed             = true;
    bool   has_host_diag_outputs = false;
    bool   keep_full_logits      = false;
    bool   skip_target_sample    = false;
    bool   graph_disabled_fault  = false;
};

// P1-2: Explicit 3-state Engram fetch contract so active-layer NVMe/RoCE/CUDA
// failures NEVER silently masquerade as an absent Engram layer!
enum class EngramFetchStatus : uint8_t {
    ABSENT = 0u, // Engram table/layer intentionally absent -> clean skip (clear mask bit)
    READY  = 1u, // Engram rows fetched & staged into device buffer -> active (set mask bit)
    ERROR  = 2u, // Active-layer NVMe/RoCE/CUDA failure -> MUST abort step fail-closed!
};

inline constexpr bool apply_engram_prestage_status(
    uint8_t& engram_mask,
    int layer_slot_idx,
    EngramFetchStatus status
) noexcept {
    if (status == EngramFetchStatus::READY) {
        if (layer_slot_idx >= 0 && layer_slot_idx < 7) {
            engram_mask = static_cast<uint8_t>(engram_mask | static_cast<uint8_t>(1u << layer_slot_idx));
        }
        return true;
    }
    if (status == EngramFetchStatus::ABSENT) {
        return true;
    }
    return false; // EngramFetchStatus::ERROR -> fail closed!
}

// P1-1: Sequence-Parallel Engram chunk projection planner.
// Guarantees strict 0-ULP equivalence with replicated TP4 execution when a >8-row
// chunk intersects this rank's SP slice in <=8 rows (e.g. M=1028 rank 0 owns [0,257),
// chunk [256,512) intersects in run_mc=1): projects the full `mc` chunk on tiled MMA
// so K32 accumulation order matches replicated MMA bit-for-bit, then slices
// `d_engram_kv_ + kv_gate_off * kEngramKvOutDim` into the gate kernel with `run_mc`!
struct SpEngramChunkPlan {
    int  run_lo             = 0;
    int  run_hi             = 0;
    int  run_mc             = 0;
    int  local_off          = 0;
    bool skip               = false;
    bool project_full_chunk = false;
    int  proj_m             = 0;
    int  proj_row_off       = 0;
    int  kv_gate_off        = 0;
    // Engram 4-gram dedup copies a repeated row from its first occurrence in the projected rows.
    // With project_full_chunk those include rows of other ranks, which this rank never fetched
    // (the sparse A2A path fills them with zeros), so dedup must stay off.
    bool dedup_sources_owned() const noexcept { return !project_full_chunk; }
};

inline SpEngramChunkPlan plan_sp_engram_chunk(
    int m0,
    int mc,
    bool sp_active,
    int sp_row_off,
    int sp_rows
) noexcept {
    SpEngramChunkPlan p{};
    p.run_lo = m0;
    p.run_hi = m0 + mc;
    if (sp_active) {
        if (sp_row_off > p.run_lo) p.run_lo = sp_row_off;
        if (sp_row_off + sp_rows < p.run_hi) p.run_hi = sp_row_off + sp_rows;
        if (p.run_hi <= p.run_lo) {
            p.skip = true;
            return p;
        }
    }
    p.run_mc    = p.run_hi - p.run_lo;
    p.local_off = p.run_lo - m0;
    p.project_full_chunk = (p.run_mc <= 8 && mc > 8);
    p.proj_m       = p.project_full_chunk ? mc : p.run_mc;
    p.proj_row_off = p.project_full_chunk ? 0 : p.local_off;
    p.kv_gate_off  = p.project_full_chunk ? p.local_off : 0;
    return p;
}

// Which rank holds each row of a sharded prefill batch, and where in that rank's Engram buffer.
//
// An A/B split of the batch (`ma` > 0) shards each half by itself. A rank's rows of half B follow its rows
// of half A in the buffer. Half A is a multiple of tp::sp_half_align(world), so every rank has the same
// number of its rows.
struct SpEngramRows {
    int M     = 0;
    int ma    = 0; // rows of half A, 0 = the batch is not split
    int world = tp::kMaxWorld;

    // Rows of half B, or of the whole batch.
    constexpr int tail() const noexcept { return M - ma; }
    constexpr int a_rows() const noexcept { return static_cast<int>(tp::sp_stride(ma, world)); }
    constexpr int tail_stride() const noexcept { return static_cast<int>(tp::sp_stride(tail(), world)); }
    // Rows of every rank's buffer. The last ranks can own fewer.
    constexpr int stride() const noexcept { return a_rows() + tail_stride(); }
    constexpr int rows(int rank) const noexcept {
        return a_rows() + static_cast<int>(tp::sp_rows(tail(), rank, world).size());
    }

    // Batch row -> rank and buffer row, with the strides read once.
    struct Locator {
        uint32_t ma, a_rows, tail_stride;
        constexpr void operator()(uint32_t m, uint32_t& rank, uint32_t& row) const noexcept {
            if (m < ma) {
                rank = m / a_rows;
                row  = m - rank * a_rows;
            } else {
                rank = (m - ma) / tail_stride;
                row  = a_rows + (m - ma) - rank * tail_stride;
            }
        }
    };
    constexpr Locator locator() const noexcept {
        return {static_cast<uint32_t>(ma), static_cast<uint32_t>(a_rows()), static_cast<uint32_t>(tail_stride())};
    }

    // The rank's rows of the half that holds batch row m0. `first` is a batch row, `buf_first` its buffer row.
    struct Window {
        int first     = 0;
        int rows      = 0;
        int buf_first = 0;
    };
    constexpr Window window(int m0, int rank) const noexcept {
        if (m0 < ma) return {rank * a_rows(), a_rows(), 0};
        const tp::Range r = tp::sp_rows(tail(), rank, world);
        return {ma + static_cast<int>(r.first), static_cast<int>(r.size()), a_rows()};
    }
};

// Engram rows per block when no rank-aligned grid applies.
inline constexpr int kEngramFixedBlockRows = 2048;

inline bool parse_engram_sp_grid(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

// DS41_ENGRAM_SP_GRID (default 1): 0 = blocks of 2,048 rows in sharded prefill too. Read once; every
// rank needs the same value (prefill_w2_startup_digest).
inline bool env_engram_sp_grid() noexcept {
    static const bool on = parse_engram_sp_grid(std::getenv("DS41_ENGRAM_SP_GRID"));
    return on;
}

// Rows of the Engram block that starts at row m0 of a microbatch of M rows.
//
// Blocks of 2,048 rows cut across the rank shares of a sharded microbatch: with 9,216 rows on four ranks
// rank 3 got 1,280 + 1,024 rows, and calls of up to 1,024 rows never reach the fast projection kernels.
// The rank-aligned grid restarts at every share, so a block belongs to one rank. A share of more than
// `cap` rows is split evenly, which keeps every part above cap / 2.
//
// The result must not depend on the rank: all ranks call fetch_rows for every block, in lockstep.
inline constexpr int engram_block_rows(int m0, int M, int cap, bool rank_aligned, int world = tp::kMaxWorld) noexcept {
    const int fixed = cap < kEngramFixedBlockRows ? cap : kEngramFixedBlockRows;
    const int left  = M - m0;
    if (!rank_aligned || M <= fixed) return left < fixed ? left : fixed;
    const int share = static_cast<int>(tp::sp_stride(M, world)); // the rank stride of every sharded prefill path
    const int parts = (share + cap - 1) / cap;
    const int step  = (share + parts - 1) / parts;
    const int edge  = share - m0 % share;
    const int rows    = step < edge ? step : edge;
    return rows < left ? rows : left;
}

// True if the block of mc rows at batch row m0 cannot come from the A/B split of `layout`, so its caller did not split the
// batch. A half of up to kEngramFixedBlockRows rows has no rank-aligned grid: its block covers the shares of several ranks.
inline constexpr bool engram_caller_is_unsplit(const SpEngramRows& layout, int m0, int mc, int cap,
                                               bool rank_aligned) noexcept {
    if (layout.ma <= 0) return false;
    const bool in_a = m0 < layout.ma;
    if (in_a && m0 + mc > layout.ma) return true;
    const int half_m0    = in_a ? m0 : m0 - layout.ma;
    const int half_M     = in_a ? layout.ma : layout.tail();
    const int half_share = in_a ? layout.a_rows() : layout.tail_stride();
    if (rank_aligned && half_M > kEngramFixedBlockRows && half_share > 0 &&
        half_m0 / half_share != (half_m0 + mc - 1) / half_share) {
        return true;
    }
    return layout.M >= cap && mc != engram_block_rows(half_m0, half_M, cap, rank_aligned, layout.world) &&
           mc == engram_block_rows(m0, layout.M, cap, rank_aligned, layout.world);
}

// Row counts at which boot runs `engram.wkv` through cuBLASLt once: the quarters of a full 16K chunk
// (2,304 and 1,792), the cap of the fixed grid (2,048), and quarters of chunks of 4.6K to 11.5K rows.
// Other row counts occur too (odd chunk tails, 4-gram dedup) and build their plan on first use.
inline constexpr int kEngramWkvWarmRows[] = {1152, 1280, 1440, 1536, 1792, 2048, 2304};

// Three ranks: every row count of full 16K and 8K chunks, whole (1,821 and 1,366) and split in two halves
// (1,536 and 1,195, 1,408 and 1,324). The smaller number next to each is the end of a share, or of the
// shorter share of rank 2.
inline constexpr int kEngramWkvWarmRowsTp3[] = {1193, 1195, 1320, 1324, 1362, 1366, 1408, 1536, 1818, 1820, 1821};

struct EngramWarmRows {
    const int* first = nullptr;
    const int* last  = nullptr;
    constexpr const int* begin() const noexcept { return first; }
    constexpr const int* end() const noexcept { return last; }
};
inline constexpr EngramWarmRows engram_wkv_warm_rows(int world) noexcept {
    if (world == 3) return {std::begin(kEngramWkvWarmRowsTp3), std::end(kEngramWkvWarmRowsTp3)};
    return {std::begin(kEngramWkvWarmRows), std::end(kEngramWkvWarmRows)};
}

struct DecodeGraphGate {
    // P0-2: Deterministic cluster-wide prestaging gate — NEVER conditioned on
    // rank-local `graph_disabled_fault` or `cuda_graph_enabled` so ALL 4 ranks ALWAYS
    // execute the exact same L1/L14 Engram prestaging and collective schedule!
    static bool should_prestage_decode(const DecodeGraphGateInput& in) noexcept {
        if (in.is_prefill) return false;
        if (in.profile_step) return false;
        if (in.has_custom_init_state || !in.run_embed || in.has_host_diag_outputs) return false;
        if (in.M <= 0 || in.M > kDecodeGraphMaxM || in.M > in.max_m) return false;
        if (in.world_size > 1) {
            if (!in.ring_direct_active) return false;
            const size_t ar_elems = static_cast<size_t>(in.M) * in.hidden_size;
            if (in.ring_max_elems > 0u && ar_elems > in.ring_max_elems) return false;
        }
        return true;
    }

    // Rank-local graph cache lookup/capture gate: when false while `should_prestage_decode`
    // is true, the caller skips graph lookup/capture and executes `run_decode_graph_body()`
    // eagerly on the exact same prestaged buffers!
    static bool should_attempt(const DecodeGraphGateInput& in) noexcept {
        if (in.graph_disabled_fault) return false;
        if (!in.cuda_graph_enabled) return false;
        return should_prestage_decode(in);
    }

    static bool parse_env_enabled() noexcept {
        const char* e = std::getenv("DS41_CUDA_GRAPH");
        if (!e || e[0] == '\0') return true; // default 1 for decode M <= 192
        return std::atoi(e) != 0;
    }

    static bool parse_strict_buckets_env() noexcept {
        const char* e = std::getenv("DS41_CUDA_GRAPH_STRICT_BUCKETS");
        if (!e || e[0] == '\0') return false;
        return std::atoi(e) != 0;
    }

    // 3-Segment Overlapped Engram Decode CUDA Graph (`DS41_GRAPH_ENGRAM_SPLIT=1` default ON).
    // Splits decode graph into SegA (embed+L0) -> fetch L1 -> SegB (L1..L13) -> fetch L14 -> SegC (L14..L39+head)
    // so L14 NVMe + legacy-QP RoCE is 100% hidden behind L1..L13 (~9.5 ms on GB10)!
    static bool parse_engram_split_env() noexcept {
        const char* e = std::getenv("DS41_GRAPH_ENGRAM_SPLIT");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }

    // 0-ULP Short-Context Indexer Skip in ordinary decode (`DS41_DECODE_SHORT_IDX_SKIP=1` default ON).
    // Skips `idx_wq_b`, RoPE, FP4 quant, and `idx_weights_proj` whenever all rows have `c_len <= 512`!
    static bool parse_short_idx_skip_env() noexcept {
        const char* e = std::getenv("DS41_DECODE_SHORT_IDX_SKIP");
        if (!e || e[0] == '\0') return true;
        return std::atoi(e) != 0;
    }

    // Deterministic gate for 3-segment Engram split (never conditioned on rank-local graph health!).
    static bool should_split_engram_graph(
        bool split_env_enabled,
        bool has_engram_provider,
        int start_layer,
        int end_layer,
        bool has_l1_engram_weights,
        bool has_l14_engram_weights,
        int l1_layer = 1,
        int l14_layer = 14
    ) noexcept {
        if (!split_env_enabled || !has_engram_provider) return false;
        if (l1_layer < start_layer || l1_layer >= end_layer) return false;
        if (l14_layer <= l1_layer || l14_layer >= end_layer) return false;
        return has_l1_engram_weights && has_l14_engram_weights;
    }
};

struct DecodeGraphCacheStats {
    uint64_t hits               = 0;
    uint64_t captures           = 0;
    uint64_t eager_fallbacks    = 0; // segment launches that ran eager (miss/warmup/disabled)
    uint64_t capture_failures   = 0;
    uint64_t backoff_suppressed = 0; // W4: capture misses deferred by exponential retry backoff
    uint64_t backoff_recoveries = 0; // W4: previously failed keys that subsequently captured cleanly
    uint64_t evictions          = 0;
    uint64_t invalidations      = 0;
    uint64_t generation         = 1;
    size_t   cached_entries     = 0;
    size_t   backoff_keys       = 0;
    bool     disabled_on_err    = false;
};

// ============================================================================
// Stage B W4: Exponential Capture Retry Backoff (`64 << (failures - 1)`)
//
// Credits & Attribution:
//   - Ash Hart (`ashhart/TensorFold`, `#11378`, `graph_cache.zig`, Apache-2.0)
//   - `@hackenschere` (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
//     PR `#314`, `patches-upstream/0134` & `0135`, Apache-2.0)
//
// Never permanently disables already-captured graphs on a single transient
// capture error; defers retries for the failing key by `64 << (failures - 1)`
// steps (`64, 128, 256, ...`) and only disables globally after 8 consecutive
// resilient failures without any intervening recovery.
// ============================================================================
inline constexpr uint64_t graph_capture_backoff_steps(uint32_t consecutive_failures) noexcept {
    if (consecutive_failures == 0u) return 0ull;
    const uint32_t shift = (consecutive_failures - 1u) < 20u ? (consecutive_failures - 1u) : 20u;
    return 64ull << shift;
}

// Generic cache templated on `ExecHandle` and `DestroyFn` so CUDA uses `cudaGraphExec_t`
// and host tests use mock handles with exact leak/destructor verification.
enum class DecodeAdmission { Canonical, Speculative };
template <typename ExecHandle, typename DestroyFn, DecodeAdmission Admission = DecodeAdmission::Canonical>
class DecodeGraphCacheT {
public:
    // 192 default capacity (64 split shapes x 3 Engram-split segments)
    // and >= 3 warmup hits for non-canonical drain shapes so transient drain shapes
    // never capture or pollute LRU!
    static constexpr size_t   kDefaultMaxEntries              = 192u;
    static constexpr uint32_t kNonCanonicalWarmupHits         = 3u;
    static constexpr uint64_t kMaxConsecutiveFailures         = 2u; // Legacy 0-arg overload
    static constexpr uint64_t kMaxResilientConsecutiveFailures = 8u; // W4 per-key resilient cap

    explicit DecodeGraphCacheT(
        DestroyFn destroy_fn = DestroyFn{},
        size_t max_entries = kDefaultMaxEntries,
        bool strict_buckets = false
    )
        : destroy_fn_(destroy_fn),
          max_entries_(std::max<size_t>(1u, max_entries)),
          strict_buckets_(strict_buckets) {}

    ~DecodeGraphCacheT() {
        clear_entries();
    }

    DecodeGraphCacheT(const DecodeGraphCacheT&) = delete;
    DecodeGraphCacheT& operator=(const DecodeGraphCacheT&) = delete;

    void set_strict_buckets(bool strict) noexcept { strict_buckets_ = strict; }
    bool strict_buckets() const noexcept { return strict_buckets_; }
    uint64_t generation() const noexcept { return generation_; }
    bool is_disabled_by_error() const noexcept { return disabled_on_err_; }
    uint64_t backoff_step() const noexcept { return backoff_step_; }

    // Advance the logical decode step counter used for exponential capture retry backoff.
    void advance_capture_step(uint64_t delta = 1ull) noexcept {
        backoff_step_ += delta;
    }

    uint32_t key_failure_count(const DecodeGraphKey& key) const noexcept {
        auto it = key_backoff_.find(key);
        return (it == key_backoff_.end()) ? 0u : it->second.failures;
    }

    uint64_t key_backoff_remaining_steps(const DecodeGraphKey& key) const noexcept {
        auto it = key_backoff_.find(key);
        if (it == key_backoff_.end() || backoff_step_ >= it->second.retry_after_step) return 0ull;
        return it->second.retry_after_step - backoff_step_;
    }

    // Lookup existing instantiated graph; returns true and populates `out_exec` on hit.
    // Note: already-captured graphs ALWAYS stay alive and replaying even while another
    // key is in capture-retry backoff (TensorFold #11378).
    bool find(const DecodeGraphKey& key, ExecHandle& out_exec) noexcept {
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        it->second.last_use_tick = ++lru_tick_;
        ++hits_;
        out_exec = it->second.exec;
        return true;
    }

    // B18 snapping is optional and SMDP allocates exact row counts.
    // Admit the dense speculative working set without changing any KV rows.
    // 48 shapes x 3 segments fit in 192 entries for a fixed context regime.
    static bool hot_bucket(const DecodeGraphKey& key) noexcept {
        return is_canonical_decode_bucket(key.M) ||
               (Admission == DecodeAdmission::Speculative && key.has_spec_snapshot != 0 &&
                key.M >= 9 && key.M <= 48);
    }

    bool should_capture_on_miss(const DecodeGraphKey& key) {
        if (disabled_on_err_) return false;
        if (key.M <= 0 || key.M > kDecodeGraphMaxM) return false;
        if (key.generation != generation_) return false;
        auto bit = key_backoff_.find(key);
        if (bit != key_backoff_.end() && backoff_step_ < bit->second.retry_after_step) {
            ++backoff_suppressed_;
            return false;
        }
        if (strict_buckets_) return is_canonical_decode_bucket(key.M);
        if (hot_bucket(key)) return true;
        const uint32_t cnt = ++non_canon_seen_[key];
        return cnt >= kNonCanonicalWarmupHits;
    }

    // Inserts a newly instantiated graph executive, evicting LRU (non-canonical first) if full.
    void insert(const DecodeGraphKey& key, ExecHandle exec) {
        auto bit = key_backoff_.find(key);
        if (bit != key_backoff_.end()) {
            key_backoff_.erase(bit);
            ++backoff_recoveries_;
        }
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            destroy_fn_(it->second.exec);
            it->second.exec = exec;
            it->second.last_use_tick = ++lru_tick_;
            ++captures_;
            consecutive_failures_ = 0u;
            consecutive_key_failures_ = 0u;
            return;
        }
        if (entries_.size() >= max_entries_) {
            evict_one();
        }
        Entry e{};
        e.exec = exec;
        e.last_use_tick = ++lru_tick_;
        e.canonical = hot_bucket(key);
        entries_.emplace(key, e);
        ++captures_;
        consecutive_failures_ = 0u;
        consecutive_key_failures_ = 0u;
    }

    // Records an eager decode-segment execution (non-canonical warmup miss or graph disabled).
    void record_eager_fallback() noexcept {
        ++eager_fallbacks_;
    }

    // Legacy 0-argument capture failure hook (preserved for backward compatibility).
    void record_capture_failure() noexcept {
        ++capture_failures_;
        ++consecutive_failures_;
        if (consecutive_failures_ >= kMaxConsecutiveFailures) {
            disabled_on_err_ = true;
        }
    }

    // W4 resilient key-scoped capture failure with exponential retry backoff (`64 << (failures - 1)`).
    // Keeps all already-captured graphs alive and only disables globally after
    // `kMaxResilientConsecutiveFailures` (8) consecutive failures without recovery.
    void record_capture_failure(const DecodeGraphKey& key) {
        ++capture_failures_;
        ++consecutive_key_failures_;
        if (key_backoff_.size() >= max_entries_ && key_backoff_.find(key) == key_backoff_.end()) {
            key_backoff_.clear();
        }
        KeyBackoffState& st = key_backoff_[key];
        ++st.failures;
        st.retry_after_step = backoff_step_ + graph_capture_backoff_steps(st.failures);
        if (consecutive_key_failures_ >= kMaxResilientConsecutiveFailures) {
            disabled_on_err_ = true;
        }
    }

    // Destroys all cached graph executives and bumps `generation_` so stale keys cannot hit.
    void invalidate_all() noexcept {
        clear_entries();
        non_canon_seen_.clear();
        key_backoff_.clear();
        ++generation_;
        ++invalidations_;
        backoff_step_ = 0u;
        consecutive_failures_ = 0u;
        consecutive_key_failures_ = 0u;
        disabled_on_err_ = false;
    }

    DecodeGraphCacheStats stats() const noexcept {
        DecodeGraphCacheStats s{};
        s.hits               = hits_;
        s.captures           = captures_;
        s.eager_fallbacks    = eager_fallbacks_;
        s.capture_failures   = capture_failures_;
        s.backoff_suppressed = backoff_suppressed_;
        s.backoff_recoveries = backoff_recoveries_;
        s.evictions          = evictions_;
        s.invalidations      = invalidations_;
        s.generation         = generation_;
        s.cached_entries     = entries_.size();
        s.backoff_keys       = key_backoff_.size();
        s.disabled_on_err    = disabled_on_err_;
        return s;
    }

private:
    struct Entry {
        ExecHandle exec{};
        uint64_t   last_use_tick = 0;
        bool       canonical     = false;
    };

    struct KeyBackoffState {
        uint32_t failures         = 0u;
        uint64_t retry_after_step = 0ull;
    };

    void clear_entries() noexcept {
        for (auto& kv : entries_) {
            destroy_fn_(kv.second.exec);
        }
        entries_.clear();
    }

    void evict_one() noexcept {
        if (entries_.empty()) return;
        // Prefer evicting the oldest non-canonical entry first to protect canonical buckets!
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!it->second.canonical) {
                if (victim == entries_.end() || it->second.last_use_tick < victim->second.last_use_tick) {
                    victim = it;
                }
            }
        }
        if (victim == entries_.end()) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (victim == entries_.end() || it->second.last_use_tick < victim->second.last_use_tick) {
                    victim = it;
                }
            }
        }
        if (victim != entries_.end()) {
            destroy_fn_(victim->second.exec);
            entries_.erase(victim);
            ++evictions_;
        }
    }

    DestroyFn destroy_fn_{};
    size_t    max_entries_ = kDefaultMaxEntries;
    bool      strict_buckets_ = false;

    std::unordered_map<DecodeGraphKey, Entry, DecodeGraphKeyHash>           entries_;
    std::unordered_map<DecodeGraphKey, uint32_t, DecodeGraphKeyHash>        non_canon_seen_;
    std::unordered_map<DecodeGraphKey, KeyBackoffState, DecodeGraphKeyHash> key_backoff_;

    uint64_t generation_               = 1u;
    uint64_t lru_tick_                 = 0u;
    uint64_t backoff_step_             = 0u;
    uint64_t hits_                     = 0u;
    uint64_t captures_                 = 0u;
    uint64_t eager_fallbacks_          = 0u;
    uint64_t capture_failures_         = 0u;
    uint64_t backoff_suppressed_       = 0u;
    uint64_t backoff_recoveries_       = 0u;
    uint64_t evictions_                = 0u;
    uint64_t invalidations_            = 0u;
    uint64_t consecutive_failures_     = 0u;
    uint64_t consecutive_key_failures_ = 0u;
    bool     disabled_on_err_          = false;
};

// The runtime and its host simulation share this admission policy. Generic
// users modelling canonical snapping retain the three-visit drain policy.
template <typename ExecHandle, typename DestroyFn>
using SpeculativeDecodeGraphCacheT = DecodeGraphCacheT<ExecHandle, DestroyFn, DecodeAdmission::Speculative>;

// ============================================================================
// DSpark Full-Graph Warmup-Gated LRU Cache (`64` entries)
//   - Canonical neural batch sizes `B_neural in {1, 2, 4, 8, 12, 16}` capture on 1st miss.
//   - Non-canonical drain shapes (e.g. B=3,5,6,7,9,10,11,13,14,15) require `>= 2` hits
//     before capture so transient C16 drain steps NEVER incur capture stalls!
//   - LRU eviction prefers non-canonical entries first to protect hot canonical graphs.
// ============================================================================
inline constexpr std::array<int, 6> kCanonicalDsparkBatches = {1, 2, 4, 8, 12, 16};

inline constexpr bool is_canonical_dspark_batch(int B_neural) noexcept {
    for (int b : kCanonicalDsparkBatches) {
        if (b == B_neural) return true;
    }
    return false;
}

template <typename Key, typename KeyHash, typename ExecHandle, typename DestroyFn>
class DsparkFullGraphCacheT {
public:
    static constexpr size_t   kDefaultMaxEntries      = 64u;
    static constexpr uint32_t kNonCanonicalWarmupHits = 2u;

    // Compaction makes every B in [1,16] a recurring production shape.
    // Keep the legacy drain policy for larger batches and generic callers.
    static constexpr int kCompactBatchLimit = 16;
    static constexpr size_t kCompactCapacity = 128u;

    explicit DsparkFullGraphCacheT(
        DestroyFn destroy_fn = DestroyFn{},
        size_t max_entries = kDefaultMaxEntries,
        int immediate_through = 0
    )
        : destroy_fn_(destroy_fn),
          max_entries_(std::max<size_t>(1u, max_entries)),
          immediate_through_(immediate_through) {}

    ~DsparkFullGraphCacheT() {
        clear();
    }

    DsparkFullGraphCacheT(const DsparkFullGraphCacheT&) = delete;
    DsparkFullGraphCacheT& operator=(const DsparkFullGraphCacheT&) = delete;

    bool find(const Key& key, ExecHandle& out_exec) noexcept {
        auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        it->second.last_use_tick = ++lru_tick_;
        ++hits_;
        out_exec = it->second.exec;
        return true;
    }

    void advance_capture_step(uint64_t delta = 1ull) noexcept {
        backoff_step_ += delta;
    }

    bool should_capture_on_miss(const Key& key, int B_neural) {
        if (B_neural <= 0) return false;
        auto bit = failed_.find(key);
        if (bit != failed_.end() && backoff_step_ < bit->second.retry_after_step) {
            return false;
        }
        if (hot_batch(B_neural)) return true;
        const uint32_t cnt = ++non_canon_seen_[key];
        return cnt >= kNonCanonicalWarmupHits;
    }

    // A failed capture for one shape must not disable unrelated captures
    // or invalidate healthy replays. Uses exponential retry backoff (`64 << (failures-1)`)
    // and clear() permits an immediate fresh attempt.
    void record_capture_failure(const Key& key) {
        if (failed_.size() >= max_entries_ && failed_.find(key) == failed_.end()) {
            failed_.clear();
        }
        BackoffState& st = failed_[key];
        ++st.failures;
        st.retry_after_step = backoff_step_ + graph_capture_backoff_steps(st.failures);
    }

    void insert(const Key& key, int B_neural, ExecHandle exec) {
        failed_.erase(key);
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            destroy_fn_(it->second.exec);
            it->second.exec = exec;
            it->second.last_use_tick = ++lru_tick_;
            it->second.canonical = hot_batch(B_neural);
            ++captures_;
            return;
        }
        if (entries_.size() >= max_entries_) {
            evict_one();
        }
        Entry e{};
        e.exec = exec;
        e.last_use_tick = ++lru_tick_;
        e.canonical = hot_batch(B_neural);
        entries_.emplace(key, e);
        ++captures_;
    }

    void clear() noexcept {
        for (auto& kv : entries_) {
            destroy_fn_(kv.second.exec);
        }
        entries_.clear();
        non_canon_seen_.clear();
        failed_.clear();
        backoff_step_ = 0u;
    }

    size_t   size() const noexcept { return entries_.size(); }
    size_t   max_entries() const noexcept { return max_entries_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t captures() const noexcept { return captures_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Entry {
        ExecHandle exec{};
        uint64_t   last_use_tick = 0u;
        bool       canonical     = false;
    };

    void evict_one() noexcept {
        if (entries_.empty()) return;
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!it->second.canonical) {
                if (victim == entries_.end() || it->second.last_use_tick < victim->second.last_use_tick) {
                    victim = it;
                }
            }
        }
        if (victim == entries_.end()) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (victim == entries_.end() || it->second.last_use_tick < victim->second.last_use_tick) {
                    victim = it;
                }
            }
        }
        if (victim != entries_.end()) {
            destroy_fn_(victim->second.exec);
            entries_.erase(victim);
            ++evictions_;
        }
    }

    DestroyFn destroy_fn_{};
    size_t    max_entries_ = kDefaultMaxEntries;
    int immediate_through_ = 0;
    bool hot_batch(int B) const noexcept {
        return (B > 0 && B <= immediate_through_) || is_canonical_dspark_batch(B);
    }
    struct BackoffState {
        uint32_t failures         = 0u;
        uint64_t retry_after_step = 0ull;
    };
    std::unordered_map<Key, BackoffState, KeyHash> failed_;
    std::unordered_map<Key, Entry, KeyHash>    entries_;
    std::unordered_map<Key, uint32_t, KeyHash> non_canon_seen_;
    uint64_t backoff_step_ = 0u;
    uint64_t lru_tick_  = 0u;
    uint64_t hits_      = 0u;
    uint64_t captures_  = 0u;
    uint64_t evictions_ = 0u;
};

// ============================================================================
// Flat Slot-Indexed `h_win_prev` Builder (replaces M > 96 unordered_map)
//   Groups rows per slot into reusable CSR buckets and sweeps a flat L1-cache
//   position LUT (O(M * min(win, slot_len)), zero hash-table allocations!).
//   Supports arbitrary multi-slot prefill batches AND active fork prefix visibility.
// ============================================================================
struct SwaWinPrevForkSpec {
    int32_t src_slot = -1;
    int32_t dst_slot = -1;
    int32_t base_pos = 0;
    int32_t j_star   = -1;
};

struct SwaWinPrevScratch {
    std::vector<int32_t> slot_counts;
    std::vector<int32_t> slot_offsets;
    std::vector<int32_t> slot_cursor;
    std::vector<int32_t> slot_rows;
    std::vector<int32_t> pos_lut;
};

inline void fill_swa_win_prev_flat(
    int32_t* h_win_prev_ptr,
    const int32_t* slot_ids,
    const int32_t* positions,
    int M,
    int max_slots,
    int swa_window,
    SwaWinPrevScratch& scratch,
    const SwaWinPrevForkSpec* forks = nullptr,
    int num_forks = 0
) {
    if (!h_win_prev_ptr || !slot_ids || !positions || M <= 0 || max_slots <= 0 || swa_window <= 0) {
        return;
    }
    const size_t S = static_cast<size_t>(max_slots);
    scratch.slot_counts.assign(S, 0);
    for (int m = 0; m < M; ++m) {
        const int32_t sm = slot_ids[m];
        if (sm >= 0 && sm < max_slots) {
            scratch.slot_counts[static_cast<size_t>(sm)]++;
        }
    }
    scratch.slot_offsets.resize(S + 1u);
    scratch.slot_offsets[0] = 0;
    for (size_t s = 0; s < S; ++s) {
        scratch.slot_offsets[s + 1u] = scratch.slot_offsets[s] + scratch.slot_counts[s];
    }
    const int total_valid = scratch.slot_offsets[S];
    scratch.slot_rows.resize(static_cast<size_t>(total_valid));
    scratch.slot_cursor.assign(scratch.slot_offsets.begin(), scratch.slot_offsets.begin() + static_cast<ptrdiff_t>(S));
    for (int m = 0; m < M; ++m) {
        const int32_t sm = slot_ids[m];
        if (sm >= 0 && sm < max_slots) {
            const int dst = scratch.slot_cursor[static_cast<size_t>(sm)]++;
            scratch.slot_rows[static_cast<size_t>(dst)] = m;
        }
    }

    const int64_t kMaxFlatSpan = std::max<int64_t>(static_cast<int64_t>(M) * 2LL, 4096LL);
    for (size_t s = 0; s < S; ++s) {
        const int beg = scratch.slot_offsets[s];
        const int end = scratch.slot_offsets[s + 1u];
        if (beg >= end) continue;

        int32_t p_min = std::numeric_limits<int32_t>::max();
        int32_t p_max = std::numeric_limits<int32_t>::min();
        for (int idx = beg; idx < end; ++idx) {
            const int32_t p = positions[scratch.slot_rows[static_cast<size_t>(idx)]];
            if (p < p_min) p_min = p;
            if (p > p_max) p_max = p;
        }
        const int64_t span = static_cast<int64_t>(p_max) - static_cast<int64_t>(p_min) + 1LL;
        if (span > 0 && span <= kMaxFlatSpan) {
            if (static_cast<int64_t>(scratch.pos_lut.size()) < span) {
                scratch.pos_lut.assign(static_cast<size_t>(span), -1);
            }
            for (int idx = beg; idx < end; ++idx) {
                const int32_t row = scratch.slot_rows[static_cast<size_t>(idx)];
                scratch.pos_lut[static_cast<size_t>(positions[row] - p_min)] = row;
            }
            for (int idx = beg; idx < end; ++idx) {
                const int32_t m = scratch.slot_rows[static_cast<size_t>(idx)];
                const int32_t pm = positions[m];
                const int32_t win_start = std::max(0, pm - swa_window + 1);
                const int32_t lo = std::max(win_start, p_min);
                const int32_t hi = std::min(pm, p_max);
                int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * static_cast<size_t>(swa_window);
                for (int32_t p = lo; p <= hi; ++p) {
                    const int32_t match_row = scratch.pos_lut[static_cast<size_t>(p - p_min)];
                    if (match_row >= 0) {
                        dst_row[p - win_start] = match_row;
                    }
                }
            }
            // O(cnt) dirty-entry reset: leaves pos_lut all -1 without memset!
            for (int idx = beg; idx < end; ++idx) {
                const int32_t row = scratch.slot_rows[static_cast<size_t>(idx)];
                scratch.pos_lut[static_cast<size_t>(positions[row] - p_min)] = -1;
            }
        } else {
            // Sparse fallback (arbitrary huge position gaps): O(cnt^2) within slot, zero hash map!
            for (int i = beg; i < end; ++i) {
                const int32_t m = scratch.slot_rows[static_cast<size_t>(i)];
                const int32_t pm = positions[m];
                const int32_t win_start = std::max(0, pm - swa_window + 1);
                int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * static_cast<size_t>(swa_window);
                for (int j = beg; j < end; ++j) {
                    const int32_t r = scratch.slot_rows[static_cast<size_t>(j)];
                    const int32_t pr = positions[r];
                    if (pr >= win_start && pr <= pm) {
                        dst_row[pr - win_start] = r;
                    }
                }
            }
        }
    }

    // Active fork prefix visibility: sibling row `m` in `f_dst` sees primary prefix
    // `[f_base .. f_base + f_j]` from `f_src` bucket directly!
    if (forks != nullptr && num_forks > 0) {
        for (int f = 0; f < num_forks; ++f) {
            const int32_t f_src  = forks[f].src_slot;
            const int32_t f_dst  = forks[f].dst_slot;
            const int32_t f_base = forks[f].base_pos;
            const int32_t f_j    = forks[f].j_star;
            if (f_src < 0 || f_src >= max_slots || f_dst < 0 || f_dst >= max_slots) continue;
            const int src_beg = scratch.slot_offsets[static_cast<size_t>(f_src)];
            const int src_end = scratch.slot_offsets[static_cast<size_t>(f_src) + 1u];
            const int dst_beg = scratch.slot_offsets[static_cast<size_t>(f_dst)];
            const int dst_end = scratch.slot_offsets[static_cast<size_t>(f_dst) + 1u];
            if (src_beg >= src_end || dst_beg >= dst_end) continue;
            for (int di = dst_beg; di < dst_end; ++di) {
                const int32_t m = scratch.slot_rows[static_cast<size_t>(di)];
                const int32_t pm = positions[m];
                const int32_t win_start = std::max(0, pm - swa_window + 1);
                const int32_t p_lo = std::max(win_start, f_base);
                const int32_t p_hi = std::min(pm - 1, f_base + f_j);
                if (p_lo > p_hi) continue;
                int32_t* dst_row = h_win_prev_ptr + static_cast<size_t>(m) * static_cast<size_t>(swa_window);
                for (int si = src_beg; si < src_end; ++si) {
                    const int32_t r = scratch.slot_rows[static_cast<size_t>(si)];
                    const int32_t pr = positions[r];
                    if (pr >= p_lo && pr <= p_hi) {
                        dst_row[pr - win_start] = r;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Zero-Copy In-Place Resident Finish (`ckpt 1`) Checkpoint Guard
//
// Tracks `(slot_id, reset_epoch, committed_len, comp_len[])` metadata for a
// parked slot whose full permanent GPU buffers (`d_win_ring`, `d_carry_*`,
// `d_slot_taps_`, `d_slot_last_hidden_`, `d_dspark_win_kv_`) remain resident
// in-place (0 bytes D2H on park, 0 bytes H2D on adopt, 0 stream syncs!).
// Strictly invalidated on slot adopt (before decode advances), reset, or evict.
// ============================================================================
struct ResidentSlotCheckpointMeta {
    static constexpr int32_t kNumCompSources = 4; // Matches kNumKvSources (layers {2, 8, 14, 20})

    bool     resident_in_place    = false;
    bool     prompt_end_untouched = false; // Certified untouched prompt-end state (0 decode rows)
    int32_t  slot_id              = -1;
    uint64_t reset_epoch          = 0ULL;
    int32_t  committed_len        = 0;
    int32_t  num_layers           = 0;
    std::array<int32_t, kNumCompSources> comp_len{};

    static bool env_enabled() noexcept {
        const char* e = std::getenv("DS41_RESIDENT_CKPT1");
        if (!e || e[0] == '\0') return true; // ON by default!
        return std::atoi(e) != 0;
    }

    static bool should_copy_prompt_ckpt0(int32_t prompt_sz, int32_t min_prefix_tokens) noexcept {
        // Skip expensive 45 MB copied ckpt 0 if prompt_sz < 512 (zero-copy ckpt 1 still parks!).
        return prompt_sz >= std::max<int32_t>(ds41::kPromptCkptMinTokens, min_prefix_tokens);
    }

    // Fail-closed predicate certifying that a resident finish checkpoint (`ckpt 1`) captures an
    // untouched prompt-end state (zero decode rows forwarded into the slot, e.g., `max_tokens=1`,
    // immediate EOS, or grammar completion on the first emitted token).
    static constexpr bool certify_resident_prompt_end(
        bool was_cancelled,
        bool faulted,
        bool vision_no_park,
        bool resume_no_park,
        int32_t prompt_sz,
        int32_t cur_seq,
        int32_t prefill_done,
        int32_t generated,
        bool redirect_armed,
        bool slot_state_faulted
    ) noexcept {
        return !was_cancelled && !faulted && !vision_no_park && !resume_no_park &&
               prompt_sz > 0 && cur_seq == prompt_sz && prefill_done == prompt_sz &&
               generated >= 0 && generated <= 1 && !redirect_armed && !slot_state_faulted;
    }

    void invalidate() noexcept {
        resident_in_place    = false;
        prompt_end_untouched = false;
        slot_id              = -1;
        reset_epoch          = 0ULL;
        committed_len        = 0;
        num_layers           = 0;
        comp_len.fill(0);
    }

    bool mark_resident(
        int32_t sid,
        uint64_t epoch,
        int32_t seq_len,
        int32_t n_layers,
        const int32_t* slot_comp_lens = nullptr,
        int32_t num_comp = kNumCompSources
    ) noexcept {
        if (sid < 0 || seq_len <= 0 || n_layers <= 0) {
            invalidate();
            return false;
        }
        resident_in_place    = true;
        prompt_end_untouched = false; // Must be explicitly certified at prompt-end finish.
        slot_id              = sid;
        reset_epoch          = epoch;
        committed_len        = seq_len;
        num_layers           = n_layers;
        comp_len.fill(0);
        if (slot_comp_lens != nullptr) {
            const int32_t n = std::min(kNumCompSources, std::max(0, num_comp));
            for (int32_t i = 0; i < n; ++i) {
                comp_len[static_cast<size_t>(i)] = slot_comp_lens[i];
            }
        }
        return true;
    }

    bool valid() const noexcept {
        return resident_in_place && slot_id >= 0 && committed_len > 0 && num_layers > 0;
    }

    bool can_adopt_prompt_end(int32_t expected_seq_len) const noexcept {
        return valid() && prompt_end_untouched && expected_seq_len > 0 &&
               committed_len == expected_seq_len;
    }

    bool can_adopt_zero_copy(
        int32_t target_slot_id,
        uint64_t live_reset_epoch,
        int32_t live_seq_len,
        int32_t live_num_layers,
        const int32_t* live_comp_lens = nullptr,
        int32_t num_comp = kNumCompSources
    ) const noexcept {
        if (!valid()) return false;
        if (slot_id != target_slot_id) return false;
        if (reset_epoch != live_reset_epoch) return false;
        if (committed_len != live_seq_len) return false;
        if (num_layers != live_num_layers) return false;
        if (live_comp_lens != nullptr) {
            const int32_t n = std::min(kNumCompSources, std::max(0, num_comp));
            for (int32_t i = 0; i < n; ++i) {
                if (comp_len[static_cast<size_t>(i)] != live_comp_lens[i]) return false;
            }
        }
        return true;
    }
};

// ============================================================================
// Stage B W4: RAII Side-Stream Prefetch Event-Join Helper
//   Guarantees every forked L2/NVMe prefetch side-stream joins back onto the
//   main stream on BOTH normal and error paths, preventing
//   `CUDA_ERROR_STREAM_CAPTURE_ISOLATION (905)` during wide batch captures.
//   Credit: `@hackenschere` (`MiaAI-Lab`, PR `#314`, patch `0135`, Apache-2.0).
// ============================================================================
template <typename StreamT, typename EventT, typename Ops>
class SideStreamEventJoinGuardT {
public:
    SideStreamEventJoinGuardT(
        StreamT main_stream,
        StreamT aux_stream,
        EventT ev_fork,
        EventT ev_done,
        bool* aux_used_flag = nullptr,
        Ops ops = Ops{}
    ) noexcept
        : main_stream_(main_stream),
          aux_stream_(aux_stream),
          ev_fork_(ev_fork),
          ev_done_(ev_done),
          aux_used_flag_(aux_used_flag),
          ops_(ops) {}

    ~SideStreamEventJoinGuardT() noexcept {
        if (forked_) {
            (void)join();
        }
    }

    SideStreamEventJoinGuardT(const SideStreamEventJoinGuardT&) = delete;
    SideStreamEventJoinGuardT& operator=(const SideStreamEventJoinGuardT&) = delete;

    // Fork `aux_stream_` from `main_stream_` via `ev_fork_`.
    bool fork() noexcept {
        if (forked_) return true;
        if (!ops_.record_event(ev_fork_, main_stream_)) return false;
        if (!ops_.wait_event(aux_stream_, ev_fork_)) return false;
        forked_ = true;
        if (aux_used_flag_) *aux_used_flag_ = true;
        return true;
    }

    // Mark an already-forked side stream so this guard guarantees its join.
    void adopt_forked() noexcept {
        forked_ = true;
        if (aux_used_flag_) *aux_used_flag_ = true;
    }

    // Record `ev_done_` on `aux_stream_` and join onto `main_stream_`.
    bool join() noexcept {
        if (!forked_) return true;
        forked_ = false;
        const bool rec_ok  = ops_.record_event(ev_done_, aux_stream_);
        const bool wait_ok = rec_ok && ops_.wait_event(main_stream_, ev_done_);
        if (wait_ok && aux_used_flag_) {
            *aux_used_flag_ = false;
        }
        return wait_ok;
    }

    // Join here, or leave it to the caller's own join of `aux_stream_` later: `aux_used_flag_` then stays set.
    bool join_or_defer(bool join_now) noexcept {
        if (join_now) return join();
        forked_ = false;
        return true;
    }

    bool is_forked() const noexcept { return forked_; }

private:
    StreamT main_stream_{};
    StreamT aux_stream_{};
    EventT  ev_fork_{};
    EventT  ev_done_{};
    bool*   aux_used_flag_ = nullptr;
    Ops     ops_{};
    bool    forked_ = false;
};

#if defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__) || defined(CUDART_VERSION)
struct CudaSideStreamJoinOps {
    bool record_event(cudaEvent_t ev, cudaStream_t s) const noexcept {
        return ev != nullptr && cudaEventRecord(ev, s) == cudaSuccess;
    }
    bool wait_event(cudaStream_t s, cudaEvent_t ev) const noexcept {
        return ev != nullptr && cudaStreamWaitEvent(s, ev, 0) == cudaSuccess;
    }
};

using SideStreamEventJoinGuard = SideStreamEventJoinGuardT<cudaStream_t, cudaEvent_t, CudaSideStreamJoinOps>;

struct CudaGraphExecDestroyer {
    void operator()(cudaGraphExec_t exec) const noexcept {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
    }
};

using DecodeGraphCache = SpeculativeDecodeGraphCacheT<cudaGraphExec_t, CudaGraphExecDestroyer>;
#endif

} // namespace ds41::runtime

#undef DS41_GRAPH_HD
