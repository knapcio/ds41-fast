#pragma once

// ============================================================================
// ds41_tp3_rank2.hpp: DS41_TP3_RANK2_BALANCE (default 0), work for the idle time of rank 2.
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
// Three ranks only. The ranks must agree on it (startup_tag). Host only.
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

} // namespace ds41::tp3_rank2
