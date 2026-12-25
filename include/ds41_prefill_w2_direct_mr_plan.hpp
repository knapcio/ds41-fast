#pragma once
// ============================================================================
// include/ds41_prefill_w2_direct_mr_plan.hpp — Pass 16B Direct-MR W2 Slot-5 TX &
//   In-Band Shared-W2 Planning, Env Gates, and Token->Quarter Mapping Helpers
//
// 100% host+device C++17 (zero CUDA-only dependencies) so host unit tests
// verify all bounds guards, Split-AB / odd-M padding math, and fallback logic
// under `-Wall -Wextra -Werror`.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "ds41_tp_layout.hpp"

#ifdef __CUDACC__
#define DS41_P16B_HD __host__ __device__ __forceinline__
#else
#define DS41_P16B_HD inline
#endif

namespace ds41 {
namespace prefill_p16b {

inline constexpr int kMaxDirectMrSpW2Bands = 20; // Matches Ds41Tp4Runtime::kMaxSpW2Bands (supports 20x256 D1/D2!)
inline constexpr int kDirectMrSmallMaxM = 4608; // 4K plus template and salt
inline constexpr int kDirectMrMaxSubNt     = 4;  // Matches d_moe_out_band_ [max_M, 1024] capacity (4 * 256 cols)
inline constexpr int kDirectMrDefaultSmReserve = 2; // 46 compute SMs + 2 comm SMs when Direct-MR TX deletes stage copy!

// ============================================================================
// Environment Controls
// ============================================================================

// FP32 and CDFP16 share the secondary-stream limit. The engine validates
// DS41_W2_COMM_BLOCKS before setting overridden.
inline constexpr int direct_mr_comm_blocks(bool secondary, bool overridden, int blocks) noexcept {
    return secondary ? (overridden ? blocks : 16) : 32;
}

// Mode 1 & SingleBatch (M >= 4096) in-band L2-hot shared_w2 (default ON = 1).
inline bool env_prefill_inband_shared_w2() noexcept {
    const char* v = std::getenv("DS41_PREFILL_INBAND_SHARED_W2");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// Producer-to-NIC Direct-MR W2 Slot-5 Remote TX Store (default ON = 1 when direct_mr_active()).
inline bool env_w2_direct_mr_tx() noexcept {
    const char* v = std::getenv("DS41_W2_DIRECT_MR_TX");
    if (!v || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

// Targeted in-kernel `discard.global.L2` on dead FP32 accumulator band lines.
// Silicon-proven on GB10 (sm_121a): -7.20% @ 4K, -5.78% @ 8K, -7.54% @ 16K
// (all far exceeding the >= 2% silicon gate) -> default ON = 1!
inline constexpr bool kDefaultW2BandDiscardL2 = true;

inline bool env_w2_band_discard_l2() noexcept {
    const char* v = std::getenv("DS41_W2_BAND_DISCARD_L2");
    if (!v || v[0] == '\0') return kDefaultW2BandDiscardL2;
    return std::atoi(v) != 0;
}

// Optional band count override for Direct-MR W2 (0 = auto: 5 @ 4K, 10 @ 8K/16K).
inline int env_w2_direct_mr_bands() noexcept {
    const char* v = std::getenv("DS41_W2_DIRECT_MR_BANDS");
    if (!v || v[0] == '\0') return 0;
    const int parsed = std::atoi(v);
    return (parsed > 0 && parsed <= kMaxDirectMrSpW2Bands) ? parsed : 0;
}

// Pass 21A: Mode-4 (H16=1) explicit Direct-MR W2 band count override (0 = auto:
// 20x256 in Unified-16K W2 for 5% last-band tail, 10x512 in Split W2).
inline int env_h16_w2_bands() noexcept {
    const char* v = std::getenv("DS41_H16_W2_BANDS");
    if (!v || v[0] == '\0') return 0;
    const int parsed = std::atoi(v);
    return (parsed > 0 && parsed <= kMaxDirectMrSpW2Bands) ? parsed : 0;
}

// Pass 21A: Mode-4 (H16=1) Unified 16K Split-AB Direct-MR W2 (default OFF = 0, opt-in = 1).
// Live 4-Spark A/B verified Split W2(A)+W2(B) (`=0`) wins by -18 ms on M=16384 (14,991 tok/s)
// and -155 ms on odd M=16125 by preserving A<->B pipeline overlap & halving Direct-MR bands.
inline bool env_h16_unified_w2() noexcept {
    const char* v = std::getenv("DS41_H16_UNIFIED_W2");
    if (!v || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

// Pass 21A: Mode-4 (H16=1) Hoist shared_w2(A) into the COMM6 (B moe_ag) overlap window
// BEFORE WAIT_moe_ag_B (0-ULP bit-exact FP32 either way). Default OFF = 0 since v0.13.0: on four
// nodes `0` was faster by 1.54% at 32K, 1.52% at 64K and 1.36% at 128K. `1` restores the hoist.
inline bool env_h16_hoist_shared_w2_a() noexcept {
    const char* v = std::getenv("DS41_H16_HOIST_SHARED_W2_A");
    if (!v || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

// Resolve preferred Direct-MR band count for Mode 4 (H16=1).
inline constexpr int resolve_h16_preferred_bands(
    int h16_env_bands,
    int global_dmr_bands,
    bool unified_w2
) noexcept {
    if (h16_env_bands > 0 && h16_env_bands <= kMaxDirectMrSpW2Bands) {
        return h16_env_bands;
    }
    if (global_dmr_bands > 0 && global_dmr_bands <= kMaxDirectMrSpW2Bands) {
        return global_dmr_bands;
    }
    // Silicon-proven defaults on GB10 (spark-01, 24 MiB L2, 12 MiB Direct-MR slot):
    //   - Unified 16K W2: 20 x 256 cols (4 MiB/peer, sub_nt=1=tpb, 1 launch/band, 5% tail!)
    //   - Split W2 (<=9728 rows/half): 0 (auto -> 10 x 512 cols, sub_nt=2, <=19 MiB L2-hot!)
    return unified_w2 ? 20 : 0;
}

// Overlap SM reserve: honors DS41_W2_OVERLAP_SM_RESERVE if explicitly set;
// otherwise defaults to `kDirectMrDefaultSmReserve` (2) for Direct-MR W2 and `8` for legacy stage-copy W2.
inline int env_w2_overlap_sm_reserve(bool direct_mr_tx) noexcept {
    const char* e = std::getenv("DS41_W2_OVERLAP_SM_RESERVE");
    if (!e || e[0] == '\0') {
        return direct_mr_tx ? kDirectMrDefaultSmReserve : 8;
    }
    int v = std::atoi(e);
    if (v < 0) v = 0;
    if (v > 16) v = 16;
    return v;
}

// ============================================================================
// Direct-MR W2 Band Plan & Token->Quarter Mapping (0-ULP Exact!)
// ============================================================================

// Three ranks have one W2 kernel that writes straight into the TX slot: P24A at expert width 768. It asks
// w2_direct_mr_map_token_for for three owners. With false here Direct-MR W2, and with it ping-pong and
// paired 32K, would be off at world_size 3 and prefill would run SingleBatch.
inline constexpr bool kP24aMapsThreeRanks = true;

DS41_P16B_HD constexpr bool w2_direct_mr_world_ok(int world) noexcept {
    return world == 4 || (world == 3 && kP24aMapsThreeRanks) || world == 2;
}

struct W2DirectMrBandPlan {
    bool   valid               = false;
    int    num_bands           = 0;
    int    tiles_per_band      = 0; // N_TILE = 256 tiles per communication band
    int    band_cols           = 0; // tiles_per_band * 256
    int    sub_nt              = 0; // L2-hot accumulator sub-band tiles (<= 4, <= 16 MiB L2)
    int    q_rows              = 0; // rows per rank (= tp::sp_stride(M), or Ma_sp + Mb_sp in Mode 1)
    size_t q_elems             = 0; // q_rows * band_cols
    size_t q_bytes             = 0; // q_elems * sizeof(float)
    int    split_m_a           = 0; // > 0 in Mode 1 Split-AB; 0 in contiguous SingleBatch/Mode 2
    int    split_ma_sp         = 0; // tp::sp_stride(Ma) in Mode 1: Ma has no padding (Ma / 4 with four ranks)
    int    split_mb_sp         = 0; // tp::sp_stride(Mb) in Mode 1 (supports any Mb: the last rank is padded)
    int    c4_trim_off         = -1; // >= 0 for cyclic rows (`owner(m) = (c4_trim_off + tok) % world`)
    uint32_t pad_rank_mask     = 0u; // bit r set iff rank r has pad_zero_rows at [pad_zero_start_row..)
    int    pad_zero_start_row  = 0; // row index inside padded rank quarter(s) where padding starts
    int    pad_zero_rows       = 0; // Block-SP: last rank only, 0..3 (0..5 with three ranks); cyclic: 0..1 per padded rank (0..2 with three)
    size_t pad_zero_start_elem = 0; // pad_zero_start_row * band_cols
    size_t pad_zero_count      = 0; // pad_zero_rows * band_cols
};

// The accumulator footprint depends on the number of live tokens,
// which can differ from either wire payload in a dual producer.
DS41_P16B_HD int w2_accumulator_tiles(int m) noexcept {
    return m <= kDirectMrSmallMaxM ? 4 : (m <= 9728 ? 2 : 1);
}

DS41_P16B_HD W2DirectMrBandPlan plan_w2_direct_mr_bands(
    int M,
    int H,
    size_t max_q_bytes,
    int split_ma = 0,
    int split_mb = 0,
    int preferred_bands = 0,
    int c4_trim_off = -1,
    int world = 4
) noexcept {
    W2DirectMrBandPlan p{};
    if (!tp::sp_capable(world)) return p;
    if (M < 12 || H <= 0 || (H % 256) != 0 || max_q_bytes < 256u * sizeof(float)) {
        return p;
    }
    if (c4_trim_off >= 0 && (split_ma > 0 || split_mb > 0)) {
        return p; // Cyclic rows and Split-AB are mutually exclusive
    }
    const int n_tiles256 = H / 256;
    int q_rows = 0;
    int pad_rows = 0;
    int pad_start_row = 0;
    uint32_t pad_mask = 0u;
    int ma_sp = 0;
    int mb_sp = 0;

    if (split_ma > 0 || split_mb > 0) {
        if (split_ma <= 0 || split_mb <= 0 || (split_ma + split_mb) != M ||
            (split_ma % tp::sp_half_align(world)) != 0) {
            return p;
        }
        ma_sp = static_cast<int>(tp::sp_stride(split_ma, world));
        mb_sp = static_cast<int>(tp::sp_stride(split_mb, world));
        // Guarantee all Mb padding rows [split_mb, world*mb_sp) reside strictly inside the last rank's Mb tail.
        if ((world - 1) * mb_sp > split_mb) {
            return p;
        }
        q_rows = ma_sp + mb_sp;
        const int mb_pad = mb_sp * world;
        pad_rows = mb_pad - split_mb;
        pad_start_row = q_rows - pad_rows;
        pad_mask = (pad_rows > 0) ? (1u << static_cast<uint32_t>(world - 1)) : 0u;
    } else if (c4_trim_off >= 0 && world == 3) {
        // The stride is even, so a rank can be two rows short. One start row serves all ranks: a rank that is
        // one row short gets its last real row zeroed too. The ring zeroes a slot before the W2 kernel of that
        // band starts, and the kernel stores every real row.
        q_rows = static_cast<int>(tp::sp_stride(M, 3));
        pad_start_row = M / 3; // the fewest rows a rank can own
        pad_rows = q_rows - pad_start_row;
        for (int r = 0; r < 3; ++r) {
            const int g0 = (r + 3 - c4_trim_off % 3) % 3; // first row of rank r in this pass
            if ((M - g0 + 2) / 3 < q_rows) pad_mask |= (1u << static_cast<uint32_t>(r));
        }
    } else if (c4_trim_off >= 0) {
        q_rows = (M + 3) / 4;
        for (int r = 0; r < 4; ++r) {
            const int ls = (c4_trim_off <= 0) ? 0 : ((c4_trim_off + 3 - r) >> 2);
            const int le = (c4_trim_off + M <= 0) ? 0 : ((c4_trim_off + M + 3 - r) >> 2);
            const int cnt = (le > ls) ? (le - ls) : 0;
            if (cnt < q_rows) {
                if (cnt != q_rows - 1) return p; // invariant check
                pad_mask |= (1u << static_cast<uint32_t>(r));
            }
        }
        pad_rows = (pad_mask != 0u) ? 1 : 0;
        pad_start_row = q_rows - pad_rows;
    } else {
        q_rows = static_cast<int>(tp::sp_stride(M, world));
        // Guarantee all padding rows [M, world*q_rows) reside strictly inside the last rank's part.
        if ((world - 1) * q_rows > M) {
            return p;
        }
        const int M_pad = q_rows * world;
        pad_rows = M_pad - M;
        pad_start_row = q_rows - pad_rows;
        pad_mask = (pad_rows > 0) ? (1u << static_cast<uint32_t>(world - 1)) : 0u;
    }

    // Keep live FP32 accumulator sub-band L2-resident inside 24 MiB GB10 L2 and <= 1024 cols (d_moe_out_band_ cap):
    //   - M <= 4608: sub_nt = 4 (1024 cols <= 18.0 MiB)
    //   - M <= 9728: sub_nt = 2 ( 512 cols <= 19.0 MiB — keeps asymmetric Ma=9344 L2-hot!)
    //   - M >  9728: sub_nt = 1 ( 256 cols <= 16.0 MiB @ 16K)
    const bool small = M <= kDirectMrSmallMaxM;
    const int base_sub_nt = w2_accumulator_tiles(M);

    auto try_nb = [&](int nb) noexcept -> bool {
        if (nb <= 0 || nb > kMaxDirectMrSpW2Bands || (n_tiles256 % nb) != 0) return false;
        const int tpb = n_tiles256 / nb;
        const int bcols = tpb * 256;
        const size_t q_el = static_cast<size_t>(q_rows) * static_cast<size_t>(bcols);
        const size_t q_by = q_el * sizeof(float);
        if (q_by == 0u || q_by > max_q_bytes) return false;
        int snt = (base_sub_nt < tpb) ? base_sub_nt : tpb;
        if (snt > kDirectMrMaxSubNt) snt = kDirectMrMaxSubNt;
        if (snt <= 0) snt = 1;
        p.valid               = true;
        p.num_bands           = nb;
        p.tiles_per_band      = tpb;
        p.band_cols           = bcols;
        p.sub_nt              = snt;
        p.q_rows              = q_rows;
        p.q_elems             = q_el;
        p.q_bytes             = q_by;
        p.split_m_a           = split_ma;
        p.split_ma_sp         = ma_sp;
        p.split_mb_sp         = mb_sp;
        p.c4_trim_off         = c4_trim_off;
        p.pad_rank_mask       = pad_mask;
        p.pad_zero_start_row  = pad_start_row;
        p.pad_zero_rows       = pad_rows;
        p.pad_zero_start_elem = static_cast<size_t>(pad_start_row) * static_cast<size_t>(bcols);
        p.pad_zero_count      = static_cast<size_t>(pad_rows) * static_cast<size_t>(bcols);
        return true;
    };

    if (preferred_bands > 0 && try_nb(preferred_bands)) {
        return p;
    }
    // Default preference:
    //   - M <= 4608: 5 x 1024 cols (<= 4.5 MiB/peer, 1 single L2-hot pass per band!)
    //   - M <= 8192: 10 x 512 cols (4 MiB/peer, 1 single L2-hot pass per band, only 10% tail!)
    //                Wait: fall back to 5 x 1024 / 4 x 1280 if 10 doesn't divide H/256.
    //   - M >  8192: 10 x 512 cols (8 MiB/peer @ 16K <= 12 MiB slot cap, 2 x 256-col L2-hot sub-passes!)
    if (small) {
        static constexpr int kCandsSmall[] = {5, 4, 10};
        for (int nb : kCandsSmall) {
            if (try_nb(nb)) return p;
        }
    } else {
        static constexpr int kCandsLarge[] = {10, 5, 4};
        for (int nb : kCandsLarge) {
            if (try_nb(nb)) return p;
        }
        // Half of a 16K chunk times 512 columns is 16 MiB, more than a slot of the ring. One tile per band is 8 MiB.
        if (world == 2) (void)try_nb(20);
    }
    return p;
}

// Mode 1 can issue up to 20 bands. A template tail can push the
// 512-column quarter just past a small negotiated slot (4111 at 2 MiB).
struct Mode1DirectPlan {
    W2DirectMrBandPlan wire{};
    const char* reason = "unused";
};

inline Mode1DirectPlan plan_mode1_direct(int ma, int mb, size_t cap, int preferred,
                                        bool cdfp16, bool p13e, bool legacy_pin,
                                        bool tx, bool enabled, bool hooks, bool scratch,
                                        int world = 4) noexcept {
    if (cdfp16) return {{}, "cdfp16"};
    if (!p13e) return {{}, "p13e-off"};
    if (legacy_pin) return {{}, "legacy-pin"};
    if (!tx) return {{}, "tx-off"};
    if (!enabled) return {{}, "ring-off"};
    if (!hooks) return {{}, "missing-hooks"};
    if (!scratch) return {{}, "no-scratch"};
    auto w = plan_w2_direct_mr_bands(ma + mb, 5120, cap, ma, mb, preferred, -1, world);
    if (!w.valid) w = plan_w2_direct_mr_bands(ma + mb, 5120, cap, ma, mb, 20, -1, world);
    return {w, w.valid ? "fp32" : "capacity-or-split"};
}

// Pass 21A: Plan Unified 16K Split-AB Direct-MR W2 for Mode 4 (H16=1).
// Defaults to 20x256 (4 MiB/peer, 5% last-band tail, 1 launch/band) when preferred_bands==0,
// falling back cleanly to plan_w2_direct_mr_bands's standard candidates (10, 5, 4).
DS41_P16B_HD W2DirectMrBandPlan plan_h16_unified_w2_bands(
    int M,
    int H,
    size_t max_q_bytes,
    int split_ma,
    int split_mb,
    int preferred_bands = 0
) noexcept {
    const int pref = (preferred_bands > 0) ? preferred_bands : 20;
    W2DirectMrBandPlan p = plan_w2_direct_mr_bands(M, H, max_q_bytes, split_ma, split_mb, pref);
    if (p.valid) return p;
    if (preferred_bands == 0) {
        return plan_w2_direct_mr_bands(M, H, max_q_bytes, split_ma, split_mb, 0);
    }
    return p;
}

struct W2DirectMrTokenDest {
    int    owner_rank = 0;  // 0..world-1
    int    peer_k     = -1; // -1 if local (owner_rank == self_rank), else tp::peer_index(self_rank, owner_rank)
    int    local_row  = 0;  // 0..q_rows-1
    size_t elem_off   = 0;  // offset inside owner's quarter (or peer_k * q_elems + elem_off in TX)
};

// Exact canonical token -> (owner_rank, peer_k, local_row, elem_off) mapping shared by
// host tests and `rt_prefill_moe_w2_p16b_kernel`.
DS41_P16B_HD W2DirectMrTokenDest w2_direct_mr_map_token(
    int tok,
    int self_rank,
    int q_rows,
    int band_cols,
    int col_in_band,
    int split_m_a = 0,
    int split_ma_sp = 0,
    int split_mb_sp = 0,
    int c4_trim_off = -1
) noexcept {
    W2DirectMrTokenDest d{};
    if (c4_trim_off >= 0) {
        const int g = c4_trim_off + tok;
        d.owner_rank = g & 3;
        const int l_start = (c4_trim_off <= 0) ? 0 : ((c4_trim_off + 3 - d.owner_rank) >> 2);
        d.local_row = (g >> 2) - l_start;
    } else {
        // TP4 guarantees 0 <= t < 4 * rows. Three independent comparisons
        // give the exact quotient without a runtime integer division in
        // the slot-5 epilogue, including odd B and its partial last quarter.
        const bool b = split_m_a > 0 && tok >= split_m_a;
        const int t = b ? tok - split_m_a : tok;
        const int rows = split_m_a > 0 ? (b ? split_mb_sp : split_ma_sp) : q_rows;
        d.owner_rank = (t >= rows) + (t >= 2 * rows) + (t >= 3 * rows);
        d.local_row = (b ? split_ma_sp : 0) + t - d.owner_rank * rows;
    }
    d.peer_k = (self_rank ^ d.owner_rank) - 1;
    d.elem_off = static_cast<size_t>(d.local_row) * static_cast<size_t>(band_cols) +
                 static_cast<size_t>(col_in_band);
    return d;
}

// The same map for `world` ranks. For three ranks it ignores `c4_trim_off`: their cyclic rows have a map of their
// own below, so the kernels of the block split keep their code. The four-rank function above stays as it is: it
// is inlined into some 60 W2 kernels, and any edit to it changes their code.
DS41_P16B_HD W2DirectMrTokenDest w2_direct_mr_map_token(
    int tok,
    int self_rank,
    int q_rows,
    int band_cols,
    int col_in_band,
    int split_m_a,
    int split_ma_sp,
    int split_mb_sp,
    int c4_trim_off,
    int world
) noexcept {
    if (world == 2) {
        W2DirectMrTokenDest d{};
        const bool b = split_m_a > 0 && tok >= split_m_a;
        const int t = b ? tok - split_m_a : tok;
        const int rows = split_m_a > 0 ? (b ? split_mb_sp : split_ma_sp) : q_rows;
        d.owner_rank = (t >= rows) ? 1 : 0;
        d.local_row = (b ? split_ma_sp : 0) + t - d.owner_rank * rows;
        d.peer_k = (d.owner_rank == self_rank) ? -1 : 0;
        d.elem_off = static_cast<size_t>(d.local_row) * static_cast<size_t>(band_cols) +
                     static_cast<size_t>(col_in_band);
        return d;
    }
    if (world != 3) {
        return w2_direct_mr_map_token(tok, self_rank, q_rows, band_cols, col_in_band,
                                      split_m_a, split_ma_sp, split_mb_sp, c4_trim_off);
    }
    W2DirectMrTokenDest d{};
    const bool b = split_m_a > 0 && tok >= split_m_a;
    const int t = b ? tok - split_m_a : tok;
    const int rows = split_m_a > 0 ? (b ? split_mb_sp : split_ma_sp) : q_rows;
    d.owner_rank = (t >= rows) + (t >= 2 * rows);
    d.local_row = (b ? split_ma_sp : 0) + t - d.owner_rank * rows;
    d.peer_k = tp::peer_index(self_rank, d.owner_rank, 3);
    d.elem_off = static_cast<size_t>(d.local_row) * static_cast<size_t>(band_cols) +
                 static_cast<size_t>(col_in_band);
    return d;
}

// Three ranks with cyclic rows (DS41_TP3_CYCLIC3_CED). Row `tok` of the pass is global row c4_trim_off + tok. Of any
// three rows in sequence each rank owns one, so it is row tok / 3 of its owner.
DS41_P16B_HD W2DirectMrTokenDest w2_direct_mr_map_token_cyclic3(
    int tok,
    int self_rank,
    int band_cols,
    int col_in_band,
    int c4_trim_off
) noexcept {
    W2DirectMrTokenDest d{};
    d.owner_rank = tp::CyclicRows<3>::owner(c4_trim_off + tok);
    d.local_row = tp::CyclicRows<3>::slot(tok);
    d.peer_k = tp::peer_index(self_rank, d.owner_rank, 3);
    d.elem_off = static_cast<size_t>(d.local_row) * static_cast<size_t>(band_cols) +
                 static_cast<size_t>(col_in_band);
    return d;
}

// For kernels that know the world size at compile time. World 1 writes locally with peer_k = -1.
// World 4 is the plain four-rank call. `Cyclic3`: the rows of three ranks are cyclic.
template <int World, bool Cyclic3 = false>
DS41_P16B_HD W2DirectMrTokenDest w2_direct_mr_map_token_for(
    int tok,
    int self_rank,
    int q_rows,
    int band_cols,
    int col_in_band,
    int split_m_a,
    int split_ma_sp,
    int split_mb_sp,
    int c4_trim_off
) noexcept {
    static_assert(World == 1 || World == 2 || World == 3 || (World == 4 && !Cyclic3));
    static_assert(!Cyclic3 || World == 3);
    if constexpr (World == 1) {
        (void)self_rank; (void)q_rows; (void)split_m_a; (void)split_ma_sp; (void)split_mb_sp; (void)c4_trim_off;
        W2DirectMrTokenDest d{};
        d.owner_rank = 0;
        d.peer_k     = -1;
        d.local_row  = tok;
        d.elem_off   = static_cast<size_t>(tok) * static_cast<size_t>(band_cols) +
                       static_cast<size_t>(col_in_band);
        return d;
    } else if constexpr (Cyclic3) {
        return w2_direct_mr_map_token_cyclic3(tok, self_rank, band_cols, col_in_band, c4_trim_off);
    } else if constexpr (World == 2) {
        return w2_direct_mr_map_token(tok, self_rank, q_rows, band_cols, col_in_band,
                                      split_m_a, split_ma_sp, split_mb_sp, c4_trim_off, 2);
    } else if constexpr (World == 3) {
        return w2_direct_mr_map_token(tok, self_rank, q_rows, band_cols, col_in_band,
                                      split_m_a, split_ma_sp, split_mb_sp, c4_trim_off, 3);
    } else {
        return w2_direct_mr_map_token(tok, self_rank, q_rows, band_cols, col_in_band,
                                      split_m_a, split_ma_sp, split_mb_sp, c4_trim_off);
    }
}

} // namespace prefill_p16b
} // namespace ds41
