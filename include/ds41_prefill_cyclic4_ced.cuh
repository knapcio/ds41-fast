#pragma once
// ============================================================================
// include/ds41_prefill_cyclic4_ced.cuh — Pass 15M (#4 & #5B):
//   1. Cyclic-4 SP (`owner(m) = m & 3`, local index `m >> 2`) Exact 0-Byte
//      Per-Layer CED Trim for L20..L39 (`DS41_CED_CYCLIC4_SP=1` default). The same with `m % 3` for three ranks
//      (`DS41_TP3_CYCLIC3_CED=1`, opt-in)
//   2. Block-SP -> Cyclic-4 SP 1-Shot A2A Entry & Cyclic-4 Exit Helpers
//   3. Zero-Host Inline `win_prev` Exact Formula (`DS41_INLINE_WIN_PREV=1`)
//
// Strictly 100% lossless (0-ULP bit-exact) and safe to include from both pure
// C++17 host unit tests and CUDA (`sm_121a`) translation units.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ds41::cyclic4_ced {

using ds41::tp::CyclicRows;

// Row-packed SP wire constants matching `src/ds41_tp4_runtime.cu`
inline constexpr int kC4WoA2aRowBytes  = 2112;  // 2048 FP8 + 64 UE8M0 = 132 x uint4
inline constexpr int kC4WoA2aRowU4     = 132;
inline constexpr int kC4QkvAgRowBytes  = 2352;  // 1280 qr_fp8 + 48 (40 sc + 8 pad) + 1024 kv_bf16 = 147 x uint4
inline constexpr int kC4QkvAgRowU4     = 147;
inline constexpr int kC4MoeAgRowBytes  = 5328;  // 5120 fp8 + 160 sc + 24 eids + 24 rw = 333 x uint4
inline constexpr int kC4MoeAgRowU4     = 333;
inline constexpr int kC4H4PackRowBytes = 40976; // 4*5120*2 h4 + 16 pre_mix = 2561 x uint4
inline constexpr int kC4H4PackRowU4    = 2561;
inline constexpr int kC4IdxTopkRowBytes = 2064; // 512*4 topk + 4 topk_n + 12 pad = 129 x uint4
inline constexpr int kC4IdxTopkRowU4    = 129;

// ============================================================================
// 1. Pure Host / Device Cyclic-4 Ownership & Exact Lightcone Helpers
// ============================================================================

inline constexpr int c4_owner(int global_row) noexcept {
    return ds41::prefill_sb::ced_cyclic4_owner(global_row);
}

inline constexpr int c4_local_slot(int global_row) noexcept {
    return ds41::prefill_sb::ced_cyclic4_local_slot(global_row);
}

inline constexpr int c4_global_row(int rank, int local_slot) noexcept {
    return ds41::prefill_sb::ced_cyclic4_global_row(rank, local_slot);
}

// `world` is 3 for the tail of three ranks. Every other world size keeps the four-rank rows.
inline constexpr int c4_l_start(int trim_off, int rank, int world = 4) noexcept {
    return world == 3 ? CyclicRows<3>::first(trim_off, rank) : ds41::prefill_sb::ced_cyclic4_l_start(trim_off, rank);
}

inline constexpr int c4_l_end(int M_total, int rank, int world = 4) noexcept {
    return world == 3 ? CyclicRows<3>::first(M_total, rank) : ds41::prefill_sb::ced_cyclic4_l_end(M_total, rank);
}

inline constexpr int c4_count(int trim_off, int M_total, int rank, int world = 4) noexcept {
    const int n = c4_l_end(M_total, rank, world) - c4_l_start(trim_off, rank, world);
    return n > 0 ? n : 0;
}

// Rows per rank on the wire. Three ranks take the even stride of tp::sp_stride(), like every other prefill gather
// there, so a rank can have two padding rows and not just one.
inline constexpr int c4_stride(int active_M, int world = 4) noexcept {
    return world == 3 ? static_cast<int>(ds41::tp::sp_stride(active_M, 3)) : ds41::prefill_sb::ced_cyclic4_stride(active_M);
}

// Local row offset within `[trim_off, M_total)` for a sub-suffix `[sub_off, M_total)` on `rank`.
inline constexpr int c4_delta_local(int trim_off, int sub_off, int rank, int world = 4) noexcept {
    return (sub_off <= trim_off) ? 0 : (c4_l_start(sub_off, rank, world) - c4_l_start(trim_off, rank, world));
}

// Exact SWA-128 backward causal lightcone for L in [20, 39]:
//   W_in(L)  = 128 + 127 * (39 - L)
//   Q_out(L) = W_in(L + 1) for L in [20..38], and 1 for L == 39
inline constexpr int ced_win_tail(int layer_id) noexcept {
    if (layer_id < 20 || layer_id >= ds41::kNumLayers) return 0;
    return ds41::kSwaWindow + (ds41::kSwaWindow - 1) * (ds41::kNumLayers - 1 - layer_id);
}

inline constexpr int ced_compute_tail(int layer_id) noexcept {
    if (layer_id < 20 || layer_id >= ds41::kNumLayers) return 0;
    if (layer_id == ds41::kNumLayers - 1) return 1;
    return ced_win_tail(layer_id + 1);
}

// Per-(src, dst) metadata for a single 1-shot Block-SP -> Cyclic-4 SP All-to-All transition.
struct BlockToCyclic4Ranges {
    int l_beg[4]; // Starting Cyclic-4 local slot `m >> 2`
    int cnt[4];   // Number of rows transferred for this peer
};

struct BlockToCyclic4Plan {
    BlockToCyclic4Ranges send_r{}; // Indexed by dst rank (for rank == my_rank)
    BlockToCyclic4Ranges recv_r{}; // Indexed by src rank (for rank == my_rank)
    int pair_cap      = 0;         // Max rows across all (src, dst) pairs (uniform across ranks!)
    int new_l_start   = 0;         // c4_l_start(new_off, my_rank)
    int new_local_cnt = 0;         // c4_count(new_off, M_total, my_rank)
    int cur_off       = 0;
    int new_off       = 0;
    int M_total       = 0;

    static BlockToCyclic4Plan build(
        int cur_off_in,
        int new_off_in,
        int M_total_in,
        int my_rank,
        int world = 4
    ) noexcept {
        BlockToCyclic4Plan p{};
        p.cur_off = cur_off_in;
        p.new_off = std::max(cur_off_in, std::min(new_off_in, M_total_in));
        p.M_total = M_total_in;
        p.new_l_start   = c4_l_start(p.new_off, my_rank, world);
        p.new_local_cnt = c4_count(p.new_off, p.M_total, my_rank, world);

        const int cur_M = p.M_total - p.cur_off;
        if (cur_M <= 0 || p.new_off >= p.M_total) return p;

        const int old_stride = c4_stride(cur_M, world); // of the block split, which is the same number
        const int ranks = (world == 3) ? 3 : 4;
        for (int src = 0; src < ranks; ++src) {
            const int s_lo = p.cur_off + src * old_stride;
            const int s_hi = std::min(p.M_total, p.cur_off + (src + 1) * old_stride);
            const int lo_abs = std::max(p.new_off, s_lo);
            const int hi_abs = s_hi;
            for (int dst = 0; dst < ranks; ++dst) {
                const int lb = (lo_abs < hi_abs) ? c4_l_start(lo_abs, dst, world) : 0;
                const int le = (lo_abs < hi_abs) ? c4_l_end(hi_abs, dst, world) : 0;
                const int c  = (le > lb) ? (le - lb) : 0;
                if (c > p.pair_cap) p.pair_cap = c;
                if (src == my_rank) {
                    p.send_r.l_beg[dst] = lb;
                    p.send_r.cnt[dst]   = c;
                }
                if (dst == my_rank) {
                    p.recv_r.l_beg[src] = lb;
                    p.recv_r.cnt[src]   = c;
                }
            }
        }
        return p;
    }
};

// ============================================================================
// 2. Zero-Host Inline `win_prev` Exact Formula (#5B)
//    For any contiguous single-slot batch (`slot[m] == slot[0]`,
//    `pos[m] == chunk_p0 + m`, no active fork):
//      win_start = max(0, pos - 127)
//      win_prev[m, w] = (win_start + w >= chunk_p0) ? ((win_start + w) - chunk_p0) : -1
//    Note: All FlashAttention kernels branch on `(bm >= 0)`, so returning
//    `(win_start + w) - chunk_p0` directly (negative iff out of batch) is
//    100% 0-ULP identical to reading the pre-built table!
// ============================================================================

inline constexpr int32_t inline_win_prev_entry(
    int32_t query_pos,
    int32_t w,
    int32_t kv_chunk_p0
) noexcept {
    const int32_t win_start = (query_pos >= ds41::kSwaWindow - 1) ? (query_pos - ds41::kSwaWindow + 1) : 0;
    const int32_t key_pos   = win_start + w;
    return (key_pos >= kv_chunk_p0) ? (key_pos - kv_chunk_p0) : -1;
}

inline bool env_ced_cyclic4_sp() noexcept {
    const char* v = std::getenv("DS41_CED_CYCLIC4_SP");
    if (!v || !*v) return true; // default ON when sp_active && ced_exact_trim
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// The cyclic tail for three ranks, default ON (unset/empty/1). "0"/"false"/"no": the block tail, which moves rows at L20/24/28/32.
inline constexpr const char* kTp3Cyclic3Env = "DS41_TP3_CYCLIC3_CED";
inline bool env_tp3_cyclic3_ced() noexcept {
    const char* v = std::getenv(kTp3Cyclic3Env);
    if (!v || !*v) return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// The attention mHC of the cyclic tail keeps three banks of max_batch / 3 rows. Three ranks need them to hold the
// longest tail (ced_win_tail(20) rows), or some row counts would take another mHC kernel than the block tail does.
inline constexpr bool cyclic3_banks_fit(int max_batch_tokens) noexcept {
    return c4_stride(ced_win_tail(20), 3) <= max_batch_tokens / 3;
}

// Fewest rows of a cyclic pass with three ranks: the shipped DS41_CED_C4_CONT_MIN_M of four.
inline constexpr int kCyclic3MinRows = 500;

// Three ranks: may a chunk of M rows take the cyclic tail, with `behind` tokens of the prompt after it? The block tail
// crops at L24, L28 and L32 and leaves the split where fewer than `sp_min_m` rows are left. Then its attention sums
// over the ranks and has other last bits. So the tail is cyclic only if neither layout leaves the split before L36.
inline constexpr bool cyclic3_chunk_ok(int M, int behind, int sp_min_m) noexcept {
    const auto rows = [=](int layer) { return std::min(M, ced_win_tail(layer) - behind); };
    return behind >= 0 && rows(32) >= sp_min_m && rows(35) >= kCyclic3MinRows;
}

// Does the tail of an exact CED prefill run on cyclic rows? `world` is the rank count of the prefill layout.
inline bool cyclic_tail_on(int world, int max_batch_tokens) noexcept {
    if (world == 3) return env_tp3_cyclic3_ced() && cyclic3_banks_fit(max_batch_tokens);
    return world == ds41::kWorldSize && env_ced_cyclic4_sp();
}

inline bool env_inline_win_prev() noexcept {
    const char* v = std::getenv("DS41_INLINE_WIN_PREV");
    if (!v || !*v) return true; // default ON for contiguous single-slot batches
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Last row count at which a prefill pass keeps the p13c MoE schedule. The ranks agree on it at startup.
inline int env_prefill_moe_p13c_max_m(int world) noexcept {
    const char* v = std::getenv("DS41_PREFILL_MOE_P13C_MAX_M");
    // Empirically optimal GB10 384-expert cold-DRAM crossover (measured on spark-02 sm_121a):
    //   M <= 768: p13c (M_TILE=16, 3 CTAs/SM) wins (-0.83 ms/L @ M=640, -0.13 ms/L @ M=763 [L34])
    //   M >  768: A4_opt<128> + p13e W2 wins at 193 GB/s cold-DRAM (env-overridable via DS41_PREFILL_MOE_P13C_MAX_M)
    // Three ranks (expert width 768) take the tiled kernels from 385 rows. That limit is an estimate from kernel
    // times of width 576, not a measurement on three ranks.
    if (!v || !*v) return world == 3 ? 384 : 768;
    const int parsed = std::atoi(v);
    return (parsed < 0) ? 0 : parsed;
}

// Pass 18E: Fuse Cyclic-4 SP Indexer AllGather (`topk[512]` + `topk_n[1]` -> 1x 2064B/row AG).
inline bool env_ced_c4_fused_idx_ag() noexcept {
    const char* v = std::getenv("DS41_CED_C4_FUSED_IDX_AG");
    if (!v || !*v) return true; // default ON (0-ULP, eliminates 1 AG + 1 kernel per idx layer)
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Pass 18E: Keep already-active Cyclic-4 SP alive through L35 (M=636) & L36 (M=509, idx source!),
// exiting at L37 (M=382, right BEFORE DSpark tap 0 at L37 so zero tap RoCE!).
// Does NOT affect the entry threshold (`sp_eligible`).
inline int env_ced_c4_cont_min_m() noexcept {
    const char* v = std::getenv("DS41_CED_C4_CONT_MIN_M");
    if (!v || !*v) return 500;
    const int parsed = std::atoi(v);
    return (parsed < 64) ? 64 : parsed;
}

inline int env_ced_c4_exit_layer() noexcept {
    const char* v = std::getenv("DS41_CED_C4_EXIT_LAYER");
    if (!v || !*v) return 37; // Exit before DSpark tap 0 (L37); keeps L35 & L36 in Cyclic-4 SP
    const int parsed = std::atoi(v);
    if (parsed < 36) return 36;
    if (parsed > 37) return 37;
    return parsed;
}

// First layer behind the cyclic tail. Three ranks run L36 on every rank, as behind their block tail.
inline int ced_c4_exit_layer(int world) noexcept { return world == 3 ? 36 : env_ced_c4_exit_layer(); }

// ============================================================================
// 3. CUDA Kernels for Cyclic-4 SP CED Execution (GPU only). W is the rank count, see tp::CyclicRows.
// ============================================================================
#if defined(__CUDACC__)

// Extract rank's Cyclic-4 local `slot_ids` & `positions` (and optional candidate blocks)
// from global active arrays `[0..M_active)` representing `[trim_off..trim_off+M_active)`.
template <int W = 4>
__global__ void rt_cyclic4_extract_meta_kernel(
    const int32_t* __restrict__ g_slot_ids,
    const int32_t* __restrict__ g_positions,
    int32_t* __restrict__ sp_slot_ids,
    int32_t* __restrict__ sp_positions,
    int trim_off,
    int rank,
    int M_sp
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= M_sp) return;
    const int l_start = CyclicRows<W>::first(trim_off, rank);
    const int m = CyclicRows<W>::row(l_start + i, rank);
    const int g = m - trim_off;
    sp_slot_ids[i]  = g_slot_ids[g];
    sp_positions[i] = g_positions[g];
}

// Gather Cyclic-4 subset of global `cand_blocks` `[M_active, kCandidateTopKBlocks]` and `cand_count` `[M_active]`
// for rank `R`'s `M_sp` rows (only needed on candidate indexer layers L24/28/32/36 at >16K ctx).
template <int W = 4>
__global__ void rt_cyclic4_gather_cand_kernel(
    const int32_t* __restrict__ g_cblk,
    const int32_t* __restrict__ g_ccnt,
    int32_t* __restrict__ sp_cblk,
    int32_t* __restrict__ sp_ccnt,
    int trim_off,
    int rank,
    int M_sp,
    int cblk_cols
) {
    const int i = static_cast<int>(blockIdx.y);
    if (i >= M_sp) return;
    const int l_start = CyclicRows<W>::first(trim_off, rank);
    const int m = CyclicRows<W>::row(l_start + i, rank);
    const int g = m - trim_off;
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col == 0) {
        sp_ccnt[i] = g_ccnt[g];
    }
    if (col < cblk_cols) {
        sp_cblk[static_cast<size_t>(i) * cblk_cols + col] =
            g_cblk[static_cast<size_t>(g) * cblk_cols + col];
    }
}

// 1-Shot Block-SP -> Cyclic-4 SP A2A Pack:
// Reads `h4_in` / `pm_in` (indexed from `cur_off`), packs rank's surviving rows by dst = m & 3.
template <int W = 4>
__global__ void rt_cyclic4_pack_block_to_c4_h4_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ pm_in,
    uint8_t* __restrict__ packed_out, // [W, pair_cap, 40976]
    BlockToCyclic4Ranges send_r,
    int cur_off,
    int pair_cap
) {
    const int dst = static_cast<int>(blockIdx.y);
    const int cnt = send_r.cnt[dst];
    if (cnt <= 0) return;
    const int l_beg = send_r.l_beg[dst];
    const size_t tot_u4 = static_cast<size_t>(cnt) * kC4H4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* h4_4 = reinterpret_cast<const uint4*>(h4_in);
    const uint4* pm_4 = reinterpret_cast<const uint4*>(pm_in);
    uint4* out_4 = reinterpret_cast<uint4*>(
        packed_out + static_cast<size_t>(dst) * static_cast<size_t>(pair_cap) * kC4H4PackRowBytes);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t r   = idx / kC4H4PackRowU4;
        const size_t col = idx - r * kC4H4PackRowU4;
        const int m      = CyclicRows<W>::row(l_beg + static_cast<int>(r), dst);
        const size_t g   = static_cast<size_t>(m - cur_off);
        out_4[idx] = (col < 2560u) ? h4_4[g * 2560u + col] : pm_4[g];
    }
}

// 1-Shot Block-SP -> Cyclic-4 SP A2A Unpack:
// Writes received rows into rank's contiguous Cyclic-4 buffer `[0..new_local_cnt)`.
__global__ void rt_cyclic4_unpack_block_to_c4_h4_kernel(
    const uint8_t* __restrict__ packed_in, // [4, pair_cap, 40976]
    __nv_bfloat16* __restrict__ h4_out,    // [new_local_cnt, 4, 5120]
    float* __restrict__ pm_out,            // [new_local_cnt, 4]
    BlockToCyclic4Ranges recv_r,
    int new_l_start,
    int pair_cap
) {
    const int src = static_cast<int>(blockIdx.y);
    const int cnt = recv_r.cnt[src];
    if (cnt <= 0) return;
    const int l_beg = recv_r.l_beg[src];
    const size_t tot_u4 = static_cast<size_t>(cnt) * kC4H4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* in_4 = reinterpret_cast<const uint4*>(
        packed_in + static_cast<size_t>(src) * static_cast<size_t>(pair_cap) * kC4H4PackRowBytes);
    uint4* h4_4 = reinterpret_cast<uint4*>(h4_out);
    uint4* pm_4 = reinterpret_cast<uint4*>(pm_out);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t r   = idx / kC4H4PackRowU4;
        const size_t col = idx - r * kC4H4PackRowU4;
        const size_t slot = static_cast<size_t>((l_beg + static_cast<int>(r)) - new_l_start);
        const uint4 v = in_4[idx];
        if (col < 2560u) {
            h4_4[slot * 2560u + col] = v;
        } else {
            pm_4[slot] = v;
        }
    }
}

// 0-RoCE local gather from replicated `(h4, pre_mix)` at `[trim_off..M)` -> rank's Cyclic-4 `[0..M_sp)`.
template <int W = 4>
__global__ void rt_cyclic4_gather_local_h4_pm_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ pm_in,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ pm_out,
    int trim_off,
    int rank,
    int M_sp
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp) * kC4H4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const int l_start = CyclicRows<W>::first(trim_off, rank);
    const uint4* h4_src = reinterpret_cast<const uint4*>(h4_in);
    const uint4* pm_src = reinterpret_cast<const uint4*>(pm_in);
    uint4* h4_dst = reinterpret_cast<uint4*>(h4_out);
    uint4* pm_dst = reinterpret_cast<uint4*>(pm_out);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t slot = idx / kC4H4PackRowU4;
        const size_t col  = idx - slot * kC4H4PackRowU4;
        const int m       = CyclicRows<W>::row(l_start + static_cast<int>(slot), rank);
        const size_t g    = static_cast<size_t>(m - trim_off);
        if (col < 2560u) {
            h4_dst[slot * 2560u + col] = h4_src[g * 2560u + col];
        } else {
            pm_dst[slot] = pm_src[g];
        }
    }
}

// Exit Cyclic-4 SP Pack: pack rank's `[0..M_sp)` `(h4, pm)` into `packed_q` `[stride_c4, 40976]`.
__global__ void rt_cyclic4_pack_h4_pm_kernel(
    const __nv_bfloat16* __restrict__ h4_sp,
    const float* __restrict__ pm_sp,
    uint8_t* __restrict__ packed_q,
    int M_sp
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp) * kC4H4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* h4_4 = reinterpret_cast<const uint4*>(h4_sp);
    const uint4* pm_4 = reinterpret_cast<const uint4*>(pm_sp);
    uint4* out_4 = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t r   = idx / kC4H4PackRowU4;
        const size_t col = idx - r * kC4H4PackRowU4;
        out_4[idx] = (col < 2560u) ? h4_4[r * 2560u + col] : pm_4[r];
    }
}

// Exit Cyclic-4 SP Unpack: unpack AllGathered `[4, stride_c4, 40976]` into contiguous `[0..M_active)`.
template <int W = 4>
__global__ void rt_cyclic4_unpack_h4_pm_kernel(
    const uint8_t* __restrict__ packed_all,
    __nv_bfloat16* __restrict__ h4_global,
    float* __restrict__ pm_global,
    int trim_off,
    int M_active,
    int stride_c4
) {
    const size_t tot_u4 = static_cast<size_t>(M_active) * kC4H4PackRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* in_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* h4_4 = reinterpret_cast<uint4*>(h4_global);
    uint4* pm_4 = reinterpret_cast<uint4*>(pm_global);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t g   = idx / kC4H4PackRowU4;
        const size_t col = idx - g * kC4H4PackRowU4;
        const int m      = trim_off + static_cast<int>(g);
        const int r      = CyclicRows<W>::owner(m);
        const int ls_r   = CyclicRows<W>::first(trim_off, r);
        const int slot   = CyclicRows<W>::slot(m) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_c4) + static_cast<size_t>(slot);
        const uint4 v    = in_4[src_row * kC4H4PackRowU4 + col];
        if (col < 2560u) {
            h4_4[g * 2560u + col] = v;
        } else {
            pm_4[g] = v;
        }
    }
}

// Cyclic-4 QKV AllGather Unpack:
// Unpacks `[W, stride_w, 2352B]` -> `kv_full[0..M_win)` AND trimmed `qr_fp8_q[0..M_q)` + `qr_sc_q[0..M_q)`
// where `delta_q = M_win - M_q`!
__global__ void rt_cyclic4_unpack_qkv_ag_kernel(
    const uint8_t* __restrict__ packed_all, // [4, stride_w, 2352]
    uint8_t* __restrict__ qr_fp8_q,         // [M_q, 1280]
    uint8_t* __restrict__ qr_sc_q,          // [M_q, 40]
    __nv_bfloat16* __restrict__ kv_full,    // [M_win, 512]
    int trim_off,
    int M_win,
    int delta_q,
    int stride_w
) {
    const size_t tot_u4 = static_cast<size_t>(M_win) * kC4QkvAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4       = reinterpret_cast<uint4*>(qr_fp8_q);
    uint4* kv_4        = reinterpret_cast<uint4*>(kv_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t g   = idx / kC4QkvAgRowU4;
        const size_t col = idx - g * kC4QkvAgRowU4;
        const int gi     = static_cast<int>(g);
        if (col < 83u && gi < delta_q) continue; // Dead Q row (only KV needed for SWA-128)!
        const int m      = trim_off + gi;
        const int r      = m & 3;
        const int ls_r   = (trim_off <= 0) ? 0 : ((trim_off + 3 - r) >> 2);
        const int slot   = (m >> 2) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_w) + static_cast<size_t>(slot);
        const uint4 v    = src_4[src_row * kC4QkvAgRowU4 + col];
        if (col < 80u) {
            const size_t gq = static_cast<size_t>(gi - delta_q);
            fp8_4[gq * 80u + col] = v;
        } else if (col < 83u) {
            const size_t gq = static_cast<size_t>(gi - delta_q);
            uint8_t* drow = qr_sc_q + gq * 40u;
            if (col == 80u) {
                *reinterpret_cast<uint2*>(drow + 0u)  = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(drow + 8u)  = make_uint2(v.z, v.w);
            } else if (col == 81u) {
                *reinterpret_cast<uint2*>(drow + 16u) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(drow + 24u) = make_uint2(v.z, v.w);
            } else {
                *reinterpret_cast<uint2*>(drow + 32u) = make_uint2(v.x, v.y);
            }
        } else {
            kv_4[g * 64u + (col - 83u)] = v;
        }
    }
}

// Cyclic-4 `wo_a -> wo_b` All-to-All Pack:
// Maps global active row `g in [0..M_q)` (global index `m = q_off + g`) directly into
// Cyclic-4 bucket `dst = m & 3`, slot `(m >> 2) - l_start(q_off, dst)` of `a2a_tx[4, stride_q, 2112B]`.
// Trailing pad slots in each bucket are cleanly zeroed (0x00 fp8, 0x7F scale).
__global__ void rt_cyclic4_wo_a2a_pack_kernel(
    const uint8_t* __restrict__ mid_fp8, // [M_q, 2048]
    const uint8_t* __restrict__ mid_sc,  // [M_q, 64]
    uint8_t* __restrict__ a2a_tx,        // [4, stride_q, 2112]
    int q_off,
    int M_q,
    int stride_q
) {
    const size_t tot_u4 = static_cast<size_t>(4 * stride_q) * kC4WoA2aRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* fp8_4 = reinterpret_cast<const uint4*>(mid_fp8);
    const uint4* sc_4  = reinterpret_cast<const uint4*>(mid_sc);
    uint4* dst_4       = reinterpret_cast<uint4*>(a2a_tx);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t dst_row = idx / kC4WoA2aRowU4;
        const size_t col     = idx - dst_row * kC4WoA2aRowU4;
        const int r          = static_cast<int>(dst_row) / stride_q;
        const int slot       = static_cast<int>(dst_row) - r * stride_q;
        const int ls_r       = (q_off <= 0) ? 0 : ((q_off + 3 - r) >> 2);
        const int m          = ((ls_r + slot) << 2) | r;
        const int g          = m - q_off;
        uint4 v;
        if (g >= 0 && g < M_q) {
            const size_t gu = static_cast<size_t>(g);
            v = (col < 128u) ? fp8_4[gu * 128u + col] : sc_4[gu * 4u + (col - 128u)];
        } else {
            v = (col < 128u) ? make_uint4(0u, 0u, 0u, 0u)
                             : make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        dst_4[idx] = v;
    }
}

// Cyclic-4 MoE AllGather Unpack:
// Unpacks `[4, stride_q, 5328B]` -> contiguous global `[0..M_q)` `(fp8, sc, eids, rw)`.
template <int W = 4>
__global__ void rt_cyclic4_unpack_moe_ag_kernel(
    const uint8_t* __restrict__ packed_all, // [W, stride_q, 5328]
    uint8_t* __restrict__ fp8_full,         // [M_q, 5120]
    uint8_t* __restrict__ sc_full,          // [M_q, 160]
    int32_t* __restrict__ eids_full,        // [M_q, 6]
    float* __restrict__ rw_full,            // [M_q, 6]
    int q_off,
    int M_q,
    int stride_q
) {
    const size_t tot_u4 = static_cast<size_t>(M_q) * kC4MoeAgRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4       = reinterpret_cast<uint4*>(fp8_full);
    uint4* sc_4        = reinterpret_cast<uint4*>(sc_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t g   = idx / kC4MoeAgRowU4;
        const size_t col = idx - g * kC4MoeAgRowU4;
        const int m      = q_off + static_cast<int>(g);
        const int r      = CyclicRows<W>::owner(m);
        const int ls_r   = CyclicRows<W>::first(q_off, r);
        const int slot   = CyclicRows<W>::slot(m) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_q) + static_cast<size_t>(slot);
        const uint4 v    = src_4[src_row * kC4MoeAgRowU4 + col];
        if (col < 320u) {
            fp8_4[g * 320u + col] = v;
        } else if (col < 330u) {
            sc_4[g * 10u + (col - 320u)] = v;
        } else {
            uint32_t* ep = reinterpret_cast<uint32_t*>(eids_full + g * 6u);
            uint32_t* rp = reinterpret_cast<uint32_t*>(rw_full + g * 6u);
            if (col == 330u) {
                ep[0] = v.x; ep[1] = v.y; ep[2] = v.z; ep[3] = v.w;
            } else if (col == 331u) {
                ep[4] = v.x; ep[5] = v.y; rp[0] = v.z; rp[1] = v.w;
            } else {
                rp[2] = v.x; rp[3] = v.y; rp[4] = v.z; rp[5] = v.w;
            }
        }
    }
}

// Vectorized float4 Cyclic-4 Pack for FP32 ReduceScatter (`[M_active, cols]` -> `[W, stride_c4, cols]`).
// Requires `cols % 4 == 0`. Trailing unused slots `[M_sp_r .. stride_c4)` are zero-filled.
template <int W = 4>
__global__ void rt_cyclic4_pack_f32_rows_kernel(
    const float* __restrict__ src_global, // [M_active, cols]
    float* __restrict__ dst_buckets,      // [W, stride_c4, cols]
    int trim_off,
    int M_active,
    int stride_c4,
    int cols
) {
    const int cols4 = cols >> 2;
    const size_t tot4 = static_cast<size_t>(W * stride_c4) * static_cast<size_t>(cols4);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(src_global);
    float4* dst4       = reinterpret_cast<float4*>(dst_buckets);
    for (size_t idx = tid; idx < tot4; idx += stride) {
        const size_t dst_row = idx / static_cast<size_t>(cols4);
        const size_t c4      = idx - dst_row * static_cast<size_t>(cols4);
        const int r          = static_cast<int>(dst_row) / stride_c4;
        const int slot       = static_cast<int>(dst_row) - r * stride_c4;
        const int ls_r       = CyclicRows<W>::first(trim_off, r);
        const int m          = CyclicRows<W>::row(ls_r + slot, r);
        const int g          = m - trim_off;
        dst4[idx] = (g >= 0 && g < M_active)
            ? src4[static_cast<size_t>(g) * static_cast<size_t>(cols4) + c4]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Unpack `[W, stride_c4, cols]` int32_t -> contiguous `[M_active, cols]` (for `comp_topk` & `comp_topk_n`).
template <int W = 4>
__global__ void rt_cyclic4_unpack_i32_rows_kernel(
    const int32_t* __restrict__ src_buckets,
    int32_t* __restrict__ dst_global,
    int trim_off,
    int M_active,
    int stride_c4,
    int cols
) {
    const size_t tot = static_cast<size_t>(M_active) * static_cast<size_t>(cols);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot; idx += stride) {
        const size_t g   = idx / static_cast<size_t>(cols);
        const size_t col = idx - g * static_cast<size_t>(cols);
        const int m      = trim_off + static_cast<int>(g);
        const int r      = CyclicRows<W>::owner(m);
        const int ls_r   = CyclicRows<W>::first(trim_off, r);
        const int slot   = CyclicRows<W>::slot(m) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_c4) + static_cast<size_t>(slot);
        dst_global[idx] = src_buckets[src_row * static_cast<size_t>(cols) + col];
    }
}

// Unpack `[W, stride_c4, cols]` BF16 -> contiguous `[M_active, cols]` (vectorized uint4; `cols % 8 == 0`).
template <int W = 4>
__global__ void rt_cyclic4_unpack_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ src_buckets,
    __nv_bfloat16* __restrict__ dst_global,
    int trim_off,
    int M_active,
    int stride_c4,
    int cols
) {
    const int cols8 = cols >> 3;
    const size_t tot8 = static_cast<size_t>(M_active) * static_cast<size_t>(cols8);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_buckets);
    uint4* dst4       = reinterpret_cast<uint4*>(dst_global);
    for (size_t idx = tid; idx < tot8; idx += stride) {
        const size_t g  = idx / static_cast<size_t>(cols8);
        const size_t c8 = idx - g * static_cast<size_t>(cols8);
        const int m     = trim_off + static_cast<int>(g);
        const int r     = CyclicRows<W>::owner(m);
        const int ls_r  = CyclicRows<W>::first(trim_off, r);
        const int slot  = CyclicRows<W>::slot(m) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_c4) + static_cast<size_t>(slot);
        dst4[idx] = src4[src_row * static_cast<size_t>(cols8) + c8];
    }
}

// Gather Cyclic-4 subset of global `qr_fp8` `[M_q, 1280]` and `qr_sc` `[M_q, 40]`
// into rank `R`'s contiguous `[M_sp_q, 1280]` and `[M_sp_q, 40]` for sharded indexer on L20/24/28/32/36.
template <int W = 4>
__global__ void rt_cyclic4_gather_qr_kernel(
    const uint8_t* __restrict__ g_qr_fp8,
    const uint8_t* __restrict__ g_qr_sc,
    uint8_t* __restrict__ sp_qr_fp8,
    uint8_t* __restrict__ sp_qr_sc,
    int q_off,
    int rank,
    int M_sp_q
) {
    // 80 x uint4 (1280B) fp8 + 5 x uint64 (40B) sc -> 85 units/row
    constexpr size_t kUnitsPerRow = 85u;
    const size_t tot = static_cast<size_t>(M_sp_q) * kUnitsPerRow;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const int l_start = CyclicRows<W>::first(q_off, rank);
    const uint4* src_fp8 = reinterpret_cast<const uint4*>(g_qr_fp8);
    uint4*       dst_fp8 = reinterpret_cast<uint4*>(sp_qr_fp8);
    const uint64_t* src_sc = reinterpret_cast<const uint64_t*>(g_qr_sc);
    uint64_t*       dst_sc = reinterpret_cast<uint64_t*>(sp_qr_sc);
    for (size_t idx = tid; idx < tot; idx += stride) {
        const size_t i = idx / kUnitsPerRow;
        const size_t u = idx - i * kUnitsPerRow;
        const int m    = CyclicRows<W>::row(l_start + static_cast<int>(i), rank);
        const size_t g = static_cast<size_t>(m - q_off);
        if (u < 80u) {
            dst_fp8[i * 80u + u] = src_fp8[g * 80u + u];
        } else {
            const size_t su = u - 80u;
            dst_sc[i * 5u + su] = src_sc[g * 5u + su];
        }
    }
}

// Pass 18E: Pack Cyclic-4 SP Indexer outputs (`topk[M_sp_q, 512]` + `topk_n[M_sp_q]`)
// into `packed_q[M_sp_q, 2064B]` (129 x uint4/row) for ONE fused AllGather instead of two.
__global__ void rt_cyclic4_pack_idx_topk_kernel(
    const int32_t* __restrict__ topk_sp_q,   // [M_sp_q, 512]
    const int32_t* __restrict__ topk_n_sp_q, // [M_sp_q]
    uint8_t* __restrict__ packed_q,          // [M_sp_q, 2064]
    int M_sp_q
) {
    const size_t tot_u4 = static_cast<size_t>(M_sp_q) * kC4IdxTopkRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* tk4 = reinterpret_cast<const uint4*>(topk_sp_q);
    uint4* dst4      = reinterpret_cast<uint4*>(packed_q);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t i   = idx / kC4IdxTopkRowU4;
        const size_t col = idx - i * kC4IdxTopkRowU4;
        if (col < 128u) {
            dst4[idx] = tk4[i * 128u + col];
        } else {
            const uint32_t tn = static_cast<uint32_t>(topk_n_sp_q[i]);
            dst4[idx] = make_uint4(tn, 0u, 0u, 0u);
        }
    }
}

// Pass 18E: Unpack `[4, stride_q, 2064B]` -> contiguous `d_topk_q[M_q, 512]` + `d_topk_n_q[M_q]`
// in a single vectorized uint4 pass (0-ULP identical to 2 separate AGs + 2 unpack kernels).
template <int W = 4>
__global__ void rt_cyclic4_unpack_idx_topk_kernel(
    const uint8_t* __restrict__ packed_all, // [W, stride_q, 2064]
    int32_t* __restrict__ topk_full,        // [M_q, 512]
    int32_t* __restrict__ topk_n_full,      // [M_q]
    int q_off,
    int M_q,
    int stride_q
) {
    const size_t tot_u4 = static_cast<size_t>(M_q) * kC4IdxTopkRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* dst_tk4    = reinterpret_cast<uint4*>(topk_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t g   = idx / kC4IdxTopkRowU4;
        const size_t col = idx - g * kC4IdxTopkRowU4;
        const int m      = q_off + static_cast<int>(g);
        const int r      = CyclicRows<W>::owner(m);
        const int ls_r   = CyclicRows<W>::first(q_off, r);
        const int slot   = CyclicRows<W>::slot(m) - ls_r;
        const size_t src_row = static_cast<size_t>(r) * static_cast<size_t>(stride_q) + static_cast<size_t>(slot);
        const uint4 v = src4[src_row * kC4IdxTopkRowU4 + col];
        if (col < 128u) {
            dst_tk4[g * 128u + col] = v;
        } else {
            topk_n_full[g] = static_cast<int32_t>(v.x);
        }
    }
}

#endif // defined(__CUDACC__)

} // namespace ds41::cyclic4_ced
