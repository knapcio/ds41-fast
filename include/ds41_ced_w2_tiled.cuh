#pragma once
// ============================================================================
// include/ds41_ced_w2_tiled.cuh — Pass 24B 0-ULP 3-CTA/SM Direct-MR Banded
//   CED W2 Kernel + Policy (Blackwell GB10 sm_121a)
//
// Physics (GB10: 48 SMs, 100 KiB SMEM/SM, 24 MiB L2, ~245 GB/s LPDDR5X):
//   Across CED L20..L36 (M_q = 2,414 -> 382), previous paths suffered:
//     - L20..L25 (M = 1779..2414): 1-CTA/SM `p16b<128>` (512T, 64 KiB SMEM)
//       only reached 158..170 GB/s (~65% of peak) with idle warps on sparse experts.
//     - L26..L34 (M = 636..1652): `p18b` ran 20 sub-bands x 4 serial kernels =
//       80 launches/layer with 6x slot_buf traffic (177..207 GB/s).
//     - L35..L36 (M = 509, 382): fell out of Direct-MR into `p13c` + pack + exposed RS!
//
//   Pass 24B replaces ALL THREE with ONE 3-CTA/SM (128T, 32.3 KiB SMEM, 0 dyn SMEM)
//   Direct-MR Banded Ticket-Ordered W2 kernel (`M_TILE=32`, `N_CTA=64`, `N_LOOPS=2`):
//     1. Single `shared_w2` per 1024-col band directly into L2-hot `d_moe_out_band_`
//        (<= 9.43 MiB @ M=2414 -> 100% resident in 24 MiB L2!).
//     2. Single 144-CTA (3 CTAs/SM) work-stealing W2 kernel per 1024-col band:
//        - Ascending-`tile_idx` (ascending `ei`) work order -> 100% deadlock-free!
//        - Register-burst `ld.global.L1::no_allocate.L2::evict_first` MXFP4 streaming
//          at ~230..240 GB/s!
//        - Slot 0..4 accumulate into L2-hot `d_moe_out_band_` (`evict_last`).
//        - Slot 5 writes remote quarters DIRECTLY to Direct-MR `ring_tx` (`evict_first`),
//          local quarter to `d_local_q_b` (`evict_first`), and discards dead 128B L2
//          lines of `d_moe_out_band_` (`discard.global.L2`)!
//     3. Only 10 kernel launches/layer (5 shared_w2 + 5 p24b W2), 0 B extra VRAM,
//        100% 0-ULP bit-exact and BINV=1 exact!
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <climits>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include <cuda_runtime.h>
#endif

namespace ds41::ced_w2_p24b {

inline constexpr int kP24bMTile = 32;
inline constexpr int kP24bNCta  = 64;  // N_LOOPS = 2 x 32 cols -> 16 tiles per 1024-col band (TRUE 3 CTAs/SM!)

inline bool parse_p24b_flag(const char* v, bool default_on = true) noexcept {
    if (!v || v[0] == '\0') return default_on;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline bool env_ced_w2_p24b() noexcept {
    static const bool s_on = parse_p24b_flag(std::getenv("DS41_CED_W2_P24B"), true);
    return s_on;
}

inline int env_ced_w2_p24b_max_m() noexcept {
    const char* v = std::getenv("DS41_CED_W2_P24B_MAX_M");
    if (!v || !*v) return 2560;
    const int parsed = std::atoi(v);
    return (parsed < 0) ? 0 : parsed;
}

inline constexpr int kLegacyMinM = 577;
inline constexpr int kP42dMinM = 320;
inline constexpr int kSharedRows = 64;

inline bool p42d_switch(const char* name, bool fallback = false) noexcept {
    const char* v = std::getenv(name);
    return !v || !*v ? fallback : v[0] == '1' && v[1] == '\0';
}

inline bool env_p42d_fuse_shared() noexcept {
    return p42d_switch("DS41_CED_P42D_FUSE_SHARED", true);
}

inline bool env_m1_p24b() noexcept {
    return p42d_switch("DS41_PP_M1_P24B", false);
}

inline uint64_t startup_digest(uint64_t h, bool enabled, int min_m, int max_m,
                               int p13c_max_m, bool m1_p24b, bool fuse_p43b = false) noexcept {
    const int32_t fields[] = {enabled, min_m, max_m, p13c_max_m, m1_p24b, fuse_p43b};
    for (uint32_t v : fields)
        for (int i = 0; i < 4; ++i, v >>= 8)
            h = (h ^ (v & 255u)) * 1099511628211ULL;
    return h;
}

inline bool env_p42d_persist_m32() noexcept {
    return p42d_switch("DS41_CED_P42D_PERSIST_M32", p42d_switch("DS41_CED_P42D"));
}

// A token routes to each selected expert at most once, so M covers any expert.
// The sequential tile builder skips empty experts and preserves ascending ei.
inline constexpr int task_rows(int m, bool pair, bool persist) noexcept {
    return persist ? m : (pair ? 2 : 1) * kP24bMTile;
}

#if defined(__CUDACC__)
#define DS41_P42D_HD __host__ __device__
#else
#define DS41_P42D_HD
#endif

DS41_P42D_HD constexpr int task_end(int first, int count, int span, bool persist) noexcept {
    return persist || first + span >= count ? count : first + span;
}

DS41_P42D_HD constexpr uint32_t ticket_before(uint32_t slot, bool fused) noexcept {
    return slot + (fused ? 1u : 0u);
}

DS41_P42D_HD constexpr uint32_t ticket_after(uint32_t slot, bool fused) noexcept {
    return slot == kTopK - 1 ? 0u : ticket_before(slot, fused) + 1u;
}
#undef DS41_P42D_HD

inline int env_ced_w2_p24b_min_m() noexcept {
    const char* v = std::getenv("DS41_CED_W2_P24B_MIN_M");
    if (!v || !*v) return kP42dMinM;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (*end || parsed < kP42dMinM || parsed > INT_MAX) return kLegacyMinM;
    return static_cast<int>(parsed);
}

inline int env_ced_w1w3_p24b_sparse_m() noexcept {
    const char* v = std::getenv("DS41_CED_W1W3_P24B_SPARSE_M");
    if (!v || !*v) return 32;
    const int parsed = std::atoi(v);
    return (parsed < 0) ? 0 : parsed;
}

inline constexpr bool should_use_ced_w2_direct_mr_p24b(
    int M,
    int H,
    int I_rank,
    int band_cols,
    int max_m_cap,
    bool enabled = true,
    int min_m = kLegacyMinM,
    int max_m = 2560
) noexcept {
    if (!enabled) return false;
    if (M < min_m || M > max_m || M > max_m_cap) return false;
    if (I_rank != 576) return false;
    if (H <= 0 || (H & 255) != 0) return false;
    if (band_cols < kP24bNCta || band_cols > 1024 || (band_cols % kP24bNCta) != 0) return false;
    // Ticket buffer capacity is >= max_m_cap * 20; band_cols / 64 <= 16 <= 20 always fits!
    if ((band_cols / kP24bNCta) > 20) return false;
    // Tile table capacity is 4096: worst case ceil(M*6/32) + 384 <= 4096 (holds up to M <= 19,700).
    const int max_tiles = (M * ds41::kTopK + kP24bMTile - 1) / kP24bMTile + ds41::kNumRoutedExperts;
    if (max_tiles > 4096) return false;
    return true;
}

inline bool should_use_m1_p24b(bool enabled, bool resw2, int m, int h, int k, int cap,
                               const prefill_p16b::W2DirectMrBandPlan& plan) noexcept {
    return enabled && !resw2 && plan.valid && plan.split_m_a > 0 &&
           plan.sub_nt == plan.tiles_per_band &&
           should_use_ced_w2_direct_mr_p24b(m, h, k, plan.band_cols, cap, true, 1,
                                            prefill_p16b::kDirectMrSmallMaxM);
}

#if defined(__CUDACC__)

struct SharedW2 {
    const uint8_t* act;
    const uint8_t* act_scale;
    const uint8_t* weight;
    const uint8_t* weight_scale;
    int rows;
};

// Reuse the routed A allocation. Each warp computes a 32x32 quadrant.
// Stages contain 64 activation rows followed by 64 weight rows at K64.
struct PrefixStorage {
    union {
        uint4 stage[2][128][4];
        float out[64][68];
    };
    uint32_t scales[66][5];
};

__device__ __forceinline__ void shared_w2_prefix(
    PrefixStorage& sm, SharedW2 sh, int row0, int nt, int band_c0, int band_cols,
    float* acc, uint32_t* tickets, uint64_t el
) {
    using namespace ds41::decode_moe_opt::detail;
    constexpr int K = 576;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wm = (tid >> 6) * 32, wn = tid & 32;
    const int g = lane >> 2, t = lane & 3;
    const int col0 = band_c0 + nt * 64;
    const int valid = min(64, sh.rows - row0);
    auto issue = [&](int step) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = (tid >> 2) + 32 * i, c = tid & 3;
            auto* dst = &sm.stage[step & 1][r][c ^ (r & 3)];
            if (i < 2 && r >= valid) {
                *dst = make_uint4(0, 0, 0, 0);
            } else {
                const uint8_t* src = i < 2 ? sh.act + (row0 + r) * K
                                           : sh.weight + (col0 + r - 64) * K;
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(addr), "l"(src + step * 64 + c * 16) : "memory");
            }
        }
        ds41::decode_fused::detail::cp_async_commit();
    };
    issue(0);
    if (tid < 66) {
        const bool live = tid < valid || tid >= 64;
        const uint8_t* src = tid < 64 ? sh.act_scale + (row0 + (live ? tid : 0)) * 18
                                      : sh.weight_scale + ((col0 >> 5) + tid - 64) * 18;
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint32_t lo = live ? __ldg(p + 2 * i) : 0x7f7fu;
            const uint32_t hi = live && i < 4 ? __ldg(p + 2 * i + 1) : 0x7f7fu;
            sm.scales[tid][i] = lo | (hi << 16);
        }
    }

    float d[2][4][4] = {};
    #pragma unroll 1
    for (int step = 0; step < 9; ++step) {
        ds41::decode_fused::detail::cp_async_wait0();
        __syncthreads();
        if (step < 8) issue(step + 1);
        auto& panel = sm.stage[step & 1];
        // Same ascending K32 MMAs and per-32-column UE8M0 scale as separate shared W2.
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int shift = (step & 1) * 16 + k * 8;
            const uint32_t sb = (sm.scales[64 + (wn >> 5)][step >> 1] >> shift) & 255;
            uint32_t b[4][2];
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int br = 64 + wn + j * 8 + (lane & 7) + ((lane >> 4) * 8);
                const int bc = k * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(b[j][0], b[j][1], b[j+1][0], b[j+1][1], &panel[br][bc ^ (br & 3)]);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ar = wm + i * 16 + (lane & 15), ac = k * 2 + (lane >> 4);
                const int sr = wm + i * 16 + g + (t & 1) * 8;
                const uint32_t sa = (sm.scales[sr][step >> 1] >> shift) & 255;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &panel[ar][ac ^ (ar & 3)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ds41::decode_fused::detail::mma_m16n8k32_e4m3_e4m3(
                        d[i][j][0], d[i][j][1], d[i][j][2], d[i][j][3],
                        a0, a1, a2, a3, b[j][0], b[j][1], sa, sb);
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = wm + i * 16 + g, c = wn + j * 8 + t * 2;
            *reinterpret_cast<float2*>(&sm.out[r][c]) = make_float2(d[i][j][0], d[i][j][1]);
            *reinterpret_cast<float2*>(&sm.out[r+8][c]) = make_float2(d[i][j][2], d[i][j][3]);
        }
    }
    __syncthreads();
    for (int r = tid >> 4; r < valid; r += 8) {
        const int c = (tid & 15) * 4;
        st_f4_cg_pol(reinterpret_cast<float4*>(acc + (row0 + r) * band_cols + nt * 64 + c),
                     *reinterpret_cast<const float4*>(&sm.out[r][c]), el);
    }
    // Every writer fences before the row owner publishes both N32 halves.
    __threadfence();
    __syncthreads();
    if (tid < valid) st_release_gpu_u32(tickets + (row0 + tid) * (band_cols / 64) + nt, 1u);
    __syncthreads();
}

// ============================================================================
// 3-CTA/SM (128T, 32.3 KiB static SMEM, 0 dynamic SMEM) Direct-MR Banded
// Ticket-Ordered W2 Kernel (`K_DIM=576`, `M_SUB=2` [32 rows], `N_LOOPS=2` [64 cols])
// ============================================================================
template <int K_DIM, int M_SUB, int N_LOOPS, bool DISCARD_L2, bool PAIR_M32 = false,
          bool FUSE_SHARED = false>
// The extra N32 register burst needs up to 20 words. 160 registers
// still fit three 128-thread CTAs in a 64K register file.
__global__ __maxnreg__(PAIR_M32 ? 160 : 128) void rt_ced_w2_direct_mr_p24b_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, K_DIM]
    const uint8_t* __restrict__ act_scale,     // [M*6, K_DIM/32]
    const int32_t* __restrict__ expert_rows,   // [M*6]
    const uint8_t* __restrict__ pair_slot,     // [M*6] in 0..5 (ascending ei!)
    const int32_t* __restrict__ expert_offs,   // [E+1]
    const int32_t* __restrict__ active_exp,    // [E]
    const int32_t* __restrict__ tile_ei,       // [num_tiles] ascending ei
    const int32_t* __restrict__ tile_moff,     // [num_tiles] row offset in expert
    const int32_t* __restrict__ d_num_tiles,   // [1]
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,      // [M, H] (nullable if shared_in_band)
    float* __restrict__ acc_band,              // [M, band_cols] L2-hot d_moe_out_band_
    uint32_t* __restrict__ ticket_band,        // [M, band_cols/N_CTA] zero-init, self-resetting!
    float* __restrict__ local_q_out,           // [q_rows, band_cols] local quarter dst
    uint32_t* __restrict__ work_ctr,           // [1] zero-init per band
    int H,                                     // 5120
    int band_c0,                               // global col start of this band (b * band_cols)
    int band_cols,                             // 1024 (multiple of N_CTA)
    bool shared_in_band,                       // true -> acc_band already holds shared_w2!
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds,
    uint32_t tx_desc_idx,
    int q_rows,
    int c4_trim_off,                           // >= 0 for Cyclic-4 SP, -1 for Block-SP
    bool persist_m32 = false,                 // PAIR_M32 with one task per expert
    SharedW2 sh = {},
    int split_m_a = 0, int split_ma_sp = 0, int split_mb_sp = 0
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(!FUSE_SHARED || (K_DIM == 576 && M_SUB == 2 && N_LOOPS == 2));
    static_assert(!PAIR_M32 || (N_LOOPS == 2 && M_SUB == 2));
    static_assert(K_DIM == 576 || K_DIM == 512);
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(N_LOOPS == 2 || N_LOOPS == 4);

    constexpr int M_TILE       = M_SUB * 16;            // 32
    constexpr int N_CTA        = N_LOOPS * 32;          // 128 or 64
    constexpr int K_BLKS       = K_DIM >> 5;            // 18
    constexpr int U4_ROW       = K_DIM >> 4;            // 36
    constexpr int SM_A_STRIDE  = (K_DIM == 512) ? 32 : 40;
    constexpr int SM_B_STRIDE  = K_BLKS + 1;            // 19 (0 bank conflicts!)
    constexpr int BURST_U4     = 32 * K_BLKS;           // 576
    constexpr int BURST_ITERS  = (BURST_U4 + 127) / 128;// 5
    constexpr int W2_ROW_BYTES = K_DIM >> 1;            // 288

    // Tile-Split 3-CTA/SM Direct-MR Banded CED W2 (`tile_idx` outer [ascending ei], `nt` inner):
    //   - 32.3 KiB static SMEM (`N_LOOPS=2`, `N_CTA=64`), 116 regs, 0 spills -> TRUE 3 CTAs/SM (144 CTAs)!
    //   - PAIR_M32 retains both N32 bursts across two slices or the entire expert.
    //   - Strictly ascending `ei` per `(tok, nt)` -> 100% mathematically deadlock-free & 0-ULP exact!
    const int n_tiles = *d_num_tiles;
    if (n_tiles <= 0 || band_cols <= 0) return;

    const int n_ntiles    = band_cols / N_CTA;
    const int prefix_tiles = FUSE_SHARED ? (sh.rows + kSharedRows - 1) / kSharedRows : 0;
    const int total_tasks = (prefix_tiles + n_tiles) * n_ntiles;

    const int tid      = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id  = tid >> 5;                      // 0..3
    const int lane     = tid & 31;
    const int g        = lane >> 2;                     // 0..7
    const int t        = lane & 3;                      // 0..3
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;                      // 0..15
    const int ep_sub   = tid & 7;                       // 0..7 (8 x float4 = 32 floats = 128 B!)

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) union {
        uint4 routed[M_TILE][SM_A_STRIDE];
        std::conditional_t<FUSE_SHARED, PrefixStorage, uint4> prefix;
    } scratch;
    auto& smA = scratch.routed;
    static_assert(!FUSE_SHARED || sizeof(PrefixStorage) <= sizeof(smA));
    __shared__ __align__(16) uint32_t smSFA[M_TILE][5];
    __shared__ __align__(16) union {
        uint4 smB[32][SM_B_STRIDE];
        float smOut[16][36];
    } smb;
    __shared__               uint32_t smSFB[N_CTA][5];
    __shared__               int32_t  sm_tok[M_TILE];
    __shared__               uint8_t  sm_slot[M_TILE];
    __shared__               int32_t  sm_task;
    __shared__               float*   sm_tx_base;
    __shared__               int      sm_self_rank;
    __shared__               int      sm_tx_ok;

    if (tid == 0) {
        if (ring_ds != nullptr) {
            const uint32_t di = tx_desc_idx % ds41::comm::kGpuDirectRingSlots;
            const ds41::comm::GpuRingDirectTxSlot& dslot = ring_ds->direct_tx_slot[di];
            sm_tx_base   = dslot.tx_base;
            sm_self_rank = static_cast<int>(dslot.self_rank);
            // RX on another stream can update fault_cached after reservation.
            // Only the signal step checks that fault before publishing the slot.
            sm_tx_ok     = dslot.ok && sm_tx_base;
        } else {
            sm_tx_base   = nullptr;
            sm_self_rank = 0;
            sm_tx_ok     = 0;
        }
    }
    __syncthreads();

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;
    const size_t q_elems = static_cast<size_t>(q_rows) * static_cast<size_t>(band_cols);

    while (true) {
        if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int task = sm_task;
        if (task >= total_tasks) break;

        // tile_idx OUTER (ascending ei!), nt INNER -> strictly ascending ei per (tok, nt) -> 100% deadlock-free!
        const int tile = n_ntiles == 16 ? task >> 4 : task / n_ntiles;
        const int nt   = task - tile * n_ntiles;
        if constexpr (FUSE_SHARED) {
            // A routed task may start while another CTA is finishing the prefix.
            // Slot zero acquires its own row ticket, never a grid-wide barrier.
            if (tile < prefix_tiles) {
                shared_w2_prefix(scratch.prefix, sh, tile * kSharedRows, nt, band_c0,
                                 band_cols, acc_band, ticket_band, el);
                continue;
            }
        }
        const int tidx = tile - prefix_tiles;

        const int ei    = tile_ei[tidx];
        const int first = tile_moff[tidx];
        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (first >= m_cnt) continue;

        const int e = active_exp[ei];
        const uint8_t*  w2_e = w2_ptrs[e];
        const uint8_t*  s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        // Always stream W2 weights with `ef` (evict_first) so 576B/row MXFP4 reads NEVER evict
        // the L2-resident `d_moe_out_band_` (`acc_band`, up to 9.4 MiB) from GB10's 24 MiB L2!
        const uint64_t w_pol = ef;

        const int col_in_band_cta = nt * N_CTA;
        const int n_cta_global    = band_c0 + col_in_band_cta;

        // 1. Load scales for all N_CTA columns once
        for (int c = tid; c < N_CTA; c += 128) {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k<K_BLKS>(s2_e, o2_e, n_cta_global + c, H, w0, w1, w2, w3, w4);
            smSFB[c][0] = w0; smSFB[c][1] = w1; smSFB[c][2] = w2; smSFB[c][3] = w3; smSFB[c][4] = w4;
        }

        auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS], uint64_t pol) {
            const int n_tile = n_cta_global + nl_idx * 32;
            const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    wreg[it] = ld_u4_l1na_pol(w2_tile_u4 + u, pol);
                }
            }
        };
        auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r = u / K_BLKS;
                    const int c = u - r * K_BLKS;
                    smb.smB[r][c] = wreg[it];
                }
            }
        };

        // The epilogue overwrites smB. Retain both N32 bursts across
        // the ticket handoff instead of fetching the same weights twice.
        uint4 first_w[BURST_ITERS], wreg[BURST_ITERS];
        issue_nl(0, first_w, w_pol);
        const int end = task_end(first, m_cnt, (PAIR_M32 ? 2 : 1) * M_TILE, PAIR_M32 && persist_m32);
        #pragma unroll 1
        for (int m_off = first; m_off < end; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);

            if (tid < M_TILE) {
                if (tid < m_valid) {
                    const int pidx = p0 + m_off + tid;
                    sm_tok[tid]  = expert_rows[pidx];
                    sm_slot[tid] = pair_slot[pidx];
                    const uint8_t* sp = act_scale + static_cast<size_t>(pidx) * K_BLKS;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        smSFA[tid][w] =
                            static_cast<uint32_t>(sp[w * 4 + 0]) |
                            (static_cast<uint32_t>(sp[w * 4 + 1]) << 8) |
                            (static_cast<uint32_t>(sp[w * 4 + 2]) << 16) |
                            (static_cast<uint32_t>(sp[w * 4 + 3]) << 24);
                    }
                    smSFA[tid][4] = (K_DIM == 576)
                        ? (static_cast<uint32_t>(sp[16]) | (static_cast<uint32_t>(sp[17]) << 8) | 0x7F7F0000u)
                        : 0x7F7F7F7Fu;
                } else {
                    sm_tok[tid]  = 0;
                    sm_slot[tid] = 0u;
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) smSFA[tid][w] = 0x7F7F7F7Fu;
                }
            }
            const int total_a_u4 = m_valid * U4_ROW;
            for (int idx = tid; idx < total_a_u4; idx += 128) {
                const int r = idx / U4_ROW;
                const int c = idx - r * U4_ROW;
                const uint4* src_u4 = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + r) * K_DIM);
                smA[r][c ^ (r & 7)] = ld_u4_pol(src_u4 + c, el);
            }
            // step_kb never reads a wholly inactive M16 fragment. Only
            // initialize the partial fragment that ldmatrix will read.
            const int m_sub_act = (m_valid + 15) >> 4;
            if (m_valid < m_sub_act * 16) {
                const int pad_a_u4 = (m_sub_act * 16 - m_valid) * U4_ROW;
                for (int idx = tid; idx < pad_a_u4; idx += 128) {
                    const int r = m_valid + idx / U4_ROW;
                    const int c = idx - (r - m_valid) * U4_ROW;
                    smA[r][c ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            store_nl(first_w);
            __syncthreads();

            uint32_t sfa[M_SUB][5];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int sr = (t & 1) ? (r0 + 8) : r0;
                    sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                    sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    sfa[ms][4] = smSFA[sr][4];
                }
            }

            // 3. Stream N_LOOPS x 32-col output sub-tiles
            #pragma unroll 1
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                const int col_in_band_sub = col_in_band_cta + nl * 32;
                const int n_tile_global   = band_c0 + col_in_band_sub;
                const int sf_row          = nl * 32 + col_w;

                if (m_off == first && nl + 1 < N_LOOPS) {
                    issue_nl(nl + 1, wreg, w_pol);
                }

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                               sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                    constexpr int bid = decltype(bid_tag)::value;
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int ar = ms * 16 + a_lane_r;
                            const int ac = kb * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                            mma_m16n8k32_e4m3_e2m1_bid<bid>(
                                d0[ms], d1[ms], d2[ms], d3[ms],
                                a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                        }
                    }
                };
                step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                if constexpr (K_BLKS == 18) {
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                }

                if (nl == 0) {
                    if (tid < m_valid) {
                        const int tok = sm_tok[tid];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                        const uint32_t expected = ticket_before(slot, FUSE_SHARED);
                        if (expected > 0u) {
                            const uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * n_ntiles + nt;
                            uint32_t backoff = 16u;
                            while (ld_acquire_gpu_u32(tptr) != expected) {
                                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                __nanosleep(backoff);
                                if (backoff < 256u) backoff <<= 1;
                                #endif
                            }
                        }
                    }
                }

                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                    smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    __syncthreads();

                    if (ep_r < r_cnt) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        const int mr = ms * 16 + ep_r;
                        const int tok = sm_tok[mr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                        const size_t band_off = static_cast<size_t>(tok) * band_cols + col_in_band_sub + ep_sub * 4;
                        float4* acc_ptr = reinterpret_cast<float4*>(acc_band + band_off);

                        if (slot == 0u) {
                            float4 base;
                            if (FUSE_SHARED || shared_in_band) {
                                base = ld_f4_cg_pol(acc_ptr, ef);
                            } else if (shared_out != nullptr) {
                                const size_t sh_off = static_cast<size_t>(tok) * H + n_tile_global + ep_sub * 4;
                                base = __ldg(reinterpret_cast<const float4*>(shared_out + sh_off));
                            } else {
                                base = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            }
                            base.x = __fadd_rn(base.x, ov.x);
                            base.y = __fadd_rn(base.y, ov.y);
                            base.z = __fadd_rn(base.z, ov.z);
                            base.w = __fadd_rn(base.w, ov.w);
                            st_f4_cg_pol(acc_ptr, base, el);
                        } else if (slot < 5u) {
                            float4 acc = ld_f4_cg_pol(acc_ptr, el);
                            acc.x = __fadd_rn(acc.x, ov.x);
                            acc.y = __fadd_rn(acc.y, ov.y);
                            acc.z = __fadd_rn(acc.z, ov.z);
                            acc.w = __fadd_rn(acc.w, ov.w);
                            st_f4_cg_pol(acc_ptr, acc, el);
                        } else {
                            float4 acc = ld_f4_cg_pol(acc_ptr, ef);
                            acc.x = __fadd_rn(acc.x, ov.x);
                            acc.y = __fadd_rn(acc.y, ov.y);
                            acc.z = __fadd_rn(acc.z, ov.z);
                            acc.w = __fadd_rn(acc.w, ov.w);

                            const ds41::prefill_p16b::W2DirectMrTokenDest dest =
                                ds41::prefill_p16b::w2_direct_mr_map_token(
                                    tok, sm_self_rank, q_rows, band_cols, col_in_band_sub,
                                    split_m_a, split_ma_sp, split_mb_sp, c4_trim_off);
                            if (dest.peer_k < 0) {
                                float4* loc_f4 = reinterpret_cast<float4*>(local_q_out + dest.elem_off);
                                st_f4_cg_pol(loc_f4 + ep_sub, acc, ef);
                            } else if (sm_tx_ok) {
                                float4* tx_f4 = reinterpret_cast<float4*>(
                                    sm_tx_base + static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off);
                                st_f4_cg_pol(tx_f4 + ep_sub, acc, ef);
                            }
                            if constexpr (DISCARD_L2) {
                                __syncwarp(0xFFu << ((lane >> 3) * 8));
                                if (ep_sub == 0) {
                                    ds41::prefill_p15o::p15o_discard_l2_128b(reinterpret_cast<uint8_t*>(acc_ptr));
                                }
                            }
                        }
                    }
                }

                if (nl + 1 < N_LOOPS) {
                    __syncthreads();
                    store_nl(wreg);
                    __syncthreads();
                }
            }

            // Release tickets for slots 0..4 and self-reset slot 5 to 0!
            // The vote itself is a CTA barrier. sm_slot has been immutable
            // since the initial load and each live row has one owner.
            const bool publish = tid < m_valid && sm_slot[tid] < 5u;
            if (__syncthreads_or(publish)) {
                __threadfence();
                __syncthreads();
            }
            if (tid < m_valid) {
                const int tok = sm_tok[tid];
                const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * n_ntiles + nt;
                st_release_gpu_u32(tptr, ticket_after(slot, FUSE_SHARED));
            }
            __syncthreads();
        }
    }
}

#endif // __CUDACC__

} // namespace ds41::ced_w2_p24b
