#pragma once
// ============================================================================
// include/ds41_prefill_w2_l2reuse.cuh — Pass 24A 0-ULP Blackwell sm_121a Prefill W2 Kernel
//   1. __maxnreg__(128) (same 1 CTA/SM @ 512T -> 0 bytes stack frame, 0 spills!)
//   2. Compile-time unrolled K-loop + unrolled cp.async with hoisted per-tile
//      act_fp8/W2 base pointers. InterWidth 576: 5 steps (4x128 + 1x64).
//      InterWidth 768: 6 steps (6x128). It uses 127 of the 128 registers, so
//      recheck spills after any change to this kernel.
//   3. L2-Pin-Synergistic Sibling-Reuse Cache Policy:
//      - `act_fp8` uses `evict_normal` until the last N sibling, then
//        `evict_first`, sharing `act_fp8` in the 11 MiB
//        non-persisting L2 partition while `d_moe_out_band_` stays pinned in the
//        13 MiB persisting L2 partition!
//      - Direct-MR remote TX stores (`sm_tx_base`) use `L2::evict_first` instead
//        of evict-normal `__stcg`, preventing 251.6 MB/L of write-only NIC TX
//        data from polluting L2!
//   4. Parallel 4-Lane Ticket Acquire/Release (lanes 0..3 + `__ballot_sync`) +
//      Fresh Slot-0 Acquire Bypass (`!FUSE_SHARED && tk_base == 0`) +
//      `fence.acq_rel.gpu` (0-ULP exact, keeps 64-row out-of-order chunks!).
//   5. Optional 0-ULP Fused `shared_w2` Persistent Prefix (`FUSE_SHARED=true`):
//      - Runs `128x256` FP8xFP8 (`K_STEP=64`, 9 steps = 18 ascending K32 MMAs, 12 = 24 at 768,
//        exact block-32 W_scale `(col>>5)`, exact `ldmatrix.x4` B) directly at
//        the front of `work_ctr` with 7 ticket states (`0->1` shared, `1..6->2..7`
//        routed slots 0..5, reset `0` on last group).
//      - Deletes 200 tiny banded `shared_w2(B)` launches & wave drains per 20L!
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_w2_direct_mr.cuh`).
//
// 100% 0-ULP bit-exact to `rt_prefill_moe_w2_p16b_kernel<128, false, true, ...>`
// and `BINV=1` deterministic (`M=1 == M=16384`).
// ============================================================================

// Note: Include `ds41_prefill_w2_l2reuse_plan.hpp` at top-level (outside
// `namespace ds41::runtime`) before including this `.cuh` inside the anonymous
// kernel namespace (same convention as `ds41_prefill_w2_direct_mr.cuh`).

#include "ds41_prefill_w2_staging.hpp"

__device__ __forceinline__ uint64_t p24a_evict_normal_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void p24a_fence_acq_rel_gpu() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

// DUAL_MB consumes the original scan_ab table (ascending expert, then
// 128-row chunks of [A | B]). A boundary chunk uses a single set of K
// loads for both halves. Sibling chunks stay adjacent in the atomic queue.
struct P24aRawTx {};
// The same stores for the cyclic rows of three ranks. A type of its own keeps the kernels of the block split as they are.
struct P24aCyclic3Tx {};
// Base of a Tx that holds the output, shared expert and ticket pointers of several chunks: the tiles have the rows of all
// of them (ds41_tp2_prefill_tma.cuh). One rank stores everything itself.
struct P24aJoinedTag {};
template <class Tx>
inline constexpr bool p24a_joined_v = std::is_base_of_v<P24aJoinedTag, Tx>;
template <class Tx>
inline constexpr bool p24a_plain_tx_v = std::is_same_v<Tx, P24aRawTx> || std::is_same_v<Tx, P24aCyclic3Tx> || p24a_joined_v<Tx>;
// ONE_FENCE drops the standalone fence.acq_rel.gpu in front of the ticket
// release. __syncwarp() orders the accumulator stores of all lanes before
// lanes 0..3, and st.release.gpu publishes everything ordered before it.
// WIDE_HINTS keeps the L2 hints of the narrow kernels at 1152 and 2304 (copy16 below). It wins in one W2 pass per layer
// and loses in one per wave, see DS41_TP2_PREFILL_W2_HINTS.
template <bool DISCARD_L2_ACC, bool FUSE_SHARED, bool DUAL_MB = false, bool SINGLE_N = false,
          class Tx = P24aRawTx, bool FRESH_BAND = false, bool ONE_FENCE = false, bool RANGE_SLICE = false,
          int InterWidth = 576, bool WIDE_HINTS = false>
__global__ __maxnreg__(128) void rt_prefill_moe_w2_p24a_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    // No __restrict__ on these three: the waves of two ranks accumulate in the output, which may also hold the
    // shared expert (ds41_tp2_prefill_tma.cuh). The tickets order every access.
    const float* shared_out,
    float* out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride, int out_col_base,
    bool shared_in_band,
    int forced_nt_group,
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds,
    uint32_t tx_desc_idx,
    int q_rows,
    int split_m_a = 0,
    int split_ma_sp = 0,
    int split_mb_sp = 0,
    const int32_t* __restrict__ expert_ends = nullptr,
    int tok_sub_offset = 0,
    int m_est_override = 0,
    int c4_trim_off = -1,
    int shared_ext_limit_tok = 0,
    // Optional fused shared_w2 inputs (used ONLY when FUSE_SHARED=true, K = InterWidth)
    const uint8_t* __restrict__ sh_act_fp8 = nullptr,
    const uint8_t* __restrict__ sh_act_sc  = nullptr,
    const uint8_t* __restrict__ sh_w2_fp8  = nullptr,
    const uint8_t* __restrict__ sh_w2_sc   = nullptr,
    int sh_M = 0,
    // DUAL_MB only: B local quarter relative to A, in floats. The two
    // descriptors are consecutive, split_m_a is the global token boundary.
    size_t local_b_delta = 0,
    bool reuse_weights = false,
    Tx tx = Tx{}
) {
    // One fresh N tile per launch eliminates both queue divisions,
    // the slot-5 -> slot-0 handoff and all cross-group ticket state.
    static_assert(!SINGLE_N || (DUAL_MB && !FUSE_SHARED));
    static_assert(!FRESH_BAND || (!DUAL_MB && p24a_plain_tx_v<Tx>));
    static_assert(!p24a_joined_v<Tx> || (FRESH_BAND && !FUSE_SHARED && !DISCARD_L2_ACC));
    static_assert(!std::is_same_v<Tx, P24aCyclic3Tx> || (!DUAL_MB && ds41::prefill_moe::tile_kernel_world(InterWidth) == 3));
    if constexpr (SINGLE_N) {
        nt256_per_band = forced_nt_group = 1;
        shared_in_band = false;
        if constexpr (!RANGE_SLICE) {
            expert_ends = nullptr;
            tok_sub_offset = 0;
        }
        out_row_stride = 512;
        N = 5120;
    }
    constexpr int M_TILE  = 128;
    constexpr int N_TILE  = 256;
    constexpr int K       = InterWidth;
    constexpr int K_BLKS  = K / 32;
    constexpr int SFW     = (K_BLKS + 3) / 4;  // words of four K32 scales per row
    constexpr int FULL    = K / 128;           // whole K128 steps; 576 adds one K64 step, 768=6, 1152=9
    static_assert(ds41::prefill_moe::has_tile_kernel_inst(K));
    static_assert(FULL == SFW ? K % 128 == 0 : K % 128 == 64);
    static_assert(!WIDE_HINTS || (FULL > 6 && !DUAL_MB)); // elsewhere it would change nothing
    constexpr int M_WARPS = 2;
    constexpr int M_SUB   = 4;
    constexpr int N_SUB   = 4;
    constexpr uint32_t kTkSpan = FUSE_SHARED ? 7u : 6u;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id >> 3;
    const int nw      = warp_id & 7;
    const int wm      = mw * 64;
    const int wn      = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int m_est = (m_est_override > 0)
        ? m_est_override
        : max(1, __ldg(expert_offs + kNumRoutedExperts) / kTopK);
    // Mode 1 and split Mode 4 pass exactly one group per launch.
    const int nt_group = FRESH_BAND ? nt256_per_band : (forced_nt_group > 0)
        ? min(nt256_per_band, forced_nt_group)
        : min(nt256_per_band, (m_est <= 2048) ? 5 : ((m_est <= 4096) ? 3 : ((m_est <= 8192) ? 2 : 1)));

    const int n_sh_mtiles  = FUSE_SHARED ? ((sh_M + M_TILE - 1) / M_TILE) : 0;
    const int tiles_per_n = n_sh_mtiles + n_tiles;
    const int grp_tiles   = tiles_per_n * nt_group;
    const int n_groups     = FRESH_BAND ? 1 : (nt256_per_band + nt_group - 1) / nt_group;
    // A partial final group has no padded jobs. Every claimed job must
    // reach a CTA barrier before thread 0 replaces sm_tile_id.
    const int total_tiles = tiles_per_n * nt256_per_band;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();
    const uint64_t en = p24a_evict_normal_pol();

    extern __shared__ uint8_t dyn_p24a_w2[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_p24a_w2);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_p24a_w2);
    __shared__ __align__(16) uint32_t smSFA[SFW][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[SFW][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int     sm_tile_id;
    __shared__ float*  sm_tx_base;
    __shared__ float*  sm_tx_b;
    __shared__ int     sm_self_rank;
    __shared__ int     sm_tx_ok;

    if (tid == 0) {
        if (ring_ds != nullptr) {
            const uint32_t di = tx_desc_idx % ds41::comm::kGpuDirectRingSlots;
            const ds41::comm::GpuRingDirectTxSlot& dslot = ring_ds->direct_tx_slot[di];
            sm_tx_base   = dslot.tx_base;
            sm_self_rank = static_cast<int>(dslot.self_rank);
            if constexpr (DUAL_MB) {
                // Both reservations have completed. Read only the published
                // descriptors, since a prior RX wait may update fault_cached.
                const auto& b = ring_ds->direct_tx_slot[(di + 1) % ds41::comm::kGpuDirectRingSlots];
                sm_tx_b = b.tx_base;
                sm_tx_ok = dslot.ok && sm_tx_base && b.ok && sm_tx_b;
            } else {
                // RX may still update fault_cached. Signal checks the sticky
                // fault and reservation identity after this producer finishes.
                sm_tx_ok = dslot.ok && sm_tx_base;
            }
        } else {
            sm_tx_base   = nullptr;
            if constexpr (DUAL_MB) sm_tx_b = nullptr;
            sm_self_rank = 0;
            sm_tx_ok     = 0;
        }
    }
    __syncthreads();

    const int a_lane_r   = lane & 15;
    const int a_lane_c   = lane >> 4;
    const int b_lane_r   = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int b_lane_c   = (lane >> 3) & 1;
    const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;
    const int cyc_stride = nt_group * N_TILE;
    const int tk_stride  = nt_group;
    const auto ticket_of = [&](int tok) -> uint32_t* {
        if constexpr (p24a_joined_v<Tx>) return tx.row(tx.ticket, tok, tk_stride);
        else return ticket_band + static_cast<size_t>(tok) * tk_stride;
    };

    if constexpr (!FUSE_SHARED) {
        (void)sh_act_fp8;
        (void)sh_act_sc;
        (void)sh_w2_fp8;
        (void)sh_w2_sc;
        (void)sh_M;
        (void)b_lane_r;
        (void)b_lane_c;
    }

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        // Split A/B and Mode 1 normally launch one fresh group per grid.
        const int g_idx   = (SINGLE_N || n_groups == 1) ? 0 : tile_id / grp_tiles;
        const int rem_all = tile_id - g_idx * grp_tiles;
        const int nt_base = g_idx * nt_group;
        const int cur_grp = min(nt_group, nt256_per_band - nt_base);

        // ---- 1. 0-ULP Fused Shared-W2 Persistent Prefix (128x256 FP8xFP8, K_STEP=64 -> 48 KiB SMEM) ----
        if constexpr (FUSE_SHARED) {
            if (rem_all < n_sh_mtiles * cur_grp) {
                const int smt          = p39e::tile_row(rem_all, cur_grp);
                const int loc_in_grp   = rem_all - smt * cur_grp;
                const int nt_loc       = nt_base + loc_in_grp;
                const int col_global   = (nt256_start + nt_loc) * N_TILE;
                const int row0         = smt * M_TILE;
                const int m_valid      = min(M_TILE, sh_M - row0);
                const uint32_t tk_base = static_cast<uint32_t>(g_idx) * kTkSpan;
                const int cyc_col      = loc_in_grp * N_TILE;

                uint4* smA_sh = reinterpret_cast<uint4*>(dyn_p24a_w2);
                uint4* smB_sh = smA_sh + 2 * M_TILE * 4;

                auto issue_sh = [&](int st, int ks64) {
                    uint4* dstA = smA_sh + st * (M_TILE * 4);
                    uint4* dstB = smB_sh + st * (N_TILE * 4);
                    const int mr = tid >> 2, c16 = tid & 3;
                    if (mr < m_valid) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            sh_act_fp8 + static_cast<size_t>(row0 + mr) * K + ks64 * 64);
                        if constexpr (FULL > 6) dev_cp_async_16b(&dstA[mr * 4 + (c16 ^ (mr & 3))], src + c16);
                        else dev_cp_async_16b_pol(&dstA[mr * 4 + (c16 ^ (mr & 3))], src + c16, en);
                    }
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        const int u  = it * 512 + tid;
                        const int ln = u >> 2, bc = u & 3;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            sh_w2_fp8 + static_cast<size_t>(col_global + ln) * K + ks64 * 64);
                        if constexpr (FULL > 6) dev_cp_async_16b(&dstB[ln * 4 + (bc ^ (ln & 3))], src + bc);
                        else dev_cp_async_16b_pol(&dstB[ln * 4 + (bc ^ (ln & 3))], src + bc, en);
                    }
                    dev_cp_async_commit();
                };

                issue_sh(0, 0);
                // Block-32 W_scale: 8 blocks of 32 output cols in N_TILE=256 (0-ULP exact to rt_prefill_linear_mxfp8!)
                if (tid < 8) {
                    const uint8_t* p0_s = sh_w2_sc + static_cast<size_t>((col_global >> 5) + tid) * K_BLKS;
                    #pragma unroll
                    for (int ks = 0; ks < SFW; ++ks) {
                        const uint8_t* p = p0_s + ks * 4;
                        smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                       | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                       | (((ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                       | (((ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                    }
                } else if (tid >= 256 && tid < 256 + M_TILE) {
                    const int r = tid - 256;
                    if (r < m_valid) {
                        const uint8_t* p0_a = sh_act_sc + static_cast<size_t>(row0 + r) * K_BLKS;
                        #pragma unroll
                        for (int ks = 0; ks < SFW; ++ks) {
                            const uint8_t* p = p0_a + ks * 4;
                            uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                            uint32_t hi16 = (ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                            smSFA[ks][r] = lo16 | (hi16 << 16);
                        }
                    } else {
                        #pragma unroll
                        for (int ks = 0; ks < SFW; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
                    }
                }
                const int r_end = min(M_TILE, (m_valid + 15) & ~15);
                for (int u = tid + m_valid * 4; u < r_end * 4; u += 512) {
                    const int mr = u >> 2, c16 = u & 3, sw = c16 ^ (mr & 3);
                    smA_sh[mr * 4 + sw] = make_uint4(0u, 0u, 0u, 0u);
                    smA_sh[M_TILE * 4 + mr * 4 + sw] = make_uint4(0u, 0u, 0u, 0u);
                }

                float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

                const int m_sub_act = min(4, max(0, (m_valid - wm + 15) >> 4));
                const bool warp_active = (m_sub_act > 0);

                dev_cp_async_wait0();
                __syncthreads();

                int cur = 0;
                #pragma unroll 1
                for (int ks64 = 0; ks64 < K / 64; ++ks64) {
                    const int nxt = cur ^ 1;
                    if (ks64 + 1 < K / 64) issue_sh(nxt, ks64 + 1);
                    if (warp_active) {
                        const uint4* smA_c = smA_sh + cur * (M_TILE * 4);
                        const uint4* smB_c = smB_sh + cur * (N_TILE * 4);
                        const int ks128 = ks64 >> 1;
                        const int half_shift = (ks64 & 1) * 16;
                        const uint32_t sfb_pk = smSFB[ks128][nw];
                        #pragma unroll
                        for (int kb_in = 0; kb_in < 2; ++kb_in) {
                            const int sh_b = half_shift + kb_in * 8;
                            const uint32_t sfb_v = (sfb_pk >> sh_b) & 0xFFu;
                            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
                            {
                                const int br = wn + b_lane_r, bc = kb_in * 2 + b_lane_c;
                                dev_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &smB_c[br * 4 + (bc ^ (br & 3))]);
                            }
                            {
                                const int br = wn + 16 + b_lane_r, bc = kb_in * 2 + b_lane_c;
                                dev_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &smB_c[br * 4 + (bc ^ (br & 3))]);
                            }
                            #pragma unroll
                            for (int mi = 0; mi < 4; ++mi) if (mi < m_sub_act) {
                                uint32_t a0, a1, a2, a3;
                                const int ar = wm + mi * 16 + a_lane_r, ac = kb_in * 2 + a_lane_c;
                                dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 4 + (ac ^ (ar & 3))]);
                                const int r0 = wm + mi * 16 + g;
                                const uint32_t sfa_v = (smSFA[ks128][(t & 1) ? (r0 + 8) : r0] >> sh_b) & 0xFFu;
                                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][0], d1[mi][0], d2[mi][0], d3[mi][0], a0, a1, a2, a3, b0_0,  b1_0,  sfa_v, sfb_v);
                                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][1], d1[mi][1], d2[mi][1], d3[mi][1], a0, a1, a2, a3, b0_1,  b1_1,  sfa_v, sfb_v);
                                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][2], d1[mi][2], d2[mi][2], d3[mi][2], a0, a1, a2, a3, nb0_0, nb1_0, sfa_v, sfb_v);
                                dev_mma_m16n8k32_e4m3_e4m3(d0[mi][3], d1[mi][3], d2[mi][3], d3[mi][3], a0, a1, a2, a3, nb0_1, nb1_1, sfa_v, sfb_v);
                            }
                        }
                    }
                    if (ks64 + 1 < K / 64) { dev_cp_async_wait0(); __syncthreads(); }
                    cur = nxt;
                }
                __syncthreads();

                for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
                    const int r_base = c_idx * 64;
                    const int chunk_valid = min(64, max(0, m_valid - r_base));
                    if (chunk_valid <= 0) break;
                    if (mw == c_idx) {
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                            #pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                                if (lr0 < chunk_valid)
                                    *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + p39e::out_vec(lr0, c4) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                                if (lr1 < chunk_valid)
                                    *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + p39e::out_vec(lr1, c4) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                            }
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r_step = 0; r_step < 4; ++r_step) {
                        const int lr = warp_id + r_step * 16;
                        if (lr >= chunk_valid) continue;
                        const int tok = row0 + r_base + lr;
                        if (tk_base != 0u) {
                            uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * tk_stride + loc_in_grp;
                            int rdy = 0;
                            while (!rdy) {
                                if (lane == 0) rdy = (dev_ld_acquire_gpu_u32(tptr) == tk_base) ? 1 : 0;
                                rdy = __shfl_sync(0xFFFFFFFFu, rdy, 0);
                                if (!rdy) __nanosleep(32u);
                            }
                            // Lane 0 acquired the previous group's ticket.
                            // Order the whole warp before reusing its accumulator.
                            __syncwarp();
                        }
                        const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                        float4 v0 = row_f4[p39e::out_vec(lr, lane)];
                        float4 v1 = row_f4[p39e::out_vec(lr, lane + 32)];
                        float4* acc_f32 = reinterpret_cast<float4*>(
                            out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);
                        dev_st_f4_cg_pol(acc_f32 + lane,      v0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, v1, el);
                    }
                    if constexpr (!ONE_FENCE) p24a_fence_acq_rel_gpu();
                    __syncwarp();
                    if (lane < 4) {
                        const int lr = warp_id + lane * 16;
                        if (lr < chunk_valid) {
                            const int tok = row0 + r_base + lr;
                            dev_st_release_gpu_u32(
                                ticket_band + static_cast<size_t>(tok) * tk_stride + loc_in_grp,
                                tk_base + 1u);
                        }
                    }
                    __syncthreads();
                }
                continue;
            }
        }

        // ---- 2. Routed W2 Tile (Unrolled K-loop, Sibling act_fp8 L2 Reuse, TX L2::evict_first) ----
        const int rem_rt = FUSE_SHARED ? (rem_all - n_sh_mtiles * cur_grp) : rem_all;
        const int wt         = p39e::tile_row(rem_rt, cur_grp);
        const int loc_in_grp = rem_rt - wt * cur_grp;
        const int nt_loc     = nt_base + loc_in_grp;
        const int col_global = (nt256_start + nt_loc) * N_TILE;

        const int ei      = tile_ei[wt];
        const int m_off   = tile_moff[wt];
        const int e       = active_exp[ei];
        const int p0      = expert_offs[ei];
        const int m_cnt   = (expert_ends ? expert_ends[ei] : expert_offs[ei + 1]) - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);

        const uint8_t* w2_e = w2_ptrs[e];
        const int base_row  = p0 + m_off;
        // Keep only weights with a following M sibling under normal L2
        // replacement. The last reader streams them like the baseline.
        const uint64_t polW = reuse_weights && m_off + M_TILE < m_cnt ? en : ef;
        // In a four-sibling Mode-1 band the middle two readers also
        // have a successor. Only the final reader requests early eviction.
        const uint64_t polA = loc_in_grp + 1 < cur_grp ? en : ef;
        const uint8_t* act_base    = act_fp8 + static_cast<size_t>(base_row) * K;
        const uint8_t* w2_col_base = w2_e + static_cast<size_t>(col_global) * (K >> 1);

        // sm_121a: keep cache-hint descriptors out of dual cp.async
        // instructions and rolled K-loops (FULL > 6, i.e. I_rank == 1152)
        // so CUDA 13.0 ptxas never allocates an odd uniform register
        // descriptor (desc[UR_odd]) on LDGSTS. Normal caching also allows
        // neighboring CTAs to reuse the same packed weights.
        // The WIDE_HINTS kernel has to pass tests/check_ldgsts.awk with every toolkit
        // (make check-tp2-prefill-waves-sass).
        auto copy16 = [](void* dst, const void* src, uint64_t policy) {
            if constexpr (DUAL_MB || (FULL > 6 && !WIDE_HINTS)) {
                (void)policy;
                dev_cp_async_16b(dst, src);
            } else {
                dev_cp_async_16b_pol(dst, src, policy);
            }
        };
        auto issue_cp = [&](auto full_tag, int stage, int ks_step) {
            constexpr bool IS_FULL = decltype(full_tag)::value;
            const int kb0 = ks_step * 4;
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);
            if constexpr (IS_FULL) {
                const int mr0 = tid >> 3, c0 = tid & 7;
                if (mr0 < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_base + static_cast<size_t>(mr0) * K + kb0 * 32);
                    copy16(&smA_st[mr0 * 8 + (c0 ^ (mr0 & 7))], src + c0, polA);
                }
                const int mr1 = mr0 + 64;
                if (mr1 < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_base + static_cast<size_t>(mr1) * K + kb0 * 32);
                    copy16(&smA_st[mr1 * 8 + (c0 ^ (mr1 & 7))], src + c0, polA);
                }
                const int ln0 = tid >> 2, bc = tid & 3;
                {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_col_base + static_cast<size_t>(ln0) * (K >> 1)) + kb0 + bc;
                    copy16(&smB_st[ln0 * 4 + (bc ^ ((ln0 >> 1) & 3))], src, polW);
                }
                const int ln1 = ln0 + 128;
                {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        w2_col_base + static_cast<size_t>(ln1) * (K >> 1)) + kb0 + bc;
                    copy16(&smB_st[ln1 * 4 + (bc ^ ((ln1 >> 1) & 3))], src, polW);
                }
            } else {
                const int mr = tid >> 2, c = tid & 3;
                if (mr < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_base + static_cast<size_t>(mr) * K + kb0 * 32);
                    copy16(&smA_st[mr * 8 + (c ^ (mr & 7))], src + c, polA);
                }
                const int ln = tid >> 1, bc = tid & 1;
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_col_base + static_cast<size_t>(ln) * (K >> 1)) + kb0 + bc;
                copy16(&smB_st[ln * 4 + (bc ^ ((ln >> 1) & 3))], src, polW);
            }
            dev_cp_async_commit();
        };

        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(std::true_type{}, 0, 0);
        // Both stages are free at tile entry. Overlap the second K128
        // copy with the variable-length scale decode and the first MMA.
        if constexpr (FRESH_BAND) issue_cp(std::true_type{}, 1, 1);

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t*  s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row = nullptr;
            uint8_t mode2_row = 255u;
            bool packed_slot = false; // S2 of a compact expert slot (its table pointer is tagged)
            if constexpr (ds41::tp2::has_compact_slots(InterWidth)) packed_slot = ds41::tp2::slot_ref_is_compact(s2_e);
            if (packed_slot) {
            } else if (o2_e == nullptr) {
                sp2_row   = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row   = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
            }
            if (packed_slot) {
                if constexpr (ds41::tp2::has_compact_slots(InterWidth)) {
                    constexpr auto kSlot       = ds41::tp2::compact_slot_layout(InterWidth);
                    constexpr int  kSplit      = static_cast<int>(kSlot.w2_split);
                    constexpr int  kRowWords   = static_cast<int>(ds41::tp2::kScaleBlksW2) / 4;
                    constexpr uint32_t kToWide = static_cast<uint32_t>(kSlot.off_wide - kSlot.off_s2);
                    static_assert(kSplit * kRowWords == SFW);
                    const uint8_t* const table = ds41::tp2::slot_ref_address(s2_e);
                    #pragma unroll 1
                    for (int h = 0; h < kSplit; ++h) {
                        const auto r = ds41::tp2::open_packed_scale_row(
                            table, static_cast<uint32_t>(sc_col * kSplit + h), ds41::tp2::kScaleBlksW2, table + kToWide);
                        #pragma unroll 1
                        for (int ks = 0; ks < kRowWords; ++ks) {
                            smSFB[h * kRowWords + ks][tid] = (r.mode == ds41::tp2::kScaleRowRaw)
                                ? ds41::tp2::load_scale_u32(r.row + ks * 4)
                                : ds41::tp2::unpack_scales4(r.base, ds41::tp2::load_scale_u8(r.row + 2 + ks));
                        }
                    }
                }
            } else if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                if constexpr (SFW > 6) {
                    #pragma unroll 1
                    for (int ks = 0; ks < SFW; ++ks) {
                        const uint8_t byte_v = __ldg(sp2_row + 2 + (ks >> 1));
                        const uint32_t bits = (static_cast<uint32_t>(byte_v) >> ((ks & 1) << 2)) & 0x0Fu;
                        smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                       | ((b + ((bits >> 1) & 1u)) << 8)
                                       | ((b + ((bits >> 2) & 1u)) << 16)
                                       | ((b + ((bits >> 3) & 1u)) << 24);
                    }
                } else {
                    const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                           | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                           | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                    #pragma unroll
                    for (int ks = 0; ks < SFW; ++ks) {
                        const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                        smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                       | ((b + ((bits >> 1) & 1u)) << 8)
                                       | (((ks * 4 + 2 < K_BLKS) ? (b + ((bits >> 2) & 1u)) : 127u) << 16)
                                       | (((ks * 4 + 2 < K_BLKS) ? (b + ((bits >> 3) & 1u)) : 127u) << 24);
                    }
                }
            } else if (mode2_row == 2u) {
                const uint32_t b = __ldg(sp2_row + 1);
                if constexpr (SFW > 6) {
                    #pragma unroll 1
                    for (int ks = 0; ks < SFW; ++ks) {
                        const uint32_t bv = static_cast<uint32_t>(__ldg(sp2_row + 2 + ks));
                        smSFB[ks][tid] = (b + ((bv >> 0) & 3u))
                                       | ((b + ((bv >> 2) & 3u)) << 8)
                                       | ((b + ((bv >> 4) & 3u)) << 16)
                                       | ((b + ((bv >> 6) & 3u)) << 24);
                    }
                } else {
                    const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                           | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                           | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16)
                                           | (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                    uint32_t bits_hi = static_cast<uint32_t>(__ldg(sp2_row + 6));
                    if constexpr (SFW == 6) bits_hi |= static_cast<uint32_t>(__ldg(sp2_row + 7)) << 8;
                    #pragma unroll
                    for (int ks = 0; ks < SFW; ++ks) {
                        const uint32_t bv = (ks < 4) ? ((bits_lo >> (ks * 8)) & 0xFFu)
                                                       : (SFW == 6 ? (bits_hi >> ((ks & 3) * 8)) : bits_hi);
                        smSFB[ks][tid] = (b + ((bv >> 0) & 3u))
                                       | ((b + ((bv >> 2) & 3u)) << 8)
                                       | (((ks * 4 + 2 < K_BLKS) ? (b + ((bv >> 4) & 3u)) : 127u) << 16)
                                       | (((ks * 4 + 2 < K_BLKS) ? (b + ((bv >> 6) & 3u)) : 127u) << 24);
                    }
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < SFW; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                   | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                   | (((ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                   | (((ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < SFW; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = (ks * 4 + 2 < K_BLKS) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < SFW; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_step = [&](auto st_tag, auto ks_tag) {
            constexpr int st = decltype(st_tag)::value;
            constexpr int ks = decltype(ks_tag)::value;
            if (!warp_active) return;
            const uint4* smA_c = smA_base + st * (M_TILE * 8);
            const uint4* smB_c = smB_base + st * (N_TILE * 4);
            uint32_t sfb_pk[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks][wn + ni * 8 + g];
            auto compute_kb = [&](auto kb_tag) {
                constexpr int kb_in = decltype(kb_tag)::value;
                uint32_t b0[N_SUB], b1[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + g;
                    const int swb = kb_in ^ ((col >> 1) & 3);
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                        0x5410u);
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
                }
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = smSFA[ks][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            };
            compute_kb(std::integral_constant<int, 0>{});
            compute_kb(std::integral_constant<int, 1>{});
            if constexpr (ks < FULL) {
                compute_kb(std::integral_constant<int, 2>{});
                compute_kb(std::integral_constant<int, 3>{});
            }
        };

        if constexpr (FULL <= 6) {
            if constexpr (FRESH_BAND) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                dev_cp_async_wait0();
            }
            __syncthreads();
            if constexpr (!FRESH_BAND) issue_cp(std::true_type{}, 1, 1);
            compute_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            dev_cp_async_wait0(); __syncthreads();
            issue_cp(std::true_type{},  0, 2); compute_step(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            dev_cp_async_wait0(); __syncthreads();
            issue_cp(std::true_type{},  1, 3); compute_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            dev_cp_async_wait0(); __syncthreads();
            issue_cp(std::bool_constant<(FULL > 4)>{}, 0, 4); compute_step(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{});
            dev_cp_async_wait0(); __syncthreads();
            if constexpr (FULL == 6) issue_cp(std::true_type{}, 1, 5);
            compute_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
            if constexpr (FULL == 6) {
                dev_cp_async_wait0(); __syncthreads();
                compute_step(std::integral_constant<int, 1>{}, std::integral_constant<int, 5>{});
            }
            __syncthreads();
        } else {
            // InterWidth >= 1152 (1152: FULL == 9, SFW == 9; 2304: FULL == 18, SFW == 18, zero K64 tail):
            // Rolled outer K-loop (`#pragma unroll 1`) indexing smSFB[ks_step] inside the loop
            // keeps register pressure <= 128 regs with 0 spills under `__maxnreg__(128)`!
            auto compute_step_rolled = [&](int st, int ks) {
                if (!warp_active) return;
                const uint4* smA_c = smA_base + st * (M_TILE * 8);
                const uint4* smB_c = smB_base + st * (N_TILE * 4);
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks][wn + ni * 8 + g];
                auto compute_kb_r = [&](auto kb_tag) {
                    constexpr int kb_in = decltype(kb_tag)::value;
                    uint32_t b0[N_SUB], b1[N_SUB];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 1) & 3);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                            0x5410u);
                        dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) if (mi < m_sub_act) {
                        uint32_t a0, a1, a2, a3;
                        const int ar = wm + mi * 16 + a_lane_r;
                        const int ac = kb_in * 2 + a_lane_c;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                        const int r0 = wm + mi * 16 + g;
                        const uint32_t sfa_pk = smSFA[ks][(t & 1) ? (r0 + 8) : r0];
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                        }
                    }
                };
                compute_kb_r(std::integral_constant<int, 0>{});
                compute_kb_r(std::integral_constant<int, 1>{});
                compute_kb_r(std::integral_constant<int, 2>{});
                compute_kb_r(std::integral_constant<int, 3>{});
            };
            if constexpr (FRESH_BAND) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                __syncthreads();
                #pragma unroll 1
                for (int ks = 0; ks < FULL; ++ks) {
                    const int st = ks & 1;
                    if (ks >= 1 && ks + 1 < FULL) issue_cp(std::true_type{}, st ^ 1, ks + 1);
                    compute_step_rolled(st, ks);
                    if (ks + 1 < FULL) { dev_cp_async_wait0(); __syncthreads(); }
                }
            } else {
                dev_cp_async_wait0();
                __syncthreads();
                #pragma unroll 1
                for (int ks = 0; ks < FULL; ++ks) {
                    const int st = ks & 1;
                    if (ks + 1 < FULL) issue_cp(std::true_type{}, st ^ 1, ks + 1);
                    compute_step_rolled(st, ks);
                    if (ks + 1 < FULL) { dev_cp_async_wait0(); __syncthreads(); }
                }
            }
            __syncthreads();
        }

        const int cyc_col        = loc_in_grp * N_TILE;
        const uint32_t tk_base   = static_cast<uint32_t>(g_idx) * kTkSpan + (FUSE_SHARED ? 1u : 0u);
        const bool is_last_g_loc = FRESH_BAND || ((nt_loc + nt_group) >= nt256_per_band);
        const int tk_col         = loc_in_grp;
        const int col_in_band    = col_global - out_col_base;

        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * 64;
            const int chunk_valid = min(64, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + p39e::out_vec(lr0, c4) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + p39e::out_vec(lr1, c4) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < 4; ++r_step) {
                if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
            }
            // Parallel 4-lane ticket metadata (lanes 0..3 own r_step 0..3!)
            int my_tok = 0;
            uint32_t my_slot = 0u;
            uint32_t* my_tptr = nullptr;
            if (lane < 4 && ((rem_mask >> lane) & 1u)) {
                const int lr = warp_id + lane * 16;
                my_tok  = sm_tok[r_base + lr];
                my_slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                my_tptr = ticket_of(my_tok) + tk_col;
            }

            int empty_sweeps = 0;
            while (rem_mask != 0u) {
                bool lane_ready = false;
                if (lane < 4 && ((rem_mask >> lane) & 1u)) {
                    const uint32_t expected = tk_base + my_slot;
                    if (!FUSE_SHARED && expected == 0u) {
                        lane_ready = true;
                    } else {
                        lane_ready = (dev_ld_acquire_gpu_u32(my_tptr) == expected);
                    }
                }
                const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & 0xFu;
                if (ready_mask == 0u) {
                    ++empty_sweeps;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    if (empty_sweeps > 8) {
                        __nanosleep(64u);
                    } else if (empty_sweeps > 2) {
                        __nanosleep(32u);
                    }
#endif
                    continue;
                }
                // The ballot shares readiness but does not order memory.
                // All lanes consume rows acquired by lanes 0 through 3.
                __syncwarp();
                empty_sweeps = 0;
                rem_mask &= ~ready_mask;
                uint32_t rel_mask = 0u;
                #pragma unroll
                for (int r_step = 0; r_step < 4; ++r_step) {
                    if ((ready_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * 16;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);

                    float4* acc_f32;
                    if constexpr (p24a_joined_v<Tx>) acc_f32 = reinterpret_cast<float4*>(tx.row(tx.out, tok, cyc_stride) + cyc_col);
                    else acc_f32 = reinterpret_cast<float4*>(
                        out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);
                    const auto src = p39e::addend<FUSE_SHARED>(
                        slot, shared_in_band, shared_out != nullptr, shared_ext_limit_tok, tok);
                    const float4* prior = acc_f32;
                    if (src == p39e::Addend::external) {
                        if constexpr (p24a_joined_v<Tx>) prior = reinterpret_cast<const float4*>(tx.row(tx.shared, tok, N) + col_global);
                        else prior = reinterpret_cast<const float4*>(
                            shared_out + static_cast<size_t>(tok) * N + col_global);
                    }
                    // Launch both L2 reads before fetching the routed fragment.
                    // All slots share one ordered add path, including the TX tail.
                    float4 a0, a1;
                    if (src != p39e::Addend::none) {
                        const uint64_t policy = (src == p39e::Addend::external ||
                                                 (slot == 5u && is_last_g_loc)) ? ef : el;
                        a0 = dev_ld_f4_cg_pol(prior + lane,      policy);
                        a1 = dev_ld_f4_cg_pol(prior + lane + 32, policy);
                    }
                    const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                    const float4 v0 = row_f4[p39e::out_vec(lr, lane)];
                    const float4 v1 = row_f4[p39e::out_vec(lr, lane + 32)];
                    if (src == p39e::Addend::none) {
                        a0 = v0;
                        a1 = v1;
                    } else {
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    }
                    if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                        dev_st_f4_cg_pol(acc_f32 + lane,      a0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, a1, el);
                    } else if constexpr (p24a_joined_v<Tx>) {
                        // The accumulator is the output.
                        dev_st_f4_cg_pol(acc_f32 + lane,      a0, ef);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, a1, ef);
                        if (lane == 0) *(ticket_of(tok) + tk_col) = 0u;
                    } else {
                        // Only slot 5 changes address spaces. Tickets, shared
                        // output and scratch always use the global token.
                        const bool to_b = DUAL_MB && tok >= split_m_a;
                        const int rows = to_b ? split_mb_sp : q_rows;
                        const auto dest = ds41::prefill_p16b::w2_direct_mr_map_token_for<
                            ds41::prefill_moe::tile_kernel_world(K), std::is_same_v<Tx, P24aCyclic3Tx>>(
                            to_b ? tok - split_m_a : tok, sm_self_rank, rows, dst_stride, col_in_band,
                            DUAL_MB ? 0 : split_m_a, split_ma_sp, split_mb_sp, DUAL_MB ? -1 : c4_trim_off);
                        if (dest.peer_k < 0) {
                            float4* loc_f4 = reinterpret_cast<float4*>(
                                moe_out_f32 + (to_b ? local_b_delta : 0) + dest.elem_off);
                            dev_st_f4_cg_pol(loc_f4 + lane,      a0, ef);
                            dev_st_f4_cg_pol(loc_f4 + lane + 32, a1, ef);
                        } else if (sm_tx_ok) {
                            const size_t q_elems = static_cast<size_t>(rows) * static_cast<size_t>(dst_stride);
                            if constexpr (p24a_plain_tx_v<Tx>) {
                                float4* tx_f4 = reinterpret_cast<float4*>(
                                    (to_b ? sm_tx_b : sm_tx_base) + static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off);
                                dev_st_f4_cg_pol(tx_f4 + lane,      a0, ef);
                                dev_st_f4_cg_pol(tx_f4 + lane + 32, a1, ef);
                            } else {
                                static_assert(!DUAL_MB && !FUSE_SHARED);
                                tx.store(sm_tx_base, dest.peer_k, q_elems, dest.elem_off, lane, a0, a1);
                            }
                        }

                        if constexpr (DISCARD_L2_ACC) {
                            if (is_last_g_loc) {
                                __syncwarp();
                                if (lane < 8) {
                                    ds41::prefill_p15o::p15o_discard_l2_128b(
                                        reinterpret_cast<uint8_t*>(acc_f32) + lane * 128);
                                }
                            }
                        }

                        if (is_last_g_loc) {
                            if (lane == 0) {
                                ticket_band[static_cast<size_t>(tok) * tk_stride + tk_col] = 0u;
                            }
                        } else {
                            // Slot 5 publishes base + 6 to the next cyclic
                            // group. Share the same warp fence as slots 0..4.
                            rel_mask |= (1u << r_step);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    if constexpr (!ONE_FENCE) p24a_fence_acq_rel_gpu();
                    __syncwarp();
                    if (lane < 4 && ((rel_mask >> lane) & 1u)) {
                        dev_st_release_gpu_u32(my_tptr, tk_base + my_slot + 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
}
