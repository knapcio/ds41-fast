#pragma once
// ============================================================================
// include/ds41_prefill_w2_direct_mr.cuh — Pass 16B 0-ULP Exact Prefill MoE W2
//   Producer-to-NIC Direct-MR Slot-5 TX + In-Band L2-Hot Shared-W2 +
//   Targeted In-Kernel L2-Band Discard (Blackwell GB10 sm_121a)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_mhc_opt.cuh`).
//
// Design invariants (100% 0-ULP bit-exact to `rt_prefill_moe_w2_p13e_kernel`):
//   1. Identical `__maxnreg__(112)`, 512T (2x8 warps), 128x256/64x256 tile,
//      K_STEP=128 (5 steps: 4x128 + 1x64), and 18 ascending K32 MXFP8xMXFP4 MMAs.
//   2. Canonical FP32 recurrence:
//        a_0 = RN32(s + r_0),  a_i = RN32(a_{i-1} + r_i)  for i = 1..5
//      enforced strictly by `ticket_band`.
//   3. CRITICAL GB10 CACHE RULE:
//      Live slots 0..4 ALWAYS accumulate in `cudaMalloc` `out_fp32_band`
//      (1,524 GB/s hot L2) — NEVER in `cudaHostRegister`/HOST_NUMA mapped TX MR
//      (438 GB/s)! Only the final slot-5 store for remote quarters (`owner != self`)
//      writes directly via coalesced 128-bit `__stcg` into the reserved Direct-MR
//      TX slot, deleting the entire 503.3 MB/L `ds41_ring_stage_prefill_rs_f32_kernel`!
//   4. Optional targeted in-kernel `discard.global.L2` (`DISCARD_L2_ACC=true`)
//      immediately invalidates the 8 dead dirty 128B L2 cache lines of `acc_f32`
//      right after slot 5 consumes them (when `!INPLACE_DST && is_last_g_loc`),
//      avoiding useless dirty L2 writebacks to LPDDR5X!
// ============================================================================

#include "ds41_cdfp16_rs.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

__device__ __forceinline__ void p16l_st_u2_cg_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    __stcg(ptr, v);
#endif
}

template <int M_TILE, bool INPLACE_DST, bool DIRECT_MR_TX, bool DISCARD_L2_ACC, int DIRECT_TX_MODE = 0, int K_DIM = 576>
__global__ __maxnreg__((DIRECT_TX_MODE == 2) ? 128 : 112) void rt_prefill_moe_w2_p16b_kernel(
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
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false,
    int forced_nt_group = 0,
    const ds41::comm::GpuRingDevState* __restrict__ ring_ds = nullptr,
    uint32_t tx_desc_idx = 0u,
    int q_rows = 0,
    int split_m_a = 0,
    int split_ma_sp = 0,
    int split_mb_sp = 0,
    size_t tx_peer_stride_bytes = 0u,
    size_t r1_codes_bytes = 0u,
    uint16_t* __restrict__ d_res16_plane = nullptr,
    uint16_t* __restrict__ d_extra16_plane = nullptr,
    const int32_t* __restrict__ expert_ends = nullptr,
    int tok_sub_offset = 0,
    int m_est_override = 0,
    int c4_trim_off = -1,
    int shared_ext_limit_tok = 0
) {
    static_assert(M_TILE == 64 || M_TILE == 128, "M_TILE must be 64 or 128");
    static_assert(!DIRECT_MR_TX || !INPLACE_DST,
                  "DIRECT_MR_TX must keep live slots 0..4 in cudaMalloc out_fp32_band (INPLACE_DST=false)");
    static_assert(DIRECT_TX_MODE == 0 || DIRECT_TX_MODE == 1 || DIRECT_TX_MODE == 2,
                  "DIRECT_TX_MODE must be 0 (Pass 16B FP32), 1 (Pass 16L FP32 tail), or 2 (Pass 16L CDFP-16)");
    static_assert(DIRECT_TX_MODE == 0 || DIRECT_MR_TX,
                  "DIRECT_TX_MODE > 0 requires DIRECT_MR_TX=true");

    static_assert(K_DIM == 576 || K_DIM == 384, "K_DIM must be 576 (TP4) or 384 (TP6)");
    constexpr int N_TILE    = 256;
    constexpr int K         = K_DIM;
    constexpr int K_BLKS    = K_DIM / 32;
    constexpr int KS        = (K_BLKS + 3) / 4; // 5 (K=576) or 3 (K=384)
    constexpr bool HALF_LAST = (K_BLKS % 4) != 0;
    constexpr int M_WARPS   = 2;
    constexpr int M_SUB     = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB     = 4;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id >> 3;
    const int nw      = warp_id & 7;
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int total_tiles = n_tiles * nt256_per_band;

    const int m_est = (m_est_override > 0)
        ? m_est_override
        : max(1, __ldg(expert_offs + kNumRoutedExperts) / kTopK);
    const int nt_group = (forced_nt_group > 0)
        ? min(nt256_per_band, forced_nt_group)
        : min(nt256_per_band, (m_est <= 2048) ? 5 : ((m_est <= 4096) ? 3 : ((m_est <= 8192) ? 2 : 1)));
    const int grp_tiles = n_tiles * nt_group;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_p16b_w2[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_p16b_w2);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_p16b_w2);
    __shared__ __align__(16) uint32_t smSFA[KS][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[KS][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    __shared__ float* sm_tx_base;
    __shared__ int    sm_self_rank;
    __shared__ int    sm_world_size;
    __shared__ int    sm_tx_ok;
    if constexpr (DIRECT_MR_TX) {
        if (tid == 0) {
            if (ring_ds != nullptr) {
                const uint32_t di = tx_desc_idx % ds41::comm::kGpuDirectRingSlots;
                const ds41::comm::GpuRingDirectTxSlot& dslot = ring_ds->direct_tx_slot[di];
                sm_tx_base    = dslot.tx_base;
                sm_self_rank  = static_cast<int>(dslot.self_rank);
                sm_world_size = (ring_ds->world_size == 6u) ? 6 : 4;
                // P16L overlaps prior RX. Signal checks its sticky fault after the producer event.
                sm_tx_ok = dslot.ok && sm_tx_base && (DIRECT_TX_MODE != 0 || !ring_ds->fault_cached);
            } else {
                sm_tx_base    = nullptr;
                sm_self_rank  = 0;
                sm_world_size = 4;
                sm_tx_ok      = 0;
            }
        }
        __syncthreads();
    } else {
        (void)ring_ds;
        (void)tx_desc_idx;
        (void)q_rows;
        (void)split_m_a;
        (void)split_ma_sp;
        (void)split_mb_sp;
        (void)c4_trim_off;
        (void)sm_tx_base;
        (void)sm_self_rank;
        (void)sm_world_size;
        (void)sm_tx_ok;
    }
    if constexpr (DIRECT_TX_MODE == 0) {
        (void)tx_peer_stride_bytes;
        (void)r1_codes_bytes;
        (void)d_res16_plane;
        (void)d_extra16_plane;
    } else if constexpr (DIRECT_TX_MODE == 1) {
        (void)r1_codes_bytes;
        (void)d_res16_plane;
        (void)d_extra16_plane;
    }

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx      = tile_id / grp_tiles;
        const int rem        = tile_id - g_idx * grp_tiles;
        const int nt_base    = g_idx * nt_group;
        const int cur_grp    = min(nt_group, nt256_per_band - nt_base);
        const int wt         = rem / cur_grp;
        const int loc_in_grp = rem - wt * cur_grp;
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

        auto issue_cp = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = !HALF_LAST || (ks_step < KS - 1);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);

            const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += 512) {
                const int mr  = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7)  : (u & 3);
                const int sw  = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, ef);
            }
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            #pragma unroll 1
            for (int u = tid; u < b_tot; u += 512) {
                const int ln  = is_full ? (u >> 2) : (u >> 1);
                const int c16 = is_full ? (u & 3)  : (u & 1);
                const int sw  = c16 ^ ((ln >> 1) & 3);
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
            }
            dev_cp_async_commit();
        };

        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(0, 0);

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t* s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row;
            uint8_t mode2_row;
            if (o2_e == nullptr) {
                sp2_row = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
            }
            if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                 | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8);
                if constexpr (K_BLKS > 16) bits_lo |= static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16;
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const bool full = !HALF_LAST || (ks < KS - 1);
                    const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                    smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                   | ((b + ((bits >> 1) & 1u)) << 8)
                                   | ((full ? (b + ((bits >> 2) & 1u)) : 127u) << 16)
                                   | ((full ? (b + ((bits >> 3) & 1u)) : 127u) << 24);
                }
            } else if (mode2_row == 2u) {
                const uint32_t b = __ldg(sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const bool full = !HALF_LAST || (ks < KS - 1);
                    const uint32_t bv = static_cast<uint32_t>(__ldg(sp2_row + 2 + ks));
                    smSFB[ks][tid] = (b + ((bv >> 0) & 3u))
                                   | ((b + ((bv >> 2) & 3u)) << 8)
                                   | ((full ? (b + ((bv >> 4) & 3u)) : 127u) << 16)
                                   | ((full ? (b + ((bv >> 6) & 3u)) : 127u) << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const bool full = !HALF_LAST || (ks < KS - 1);
                    const uint8_t* p = p0_s + ks * 4;
                    smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                   | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                   | ((full ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                   | ((full ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    const bool full = !HALF_LAST || (ks < KS - 1);
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = full ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < KS; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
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

        auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                              int ks_idx, const uint32_t* sfb_pk) {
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
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            }
        };

        dev_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int ks_step = 0; ks_step < KS; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < KS) issue_cp(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
                compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
                if (!HALF_LAST || ks_step < KS - 1) {
                    compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                    compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
                }
            }
            if (ks_step + 1 < KS) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        const int dst_stride     = (out_row_stride > 0) ? out_row_stride : N;
        const int cyc_stride     = nt_group * N_TILE;
        const int cyc_col        = loc_in_grp * N_TILE;
        const uint32_t tk_base   = INPLACE_DST ? 0u : static_cast<uint32_t>(g_idx * 6);
        const bool is_last_g_loc = INPLACE_DST ? true : ((nt_loc + nt_group) >= nt256_per_band);
        const int tk_stride      = INPLACE_DST ? nt256_per_band : nt_group;
        const int tk_col         = INPLACE_DST ? nt_loc : loc_in_grp;
        const int col_in_band    = col_global - out_col_base;

        constexpr int CHUNK_ROWS = M_SUB * 16;
        constexpr int R_STEPS    = CHUNK_ROWS / 16;
        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * CHUNK_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
            }
            int empty_sweeps = 0;
            while (rem_mask != 0u) {
                uint32_t rel_mask = 0u;
                uint32_t s5_rel_mask = 0u;
                bool did_any = false;
                #pragma unroll
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    if ((rem_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * 16;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    const uint32_t expected = tk_base + slot;
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * tk_stride + tk_col;

                    int ready = 0;
                    if (lane == 0) ready = (dev_ld_acquire_gpu_u32(tptr) == expected) ? 1 : 0;
                    ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
                    if (!ready) continue;
                    __syncwarp();

                    did_any = true;
                    rem_mask &= ~(1u << r_step);

                    const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                    float4 v0 = row_f4[lane ^ (lr & 7)];
                    float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];

                    float4* acc_f32 = INPLACE_DST
                        ? reinterpret_cast<float4*>(moe_out_f32 + static_cast<size_t>(tok) * dst_stride + col_in_band)
                        : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);

                    if (slot == 0u) {
                        rel_mask |= (1u << r_step);
                        const bool use_ext_sh =
                            (shared_out != nullptr) &&
                            (!shared_in_band || (shared_ext_limit_tok > 0 && tok < shared_ext_limit_tok));
                        const bool use_inl_sh = shared_in_band && !use_ext_sh;
                        if (use_inl_sh) {
                            // In-band L2-hot shared_w2 pre-filled `acc_f32` (c_evict_last=true):
                            // stays 100% inside GB10's 24 MiB L2 (zero 335.5 MB DRAM round-trip!).
                            const float4 s0 = dev_ld_f4_cg_pol(acc_f32 + lane,      el);
                            const float4 s1 = dev_ld_f4_cg_pol(acc_f32 + lane + 32, el);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        } else if (use_ext_sh) {
                            const float4* sh_base = reinterpret_cast<const float4*>(
                                shared_out + static_cast<size_t>(tok) * N + col_global);
                            const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane,      ef);
                            const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        }
                        dev_st_f4_cg_pol(acc_f32 + lane,      v0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, v1, el);
                    } else if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                        float4 a0 = dev_ld_f4_cg_pol(acc_f32 + lane,      el);
                        float4 a1 = dev_ld_f4_cg_pol(acc_f32 + lane + 32, el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(acc_f32 + lane,      a0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, a1, el);
                    } else {
                        float4 a0 = dev_ld_f4_cg_pol(acc_f32 + lane,      is_last_g_loc ? ef : el);
                        float4 a1 = dev_ld_f4_cg_pol(acc_f32 + lane + 32, is_last_g_loc ? ef : el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);

                        if constexpr (DIRECT_MR_TX) {
                            const ds41::prefill_p16b::W2DirectMrTokenDest dest =
                                ds41::prefill_p16b::w2_direct_mr_map_token(
                                    tok, sm_self_rank, q_rows, dst_stride, col_in_band,
                                    split_m_a, split_ma_sp, split_mb_sp, c4_trim_off, sm_world_size);
                            if (dest.peer_k < 0) {
                                float4* loc_f4 = reinterpret_cast<float4*>(moe_out_f32 + dest.elem_off);
                                dev_st_f4_cg_pol(loc_f4 + lane,      a0, ef);
                                dev_st_f4_cg_pol(loc_f4 + lane + 32, a1, ef);
                            } else if (sm_tx_ok) {
                                const size_t q_elems = static_cast<size_t>(q_rows) * static_cast<size_t>(dst_stride);
                                if constexpr (DIRECT_TX_MODE == 0) {
                                    float4* tx_f4 = reinterpret_cast<float4*>(
                                        sm_tx_base + static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off);
                                    __stcg(tx_f4 + lane,      a0);
                                    __stcg(tx_f4 + lane + 32, a1);
                                } else if constexpr (DIRECT_TX_MODE == 1) {
                                    uint8_t* tx_p = reinterpret_cast<uint8_t*>(sm_tx_base)
                                                  + static_cast<size_t>(dest.peer_k) * tx_peer_stride_bytes
                                                  + ds41::prefill_p16l::kP16lHeaderBytes;
                                    float4* tx_f4 = reinterpret_cast<float4*>(tx_p) + (dest.elem_off >> 2);
                                    __stcg(tx_f4 + lane,      a0);
                                    __stcg(tx_f4 + lane + 32, a1);
                                } else {
                                    // Pass 16L DIRECT_TX_MODE == 2: Fused in-register CDFP-16 encode
                                    // directly into Direct-MR TX (+ coalesced tagged res16/sparse extra16 in HBM)!
                                    // Uses __maxnreg__(128) (same 1 CTA/SM occupancy @ 512T & 64KiB smem) -> 0 spills!
                                    uint8_t* tx_p = reinterpret_cast<uint8_t*>(sm_tx_base)
                                                  + static_cast<size_t>(dest.peer_k) * tx_peer_stride_bytes
                                                  + ds41::prefill_p16l::kP16lHeaderBytes;
                                    uint2* tx_c2 = reinterpret_cast<uint2*>(tx_p) + (dest.elem_off >> 2);
                                    uint8_t* tx_em = tx_p + r1_codes_bytes + (dest.elem_off >> 5);
                                    const size_t peer_base_el = static_cast<size_t>(dest.peer_k) * q_elems + dest.elem_off;
                                    uint2* res_u2 = reinterpret_cast<uint2*>(d_res16_plane + peer_base_el);
                                    uint16_t* ext_u16 = d_extra16_plane + peer_base_el;

                                    auto enc_half = [&](const float4& v, int lane_off) -> uint32_t {
                                        const uint32_t u0 = __float_as_uint(v.x);
                                        const uint32_t u1 = __float_as_uint(v.y);
                                        const uint32_t u2 = __float_as_uint(v.z);
                                        const uint32_t u3 = __float_as_uint(v.w);
                                        const uint32_t ex0 = (u0 >> 23) & 0xFFu;
                                        const uint32_t ex1 = (u1 >> 23) & 0xFFu;
                                        const uint32_t ex2 = (u2 >> 23) & 0xFFu;
                                        const uint32_t ex3 = (u3 >> 23) & 0xFFu;
                                        uint32_t em = max(
                                            max((ex0 >= 1u && ex0 <= 254u) ? ex0 : 0u,
                                                (ex1 >= 1u && ex1 <= 254u) ? ex1 : 0u),
                                            max((ex2 >= 1u && ex2 <= 254u) ? ex2 : 0u,
                                                (ex3 >= 1u && ex3 <= 254u) ? ex3 : 0u));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
                                        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
                                        const uint8_t em8 = static_cast<uint8_t>(em);

                                        const uint16_t c0 = ds41::cdfp16::encode_elem(u0, em8);
                                        const uint16_t c1 = ds41::cdfp16::encode_elem(u1, em8);
                                        const uint16_t c2 = ds41::cdfp16::encode_elem(u2, em8);
                                        const uint16_t c3 = ds41::cdfp16::encode_elem(u3, em8);
                                        const uint2 cpack = make_uint2(
                                            static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16),
                                            static_cast<uint32_t>(c2) | (static_cast<uint32_t>(c3) << 16));
                                        __stcg(tx_c2 + lane_off, cpack);

                                        uint16_t r0, r1, r2, r3, e0, e1, e2, e3;
                                        const bool x0 = ds41::cdfp16::encode_tagged_res16(u0, c0, r0, e0);
                                        const bool x1 = ds41::cdfp16::encode_tagged_res16(u1, c1, r1, e1);
                                        const bool x2 = ds41::cdfp16::encode_tagged_res16(u2, c2, r2, e2);
                                        const bool x3 = ds41::cdfp16::encode_tagged_res16(u3, c3, r3, e3);
                                        const uint2 rpack = make_uint2(
                                            static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16),
                                            static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16));
                                        p16l_st_u2_cg_pol(res_u2 + lane_off, rpack, ef);
                                        if (x0 | x1 | x2 | x3) {
                                            const int bi = lane_off * 4;
                                            if (x0) ext_u16[bi + 0] = e0;
                                            if (x1) ext_u16[bi + 1] = e1;
                                            if (x2) ext_u16[bi + 2] = e2;
                                            if (x3) ext_u16[bi + 3] = e3;
                                        }
                                        return em;
                                    };

                                    const uint32_t em_lo = enc_half(a0, lane);
                                    const uint32_t em_hi = enc_half(a1, lane + 32);
                                    const uint32_t e0 = __shfl_sync(0xFFFFFFFFu, em_lo, 0);
                                    const uint32_t e1 = __shfl_sync(0xFFFFFFFFu, em_lo, 8);
                                    const uint32_t e2 = __shfl_sync(0xFFFFFFFFu, em_lo, 16);
                                    const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, em_lo, 24);
                                    const uint32_t e4 = __shfl_sync(0xFFFFFFFFu, em_hi, 0);
                                    const uint32_t e5 = __shfl_sync(0xFFFFFFFFu, em_hi, 8);
                                    const uint32_t e6 = __shfl_sync(0xFFFFFFFFu, em_hi, 16);
                                    const uint32_t e7 = __shfl_sync(0xFFFFFFFFu, em_hi, 24);
                                    if (lane == 0) {
                                        const uint2 em_pack = make_uint2(
                                            e0 | (e1 << 8) | (e2 << 16) | (e3 << 24),
                                            e4 | (e5 << 8) | (e6 << 16) | (e7 << 24));
                                        __stcg(reinterpret_cast<uint2*>(tx_em), em_pack);
                                    }
                                }
                            }
                        } else {
                            float4* dst_f32 = reinterpret_cast<float4*>(
                                moe_out_f32 + static_cast<size_t>(tok) * dst_stride + col_in_band);
                            dev_st_f4_cg_pol(dst_f32 + lane,      a0, ef);
                            dev_st_f4_cg_pol(dst_f32 + lane + 32, a1, ef);
                        }

                        // Targeted L2 discard on the 8 dead dirty 128B lines of `acc_f32` (1024B aligned).
                        if constexpr (DISCARD_L2_ACC && !INPLACE_DST) {
                            if (is_last_g_loc) {
                                __syncwarp();
                                if (lane < 8) {
                                    ds41::prefill_p15o::p15o_discard_l2_128b(
                                        reinterpret_cast<uint8_t*>(acc_f32) + lane * 128);
                                }
                            }
                        }

                        if (is_last_g_loc) {
                            if (lane == 0) *tptr = 0u;
                        } else {
                            s5_rel_mask |= (1u << r_step);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + slot + 1u);
                            }
                        }
                    }
                }
                if (s5_rel_mask != 0u) {
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (s5_rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + 6u);
                            }
                        }
                    }
                }
                if (did_any) {
                    empty_sweeps = 0;
                } else {
                    ++empty_sweeps;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    if (empty_sweeps > 8) {
                        __nanosleep(64u);
                    } else if (empty_sweeps > 2) {
                        __nanosleep(32u);
                    }
#endif
                }
            }
            __syncthreads();
        }
    }
}
