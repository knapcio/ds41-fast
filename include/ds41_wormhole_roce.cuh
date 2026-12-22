#pragma once

// ============================================================================
// include/ds41_wormhole_roce.cuh — Pass 15O Blackwell sm_121a CUDA Kernels
//   for Symmetric 4-Wave Cut-Through / Wormhole RoCE AllReduce
//
// Kernels:
//   1. `ds41_wormhole_begin_op_kernel`:
//        1-warp CUDA-Graph-safe slot send-credit wait + descriptor arming into
//        both `WormholeControl` (HOST_NUMA) and `WormholeDevState` (GPU-HBM).
//        Can run BEFORE `W1W3` so `W1W3 -> W2` hardware PDL stays 100% unbroken!
//   2. `rt_moe_decode_w2_wormhole_p15o_kernel`:
//        Wave-outer (`wave = 0..3` OUTER, `ei` MIDDLE, `nt_in_wave` INNER)
//        adaptation of `rt_moe_decode_w2_fast_p13c_kernel`:
//          - Writes zero-copy directly into `slot->dev_tx_buf` in canonical
//            wave-major (Low-M `M <= 8`) or wave+320-col-subquarter (High-M
//            `M >= 9`) layout — 0-ULP bit-exact to `rt_moe_decode_w2_fast_p13c_kernel`!
//          - Signals `slot->gpu_wave_ready_seq[w]` via `__threadfence_system()`
//            + `st.release.sys` the instant wave `w` finishes all `M * 20`
//            slot-5 tiles, waking Grace CPU RoCE proxy while SMs compute
//            waves `w+1..3`!
//          - Optional wave-ordered `shared_w2` poll (`shared_wave_ready[4]`)
//            before slot-0 reads `d_shared_out_`, eliminating
//            `cudaStreamWaitEvent(ev_shared_done_)`!
//   3. `ds41_wormhole_wait_waves_1warp_kernel`:
//        1-warp (1 SM) warp-parallel C2C poll of `peer_wave_rx_flag[0..2][w]`
//        (+ `local_wave_aux_ready_seq[w]` in High-M), checking tail wave `w=3`
//        first so waves `0..2` hit in 1 cycle!
//   4. `ds41_wormhole_unpack_bf16_reduce_kernel`:
//        Wave-aware 0-ULP canonical `((r0+r1)+(r2+r3))` Low-M FP32->FP32/BF16
//        reduction AND High-M 320-col sub-quarter BF16 unpack, CUDA-Graph safe
//        with monotonic `seq` + optional per-wave progressive polling!
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_l2pf_post.cuh"
#include "ds41_wormhole_roce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace ds41::wormhole {

#ifdef __CUDACC__

namespace detail {

__device__ __forceinline__ void wh_ensure_ds_cfg(
    const WormholeControl* __restrict__ ctrl,
    WormholeDevState* __restrict__ ds
) {
    if (ds && ds->direct_mr_enabled == 0xFFFFFFFFu) {
        ds->direct_mr_enabled = ctrl->direct_mr_enabled;
        ds->rsbal_enabled     = ctrl->rsbal_enabled;
        ds->rsbal_min_bytes   = ctrl->rsbal_min_bytes;
        ds->rx_capacity_bytes = ctrl->slots[0].rx_capacity_bytes;
    }
}

__device__ __forceinline__ int64_t wh_globaltimer_ns() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return static_cast<int64_t>(t);
#else
    return static_cast<int64_t>(clock64());
#endif
}

__device__ __forceinline__ uint32_t wh_load_fault_sys(const WormholeControl* __restrict__ ctrl) {
    return ds41::comm::ds41_ld_acq_sys_u32(&ctrl->fault);
}

// Warp-0 parallel Direct-MR send-credit wait (1 NVLink-C2C RTT in steady state).
__device__ __forceinline__ bool wh_wait_send_credit_warp(
    WormholeControl* __restrict__ ctrl,
    WormholeSlot* __restrict__ slot,
    WormholeDevState* __restrict__ ds,
    uint64_t next_seq,
    uint32_t max_spin_iters = 20000000u
) {
    const unsigned lane = threadIdx.x & 31u;
    if (lane == 0u) wh_ensure_ds_cfg(ctrl, ds);
    __syncwarp(0xFFFFFFFFu);

    const uint32_t dmr      = ds ? ds->direct_mr_enabled : ctrl->direct_mr_enabled;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const bool need_credit  = (dmr != 0u) && ((next_seq - init_seq) > static_cast<uint64_t>(kWormholeSlots));
    if (!need_credit) {
        int ok = 1;
        if (lane == 0u) ok = (wh_load_fault_sys(ctrl) == 0u) ? 1 : 0;
        return __shfl_sync(0xFFFFFFFFu, ok, 0) != 0;
    }

    const uint64_t prev_seq = next_seq - static_cast<uint64_t>(kWormholeSlots);
    uint32_t spins = 0u;
    for (;;) {
        int my_ready = 1;
        int my_fault = 0;
        if (lane == 0u) {
            my_ready = ds41::comm::ring_seq_reached(
                ds41::comm::ds41_ld_acq_sys_u64(&slot->send_done_seq), prev_seq) ? 1 : 0;
        } else if (lane == 1u) {
            if ((spins & 15u) == 0u) {
                my_fault = (wh_load_fault_sys(ctrl) != 0u) ? 1 : 0;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, my_fault != 0) != 0u) return false;
        if (__ballot_sync(0xFFFFFFFFu, my_ready != 0) == 0xFFFFFFFFu) return true;
        if (++spins >= max_spin_iters) {
            if (lane == 0u) {
                atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                __threadfence_system();
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        __nanosleep(16u);
    }
}

// Warp-parallel poll for ONE wave `w` of `(slot, target_seq)`:
//   lanes 0..5 check peer_wave_rx_flag[p][w][rail]
//   lane  6    checks local_wave_aux_ready_seq[w] (when require_local_aux)
//   lane  7    checks ctrl->fault
__device__ __forceinline__ bool wh_wait_single_wave_warp(
    WormholeControl* __restrict__ ctrl,
    WormholeSlot* __restrict__ slot,
    int wave,
    uint64_t target_seq,
    bool dual,
    bool require_local_aux,
    uint32_t max_spin_iters = 40000000u
) {
    const unsigned lane = threadIdx.x & 31u;
    uint32_t spins = 0u;
    for (;;) {
        int my_ready = 1;
        int my_fault = 0;
        if (lane < 6u) {
            const uint32_t k    = lane >> 1;
            const uint32_t rail = lane & 1u;
            if (rail == 0u || dual) {
                my_ready = ds41::comm::ring_seq_reached(
                    ds41::comm::ds41_ld_acq_sys_u64(&slot->peer_wave_rx_flag[k][wave][rail].seq),
                    target_seq) ? 1 : 0;
            }
        } else if (lane == 6u) {
            if (require_local_aux) {
                my_ready = ds41::comm::ring_seq_reached(
                    ds41::comm::ds41_ld_acq_sys_u64(&slot->local_wave_aux_ready_seq[wave].seq),
                    target_seq) ? 1 : 0;
            }
        } else if (lane == 7u) {
            if ((spins & 15u) == 0u) {
                my_fault = (wh_load_fault_sys(ctrl) != 0u) ? 1 : 0;
            }
        }

        if (__ballot_sync(0xFFFFFFFFu, my_fault != 0) != 0u) return false;
        if (__ballot_sync(0xFFFFFFFFu, my_ready != 0) == 0xFFFFFFFFu) return true;

        if (++spins >= max_spin_iters) {
            if (lane == 0u) {
                atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                __threadfence_system();
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        const uint32_t ns = (spins < 4096u) ? 16u : ((spins < 16384u) ? 256u : 1024u);
        __nanosleep(ns);
    }
}

__device__ __forceinline__ bool wh_wait_cpu_done_thread0(
    WormholeControl* __restrict__ ctrl,
    WormholeSlot* __restrict__ slot,
    uint64_t target_seq,
    uint32_t max_spin_iters = 40000000u
) {
    uint32_t spins = 0u;
    for (;;) {
        if (wh_load_fault_sys(ctrl) != 0u) return false;
        const uint64_t done = ds41::comm::ds41_ld_acq_sys_u64(&slot->cpu_done_seq);
        if (ds41::comm::ring_seq_reached(done, target_seq)) {
            __threadfence_system();
            const uint32_t st = *reinterpret_cast<const volatile uint32_t*>(&slot->status);
            if (st != ds41::comm::kRingStatusOk) {
                atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                static_cast<unsigned int>(st));
                __threadfence_system();
                return false;
            }
            return wh_load_fault_sys(ctrl) == 0u;
        }
        if (++spins >= max_spin_iters) {
            atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                            static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
            __threadfence_system();
            return false;
        }
        __nanosleep(64u);
    }
}

} // namespace detail

// ============================================================================
// Device Helpers for Wave-Ordered `shared_w2` & `wo_b` Producers
// ============================================================================

// Called by thread 0 of each `shared_w2` CTA after writing wave `wave` of `d_shared_out_`.
// Self-resetting CTA counter + monotonic `shared_wave_ready[wave]` epoch -> CUDA-Graph safe!
__device__ __forceinline__ void wormhole_shared_w2_signal_wave_cta_done(
    WormholeSharedWaveSync* __restrict__ sync,
    int wave,
    uint32_t expected_ctas_per_wave
) {
    __threadfence();
    const uint32_t prev = atomicAdd(&sync->shared_wave_ctas[wave], 1u);
    if (prev + 1u == expected_ctas_per_wave) {
        sync->shared_wave_ctas[wave] = 0u;
        const uint32_t next_ep = sync->shared_wave_ready[wave] + 1u;
        ds41::decode_moe_opt::detail::st_release_gpu_u32(&sync->shared_wave_ready[wave], next_ep);
    }
}

// Called by thread 0 of each `wo_b` CTA after ALL threads in the CTA called
// `__threadfence_system(); __syncthreads();` after writing wave `wave` into `dev_tx_buf`.
// Self-resetting CTA counter + system-scope wave doorbell release (`gpu_wave_ready_seq[wave]`).
template <typename CtrlT, typename DevStateT>
__device__ __forceinline__ void wormhole_wob_signal_wave_cta_done(
    CtrlT* __restrict__ ctrl,
    const DevStateT* __restrict__ ds,
    WormholeSharedWaveSync* __restrict__ sync,
    int wave,
    uint32_t expected_ctas_per_wave = static_cast<uint32_t>(kWormholeWobCtasPerWave)
) {
    if (!ctrl || !ds || !sync || ds->fault_cached != 0u) return;
    __threadfence_system();
    const uint32_t prev = atomicAdd(&sync->wob_wave_done[wave], 1u);
    if (prev + 1u == expected_ctas_per_wave) {
        sync->wob_wave_done[wave] = 0u;
        __threadfence_system();
        ds41::comm::ds41_st_rel_sys_u64(
            &ctrl->slots[ds->active_slot_idx].gpu_wave_ready_seq[wave].seq,
            ds->active_seq);
    }
}

// ============================================================================
// 1. `ds41_wormhole_begin_op_kernel` (`<<<1, 32>>>`, CUDA-Graph Safe)
//    Arms next slot descriptor + checks Direct-MR send credit BEFORE producer
//    `W2` or `wo_b` launches. Can run BEFORE `W1W3` so `W1W3 -> W2` hardware
//    PDL has ZERO intervening kernel!
// ============================================================================
template <bool USE_PDL = false>
__global__ void ds41_wormhole_begin_op_kernel(
    WormholeControl* __restrict__ ctrl,
    WormholeDevState* __restrict__ ds,
    WormholeMode mode,
    uint32_t M,
    uint32_t flags = ds41::comm::kRingFlagDefault,
    uint32_t max_spin_iters = 20000000u
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    if (ds && ds->fault_cached != 0u) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const uint64_t next_seq = (ds ? ds->gpu_seq_counter
                                  : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) + 1ull;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx     = wormhole_slot_index(next_seq, init_seq);
    WormholeSlot* slot      = &ctrl->slots[sidx];

    const bool ok = detail::wh_wait_send_credit_warp(ctrl, slot, ds, next_seq, max_spin_iters);
    if (threadIdx.x == 0) {
        if (!ok) {
            if (ds) ds->fault_cached = 1u;
        } else {
            slot->mode      = mode;
            slot->flags     = flags;
            slot->M         = M;
            slot->H         = static_cast<uint32_t>(kWormholeHiddenSize);
            slot->armed_seq = next_seq;
            ctrl->gpu_seq_counter = next_seq;
            __threadfence_system();
            if (ds) {
                ds->gpu_seq_counter  = next_seq;
                ds->active_seq       = next_seq;
                ds->active_slot_idx  = sidx;
                ds->active_mode      = static_cast<uint32_t>(mode);
                ds->active_M         = M;
                ds->active_H         = static_cast<uint32_t>(kWormholeHiddenSize);
                ds->active_flags     = flags;
                ds->slot_mode[sidx]  = static_cast<uint32_t>(mode);
                ds->slot_M[sidx]     = M;
                ds->slot_flags[sidx] = flags;
                ds->fault_cached     = 0u;
            }
        }
    }
    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 2. `rt_moe_decode_w2_wormhole_p15o_kernel`
//    Wave-outer adaptation of `rt_moe_decode_w2_fast_p13c_kernel`:
//      - Task order: `wave (0..3)` OUTER, `ei (0..n_act-1)` MIDDLE,
//        `nt_in_wave (0..19)` INNER -> strictly ascending `ei` per `(tok, nt)`
//        -> 100% deadlock-free & 0-ULP bit-identical FP32 accumulation!
//      - Zero-copy direct-to-`dev_tx_buf` write in `TX_LAYOUT` (`WAVE_MAJOR`
//        for Low-M `M <= 8`, `WAVE_SUBQ_MAJOR` for High-M `M >= 9`, or
//        `ROW_MAJOR` for reference comparison).
//      - Atomic wave completion doorbell releasing `gpu_wave_ready_seq[wave]`
//        the instant wave `wave` finishes (`~25%, 50%, 75%, 100%` of W2 time!).
//      - Optional wave-ordered `shared_w2` poll (`shared_wave_ready[4]`) before
//        slot-0 reads `shared_out`, eliminating `cudaStreamWaitEvent`!
// ============================================================================
template <
    int K_DIM,
    int M_SUB,
    int N_LOOPS,
    bool FUSE_COMBINE,
    bool USE_PDL,
    bool HALF_M,
    WormholeTxLayout TX_LAYOUT,
    bool SPLIT_TICKET = false,
    typename CtrlT = WormholeControl,
    typename DevStateT = WormholeDevState
>
__global__ __launch_bounds__(128, (M_SUB == 1 ? 4 : 3)) void rt_moe_decode_w2_wormhole_p15o_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ fallback_out_ptr,
    int M,
    int N,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const float* __restrict__ shared_out,
    uint32_t* __restrict__ ticket,
    CtrlT* __restrict__ wh_ctrl = nullptr,
    const DevStateT* __restrict__ wh_ds = nullptr,
    WormholeSharedWaveSync* __restrict__ wave_sync = nullptr,
    bool poll_shared_wave = false,
    int64_t* __restrict__ wave_clock_out = nullptr
) {
    using namespace ds41::decode_moe_opt::detail;
    static_assert(K_DIM == 512 || K_DIM == 576);
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(!HALF_M || M_SUB == 1);
    static_assert(N_LOOPS == 1 || N_LOOPS == 2 || N_LOOPS == 4);

    constexpr int M_TILE         = HALF_M ? 8 : (M_SUB * 16);
    constexpr int N_CTA          = N_LOOPS * 32;
    constexpr int K_BLKS         = K_DIM >> 5;           // 16 or 18
    constexpr int U4_ROW         = K_DIM >> 4;           // 32 or 36
    constexpr int SM_A_STRIDE    = (K_DIM == 512) ? 32 : 40;
    constexpr int SM_B_STRIDE    = K_BLKS + 1;           // 17 or 19
    constexpr int BURST_U4       = 32 * K_BLKS;          // 512 or 576
    constexpr int BURST_ITERS    = (BURST_U4 + 127) / 128; // 4 or 5
    constexpr int W2_ROW_BYTES   = K_DIM >> 1;           // 256 or 288
    constexpr int NTILES_PER_WAVE = kWormholeWaveCols / N_CTA; // 20 for N_CTA=64
    constexpr int NTILES_PER_SUBQ = kWormholeSubQuarterCols / N_CTA; // 5 for N_CTA=64

    static_assert((kWormholeWaveCols % N_CTA) == 0, "Wave cols must divide by N_CTA");
    static_assert(TX_LAYOUT != WormholeTxLayout::WAVE_SUBQ_MAJOR || (kWormholeSubQuarterCols % N_CTA) == 0,
                  "Sub-quarter cols must divide by N_CTA for WAVE_SUBQ_MAJOR");

    const int n_act = *d_num_active;
    if (n_act <= 0 || M <= 0) {
        pdl_wait<USE_PDL>();
        pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int n_ntiles        = (N + N_CTA - 1) / N_CTA;
    const int tasks_per_wave  = n_act * NTILES_PER_WAVE;
    const int total_tasks     = kWormholeNumWaves * tasks_per_wave;
    const uint32_t expected_per_wave = static_cast<uint32_t>(M * NTILES_PER_WAVE);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][SM_A_STRIDE];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][5];
    __shared__ __align__(16) union {
        uint4 smB[32][SM_B_STRIDE];
        float smOut[HALF_M ? 8 : 16][36];
    } smb;
    __shared__               uint32_t smSFB[N_CTA][5];
    __shared__               int32_t  sm_tok[M_TILE];
    __shared__               uint8_t  sm_slot[M_TILE];
    __shared__               int32_t  sm_task;
    __shared__               uint32_t sm_cnt5;

    // Resolve Zero-Copy `tx_out_ptr` (`slot->dev_tx_buf`) ONCE from GPU-HBM `wh_ds`!
    // CRITICAL GB10 SILICON INSIGHT:
    //   `slot 0..4` intermediate RMWs stay 100% inside GPU-HBM L2-hot `l2_combine_buf`
    //   (`fallback_out_ptr`), while `slot == 5` (final expert) writes ONCE straight into
    //   coherent `CU_MEM_HOST_NUMA` `tx_out_ptr[dst_off]`! This eliminates 10/11 (91%) of
    //   C2C coherent RMW traffic (-70 us at M=64!) while preserving 100% zero-copy output!
    float* __restrict__ tx_out_ptr     = fallback_out_ptr;
    float* __restrict__ l2_combine_ptr = fallback_out_ptr;
    uint64_t active_seq  = 0ull;
    uint32_t active_sidx = 0u;
    if (wh_ds != nullptr) {
        if (wh_ds->fault_cached != 0u) {
            pdl_wait<USE_PDL>();
            pdl_launch_dependents<USE_PDL>();
            return;
        }
        active_seq  = wh_ds->active_seq;
        active_sidx = wh_ds->active_slot_idx;
        tx_out_ptr  = reinterpret_cast<float*>(wh_ds->tx_buf[active_sidx]);
    } else if (wh_ctrl != nullptr) {
        active_seq  = *reinterpret_cast<const volatile uint64_t*>(&wh_ctrl->gpu_seq_counter);
        active_sidx = wormhole_slot_index(active_seq, wh_ctrl->initial_seq);
        tx_out_ptr  = reinterpret_cast<float*>(wh_ctrl->slots[active_sidx].dev_tx_buf);
    }
    const bool split_hbm_tx = (l2_combine_ptr != nullptr && l2_combine_ptr != tx_out_ptr);
    if (l2_combine_ptr == nullptr) {
        l2_combine_ptr = tx_out_ptr;
    }

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    bool pdl_waited = false;
    uint32_t waited_shared_wave_mask = 0u;
    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);

    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if constexpr (HALF_M) {
                if (first_iter) {
                    task = static_cast<int>(blockIdx.x);
                    first_iter = 0;
                } else {
                    if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                    __syncthreads();
                    task = sm_task;
                }
            } else {
                if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        // WAVE OUTER, ei MIDDLE, nt_in_wave INNER:
        //   - Wave 0 finishes at ~25% of W2 time, Wave 1 at ~50%, Wave 2 at ~75%!
        //   - Strictly ascending `ei` per `(tok, nt)` -> 100% deadlock-free & 0-ULP!
        const int wave       = task / tasks_per_wave;
        const int rem        = task - wave * tasks_per_wave;
        const int ei         = rem / NTILES_PER_WAVE;
        const int nt_in_wave = rem - ei * NTILES_PER_WAVE;
        const int nt         = wave * NTILES_PER_WAVE + nt_in_wave;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) continue;

        const int subq       = (TX_LAYOUT == WormholeTxLayout::WAVE_SUBQ_MAJOR) ? (nt_in_wave / NTILES_PER_SUBQ) : 0;
        const int nt_in_subq = (TX_LAYOUT == WormholeTxLayout::WAVE_SUBQ_MAJOR) ? (nt_in_wave - subq * NTILES_PER_SUBQ) : 0;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t*  w2_e = w2_ptrs[e];
        const uint8_t*  s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        if (tid < N_CTA) {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k<K_BLKS>(s2_e, o2_e, n_cta_base + tid, N, w0, w1, w2, w3, w4);
            smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
        }

        const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = HALF_M ? 1 : ((m_valid + 15) >> 4);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            if constexpr (FUSE_COMBINE) {
                if (tid < m_valid) {
                    sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                    sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
                }
            }

            auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r = (K_DIM == 512) ? (u >> 4) : ((u * 3641) >> 16);
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + u, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r  = (K_DIM == 512) ? (u >> 4) : ((u * 3641) >> 16);
                        const int kb = u - r * K_BLKS;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
            };

            uint4 wreg[BURST_ITERS];
            issue_nl(0, wreg);
            if constexpr (USE_PDL) {
                if (!pdl_waited) {
                    pdl_wait<true>();
                    pdl_waited = true;
                }
            }

            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
                const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            const int r_end = HALF_M ? 8 : (m_sub_act * 16);
            if (m_valid < r_end) {
                const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / SM_A_STRIDE;
                    const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < r_end) {
                if (tid < m_valid) {
                    const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                    smSFA[tid][0] = load_u32_unaligned(sp + 0);
                    smSFA[tid][1] = load_u32_unaligned(sp + 4);
                    smSFA[tid][2] = load_u32_unaligned(sp + 8);
                    smSFA[tid][3] = load_u32_unaligned(sp + 12);
                    if constexpr (K_BLKS == 18) {
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    } else {
                        smSFA[tid][4] = 0x7F7F7F7Fu;
                    }
                } else {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                    smSFA[tid][4] = 0x7F7F7F7Fu;
                }
            }

            store_nl(wreg);
            __syncthreads();
            if constexpr (FUSE_COMBINE) {
                if (tid < 32) {
                    const unsigned mask5 = __ballot_sync(0xFFFFFFFFu, (tid < m_valid) && (sm_slot[tid] == 5u));
                    if (tid == 0) sm_cnt5 = static_cast<uint32_t>(__popc(mask5));
                }
            }

            uint32_t sfa[M_SUB][5];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int sr = HALF_M ? g : ((t & 1) ? (r0 + 8) : r0);
                    sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                    sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    sfa[ms][4] = smSFA[sr][4];
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                if (nl + 1 < num_nl) issue_nl(nl + 1, wreg);

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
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
                            const int ar = HALF_M ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                            const int ac = kb * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                            if constexpr (HALF_M) { a1 = 0u; a3 = 0u; }
                            mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[ms], d1[ms], d2[ms], d3[ms],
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

                if constexpr (FUSE_COMBINE) {
                    if (nl == 0) {
                        // Wave-ordered `shared_w2` poll BEFORE slot-0 reads `shared_out`:
                        // eliminates `cudaStreamWaitEvent(ev_shared_done_)` and keeps PDL unbroken!
                        if (poll_shared_wave && wave_sync != nullptr && shared_out != nullptr &&
                            ((waited_shared_wave_mask & (1u << wave)) == 0u)) {
                            const bool has_slot0 = (tid < m_valid) && (sm_slot[tid] == 0u);
                            if (__syncthreads_or(has_slot0)) {
                                if (tid == 0) {
                                    const uint32_t target_ep = ld_acquire_gpu_u32(&wave_sync->w2_shared_epoch[wave]) + 1u;
                                    uint32_t backoff = 16u;
                                    while (static_cast<int32_t>(
                                               ld_acquire_gpu_u32(&wave_sync->shared_wave_ready[wave]) - target_ep) < 0) {
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                        __nanosleep(backoff);
                                        if (backoff < 256u) backoff <<= 1;
                                        #endif
                                    }
                                }
                                __syncthreads();
                                waited_shared_wave_mask |= (1u << wave);
                            }
                        }
                    }

                    // For tiny batches (M <= 2, SPLIT_TICKET=true) where all 6 slots collide in a
                    // wave, use per-`nl` nibble-packed ticket to overlap nl=0 & nl=1 MMAs; for M >= 3
                    // (`SPLIT_TICKET=false`), use single-release ticket matching p13c (zero atomic RMW!).
                    if constexpr (SPLIT_TICKET) {
                        if (tid < m_valid) {
                            const int tok = sm_tok[tid];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                            if (slot > 0u) {
                                const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                                const uint32_t shift = static_cast<uint32_t>(nl) << 2;
                                uint32_t backoff = 16u;
                                while (((ld_acquire_gpu_u32(tptr) >> shift) & 0xFu) != slot) {
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                    __nanosleep(backoff);
                                    if (backoff < 256u) backoff <<= 1;
                                    #endif
                                }
                            }
                        }
                    } else if (nl == 0) {
                        if (tid < m_valid) {
                            const int tok = sm_tok[tid];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                            if (slot > 0u) {
                                const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                                uint32_t backoff = 16u;
                                while (ld_acquire_gpu_u32(tptr) != slot) {
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                    __nanosleep(backoff);
                                    if (backoff < 256u) backoff <<= 1;
                                    #endif
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = HALF_M ? m_valid : min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    if constexpr (!HALF_M) {
                        smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                        smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    }
                    __syncthreads();
                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        if constexpr (!FUSE_COMBINE) {
                            float4* dst = reinterpret_cast<float4*>(
                                tx_out_ptr + static_cast<size_t>(p0 + m_off + ms * 16 + ep_r) * N + n_tile + ep_sub * 4);
                            st_f4_pol(dst, ov, el);
                        } else {
                            const int mr        = ms * 16 + ep_r;
                            const int tok       = sm_tok[mr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                            const int col       = n_tile + ep_sub * 4;
                            const size_t sh_off = static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(col);
                            auto calc_tx_off = [&]() -> size_t {
                                if constexpr (TX_LAYOUT == WormholeTxLayout::WAVE_MAJOR) {
                                    const int c_in_w = nt_in_wave * N_CTA + nl * 32 + ep_sub * 4;
                                    return static_cast<size_t>(wave) * static_cast<size_t>(M) * kWormholeWaveCols +
                                           static_cast<size_t>(tok) * kWormholeWaveCols +
                                           static_cast<size_t>(c_in_w);
                                } else if constexpr (TX_LAYOUT == WormholeTxLayout::WAVE_SUBQ_MAJOR) {
                                    const int c_in_q = nt_in_subq * N_CTA + nl * 32 + ep_sub * 4;
                                    return static_cast<size_t>(wave * 4 + subq) * static_cast<size_t>(M) * kWormholeSubQuarterCols +
                                           static_cast<size_t>(tok) * kWormholeSubQuarterCols +
                                           static_cast<size_t>(c_in_q);
                                } else {
                                    return sh_off;
                                }
                            };

                            const size_t l2_off = split_hbm_tx ? sh_off : calc_tx_off();
                            float4* l2_ptr = reinterpret_cast<float4*>(l2_combine_ptr + l2_off);
                            float4 acc;
                            if (slot == 0u) {
                                acc = (shared_out != nullptr)
                                    ? __ldg(reinterpret_cast<const float4*>(shared_out + sh_off))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            } else {
                                // On slot==5, evict_first frees the scratch L2 line immediately!
                                acc = ld_f4_cg_pol(l2_ptr, (slot == 5u && split_hbm_tx) ? ef : el);
                            }
                            acc.x = __fadd_rn(acc.x, ov.x);
                            acc.y = __fadd_rn(acc.y, ov.y);
                            acc.z = __fadd_rn(acc.z, ov.z);
                            acc.w = __fadd_rn(acc.w, ov.w);

                            if (slot == 5u) {
                                const size_t tx_off = split_hbm_tx ? calc_tx_off() : l2_off;
                                float4* tx_dst = reinterpret_cast<float4*>(tx_out_ptr + tx_off);
                                st_f4_cg_pol(tx_dst, acc, ef);
                            } else {
                                st_f4_cg_pol(l2_ptr, acc, el);
                            }
                        }
                    }
                }

                // SPLIT_TICKET (M <= 2): immediately release this `nl` sub-tile's nibble ticket!
                if constexpr (FUSE_COMBINE && SPLIT_TICKET) {
                    __syncthreads();
                    __threadfence();
                    if (tid < m_valid) {
                        const int tok       = sm_tok[tid];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                        uint32_t* tptr      = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                        const uint32_t shift = static_cast<uint32_t>(nl) << 2;
                        if (slot < 5u) {
                            atomicAdd(tptr, 1u << shift);
                        } else {
                            atomicAnd(tptr, ~(0xFu << shift));
                        }
                    }
                }

                if (nl + 1 < num_nl) {
                    __syncthreads();
                    store_nl(wreg);
                    __syncthreads();
                }
            }

            if constexpr (FUSE_COMBINE) {
                const uint32_t cnt5 = sm_cnt5;
                if (cnt5 > 0u && wh_ctrl != nullptr) {
                    // Formal PTX .sys causality: EVERY thread that wrote slot==5 to CU_MEM_HOST_NUMA
                    // flushes to system scope BEFORE thread 0 increments w2_wave_done[wave]!
                    __threadfence_system();
                    __syncthreads();
                } else if constexpr (!SPLIT_TICKET) {
                    __syncthreads();
                    __threadfence();
                }

                if constexpr (!SPLIT_TICKET) {
                    if (tid < m_valid) {
                        const int tok = sm_tok[tid];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                        uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                        if (slot < 5u) {
                            st_release_gpu_u32(tptr, slot + 1u);
                        } else {
                            *tptr = 0u;
                        }
                    }
                }

                if (tid == 0 && cnt5 > 0u && wave_sync != nullptr) {
                    const uint32_t prev = atomicAdd(&wave_sync->w2_wave_done[wave], cnt5);
                    if (prev + cnt5 == expected_per_wave) {
                        wave_sync->w2_wave_done[wave] = 0u;
                        if (poll_shared_wave && shared_out != nullptr) {
                            const uint32_t next_ep = ld_acquire_gpu_u32(&wave_sync->w2_shared_epoch[wave]) + 1u;
                            st_release_gpu_u32(&wave_sync->w2_shared_epoch[wave], next_ep);
                        }
                        if (wave_clock_out != nullptr) {
                            wave_clock_out[wave] = ds41::wormhole::detail::wh_globaltimer_ns();
                        }
                        if (wh_ctrl != nullptr) {
                            __threadfence_system();
                            ds41::comm::ds41_st_rel_sys_u64(
                                &wh_ctrl->slots[active_sidx].gpu_wave_ready_seq[wave].seq,
                                active_seq);
                        }
                    }
                }
            }

            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }

    if constexpr (USE_PDL) {
        if (!pdl_waited) pdl_wait<true>();
        pdl_launch_dependents<true>();
    }
}

// Clean drop-in launch helper mirroring `launch_decode_w2_fused_combine_p13c`. Widths 512 and 576 only:
// at any other width it launches nothing and returns cudaErrorInvalidValue.
template <WormholeTxLayout TX_LAYOUT, typename CtrlT = WormholeControl, typename DevStateT = WormholeDevState>
inline cudaError_t launch_decode_w2_wormhole_p15o(
    const uint8_t* d_act_fp8, const uint8_t* d_act_scale,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    const int32_t* d_expert_rows, const uint8_t* d_pair_slot, const float* d_shared_out,
    float* d_fallback_moe_out, uint32_t* d_ticket, uint32_t* d_work_ctr,
    int M, int K, int N, int sm_count,
    cudaStream_t stream,
    CtrlT* wh_ctrl = nullptr,
    const DevStateT* wh_ds = nullptr,
    WormholeSharedWaveSync* wave_sync = nullptr,
    bool poll_shared_wave = false,
    int64_t* wave_clock_out = nullptr,
    int pdl_override = -1
) {
    if (!ds41::moe_w2::wormhole_width(K)) return cudaErrorInvalidValue;
    const int max_active = (M * ds41::kTopK < ds41::kNumRoutedExperts) ? (M * ds41::kTopK) : ds41::kNumRoutedExperts;
    const int ntiles     = (N + 63) / 64;
    const int wave_tasks = max_active * kWormholeW2NTilesPerWave;
    const bool use_pdl   = ds41::decode_moe_opt::decode_pdl_enabled(M, pdl_override);

    auto dispatch_k = [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        if (M <= 2) {
            const int target_cap = (wave_tasks < sm_count * 4)
                ? ((wave_tasks > sm_count * 2) ? wave_tasks : (sm_count * 2))
                : (sm_count * 4);
            const int grid = (max_active * ntiles < target_cap) ? (max_active * ntiles) : target_cap;
            if (use_pdl) {
                ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(grid), dim3(128), 0, stream,
                    rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, true, true, TX_LAYOUT, true, CtrlT, DevStateT>,
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            } else {
                rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, false, true, TX_LAYOUT, true, CtrlT, DevStateT><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            }
        } else if (M <= 8) {
            const int grid = (max_active * ntiles < sm_count * 4) ? (max_active * ntiles) : (sm_count * 4);
            if (use_pdl) {
                ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(grid), dim3(128), 0, stream,
                    rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, true, true, TX_LAYOUT, false, CtrlT, DevStateT>,
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            } else {
                rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, false, true, TX_LAYOUT, false, CtrlT, DevStateT><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            }
        } else if (M <= ds41::decode_moe_opt::kPdlMaxM) {
            const int grid = (max_active * ntiles < sm_count * 4) ? (max_active * ntiles) : (sm_count * 4);
            if (use_pdl) {
                ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
                    dim3(grid), dim3(128), 0, stream,
                    rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, true, false, TX_LAYOUT, false, CtrlT, DevStateT>,
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            } else {
                rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, false, false, TX_LAYOUT, false, CtrlT, DevStateT><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
            }
        } else if (M <= 48) {
            const int grid = (max_active * ntiles < sm_count * 4) ? (max_active * ntiles) : (sm_count * 4);
            rt_moe_decode_w2_wormhole_p15o_kernel<KD, 1, 2, true, false, false, TX_LAYOUT, false, CtrlT, DevStateT><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
        } else {
            const int grid = (max_active * ntiles < sm_count * 3) ? (max_active * ntiles) : (sm_count * 3);
            rt_moe_decode_w2_wormhole_p15o_kernel<KD, 2, 2, true, false, false, TX_LAYOUT, false, CtrlT, DevStateT><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_fallback_moe_out, M, N, d_work_ctr,
                d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                wh_ctrl, wh_ds, wave_sync, poll_shared_wave, wave_clock_out);
        }
    };
    if (K == 576) dispatch_k(std::integral_constant<int, 576>{});
    else if (K == 512) dispatch_k(std::integral_constant<int, 512>{});
    return cudaPeekAtLastError();
}

// ============================================================================
// 3. `ds41_wormhole_wait_waves_1warp_kernel` (`<<<1, 32>>>`, 1 SM, 0 C2C Storm)
//    Polls tail wave `w = 3` FIRST, then verifies `w = 2, 1, 0` (already landed
//    -> 1-cycle coherent hit!). 100% CUDA-Graph safe with monotonic `seq_lag`.
// ============================================================================
template <bool USE_PDL = false>
__global__ void ds41_wormhole_wait_waves_1warp_kernel(
    WormholeControl* __restrict__ ctrl,
    WormholeDevState* __restrict__ ds,
    uint64_t seq_lag = 0ull,
    uint32_t max_spin_iters = 40000000u
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    if (ds && ds->fault_cached != 0u) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }
    if (threadIdx.x == 0) detail::wh_ensure_ds_cfg(ctrl, ds);
    __syncwarp(0xFFFFFFFFu);

    const uint64_t seq      = (ds ? ds->gpu_seq_counter
                                  : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx     = wormhole_slot_index(seq, init_seq);
    WormholeSlot* slot      = &ctrl->slots[sidx];
    const bool direct_mr    = ((ds ? ds->direct_mr_enabled : ctrl->direct_mr_enabled) != 0u);

    bool ok = true;
    if (direct_mr) {
        const WormholeMode mode = static_cast<WormholeMode>(ds ? ds->slot_mode[sidx] : static_cast<uint32_t>(slot->mode));
        const uint32_t M        = ds ? ds->slot_M[sidx] : slot->M;
        const uint32_t sflags   = ds ? ds->slot_flags[sidx] : slot->flags;
        const bool rsbal_on     = ((ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u);
        const size_t rsbal_min  = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
        const bool is_high_m    = (mode == WormholeMode::HIGH_M_RS_F32_AG_BF16);
        const size_t wire_bytes = is_high_m
            ? wormhole_subq_bf16_bytes(static_cast<int>(M))
            : wormhole_wave_bytes_low_m(static_cast<int>(M));
        const bool dual = ds41::comm::ring_use_dual_rail(wire_bytes, sflags, rsbal_on, rsbal_min);

        // Poll Wave 3 (tail) FIRST, then Waves 2, 1, 0
        #pragma unroll
        for (int wi = 0; wi < kWormholeNumWaves; ++wi) {
            const int w = 3 - wi;
            if (!detail::wh_wait_single_wave_warp(ctrl, slot, w, seq, dual, is_high_m, max_spin_iters)) {
                ok = false;
                break;
            }
        }
    } else {
        int done_ok = 0;
        if (threadIdx.x == 0) {
            done_ok = detail::wh_wait_cpu_done_thread0(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        }
        ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
    }

    if (threadIdx.x == 0 && ds) {
        ds->fault_cached = ok ? 0u : 1u;
    }
    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 4. `ds41_wormhole_unpack_bf16_reduce_kernel`
//    Wave-aware 0-ULP canonical `((r0+r1)+(r2+r3))` reduction (Low-M) AND
//    320-col symmetric sub-quarter BF16 unpack (High-M) into row-major
//    `[M, 5120]` `out_bf16` / `out_f32`!
//      - Grid: `dim3(ctas_per_wave, 4)` (`blockIdx.y == wave in 0..3`)
//      - Block: `dim3(256)`
//      - CUDA-Graph safe with monotonic `seq = ds->gpu_seq_counter - seq_lag`!
//      - When `POLL_PER_WAVE == true`, each wave's CTAs poll ONLY their own
//        wave `w` flag so waves `0..2` unpack progressively before wave 3 lands!
// ============================================================================
template <bool USE_PDL = false, bool POLL_PER_WAVE = false>
__global__ __launch_bounds__(256, 2) void ds41_wormhole_unpack_bf16_reduce_kernel(
    WormholeControl* __restrict__ ctrl,
    const WormholeDevState* __restrict__ ds,
    __nv_bfloat16* __restrict__ out_bf16, // [M, 5120] row-major (nullable if out_f32 != nullptr)
    float* __restrict__ out_f32,          // [M, 5120] row-major (nullable if out_bf16 != nullptr)
    uint64_t seq_lag = 0ull,
    uint32_t max_spin_iters = 40000000u
) {
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    const int wave = static_cast<int>(blockIdx.y);
    if (wave < 0 || wave >= kWormholeNumWaves) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    int self_rank = 0;
    uint32_t sidx = 0u;
    uint64_t seq  = 0ull;
    WormholeMode mode = WormholeMode::DISABLED;
    int M = 0;
    const uint8_t* tx_p  = nullptr;
    const uint8_t* aux_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds != nullptr) {
        if (ds->fault_cached != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = ds->gpu_seq_counter - seq_lag;
        sidx      = wormhole_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        mode      = static_cast<WormholeMode>(ds->slot_mode[sidx]);
        M         = static_cast<int>(ds->slot_M[sidx]);
        tx_p      = ds->tx_buf[sidx];
        aux_p     = ds->aux_buf[sidx];
        rx0_p     = ds->rx_buf[sidx][0];
        rx1_p     = ds->rx_buf[sidx][1];
        rx2_p     = ds->rx_buf[sidx][2];
    } else if (ctrl != nullptr) {
        if (detail::wh_load_fault_sys(ctrl) != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        sidx      = wormhole_slot_index(seq, ctrl->initial_seq);
        const WormholeSlot* sl = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        mode      = sl->mode;
        M         = static_cast<int>(sl->M);
        tx_p      = sl->dev_tx_buf;
        aux_p     = sl->dev_aux_buf;
        rx0_p     = sl->dev_rx_buf[0];
        rx1_p     = sl->dev_rx_buf[1];
        rx2_p     = sl->dev_rx_buf[2];
    } else {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if (M <= 0 || mode == WormholeMode::DISABLED) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if constexpr (POLL_PER_WAVE) {
        __shared__ int sm_wave_ok;
        if (threadIdx.x < 32 && ctrl != nullptr) {
            WormholeSlot* sl = &ctrl->slots[sidx];
            const bool direct_mr = ((ds ? ds->direct_mr_enabled : ctrl->direct_mr_enabled) != 0u);
            bool ok = true;
            if (direct_mr) {
                const uint32_t sflags  = ds ? ds->slot_flags[sidx] : sl->flags;
                const bool rsbal_on    = ((ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u);
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const bool is_high_m   = (mode == WormholeMode::HIGH_M_RS_F32_AG_BF16);
                const size_t wbytes    = is_high_m ? wormhole_subq_bf16_bytes(M) : wormhole_wave_bytes_low_m(M);
                const bool dual        = ds41::comm::ring_use_dual_rail(wbytes, sflags, rsbal_on, rsbal_min);
                ok = detail::wh_wait_single_wave_warp(ctrl, sl, wave, seq, dual, is_high_m, max_spin_iters);
            } else {
                int done_ok = 0;
                if (threadIdx.x == 0) {
                    done_ok = detail::wh_wait_cpu_done_thread0(ctrl, sl, seq, max_spin_iters) ? 1 : 0;
                }
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (threadIdx.x == 0) sm_wave_ok = ok ? 1 : 0;
        }
        __syncthreads();
        if (ctrl != nullptr && !sm_wave_ok) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
    }

    const int tid_in_wave    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride_in_wave = static_cast<int>(gridDim.x * blockDim.x);

    if (mode == WormholeMode::LOW_M_1HOP_AR) {
        // Canonical 4-rank FP32 reduction: ((r0 + r1) + (r2 + r3)) via 128-bit `__ldcv`!
        const float* tx  = reinterpret_cast<const float*>(tx_p);
        const float* rx0 = reinterpret_cast<const float*>(rx0_p);
        const float* rx1 = reinterpret_cast<const float*>(rx1_p);
        const float* rx2 = reinterpret_cast<const float*>(rx2_p);
        const float *r0, *r1, *r2, *r3;
        if (self_rank == 0)      { r0 = tx;  r1 = rx0; r2 = rx1; r3 = rx2; }
        else if (self_rank == 1) { r0 = rx0; r1 = tx;  r2 = rx2; r3 = rx1; }
        else if (self_rank == 2) { r0 = rx1; r1 = rx2; r2 = tx;  r3 = rx0; }
        else                     { r0 = rx2; r1 = rx1; r2 = rx0; r3 = tx;  }

        constexpr int kVec4PerRowWave = kWormholeWaveCols / 4; // 320
        const int total_v4 = M * kVec4PerRowWave;
        const size_t wave_v4_base = static_cast<size_t>(wave) * static_cast<size_t>(total_v4);

        const float4* r0v = reinterpret_cast<const float4*>(r0) + wave_v4_base;
        const float4* r1v = reinterpret_cast<const float4*>(r1) + wave_v4_base;
        const float4* r2v = reinterpret_cast<const float4*>(r2) + wave_v4_base;
        const float4* r3v = reinterpret_cast<const float4*>(r3) + wave_v4_base;

        for (int idx = tid_in_wave; idx < total_v4; idx += stride_in_wave) {
            const int tok    = idx / kVec4PerRowWave;
            const int c4_w   = idx - tok * kVec4PerRowWave;
            const int dst_v4 = tok * (kWormholeHiddenSize / 4) + wave * kVec4PerRowWave + c4_w;

            const float4 v0 = __ldcv(r0v + idx);
            const float4 v1 = __ldcv(r1v + idx);
            const float4 v2 = __ldcv(r2v + idx);
            const float4 v3 = __ldcv(r3v + idx);

            float4 s;
            s.x = __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x));
            s.y = __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y));
            s.z = __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z));
            s.w = __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w));

            if (out_f32) {
                reinterpret_cast<float4*>(out_f32)[dst_v4] = s;
            }
            if (out_bf16) {
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(s.x, s.y);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(s.z, s.w);
                uint2 pk{};
                pk.x = *reinterpret_cast<const uint32_t*>(&b01);
                pk.y = *reinterpret_cast<const uint32_t*>(&b23);
                reinterpret_cast<uint2*>(out_bf16)[dst_v4] = pk;
            }
        }
    } else if (mode == WormholeMode::HIGH_M_RS_F32_AG_BF16) {
        // Symmetric 320-col sub-quarter BF16 unpack via 128-bit `__ldcv` (8 BF16s/load)!
        const uint16_t* aux = reinterpret_cast<const uint16_t*>(aux_p);
        const uint16_t* rx0 = reinterpret_cast<const uint16_t*>(rx0_p);
        const uint16_t* rx1 = reinterpret_cast<const uint16_t*>(rx1_p);
        const uint16_t* rx2 = reinterpret_cast<const uint16_t*>(rx2_p);
        const uint16_t *q0, *q1, *q2, *q3;
        if (self_rank == 0)      { q0 = aux; q1 = rx0; q2 = rx1; q3 = rx2; }
        else if (self_rank == 1) { q0 = rx0; q1 = aux; q2 = rx2; q3 = rx1; }
        else if (self_rank == 2) { q0 = rx1; q1 = rx2; q2 = aux; q3 = rx0; }
        else                     { q0 = rx2; q1 = rx1; q2 = rx0; q3 = aux; }

        constexpr int kVec8PerRowSubQ = kWormholeSubQuarterCols / 8; // 40
        constexpr int kVec8PerRowWave = kWormholeWaveCols / 8;       // 160
        const int total_v8 = M * kVec8PerRowWave;
        const size_t wave_subq_v8_base = static_cast<size_t>(wave) * static_cast<size_t>(M * kVec8PerRowSubQ);

        for (int idx = tid_in_wave; idx < total_v8; idx += stride_in_wave) {
            const int tok    = idx / kVec8PerRowWave;
            const int c8_w   = idx - tok * kVec8PerRowWave;
            const int owner  = c8_w / kVec8PerRowSubQ; // 0..3
            const int c8_q   = c8_w - owner * kVec8PerRowSubQ;
            const size_t src_v8 = wave_subq_v8_base + static_cast<size_t>(tok) * kVec8PerRowSubQ + static_cast<size_t>(c8_q);

            const uint16_t* src_buf = (owner == 0) ? q0 : ((owner == 1) ? q1 : ((owner == 2) ? q2 : q3));
            const uint4 bv = __ldcv(reinterpret_cast<const uint4*>(src_buf) + src_v8);

            const int dst_v8 = tok * (kWormholeHiddenSize / 8) + wave * kVec8PerRowWave + c8_w;
            if (out_bf16) {
                reinterpret_cast<uint4*>(out_bf16)[dst_v8] = bv;
            }
            if (out_f32) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
                float4* df4 = reinterpret_cast<float4*>(out_f32) + static_cast<size_t>(dst_v8) * 2u;
                df4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                df4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }

    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

// Convenience launcher for Wait + Unpack/Reduce
inline void launch_wormhole_wait_and_unpack(
    WormholeControl* ctrl,
    WormholeDevState* ds,
    __nv_bfloat16* out_bf16,
    float* out_f32,
    int M,
    cudaStream_t stream,
    uint64_t seq_lag = 0ull,
    bool use_pdl = false
) {
    const int ctas_per_wave = (M <= 2) ? 2 : ((M <= 8) ? 4 : ((M <= 32) ? 8 : 12));
    if (use_pdl) {
        ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(1), dim3(32), 0, stream,
            ds41_wormhole_wait_waves_1warp_kernel<true>,
            ctrl, ds, seq_lag, 40000000u);
        ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(ctas_per_wave, kWormholeNumWaves), dim3(256), 0, stream,
            ds41_wormhole_unpack_bf16_reduce_kernel<true, false>,
            ctrl, ds, out_bf16, out_f32, seq_lag, 40000000u);
    } else {
        ds41_wormhole_wait_waves_1warp_kernel<false><<<1, 32, 0, stream>>>(
            ctrl, ds, seq_lag, 40000000u);
        ds41_wormhole_unpack_bf16_reduce_kernel<false, false><<<dim3(ctas_per_wave, kWormholeNumWaves), 256, 0, stream>>>(
            ctrl, ds, out_bf16, out_f32, seq_lag, 40000000u);
    }
}

// ============================================================================
// Pass 15Q: Unified GpuDirectRingControl / GpuRingDevState Wormhole Kernels
//   Executes 4-Wave Cut-Through RoCE natively over the existing Direct-MR slab
//   & GpuDirectRingProxy (zero extra MRs, zero extra QPs, 100% CUDA-Graph safe!).
// ============================================================================

namespace detail {

__device__ __forceinline__ bool ring_wh_wait_single_wave_warp(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuDirectRingSlot* __restrict__ slot,
    int wave,
    uint64_t target_seq,
    bool dual,
    bool require_local_aux,
    uint32_t max_spin_iters = 40000000u
) {
    const unsigned lane = threadIdx.x & 31u;
    uint32_t spins = 0u;
    for (;;) {
        int my_ready = 1;
        int my_fault = 0;
        if (lane < 6u) {
            const uint32_t k    = lane >> 1;
            const uint32_t rail = lane & 1u;
            if (rail == 0u || dual) {
                my_ready = ds41::comm::ring_seq_reached(
                    ds41::comm::ds41_ld_acq_sys_u64(&slot->peer_wave_rx_flag[k][wave][rail].seq),
                    target_seq) ? 1 : 0;
            }
        } else if (lane == 6u) {
            if (require_local_aux) {
                my_ready = ds41::comm::ring_seq_reached(
                    ds41::comm::ds41_ld_acq_sys_u64(&slot->local_wave_aux_ready_seq[wave].seq),
                    target_seq) ? 1 : 0;
            }
        } else if (lane == 7u) {
            if ((spins & 15u) == 0u) {
                my_fault = (ds41::comm::ds41_ring_load_fault_device(ctrl) != 0u) ? 1 : 0;
            }
        }

        if (__ballot_sync(0xFFFFFFFFu, my_fault != 0) != 0u) return false;
        if (__ballot_sync(0xFFFFFFFFu, my_ready != 0) == 0xFFFFFFFFu) return true;

        if (++spins >= max_spin_iters) {
            if (lane == 0u) {
                atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                __threadfence_system();
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        const uint32_t ns = (spins < 4096u) ? 16u : ((spins < 16384u) ? 256u : 1024u);
        __nanosleep(ns);
    }
}

} // namespace detail

template <bool USE_PDL = false>
__global__ void ds41_ring_wormhole_begin_op_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    ds41::comm::GpuDirectRingOp op,
    uint32_t M,
    uint32_t flags = ds41::comm::kRingFlagDefault,
    uint32_t max_spin_iters = 20000000u
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    if (ds && ds->fault_cached != 0u) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const uint64_t next_seq = (ds ? ds->gpu_seq_counter
                                  : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) + 1ull;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx     = ds41::comm::ring_slot_index(next_seq, init_seq);
    ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];

    const bool ok = ds41::comm::ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq, max_spin_iters);
    if (threadIdx.x == 0) {
        if (!ok) {
            if (ds) ds->fault_cached = 1u;
        } else {
            slot->op          = op;
            slot->flags       = flags;
            slot->elem_count  = static_cast<uint64_t>(M) * static_cast<uint64_t>(kWormholeHiddenSize);
            slot->dtype_bytes = static_cast<uint32_t>(sizeof(float));
            slot->reserved0   = M;
            ctrl->gpu_seq_counter = next_seq;
            if (ds) {
                ds->gpu_seq_counter  = next_seq;
                ds->active_seq       = next_seq;
                ds->active_slot_idx  = sidx;
                ds->active_op        = static_cast<uint32_t>(op);
                ds->active_M         = M;
                ds->slot_op[sidx]    = static_cast<uint32_t>(op);
                ds->slot_flags[sidx] = flags;
                ds->slot_M[sidx]     = M;
                ds->fault_cached     = 0u;
            }
            __threadfence_system();
            // Wake GpuDirectRingProxy immediately into its 4-wave polling loop!
            ds41::comm::ds41_st_rel_sys_u64(&slot->gpu_ready_seq, next_seq);
        }
    }
    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ void ds41_ring_wormhole_wait_waves_1warp_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag = 0ull,
    uint32_t max_spin_iters = 40000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    if (blockIdx.x != 0) return;
    const unsigned int tid = threadIdx.x;
    __shared__ uint32_t s_wait_done;
    if (tid == 0u) s_wait_done = 0u;
    if (blockDim.x > 32u) __syncthreads();

    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    if (tid < 32u) {
        bool ok = true;
        if (ds && ds->fault_cached != 0u) {
            ok = false;
        } else {
            if (tid == 0u) ds41::comm::ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);

            const uint64_t seq      = (ds ? ds->gpu_seq_counter
                                          : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx     = ds41::comm::ring_slot_index(seq, init_seq);
            ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const ds41::comm::GpuDirectRingOp op = ds
                ? static_cast<ds41::comm::GpuDirectRingOp>(ds->slot_op[sidx])
                : slot->op;
            const uint32_t M = ds ? ds->slot_M[sidx] : slot->reserved0;
            const bool direct_ok = ds
                ? ds41::comm::ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, static_cast<uint64_t>(M) * kWormholeHiddenSize)
                : ds41::comm::ring_slot_uses_direct_peer_flags(ctrl, slot);

            if (direct_ok) {
                const uint32_t sflags   = ds ? ds->slot_flags[sidx] : slot->flags;
                const bool rsbal_on     = ((ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u);
                const size_t rsbal_min  = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const bool is_high_m    = (op == ds41::comm::GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16);
                const size_t wire_bytes = is_high_m
                    ? wormhole_subq_bf16_bytes(static_cast<int>(M))
                    : wormhole_wave_bytes_low_m(static_cast<int>(M));
                const bool dual = ds41::comm::ring_use_dual_rail(wire_bytes, sflags, rsbal_on, rsbal_min);

                // Poll tail wave w=3 FIRST, then waves 2, 1, 0 (already landed -> 1-cycle hit!)
                #pragma unroll
                for (int wi = 0; wi < kWormholeNumWaves; ++wi) {
                    const int w = 3 - wi;
                    if (!detail::ring_wh_wait_single_wave_warp(ctrl, slot, w, seq, dual, is_high_m, max_spin_iters)) {
                        ok = false;
                        break;
                    }
                }
            } else {
                int done_ok = 0;
                if (tid == 0u) {
                    done_ok = ds41::comm::ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                }
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (tid == 0u && ds) {
                ds->fault_cached = ok ? 0u : 1u;
            }
        }
        if (tid == 0u && blockDim.x > 32u) {
            ds41::comm::ds41_ring_cta_flag_store(&s_wait_done, 1u);
        }
    } else if (pf_ptr0 != nullptr || pf_ptr1 != nullptr) {
        ds41::comm::ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }

    if (blockDim.x > 32u) __syncthreads();
    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

template <bool USE_PDL = false>
__global__ __launch_bounds__(256, 2) void ds41_ring_wormhole_unpack_reduce_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    uint64_t seq_lag = 0ull
) {
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    const int wave = static_cast<int>(blockIdx.y);
    if (wave < 0 || wave >= kWormholeNumWaves) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    int self_rank = 0;
    uint32_t sidx = 0u;
    uint64_t seq  = 0ull;
    ds41::comm::GpuDirectRingOp op = ds41::comm::GpuDirectRingOp::NONE;
    int M = 0;
    const uint8_t* tx_p  = nullptr;
    const uint8_t* aux_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds != nullptr) {
        if (ds->fault_cached != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = ds->gpu_seq_counter - seq_lag;
        sidx      = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        op        = static_cast<ds41::comm::GpuDirectRingOp>(ds->slot_op[sidx]);
        M         = static_cast<int>(ds->slot_M[sidx]);
        tx_p      = ds->tx_buf[sidx];
        aux_p     = ds->aux_buf[sidx];
        rx0_p     = ds->rx_buf[sidx][0];
        rx1_p     = ds->rx_buf[sidx][1];
        rx2_p     = ds->rx_buf[sidx][2];
    } else if (ctrl != nullptr) {
        if (ds41::comm::ds41_ld_acq_sys_u32(&ctrl->fault) != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        sidx      = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* sl = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        op        = sl->op;
        M         = static_cast<int>(sl->reserved0);
        tx_p      = sl->dev_tx_buf;
        aux_p     = sl->dev_aux_buf;
        rx0_p     = sl->dev_rx_buf[0];
        rx1_p     = sl->dev_rx_buf[1];
        rx2_p     = sl->dev_rx_buf[2];
    } else {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if (M <= 0) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const int tid_in_wave    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride_in_wave = static_cast<int>(gridDim.x * blockDim.x);

    if (op == ds41::comm::GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR) {
        const float* tx  = reinterpret_cast<const float*>(tx_p);
        const float* rx0 = reinterpret_cast<const float*>(rx0_p);
        const float* rx1 = reinterpret_cast<const float*>(rx1_p);
        const float* rx2 = reinterpret_cast<const float*>(rx2_p);
        const float *r0, *r1, *r2, *r3;
        if (self_rank == 0)      { r0 = tx;  r1 = rx0; r2 = rx1; r3 = rx2; }
        else if (self_rank == 1) { r0 = rx0; r1 = tx;  r2 = rx2; r3 = rx1; }
        else if (self_rank == 2) { r0 = rx1; r1 = rx2; r2 = tx;  r3 = rx0; }
        else                     { r0 = rx2; r1 = rx1; r2 = rx0; r3 = tx;  }

        constexpr int kVec4PerRowWave = kWormholeWaveCols / 4; // 320
        const int total_v4 = M * kVec4PerRowWave;
        const size_t wave_v4_base = static_cast<size_t>(wave) * static_cast<size_t>(total_v4);

        const float4* r0v = reinterpret_cast<const float4*>(r0) + wave_v4_base;
        const float4* r1v = reinterpret_cast<const float4*>(r1) + wave_v4_base;
        const float4* r2v = reinterpret_cast<const float4*>(r2) + wave_v4_base;
        const float4* r3v = reinterpret_cast<const float4*>(r3) + wave_v4_base;

        for (int idx = tid_in_wave; idx < total_v4; idx += stride_in_wave) {
            const int tok    = idx / kVec4PerRowWave;
            const int c4_w   = idx - tok * kVec4PerRowWave;
            const int dst_v4 = tok * (kWormholeHiddenSize / 4) + wave * kVec4PerRowWave + c4_w;

            const float4 v0 = __ldcv(r0v + idx);
            const float4 v1 = __ldcv(r1v + idx);
            const float4 v2 = __ldcv(r2v + idx);
            const float4 v3 = __ldcv(r3v + idx);

            float4 s;
            s.x = __fadd_rn(__fadd_rn(v0.x, v1.x), __fadd_rn(v2.x, v3.x));
            s.y = __fadd_rn(__fadd_rn(v0.y, v1.y), __fadd_rn(v2.y, v3.y));
            s.z = __fadd_rn(__fadd_rn(v0.z, v1.z), __fadd_rn(v2.z, v3.z));
            s.w = __fadd_rn(__fadd_rn(v0.w, v1.w), __fadd_rn(v2.w, v3.w));

            if (out_f32) {
                reinterpret_cast<float4*>(out_f32)[dst_v4] = s;
            }
            if (out_bf16) {
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(s.x, s.y);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(s.z, s.w);
                uint2 pk{};
                pk.x = *reinterpret_cast<const uint32_t*>(&b01);
                pk.y = *reinterpret_cast<const uint32_t*>(&b23);
                reinterpret_cast<uint2*>(out_bf16)[dst_v4] = pk;
            }
        }
    } else if (op == ds41::comm::GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16) {
        const uint16_t* aux = reinterpret_cast<const uint16_t*>(aux_p);
        const uint16_t* rx0 = reinterpret_cast<const uint16_t*>(rx0_p);
        const uint16_t* rx1 = reinterpret_cast<const uint16_t*>(rx1_p);
        const uint16_t* rx2 = reinterpret_cast<const uint16_t*>(rx2_p);
        const uint16_t *q0, *q1, *q2, *q3;
        if (self_rank == 0)      { q0 = aux; q1 = rx0; q2 = rx1; q3 = rx2; }
        else if (self_rank == 1) { q0 = rx0; q1 = aux; q2 = rx2; q3 = rx1; }
        else if (self_rank == 2) { q0 = rx1; q1 = rx2; q2 = aux; q3 = rx0; }
        else                     { q0 = rx2; q1 = rx1; q2 = rx0; q3 = aux; }

        constexpr int kVec8PerRowSubQ = kWormholeSubQuarterCols / 8; // 40
        constexpr int kVec8PerRowWave = kWormholeWaveCols / 8;       // 160
        const int total_v8 = M * kVec8PerRowWave;
        const size_t wave_subq_v8_base = static_cast<size_t>(wave) * static_cast<size_t>(M * kVec8PerRowSubQ);

        for (int idx = tid_in_wave; idx < total_v8; idx += stride_in_wave) {
            const int tok    = idx / kVec8PerRowWave;
            const int c8_w   = idx - tok * kVec8PerRowWave;
            const int owner  = c8_w / kVec8PerRowSubQ; // 0..3
            const int c8_q   = c8_w - owner * kVec8PerRowSubQ;
            const size_t src_v8 = wave_subq_v8_base + static_cast<size_t>(tok) * kVec8PerRowSubQ + static_cast<size_t>(c8_q);

            const uint16_t* src_buf = (owner == 0) ? q0 : ((owner == 1) ? q1 : ((owner == 2) ? q2 : q3));
            const uint4 bv = __ldcv(reinterpret_cast<const uint4*>(src_buf) + src_v8);

            const int dst_v8 = tok * (kWormholeHiddenSize / 8) + wave * kVec8PerRowWave + c8_w;
            if (out_bf16) {
                reinterpret_cast<uint4*>(out_bf16)[dst_v8] = bv;
            }
            if (out_f32) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
                float4* df4 = reinterpret_cast<float4*>(out_f32) + static_cast<size_t>(dst_v8) * 2u;
                df4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                df4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }

    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

inline void launch_ring_wormhole_begin_op(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    ds41::comm::GpuDirectRingOp op,
    int M,
    uint32_t flags,
    cudaStream_t stream,
    bool use_pdl = false
) {
    if (use_pdl && M <= ds41::decode_moe_opt::kPdlMaxM) {
        ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(1), dim3(32), 0, stream,
            ds41_ring_wormhole_begin_op_kernel<true>,
            ctrl, ds, op, static_cast<uint32_t>(M), flags, 20000000u);
    } else {
        ds41_ring_wormhole_begin_op_kernel<false><<<1, 32, 0, stream>>>(
            ctrl, ds, op, static_cast<uint32_t>(M), flags, 20000000u);
    }
}

inline cudaError_t launch_ring_wormhole_wait_and_unpack(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    __nv_bfloat16* out_bf16,
    float* out_f32,
    int M,
    cudaStream_t stream,
    uint64_t seq_lag = 0ull,
    bool use_pdl = false,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    const bool attach_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const unsigned int wait_thr = attach_pf ? 256u : 32u;
    const int ctas_per_wave = (M <= 2) ? 2 : ((M <= 8) ? 4 : ((M <= 32) ? 8 : 12));
    cudaError_t err = cudaSuccess;
    if (use_pdl && M <= ds41::decode_moe_opt::kPdlMaxM) {
        err = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(1), dim3(wait_thr), 0, stream,
            ds41_ring_wormhole_wait_waves_1warp_kernel<true>,
            ctrl, ds, seq_lag, 40000000u, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1);
        if (err != cudaSuccess) return err;
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        err = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(ctas_per_wave, kWormholeNumWaves), dim3(256), 0, stream,
            ds41_ring_wormhole_unpack_reduce_kernel<true>,
            ctrl, ds, out_bf16, out_f32, seq_lag);
        if (err != cudaSuccess) return err;
        return cudaGetLastError();
    } else {
        ds41_ring_wormhole_wait_waves_1warp_kernel<false><<<1, wait_thr, 0, stream>>>(
            ctrl, ds, seq_lag, 40000000u, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        ds41_ring_wormhole_unpack_reduce_kernel<false><<<dim3(ctas_per_wave, kWormholeNumWaves), 256, 0, stream>>>(
            ctrl, ds, out_bf16, out_f32, seq_lag);
        return cudaGetLastError();
    }
}

// ============================================================================
// Pass 17D-B: 2-Wave LPT-1K Cut-Through Wormhole Wait + Unpack Kernels
//   (`WORMHOLE_2WAVE_RS_F32_AG_BF16`: symmetric 2560+2560 & asymmetric 4096+1024)
//   Keeps 4-wave 1280/320 kernels above 100% untouched!
// ============================================================================
template <bool USE_PDL = false>
__global__ void ds41_ring_wormhole_2wave_wait_1warp_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag = 0ull,
    uint32_t max_spin_iters = 40000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    ds41::l2pf_windows::PostCursor* __restrict__ pf_cursor = nullptr  // DS41_L2PF_WINDOWS bit 16
) {
    if (blockIdx.x != 0) return;
    const unsigned int tid = threadIdx.x;
    __shared__ uint32_t s_wait_done;
    if (tid == 0u) s_wait_done = 0u;
    if (blockDim.x > 32u) __syncthreads();

    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    if (tid < 32u) {
        bool ok = true;
        if (ds && ds->fault_cached != 0u) {
            ok = false;
        } else {
            if (tid == 0u) ds41::comm::ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);

            const uint64_t seq      = (ds ? ds->gpu_seq_counter
                                          : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx     = ds41::comm::ring_slot_index(seq, init_seq);
            ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const uint32_t M       = ds ? ds->slot_M[sidx] : ds41::comm::ring_wormhole_2wave_unpack_M(slot->reserved0);
            const uint32_t w0_cols = ds ? ds->slot_w0_cols[sidx] : ds41::comm::ring_wormhole_2wave_unpack_w0_cols(slot->reserved0);
            const bool direct_ok   = ds
                ? ds41::comm::ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, static_cast<uint64_t>(M) * kWormholeHiddenSize)
                : ds41::comm::ring_slot_uses_direct_peer_flags(ctrl, slot);

            if (direct_ok) {
                const uint32_t sflags   = ds ? ds->slot_flags[sidx] : slot->flags;
                const bool rsbal_on     = ((ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u);
                const size_t rsbal_min  = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const uint32_t w_subq[2] = {w0_cols >> 2, (static_cast<uint32_t>(kWormholeHiddenSize) - w0_cols) >> 2};
                // Poll tail wave w=1 FIRST, then wave w=0 (already landed -> 1-cycle hit!)
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
                    const int w = 1 - wi;
                    // Striped tail: the peers' FP32 is the final data, there is no local sum to wait for.
                    const bool hop = w == 1 && ds41::comm::ring_wormhole_2wave_tail_1hop(w0_cols);
                    const size_t wire_bytes = hop
                        ? ds41::comm::ring_wormhole_2wave_w1_f32_rx_bytes(M, w0_cols)
                        : static_cast<size_t>(M) * static_cast<size_t>(w_subq[w]) * sizeof(uint16_t);
                    const bool dual = ds41::comm::ring_use_dual_rail(wire_bytes, sflags, rsbal_on, rsbal_min);
                    if (!detail::ring_wh_wait_single_wave_warp(ctrl, slot, w, seq, dual, /*require_local_aux=*/!hop, max_spin_iters)) {
                        ok = false;
                        break;
                    }
                }
            } else {
                int done_ok = 0;
                if (tid == 0u) {
                    done_ok = ds41::comm::ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                }
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (tid == 0u && ds) {
                ds->fault_cached = ok ? 0u : 1u;
            }
        }
        if (tid == 0u && blockDim.x > 32u) {
            ds41::comm::ds41_ring_cta_flag_store(&s_wait_done, 1u);
            if (pf_cursor != nullptr) pf_cursor->arrival_ns = ds41::l2pf_windows::post_now_ns();
        }
    } else if (pf_cursor != nullptr) {
        ds41::l2pf_windows::PostSpans ps{};
        ps.ptr[0] = static_cast<const uint8_t*>(pf_ptr0); ps.bytes[0] = pf_bytes0;
        ps.ptr[1] = static_cast<const uint8_t*>(pf_ptr1); ps.bytes[1] = pf_bytes1;
        ds41::l2pf_windows::wait_prefetch_warps_with_cursor(ps, &s_wait_done, pf_cursor);
    } else if (pf_ptr0 != nullptr || pf_ptr1 != nullptr) {
        ds41::comm::ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }

    if (blockDim.x > 32u) __syncthreads();
    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

// STRIPE_TAIL: wave 1 arrived as four FP32 copies (3840 + 1280 columns) and is summed here.
template <bool USE_PDL = false, bool STRIPE_TAIL = false>
__global__ __launch_bounds__(256, 2) void ds41_ring_wormhole_2wave_unpack_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    uint64_t seq_lag = 0ull
) {
    ds41::decode_moe_opt::detail::pdl_wait<USE_PDL>();

    const int wave = static_cast<int>(blockIdx.y);
    if (wave < 0 || wave >= 2) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    int self_rank = 0;
    uint32_t sidx = 0u;
    uint64_t seq  = 0ull;
    int M = 0;
    int w0_cols = static_cast<int>(ds41::comm::kRingWormhole2WaveSymW0Cols);
    const uint8_t* aux_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds != nullptr) {
        if (ds->fault_cached != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = ds->gpu_seq_counter - seq_lag;
        sidx      = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        M         = static_cast<int>(ds->slot_M[sidx]);
        w0_cols   = static_cast<int>(ds->slot_w0_cols[sidx]);
        aux_p     = ds->aux_buf[sidx];
        rx0_p     = ds->rx_buf[sidx][0];
        rx1_p     = ds->rx_buf[sidx][1];
        rx2_p     = ds->rx_buf[sidx][2];
    } else if (ctrl != nullptr) {
        if (ds41::comm::ds41_ld_acq_sys_u32(&ctrl->fault) != 0u) {
            ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
            return;
        }
        seq       = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        sidx      = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* sl = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        M         = static_cast<int>(ds41::comm::ring_wormhole_2wave_unpack_M(sl->reserved0));
        w0_cols   = static_cast<int>(ds41::comm::ring_wormhole_2wave_unpack_w0_cols(sl->reserved0));
        aux_p     = sl->dev_aux_buf;
        rx0_p     = sl->dev_rx_buf[0];
        rx1_p     = sl->dev_rx_buf[1];
        rx2_p     = sl->dev_rx_buf[2];
    } else {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    if (M <= 0 || !ds41::comm::ring_wormhole_2wave_valid_w0_cols(static_cast<uint32_t>(w0_cols))) {
        ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
        return;
    }

    const uint16_t* aux = reinterpret_cast<const uint16_t*>(aux_p);
    const uint16_t* rx0 = reinterpret_cast<const uint16_t*>(rx0_p);
    const uint16_t* rx1 = reinterpret_cast<const uint16_t*>(rx1_p);
    const uint16_t* rx2 = reinterpret_cast<const uint16_t*>(rx2_p);
    const uint16_t *q0, *q1, *q2, *q3;
    if (self_rank == 0)      { q0 = aux; q1 = rx0; q2 = rx1; q3 = rx2; }
    else if (self_rank == 1) { q0 = rx0; q1 = aux; q2 = rx2; q3 = rx1; }
    else if (self_rank == 2) { q0 = rx1; q1 = rx2; q2 = aux; q3 = rx0; }
    else                     { q0 = rx2; q1 = rx1; q2 = rx0; q3 = aux; }

    const float *t0 = nullptr, *t1 = nullptr, *t2 = nullptr, *t3 = nullptr;
    if constexpr (STRIPE_TAIL) {
        if (!ds41::comm::ring_wormhole_2wave_tail_1hop(static_cast<uint32_t>(w0_cols)) ||
            !ds41::comm::ds41_ring_stripe_tail_ptrs(ctrl, ds, seq_lag, M, t0, t1, t2, t3)) return;
    }

    const int w0_subq = w0_cols >> 2;
    const int cur_cols = (wave == 0) ? w0_cols : (kWormholeHiddenSize - w0_cols);
    const int cur_subq = cur_cols >> 2;
    const int col_base_v8 = ((wave == 0) ? 0 : w0_cols) >> 3;
    const int v8_per_subq = cur_subq >> 3;
    const int v8_per_wave = cur_cols >> 3;
    const int total_v8    = M * v8_per_wave;
    const size_t wave_subq_v8_base = (wave == 0) ? 0u : (static_cast<size_t>(M) * static_cast<size_t>(w0_subq >> 3));

    const int tid_in_wave    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride_in_wave = static_cast<int>(gridDim.x * blockDim.x);

    for (int idx = tid_in_wave; idx < total_v8; idx += stride_in_wave) {
        const int tok    = idx / v8_per_wave;
        const int c8_w   = idx - tok * v8_per_wave;
        const int owner  = c8_w / v8_per_subq; // 0..3
        const int c8_q   = c8_w - owner * v8_per_subq;
        const size_t src_v8 = wave_subq_v8_base + static_cast<size_t>(tok) * static_cast<size_t>(v8_per_subq) + static_cast<size_t>(c8_q);

        uint4 bv;
        if (STRIPE_TAIL && wave == 1) {
            const size_t off = ds41::comm::ring_wormhole_2wave_tx_index(M, tok, w0_cols + c8_w * 8, w0_cols) -
                               static_cast<size_t>(M) * static_cast<size_t>(w0_cols);
            bv = ds41::comm::ds41_ring_sum4_f32x8_to_bf16(t0 + off, t1 + off, t2 + off, t3 + off);
        } else {
            const uint16_t* src_buf = (owner == 0) ? q0 : ((owner == 1) ? q1 : ((owner == 2) ? q2 : q3));
            bv = __ldcv(reinterpret_cast<const uint4*>(src_buf) + src_v8);
        }

        const int dst_v8 = tok * (kWormholeHiddenSize / 8) + col_base_v8 + c8_w;
        if (out_bf16) {
            reinterpret_cast<uint4*>(out_bf16)[dst_v8] = bv;
        }
        if (out_f32) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
            float4* df4 = reinterpret_cast<float4*>(out_f32) + static_cast<size_t>(dst_v8) * 2u;
            df4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
            df4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }

    ds41::decode_moe_opt::detail::pdl_launch_dependents<USE_PDL>();
}

template <class AfterWait = std::nullptr_t>
inline cudaError_t launch_ring_wormhole_2wave_wait_and_unpack(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    __nv_bfloat16* out_bf16,
    float* out_f32,
    int M,
    cudaStream_t stream,
    uint64_t seq_lag = 0ull,
    bool use_pdl = false,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    ds41::l2pf_windows::PostCursor* pf_cursor = nullptr,  // non-PDL only
    AfterWait after_wait = nullptr,                       // host callback between wait and unpack
    bool stripe_tail = false                              // 3840 + 1280 columns, non-PDL only
) {
    const bool attach_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const unsigned int wait_thr = attach_pf ? 256u : 32u;
    const int ctas_per_wave = (M <= 4) ? 4 : ((M <= 12) ? 8 : ((M <= 32) ? 16 : 24));
    cudaError_t err = cudaSuccess;
    if (use_pdl && !stripe_tail && M <= ds41::decode_moe_opt::kPdlMaxM) {
        err = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(1), dim3(wait_thr), 0, stream,
            ds41_ring_wormhole_2wave_wait_1warp_kernel<true>,
            ctrl, ds, seq_lag, 40000000u, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1,
            static_cast<ds41::l2pf_windows::PostCursor*>(nullptr));
        if (err != cudaSuccess) return err;
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        err = ds41::decode_moe_opt::detail::launch_pdl_kernel<true>(
            dim3(ctas_per_wave, 2), dim3(256), 0, stream,
            ds41_ring_wormhole_2wave_unpack_kernel<true>,
            ctrl, ds, out_bf16, out_f32, seq_lag);
        if (err != cudaSuccess) return err;
        return cudaGetLastError();
    } else {
        ds41_ring_wormhole_2wave_wait_1warp_kernel<false><<<1, wait_thr, 0, stream>>>(
            ctrl, ds, seq_lag, 40000000u, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, pf_cursor);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        if constexpr (!std::is_same_v<AfterWait, std::nullptr_t>) {
            after_wait();
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
        }
        if (stripe_tail) {
            ds41_ring_wormhole_2wave_unpack_kernel<false, true><<<dim3(ctas_per_wave, 2), 256, 0, stream>>>(
                ctrl, ds, out_bf16, out_f32, seq_lag);
            return cudaGetLastError();
        }
        ds41_ring_wormhole_2wave_unpack_kernel<false><<<dim3(ctas_per_wave, 2), 256, 0, stream>>>(
            ctrl, ds, out_bf16, out_f32, seq_lag);
        return cudaGetLastError();
    }
}

#endif // __CUDACC__

} // namespace ds41::wormhole
