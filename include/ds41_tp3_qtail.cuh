#pragma once

// ============================================================================
// ds41_tp3_qtail.cuh: `wq_b` + RoPE of three ranks with DS41_TP3_QTAIL_HEADS = x (ds41_tp3_rank2.hpp).
//
//   rank 2        x heads of rank 0, x heads of rank 1, submit (copies both to the send slot), own 16 heads
//   ranks 0, 1    submit (no payload), own first 24 - x heads, wait for rank 2 and place the last x heads
//
// Ranks 0 and 1 submit first because their proxy grants rank 2 the receive slot only for an op it has seen.
// The op sits between the QKV all-gather and the attention all-reduce, so a layer has four ring ops instead
// of three. Every one of them is read before the next is submitted: all waits use lag 0. With three slots,
// op s + 3 needs the slot of op s released on every rank, and the wait for op s + 1 does that. Rank 2 waits
// for nothing here, so its submit kernel releases the QKV slot. The mHC sums in that slot may still be read
// on a second stream (DS41_TP3_RANK2_BALANCE). That is safe: a peer gets the slot again only after this rank
// has submitted op s + 3, the MoE all-reduce, and the attention epilogue has joined that stream by then.
//
// Every kernel reads the slot from the ring state on the device, so a captured graph can be replayed.
// Three ranks only. The kernels are templates and exist only where they are launched.
// ============================================================================

#include "ds41_decode_fused.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_tp3_rank2.hpp"

#include <cstddef>
#include <cstdint>

namespace ds41::tp3_qtail {

inline constexpr int      kWorld    = 3;
inline constexpr uint32_t kMaxSpins = 40000000u; // as in the other waits of the decode path

// `tails`: both slices, `elem_count` values each, in the order of ring_peer_index. Null on ranks 0 and 1.
template <bool USE_PDL>
static __global__ void qtail_submit_kernel(
    comm::GpuDirectRingControl* __restrict__ ctrl, comm::GpuRingDevState* __restrict__ ds,
    const __nv_bfloat16* __restrict__ tails, uint64_t elem_count, uint32_t flags
) {
    using namespace ds41::comm;
    decode_fused::detail::pdl_launch_dependents<USE_PDL>(); // the next `wq_b` loads weights, then waits for this kernel
    decode_fused::detail::pdl_wait<USE_PDL>();
    __shared__ uint4* s_dst;
    __shared__ int s_ok;
    if (threadIdx.x < 32u) {
        bool ok = ds->fault_cached == 0u;
        uint32_t sidx = 0u;
        if (ok) {
            const uint64_t seq = ds->gpu_seq_counter + 1ull;
            sidx = ring_slot_index(seq, ds->initial_seq);
            ok = ds41_ring_wait_send_credit_warp_device(ctrl, &ctrl->slots[sidx], ds, seq);
            if (threadIdx.x == 0u && !ok) ds->fault_cached = 1u;
        }
        if (threadIdx.x == 0u) {
            s_ok  = ok ? 1 : 0;
            s_dst = ok ? reinterpret_cast<uint4*>(ds->tx_buf[sidx]) : nullptr;
        }
    }
    __syncthreads();
    if (!s_ok) return;
    if (tails != nullptr) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(tails);
        uint4* __restrict__ dst = s_dst;
        const uint64_t n = static_cast<uint64_t>(kWorld - 1) * elem_count / 8ull;
        for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) __stcg(dst + i, src[i]);
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        const uint64_t seq = ds41_ring_signal_ready_device(
            ctrl, GpuDirectRingOp::QTAIL_ROOT2_BF16, elem_count, static_cast<uint32_t>(sizeof(uint16_t)), flags, ds,
            /*skip_ctrl_fault_check=*/true);
        if (tails != nullptr) {
            ds41_ring_release_prev_slot<kWorld>(ctrl, &ctrl->slots[ring_slot_index(seq, ds->initial_seq)], seq);
        }
    }
}

// Ranks 0 and 1, one CTA: waits for rank 2 and copies its `tail_cols` values per row behind the
// `row_cols - tail_cols` that this rank computes. May start while `wq_b` still writes those: the columns are
// disjoint, and the kernel ends after `wq_b`, so whatever follows sees complete rows. After a fault or a
// timeout nothing is written, and the later ring kernels skip as well.
template <bool USE_PDL>
static __global__ void qtail_place_kernel(
    comm::GpuDirectRingControl* __restrict__ ctrl, comm::GpuRingDevState* __restrict__ ds,
    __nv_bfloat16* __restrict__ q_out, int M, int tail_cols, int row_cols, uint32_t max_spin_iters
) {
    using namespace ds41::comm;
    __shared__ const uint4* s_src;
    const unsigned lane = threadIdx.x;
    if (lane < 32u) {
        const uint4* src = nullptr;
        if (ds->fault_cached == 0u) {
            const uint64_t seq  = ds->gpu_seq_counter;
            const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
            const int k = ring_peer_index(static_cast<int>(ds->self_rank), tp3_rank2::kQtailRoot, kWorld);
            GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            if (lane == 0u) ds41_ring_release_prev_slot<kWorld>(ctrl, slot, seq);
            const size_t bytes = static_cast<size_t>(M) * static_cast<size_t>(tail_cols) * sizeof(uint16_t);
            const bool dual = ring_use_dual_rail(bytes, ds->slot_flags[sidx], ds->rsbal_enabled != 0u,
                                                 static_cast<size_t>(ds->rsbal_min_bytes));
            const uint64_t* flag = (lane == 0u || (lane == 1u && dual)) ? &slot->peer_rx_flag[k][lane].seq : nullptr;
            bool ok = ds->direct_mr_enabled != 0u;
            int ready = flag == nullptr;
            for (uint32_t spins = 0u; ok; ++spins) {
                if (!ready) ready = ring_seq_reached(ds41_ld_acq_sys_u64(flag), seq);
                const int fault = (lane == 7u && (spins & 15u) == 0u) ? ds41_ring_load_fault_device(ctrl) != 0u : 0;
                const unsigned pending = __ballot_sync(0xFFFFFFFFu, !ready || fault);
                if (pending & (1u << 7)) ok = false;
                if (!pending || !ok) break;
                if (spins + 1u >= max_spin_iters) {
                    if (lane == 0u) {
                        atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault), static_cast<unsigned int>(kRingStatusTimeout));
                        __threadfence_system();
                    }
                    __syncwarp(0xFFFFFFFFu);
                    ok = false;
                    break;
                }
                __nanosleep(spins < 4096u ? 16u : spins < 16384u ? 256u : 1024u);
            }
            if (ok) src = reinterpret_cast<const uint4*>(ds->rx_buf[sidx][k]);
            else if (lane == 0u) ds->fault_cached = 1u;
        }
        if (lane == 0u) s_src = src;
    }
    __syncthreads();
    if (const uint4* const src = s_src; src != nullptr) {
        const int per_row = tail_cols / 8, n = M * per_row;
        uint4* const dst = reinterpret_cast<uint4*>(q_out + (row_cols - tail_cols));
        for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
            const int m = i / per_row;
            __stcg(dst + static_cast<size_t>(m) * static_cast<size_t>(row_cols / 8) + (i - m * per_row), __ldcv(src + i));
        }
    }
    decode_fused::detail::pdl_wait<USE_PDL>();
}

// Replaces the one `wq_b` launch of this rank. `W_fp8` and `W_sc` are the whole matrix, `q_out` is [M, heads
// of this rank, 512] as before. `stage` holds kQtailStageElems values and is used on rank 2 only.
inline cudaError_t launch_wq_b_rope(
    int rank, int heads, comm::GpuDirectRingControl* ctrl, comm::GpuRingDevState* ds, uint32_t flags,
    const uint8_t* qr_fp8, const uint8_t* qr_sc, const uint8_t* W_fp8, const uint8_t* W_sc,
    __nv_bfloat16* q_out, __nv_bfloat16* stage, int M, const int32_t* positions, const float* freqs32,
    cudaStream_t stream, uint32_t max_spin_iters = kMaxSpins
) {
    namespace df = ds41::decode_fused;
    namespace r2 = ds41::tp3_rank2;
    if (!tp::valid_rank(rank, kWorld) || heads <= 0 || heads > r2::kQtailMaxHeads || M < 1 || M > r2::kQtailMaxM ||
        ctrl == nullptr || ds == nullptr || q_out == nullptr || (rank == r2::kQtailRoot && stage == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const bool use_pdl  = df::attn_pdl_enabled(M);
    const int  row_cols = tp::attn_shard(rank, kWorld).q_rows;
    const int  cols     = heads * kHeadDim;
    const uint64_t elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(cols);
    const auto slice = [&](const tp::Range& rows, __nv_bfloat16* out, int out_stride) {
        return df::launch_wq_b_rope_p12(qr_fp8, qr_sc, W_fp8, W_sc, out, M, static_cast<int>(rows.size()), kQLoraRank,
                                        static_cast<int>(rows.begin()), positions, freqs32, stream, -1,
                                        df::dense_load_mode(), m32_fast::mask(), out_stride);
    };
    const auto submit = [&](const __nv_bfloat16* tails) {
        const dim3 threads(tails != nullptr ? 512u : 32u);
        return use_pdl ? df::detail::launch_pdl_kernel<true>(dim3(1u), threads, 0, stream, qtail_submit_kernel<true>,
                                                             ctrl, ds, tails, elems, flags)
                       : df::detail::launch_pdl_kernel<false>(dim3(1u), threads, 0, stream, qtail_submit_kernel<false>,
                                                              ctrl, ds, tails, elems, flags);
    };
    cudaError_t e = cudaSuccess;
    if (rank == r2::kQtailRoot) {
        for (int owner = 0; owner < r2::kQtailRoot && e == cudaSuccess; ++owner) {
            const int part = comm::ring_peer_index(rank, owner, kWorld);
            e = slice(r2::qtail_foreign_rows(owner, heads), stage + static_cast<uint64_t>(part) * elems, 0);
        }
        if (e == cudaSuccess) e = submit(stage);
        return e == cudaSuccess ? slice(r2::qtail_own_rows(rank, heads), q_out, row_cols) : e;
    }
    e = submit(nullptr);
    if (e == cudaSuccess) e = slice(r2::qtail_own_rows(rank, heads), q_out, row_cols);
    if (e != cudaSuccess) return e;
    return use_pdl ? df::detail::launch_pdl_kernel<true>(dim3(1u), dim3(512u), 0, stream, qtail_place_kernel<true>,
                                                         ctrl, ds, q_out, M, cols, row_cols, max_spin_iters)
                   : df::detail::launch_pdl_kernel<false>(dim3(1u), dim3(512u), 0, stream, qtail_place_kernel<false>,
                                                          ctrl, ds, q_out, M, cols, row_cols, max_spin_iters);
}

} // namespace ds41::tp3_qtail
