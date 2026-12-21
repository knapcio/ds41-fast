#pragma once

// ============================================================================
// ds41_ring3.hpp: world_size 3 collectives on the GpuDirectRing slab.
//
// Topology: a switchless 3-node ring is K3, so both peers are one cable away. There is
// no relay, no switch and therefore no incast to schedule around: the proxy posts to both
// peers at once instead of running the TP4 pairwise phases.
//
// Slot layout for world 3 (slot struct and capacities are the TP4 ones; rx_buf[2] is null):
//   rx_buf[k]              payload from ring_peer_rank(self, k, 3), k = 0 next, 1 previous
//   PREFILL_RS_F32_TO_BF16 tx_buf = 2 peer thirds in k order, own third stays in GPU memory
//   ALLTOALL_FP8_1HOP      tx_buf = 3 slices in destination-rank order
//   RS_F32_AG_BF16_2ROUND  tx_buf = full FP32 vector, split by ring_make_third_partition
//
// Reduction is always (r0 + r1) + r2 in FP32, on every rank, so all ranks hold identical
// bits. A missing 4th operand must not be replaced by +0.0f: (-0) + (+0) is +0.
//
// Not available at world 3 (the proxy returns kRingStatusInvalidOp): the wormhole 2/4-wave
// ops and ALLTOALL_VAR_BYTES. They encode H / 4 column geometry in the GPU producers.
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"

namespace ds41::comm {

inline constexpr int kRing3World = 3;
inline constexpr int kRing3Peers = 2;

// Same rule as ring_make_quarter_partition: multiples of 4 elements, the last part takes the rest.
struct RingThirdPartition {
    size_t off[3];
    size_t len[3];
};

DS41_RING_HD inline RingThirdPartition ring_make_third_partition(size_t num_elems) noexcept {
    const size_t base = (num_elems / 3u) & ~static_cast<size_t>(3u);
    RingThirdPartition p{};
    p.off[0] = 0u;
    p.off[1] = base;
    p.off[2] = 2u * base;
    p.len[0] = base;
    p.len[1] = base;
    p.len[2] = num_elems - 2u * base;
    return p;
}

// Round-1 FP32 lands in the upper half of rx_buf, round-2 BF16 in the lower half.
DS41_RING_HD inline size_t ring3_round1_rx_off(const GpuDirectRingSlot* slot) noexcept {
    return (slot->rx_capacity_bytes / 2u) & ~static_cast<size_t>(15u);
}

// Bytes that `from_rank` delivers to each peer in the op's final round. Sender and receiver
// both use this, so they agree on single vs dual rail.
DS41_RING_HD inline size_t ring3_payload_bytes(const GpuDirectRingSlot* slot, int from_rank) noexcept {
    const size_t n = static_cast<size_t>(slot->elem_count);
    switch (slot->op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
            return n * sizeof(float);
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
            return n * sizeof(uint16_t);
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
            return n;
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
            return from_rank == 0 ? n : 0u;
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::ALLGATHER_FP8_1HOP:
            return n * static_cast<size_t>(slot->dtype_bytes);
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return ring_make_third_partition(n).len[from_rank] * sizeof(uint16_t);
        default:
            return 0u;
    }
}

// World-3 counterpart of ring_slot_uses_direct_peer_flags: true if the op completes through
// peer_rx_flag, false if through cpu_done_seq.
DS41_RING_HD inline bool ring3_uses_direct_peer_flags(
    const GpuDirectRingControl* ctrl, const GpuDirectRingSlot* slot
) noexcept {
    if (!ctrl || !slot || ctrl->direct_mr_enabled == 0u) return false;
    switch (slot->op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
            return true;
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND: {
            const size_t max_len = ring_make_third_partition(static_cast<size_t>(slot->elem_count)).len[2];
            const size_t r1_off  = ring3_round1_rx_off(slot);
            return max_len * sizeof(float) <= slot->rx_capacity_bytes - r1_off &&
                   max_len * sizeof(uint16_t) <= r1_off;
        }
        default:
            return false;
    }
}

// dst[i] = bf16((r0[i] + r1[i]) + r2[i]), rounded to nearest even.
inline void ring3_add3_f32_to_bf16(
    const float* r0, const float* r1, const float* r2, uint16_t* dst, size_t n
) noexcept {
    constexpr size_t kBlock = 256u;
    float sum[kBlock];
    for (size_t i = 0u; i < n; i += kBlock) {
        const size_t m = (n - i < kBlock) ? n - i : kBlock;
        for (size_t j = 0u; j < m; ++j) sum[j] = (r0[i + j] + r1[i + j]) + r2[i + j];
        f32_to_bf16_rn_vec_impl(sum, dst + i, m);
    }
}

// ----------------------------------------------------------------------------
// Host consumers: the reference the future CUDA kernels have to match bit for bit.
// ----------------------------------------------------------------------------

// Payload pointers in rank order; the caller supplies its own rank's pointer.
template <typename T>
inline void ring3_rank_ptrs(const GpuDirectRingSlot& slot, int self, const T* own, const T* out[3]) noexcept {
    out[self] = own;
    for (int k = 0; k < kRing3Peers; ++k) {
        out[ring_peer_rank(self, k, kRing3World)] = reinterpret_cast<const T*>(slot.rx_buf[k]);
    }
}

inline bool ring3_host_wait_slot(GpuDirectRingControl* ctrl, uint64_t seq, uint32_t timeout_ms = 5000u) noexcept {
    if (!ctrl || ctrl->world_size != static_cast<uint32_t>(kRing3World)) return false;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const int  self   = static_cast<int>(ctrl->self_rank);
    const bool direct = ring3_uses_direct_peer_flags(ctrl, &slot);
    const bool bcast  = slot.op == GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
    const auto seen   = [seq](const uint64_t& flag) { return ring_seq_reached(ring_host_load_acquire(&flag), seq); };
    const auto done   = [&]() {
        if (!direct) return seen(slot.cpu_done_seq);
        if (bcast && self == 0) return seen(slot.send_done_seq);
        for (int k = 0; k < kRing3Peers; ++k) {
            const int peer = ring_peer_rank(self, k, kRing3World);
            if (bcast && peer != 0) continue;
            const bool dual = ring_use_dual_rail(ring3_payload_bytes(&slot, peer), slot.flags,
                                                 ctrl->rsbal_enabled != 0u, static_cast<size_t>(ctrl->rsbal_min_bytes));
            if (!seen(slot.peer_rx_flag[k][0].seq) || (dual && !seen(slot.peer_rx_flag[k][1].seq))) return false;
        }
        return slot.op != GpuDirectRingOp::RS_F32_AG_BF16_2ROUND || seen(slot.local_aux_ready_seq);
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (uint32_t spins = 1u;; ++spins) {
        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
        if (done()) return ring_host_load_acquire_u32(&ctrl->fault) == 0u;
        if ((spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_or_release_u32(&ctrl->fault, kRingStatusTimeout);
            return false;
        }
        ring_cpu_pause();
    }
}

// ALLREDUCE_F32_1HOP
inline void ring3_host_reduce_f32(const GpuDirectRingSlot& slot, int self, float* out, size_t n) noexcept {
    const float* r[3]{};
    ring3_rank_ptrs(slot, self, reinterpret_cast<const float*>(slot.tx_buf), r);
    for (size_t i = 0u; i < n; ++i) out[i] = (r[0][i] + r[1][i]) + r[2][i];
}

// ALLREDUCE_BF16_1HOP: upcast, sum in FP32, round once.
inline void ring3_host_reduce_bf16(const GpuDirectRingSlot& slot, int self, uint16_t* out, size_t n) noexcept {
    const uint16_t* r[3]{};
    ring3_rank_ptrs(slot, self, reinterpret_cast<const uint16_t*>(slot.tx_buf), r);
    for (size_t i = 0u; i < n; ++i) {
        out[i] = float_to_bf16_rn((bf16_to_float(r[0][i]) + bf16_to_float(r[1][i])) + bf16_to_float(r[2][i]));
    }
}

// PREFILL_RS_F32_TO_BF16: `own_third` is the part of this rank's vector that it owns.
inline void ring3_host_reduce_rs(
    const GpuDirectRingSlot& slot, int self, const float* own_third, uint16_t* out, size_t n
) noexcept {
    const float* r[3]{};
    ring3_rank_ptrs(slot, self, own_third, r);
    ring3_add3_f32_to_bf16(r[0], r[1], r[2], out, n);
}

// RS_F32_AG_BF16_2ROUND
inline void ring3_host_unpack_rsag(const GpuDirectRingSlot& slot, int self, uint16_t* out, size_t n) noexcept {
    const RingThirdPartition part = ring_make_third_partition(n);
    const uint16_t* r[3]{};
    ring3_rank_ptrs(slot, self, reinterpret_cast<const uint16_t*>(slot.aux_buf), r);
    for (int q = 0; q < kRing3World; ++q) {
        if (part.len[q] > 0u) std::memcpy(out + part.off[q], r[q], part.len[q] * sizeof(uint16_t));
    }
}

// ALLGATHER_*: `chunk_bytes` from every rank, `rank_stride` apart in `out`.
inline void ring3_host_unpack_allgather(
    const GpuDirectRingSlot& slot, int self, uint8_t* out, size_t chunk_bytes, size_t rank_stride
) noexcept {
    const uint8_t* r[3]{};
    ring3_rank_ptrs<uint8_t>(slot, self, slot.tx_buf, r);
    for (int p = 0; p < kRing3World; ++p) std::memcpy(out + static_cast<size_t>(p) * rank_stride, r[p], chunk_bytes);
}

// ALLTOALL_FP8_1HOP
inline void ring3_host_unpack_alltoall(
    const GpuDirectRingSlot& slot, int self, uint8_t* out, size_t slice_bytes
) noexcept {
    const uint8_t* r[3]{};
    ring3_rank_ptrs<uint8_t>(slot, self, slot.tx_buf + static_cast<size_t>(self) * slice_bytes, r);
    for (int p = 0; p < kRing3World; ++p) std::memcpy(out + static_cast<size_t>(p) * slice_bytes, r[p], slice_bytes);
}

} // namespace ds41::comm
