#pragma once

// DS41_RING4_PAIRED_RS: prefill FP32 reduce-scatter for the switchless ring of four that never
// addresses the opposite rank.
//
// Cables join (0,1), (1,2), (2,3) and (3,0). The canonical sum is RN(RN(r0 + r1) + RN(r2 + r3)), and
// both inner pairs share a cable. So a rank does not need the raw operand of the rank two hops away:
// its cross neighbour already holds the inner sum that contains it. With p = self ^ 1 (partner),
// t = self ^ 3 (cross) and o = self ^ 2 (opposite), and x_r[Q_d] the operand of rank r for the
// quarter that rank d reduces:
//
//   stage 1, self <-> p   raw FP32     x_self[Q_p] and x_self[Q_o]          tx parts 0 and 1
//   GPU                   pair sum     RN(x_low[Q_t] + x_high[Q_t])         in place in tx part 2
//   stage 2, self <-> t   FP32 sums    the pair sum over Q_t                tx part 2
//   GPU                   final        RN(RN(r0 + r1) + RN(r2 + r3)) -> BF16 (ties to even)
//
// Part k always lands in rx_buf[k] of the rank that receives it, so the final wait polls the same
// three flags as before. Every sum stays FP32 until the last one, and operands keep their rank
// order. A rank sends three quarters; the unpaired schedule sends three and forwards one more for
// its neighbours. The relay threads stay idle.
//
// Parts 1 and 2, where stage 2 depends on stage 1, are cut in two segments, so the first half of
// stage 2 is on the wire while the second half of stage 1 arrives. Flags, all written with the seq:
//   peer_wave_rx_flag[k][0][rail]  segment 0 of the part in rx_buf[k]  (k = 1, 2)
//   peer_rx_flag[k][rail]          the whole part. Segments share a queue pair per rail and stay ordered.
//   gpu_wave_ready_seq[segment]    GPU -> proxy: the pair sums of this segment are in tx part 2
//
// The proxy waits for that doorbell inside the op. The two pair-sum steps must therefore be queued
// where nothing before them waits for this op or a later one: directly after the signal when one
// stream does everything, first on the reduce stream when signal and reduce are decoupled.

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"

#include <cstddef>
#include <cstdint>

namespace ds41::comm {

inline constexpr const char* kRing4PairedRsEnv     = "DS41_RING4_PAIRED_RS";
inline constexpr bool        kRing4PairedRsDefault = false;
inline constexpr uint32_t    kRing4PairedSegments  = 2u;
inline constexpr size_t      kRing4PairedMinBytes  = 64u * 1024u; // per quarter

inline bool ring4_paired_rs_requested(const char* env) noexcept {
    return ds41::parse_bool_with_default(env, kRing4PairedRsDefault);
}

// Folded into the startup digest only when on: off leaves the digest as it was, and ranks that
// disagree refuse to start instead of waiting for each other.
inline constexpr uint64_t ring4_paired_rs_fold_startup_agreement(uint64_t digest, bool enabled) noexcept {
    if (!enabled) return digest;
    constexpr uint64_t kTag = 0x5034525250525331ull; // "P4RRPRS1"
    return (digest ^ kTag) * 1099511628211ull;
}

// The ops that are paired: those that already take the paced schedule. Smaller ones are one round of
// plain writes, where a second GPU round trip costs more than the relay. The mesh and the proxy both
// ask here, with the threshold that all ranks agreed on.
DS41_RING_HD inline constexpr bool ring4_paired_rs_eligible(uint64_t q_elems, size_t pairwise_min_bytes) noexcept {
    const uint64_t bytes = q_elems * sizeof(float);
    return q_elems <= (UINT64_MAX / sizeof(float)) && bytes > pairwise_min_bytes && bytes >= kRing4PairedMinBytes;
}

struct Ring4PairedSegment {
    uint64_t off;
    uint64_t len;
};

// Segment 0 ends on a cache line in FP32. Segment 1 takes the rest.
DS41_RING_HD inline constexpr Ring4PairedSegment ring4_paired_segment(uint64_t q_elems, uint32_t segment) noexcept {
    const uint64_t half = (q_elems / 2ull) & ~63ull;
    return segment == 0u ? Ring4PairedSegment{0ull, half} : Ring4PairedSegment{half, q_elems - half};
}

DS41_RING_HD inline float ring4_fadd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

// RN(r0 + r1) or RN(r2 + r3): the lower rank is the left operand.
DS41_RING_HD inline float ring4_pair_sum(int self_rank, float own, float partner) noexcept {
    return (self_rank & 1) == 0 ? ring4_fadd(own, partner) : ring4_fadd(partner, own);
}

// RN(p01 + p23): p01 is the left operand.
DS41_RING_HD inline float ring4_final_sum(int self_rank, float own_pair, float other_pair) noexcept {
    return self_rank < 2 ? ring4_fadd(own_pair, other_pair) : ring4_fadd(other_pair, own_pair);
}

// ---------------------------------------------------------------------------------------------
// Host mirrors of the kernels below
// ---------------------------------------------------------------------------------------------

// The pair-sum steps of op `seq`. False on a fault or a timeout, which raises kRingStatusTimeout.
inline bool ring4_host_paired_forward(GpuDirectRingControl* ctrl, uint64_t seq, uint32_t timeout_ms = 5000u) noexcept {
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const uint64_t q = slot.elem_count;
    const int self = static_cast<int>(ctrl->self_rank);
    const bool dual = ring_use_dual_rail(
        static_cast<size_t>(q) * sizeof(float), slot.flags, ctrl->rsbal_enabled != 0u,
        static_cast<size_t>(ctrl->rsbal_min_bytes));
    float* const own = reinterpret_cast<float*>(slot.tx_buf) + 2ull * q;
    const float* const partner = reinterpret_cast<const float*>(slot.rx_buf[1]);
    for (uint32_t seg = 0u; seg < kRing4PairedSegments; ++seg) {
        const RingPeerRxFlag* const flag = seg == 0u ? slot.peer_wave_rx_flag[1][0] : slot.peer_rx_flag[1];
        if (!ring_host_spin_until(ctrl, timeout_ms, [&] {
                return ring_seq_reached(ring_host_load_acquire(&flag[0].seq), seq) &&
                       (!dual || ring_seq_reached(ring_host_load_acquire(&flag[1].seq), seq));
            })) {
            return false;
        }
        const Ring4PairedSegment s = ring4_paired_segment(q, seg);
        for (uint64_t i = s.off; i < s.off + s.len; ++i) own[i] = ring4_pair_sum(self, own[i], partner[i]);
        ring_host_store_release(&slot.gpu_wave_ready_seq[seg].seq, seq);
    }
    return true;
}

// The final sum. `own_q` is this rank's operand for its own quarter. `out_f32` may be null.
inline void ring4_host_paired_reduce(
    const GpuDirectRingSlot& slot, int self_rank, const float* own_q, uint16_t* out_bf16, float* out_f32, size_t q_elems
) noexcept {
    const float* const partner = reinterpret_cast<const float*>(slot.rx_buf[0]);
    const float* const other_pair = reinterpret_cast<const float*>(slot.rx_buf[2]);
    for (size_t i = 0u; i < q_elems; ++i) {
        const float sum = ring4_final_sum(self_rank, ring4_pair_sum(self_rank, own_q[i], partner[i]), other_pair[i]);
        if (out_f32) out_f32[i] = sum;
        out_bf16[i] = float_to_bf16_rn(sum);
    }
}

#ifdef __CUDACC__

// ---------------------------------------------------------------------------------------------
// Kernels. `band_slot >= 0`: the decoupled mode, where the reduce stream only reads what the signal
// published for the band and keeps its progress in w2_decoupled_rx_ok. `band_slot < 0`: one stream,
// the op `seq_lag` signals ago, progress in fault_cached.
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint64_t ds41_ring4_paired_seq(const GpuRingDevState* ds, int band_slot, uint64_t seq_lag) {
    return band_slot >= 0 ? ds->w2_decoupled_seq[band_slot] : ds->gpu_seq_counter - seq_lag;
}

__device__ __forceinline__ bool ds41_ring4_paired_ok(const GpuRingDevState* ds, int band_slot) {
    return band_slot >= 0 ? ds->w2_decoupled_rx_ok[band_slot] != 0u : ds->fault_cached == 0u;
}

// Step s of 0..kRing4PairedSegments, one warp: hands the pair sums of segment s - 1 to the proxy, then
// waits for the partner's operands of segment s. The last step only does the first half.
static __global__ void ds41_ring4_paired_step_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t q_elems,
    uint32_t step,
    int band_slot,
    uint32_t max_spin_iters,
    GpuRingDevState* __restrict__ ds
) {
    const unsigned lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= 32u || !ds) return;
    // Lane 0 decides for the warp.
    int go = 0;
    if (lane == 0u) {
        go = (band_slot >= 0 && step == 0u) ? ds->w2_decoupled_tx_ok[band_slot] != 0u : ds41_ring4_paired_ok(ds, band_slot);
        if (!go && band_slot >= 0) ds->w2_decoupled_rx_ok[band_slot] = 0u;
    }
    if (__shfl_sync(0xFFFFFFFFu, go, 0) == 0) return;

    const uint64_t seq  = ds41_ring4_paired_seq(ds, band_slot, 0ull);
    const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    if (step > 0u && lane == 0u) {
        __threadfence_system();
        ds41_st_rel_sys_u64(&slot->gpu_wave_ready_seq[step - 1u].seq, seq);
    }
    if (step >= kRing4PairedSegments) return;

    const bool dual = ring_use_dual_rail(
        static_cast<size_t>(q_elems) * sizeof(float), ds->slot_flags[sidx], ds->rsbal_enabled != 0u,
        static_cast<size_t>(ds->rsbal_min_bytes));
    const RingPeerRxFlag* const rails = step == 0u ? slot->peer_wave_rx_flag[1][0] : slot->peer_rx_flag[1];
    const uint64_t* const flag = (lane == 0u || (lane == 1u && dual)) ? &rails[lane].seq : nullptr;
    int ready = flag == nullptr;
    bool ok = true;
    for (uint32_t spins = 0u;; ++spins) {
        if (!ready) ready = ring_seq_reached(ds41_ld_acq_sys_u64(flag), seq);
        // Lane 7 owns no flag, so its bit in the vote means a fault.
        const int fault = (lane == 7u && (spins & 15u) == 0u) ? ds41_ring_load_fault_device(ctrl) != 0u : 0;
        const unsigned pending = __ballot_sync(0xFFFFFFFFu, !ready || fault);
        if (pending & (1u << 7)) { ok = false; break; }
        if (!pending) break;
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
    if (lane == 0u) {
        if (band_slot >= 0) ds->w2_decoupled_rx_ok[band_slot] = ok ? 1u : 0u;
        else if (!ok) ds->fault_cached = 1u;
    }
}

// The pair sums of one segment over the cross neighbour's quarter, in place in tx part 2.
static __global__ void ds41_ring4_paired_partial_kernel(
    uint64_t q_elems,
    uint32_t segment,
    int band_slot,
    const GpuRingDevState* __restrict__ ds
) {
    if (!ds || !ds41_ring4_paired_ok(ds, band_slot)) return;
    const uint32_t sidx = ring_slot_index(ds41_ring4_paired_seq(ds, band_slot, 0ull), ds->initial_seq);
    const int self = static_cast<int>(ds->self_rank);
    const Ring4PairedSegment s = ring4_paired_segment(q_elems, segment);
    float* const own = reinterpret_cast<float*>(ds->tx_buf[sidx]) + 2ull * q_elems + s.off;
    const float* const partner = reinterpret_cast<const float*>(ds->rx_buf[sidx][1]) + s.off;

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(own) | reinterpret_cast<uintptr_t>(partner)) & 15u) == 0u && (s.len & 3ull) == 0ull) {
        float4* const own4 = reinterpret_cast<float4*>(own);
        const float4* const partner4 = reinterpret_cast<const float4*>(partner);
        for (uint64_t i = tid; i < (s.len >> 2); i += stride) {
            const float4 a = __ldcv(own4 + i);
            const float4 b = __ldcv(partner4 + i);
            __stcg(own4 + i, make_float4(
                ring4_pair_sum(self, a.x, b.x), ring4_pair_sum(self, a.y, b.y),
                ring4_pair_sum(self, a.z, b.z), ring4_pair_sum(self, a.w, b.w)));
        }
    } else {
        for (uint64_t i = tid; i < s.len; i += stride) {
            __stcg(own + i, ring4_pair_sum(self, __ldcv(own + i), __ldcv(partner + i)));
        }
    }
}

// Where element `i` of the quarter goes: contiguous, or row by row into a band of a wider matrix whose
// rows from `split` on live in `b`. T is a BF16 value or four of them, with all counts in units of T.
template <typename T>
__device__ __forceinline__ T* ds41_ring4_paired_dst(
    T* a, T* b, uint64_t i, uint64_t band_cols, uint64_t row_stride, uint64_t col_base, uint64_t split
) {
    if (band_cols == 0ull) return a + i;
    const uint64_t row = i / band_cols;
    const uint64_t col = i - row * band_cols;
    if (b != nullptr && row >= split) return b + (row - split) * row_stride + col_base + col;
    return a + row * row_stride + col_base + col;
}

// The final sum of one quarter, RNE to BF16. Same output layouts as ds41_ring_reduce_rs_f32_to_bf16_direct_body.
static __global__ void ds41_ring4_paired_reduce_kernel(
    const float* __restrict__ d_own_q_f32,
    __nv_bfloat16* __restrict__ d_out_bf16,
    __nv_bfloat16* __restrict__ d_out_bf16_b,
    uint64_t q_elems,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp,
    uint64_t seq_lag,
    int band_slot,
    const GpuRingDevState* __restrict__ ds
) {
    if (!ds || !ds41_ring4_paired_ok(ds, band_slot)) return;
    const uint32_t sidx = ring_slot_index(ds41_ring4_paired_seq(ds, band_slot, seq_lag), ds->initial_seq);
    const int self = static_cast<int>(ds->self_rank);
    const float* const partner    = reinterpret_cast<const float*>(ds->rx_buf[sidx][0]);
    const float* const other_pair = reinterpret_cast<const float*>(ds->rx_buf[sidx][2]);

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool strided = dst_row_stride > 0 && band_cols > 0;
    const uint64_t cols  = strided ? static_cast<uint64_t>(band_cols) : 0ull;
    const uint64_t rows  = strided ? static_cast<uint64_t>(dst_row_stride) : 0ull;
    const uint64_t base  = strided ? static_cast<uint64_t>(band_col_base) : 0ull;
    const uint64_t split = split_ma_sp > 0 ? static_cast<uint64_t>(split_ma_sp) : 0ull;
    const bool vec4 =
        ((reinterpret_cast<uintptr_t>(d_own_q_f32) | reinterpret_cast<uintptr_t>(partner) |
          reinterpret_cast<uintptr_t>(other_pair)) & 15u) == 0u &&
        ((reinterpret_cast<uintptr_t>(d_out_bf16) | reinterpret_cast<uintptr_t>(d_out_bf16_b)) & 7u) == 0u &&
        ((q_elems | cols | rows | base) & 3ull) == 0ull;

    if (vec4) {
        const float4* const own4     = reinterpret_cast<const float4*>(d_own_q_f32);
        const float4* const partner4 = reinterpret_cast<const float4*>(partner);
        const float4* const other4   = reinterpret_cast<const float4*>(other_pair);
        for (uint64_t i = tid; i < (q_elems >> 2); i += stride) {
            const float4 a = __ldcv(own4 + i);
            const float4 b = __ldcv(partner4 + i);
            const float4 c = __ldcv(other4 + i);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(
                ring4_final_sum(self, ring4_pair_sum(self, a.x, b.x), c.x),
                ring4_final_sum(self, ring4_pair_sum(self, a.y, b.y), c.y));
            const __nv_bfloat162 hi = __floats2bfloat162_rn(
                ring4_final_sum(self, ring4_pair_sum(self, a.z, b.z), c.z),
                ring4_final_sum(self, ring4_pair_sum(self, a.w, b.w), c.w));
            uint2 pack{};
            pack.x = *reinterpret_cast<const unsigned int*>(&lo);
            pack.y = *reinterpret_cast<const unsigned int*>(&hi);
            *ds41_ring4_paired_dst(
                reinterpret_cast<uint2*>(d_out_bf16), reinterpret_cast<uint2*>(d_out_bf16_b),
                i, cols >> 2, rows >> 2, base >> 2, split) = pack;
        }
    } else {
        for (uint64_t i = tid; i < q_elems; i += stride) {
            const float sum = ring4_final_sum(
                self, ring4_pair_sum(self, __ldcv(d_own_q_f32 + i), __ldcv(partner + i)), __ldcv(other_pair + i));
            *ds41_ring4_paired_dst(d_out_bf16, d_out_bf16_b, i, cols, rows, base, split) = __float2bfloat16_rn(sum);
        }
    }
}

#endif // __CUDACC__

} // namespace ds41::comm
