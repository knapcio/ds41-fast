#pragma once

// ============================================================================
// include/ds41_cdfp16_ring_cuda.cuh — Pass 15M 100% Async GPU-Polled Direct-MR
//   RoCE Ring Bridge for Certified CDFP-16 0-ULP 4-Rank FP32 -> BF16 ReduceScatter
//
// Protocol per chunk of `cnt <= ws.cap_elems` elements per rank:
//   Round 1 (`PREFILL_RS_F32_TO_BF16`, fixed `r1_wire_bytes(cnt)` per peer):
//     1. Encode self quarter into HBM + 3 peer quarters directly into `slot.dev_tx_buf`
//        (`codes[cnt]` 16B-aligned + `block_emax[ceil(cnt/32)]` 16B-aligned, ~2.03125 B/elem).
//     2. Direct-MR 3-phase pairwise exchange -> `slot.dev_rx_buf[0..2]`.
//     3. Certify + reduce4 directly from `slot.dev_rx_buf[0..2]` via `__ldcv` (L1-bypassing
//        coherent loads) with ascending per-CTA `UncertStash` + conditional overflow backup.
//   Round 2a (`ALLGATHER_BYTES_1HOP`, fixed `bitmap_bytes(cnt)` = 0.125 B/elem):
//     4. Broadcast 1-bit uncertified bitmap to all 3 peers -> `ws.d_bitmaps_4r`.
//   Round 2b (`ALLTOALL_VAR_BYTES_1HOP`, variable 16 B .. `r2_max_patch_wire_bytes(cnt)`):
//     5. Compact peer bitmaps + pack sparse 11-bit residuals & EscapePatch for 3 peers ->
//        stage `RingVarSliceHeader` + `low11` + `esc32` into `slot.dev_tx_buf`.
//     6. Signal variable-byte 3-phase pairwise Direct-MR exchange; while NIC transfers,
//        overlap self's own `bitmap_to_uncert_idx` + `pack_patch` on GPU for free!
//     7. Unpack 3 peer patches via `__ldcv` (with fail-closed header/count validation) ->
//        `launch_apply_patch_reduce4` -> exact 0-ULP BF16 output!
//
// Zero `cudaStreamSynchronize`, zero runtime `cudaMalloc`, 100% `comm_stream_` safe!
// ============================================================================

#include "ds41_cdfp16_rs_cuda.cuh"
#include "ds41_gpu_direct_ring.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ds41::cdfp16::cuda {

inline void preload_cdfp16_ring_kernels() noexcept;

struct Cdfp16PatchPtrs4 {
    uint32_t*    low11[4];
    EscapePatch* esc32[4];
};

// Single-allocation GPU HBM workspace for chunked CDFP-16 Direct-MR Ring ReduceScatter.
// Pre-allocated once at startup (before cluster capability agreement) so prefill never
// stalls on runtime `cudaMalloc` and all 4 ranks agree fail-closed on OOM.
struct Cdfp16RingWorkspace {
    void*        d_slab             = nullptr;
    size_t       slab_bytes         = 0u;
    size_t       cap_elems          = 0u;
    size_t       emax_stride_bytes  = 0u;
    size_t       r1_backup_stride   = 0u;
    size_t       bmap_stride_bytes  = 0u;

    uint16_t*    d_codes_self       = nullptr;
    uint8_t*     d_emax_self        = nullptr;
    uint8_t*     d_emax_peer_tx     = nullptr; // [3 * emax_stride_bytes]
    uint8_t*     d_r1_rx_backup     = nullptr; // [3 * r1_backup_stride] (used only on >25% uncert overflow)
    uint32_t*    d_bitmaps_4r       = nullptr; // [4 * (bmap_stride_bytes / 4)]
    UncertStash* d_stash            = nullptr;
    uint32_t*    d_cta_counts       = nullptr;
    uint32_t*    d_cta_offsets      = nullptr;
    uint32_t*    d_cta_overflow     = nullptr;
    uint32_t*    d_scan_counts      = nullptr;
    uint32_t*    d_scan_offsets     = nullptr;
    uint32_t*    d_uncert_idx       = nullptr; // Reused across Step 4 peers, then Step 5 self
    uint32_t*    d_n_uncert_self    = nullptr;
    uint32_t*    d_n_uncert_chk     = nullptr;
    uint32_t*    d_peer_n_uncert    = nullptr; // [3]
    uint32_t*    d_n_esc32_4r       = nullptr; // [4]
    uint32_t*    d_n_any_esc        = nullptr;
    uint32_t*    d_patch_low11_4r[4]{nullptr, nullptr, nullptr, nullptr};
    EscapePatch* d_patch_esc32_4r[4]{nullptr, nullptr, nullptr, nullptr};
    float*       d_uncert_f32_4r    = nullptr; // [4 * cap_elems]
    uint32_t*    d_any_esc_u_list   = nullptr;
    uint32_t*    d_any_esc_idx_list = nullptr;

    bool ready() const noexcept { return d_slab != nullptr && cap_elems >= kBlockSize; }

    uint32_t* bitmap_ptr(int rank) const noexcept {
        return reinterpret_cast<uint32_t*>(
            reinterpret_cast<uint8_t*>(d_bitmaps_4r) + static_cast<size_t>(rank) * bmap_stride_bytes);
    }

    uint8_t* emax_peer_tx_ptr(int pidx) const noexcept {
        return d_emax_peer_tx + static_cast<size_t>(pidx) * emax_stride_bytes;
    }

    uint8_t* r1_rx_backup_ptr(int pidx) const noexcept {
        return d_r1_rx_backup + static_cast<size_t>(pidx) * r1_backup_stride;
    }

    void release() noexcept {
        if (d_slab) {
            (void)cudaFree(d_slab);
            d_slab = nullptr;
        }
        slab_bytes        = 0u;
        cap_elems         = 0u;
        emax_stride_bytes = 0u;
        r1_backup_stride  = 0u;
        bmap_stride_bytes = 0u;
        d_codes_self      = nullptr;
        d_emax_self       = nullptr;
        d_emax_peer_tx    = nullptr;
        d_r1_rx_backup    = nullptr;
        d_bitmaps_4r      = nullptr;
        d_stash           = nullptr;
        d_cta_counts      = nullptr;
        d_cta_offsets     = nullptr;
        d_cta_overflow    = nullptr;
        d_scan_counts     = nullptr;
        d_scan_offsets    = nullptr;
        d_uncert_idx      = nullptr;
        d_n_uncert_self   = nullptr;
        d_n_uncert_chk    = nullptr;
        d_peer_n_uncert   = nullptr;
        d_n_esc32_4r      = nullptr;
        d_n_any_esc       = nullptr;
        for (int r = 0; r < 4; ++r) {
            d_patch_low11_4r[r] = nullptr;
            d_patch_esc32_4r[r] = nullptr;
        }
        d_uncert_f32_4r    = nullptr;
        d_any_esc_u_list   = nullptr;
        d_any_esc_idx_list = nullptr;
    }

    bool alloc(size_t max_chunk_elems) {
        release();
        if (max_chunk_elems < kBlockSize) return false;

        constexpr size_t kAlign = 256u;
        auto bump = [](size_t& cur, size_t bytes) -> size_t {
            const size_t off = align_up_size(cur, kAlign);
            cur = off + bytes;
            return off;
        };

        const size_t nb              = num_blocks(max_chunk_elems);
        const size_t emax_stride     = align_up_size(nb * sizeof(uint8_t), kAlign);
        const size_t r1_bkp_stride   = align_up_size(r1_wire_bytes(max_chunk_elems), kAlign);
        const size_t bmap_stride     = align_up_size(bitmap_bytes(max_chunk_elems), kAlign);
        const size_t stash_entries   = std::max<size_t>(
            stash_total_entries(max_chunk_elems),
            static_cast<size_t>(kScanMaxBlocks) * 384u);
        const size_t low11_bytes_max = patch_low11_bytes(max_chunk_elems);

        size_t cur = 0u;
        const size_t off_codes_self      = bump(cur, max_chunk_elems * sizeof(uint16_t));
        const size_t off_emax_self       = bump(cur, nb * sizeof(uint8_t));
        const size_t off_emax_peer_tx    = bump(cur, 3u * emax_stride);
        const size_t off_r1_rx_backup    = bump(cur, 3u * r1_bkp_stride);
        const size_t off_bitmaps_4r      = bump(cur, 4u * bmap_stride);
        const size_t off_stash           = bump(cur, stash_entries * sizeof(UncertStash));
        const size_t off_cta_counts      = bump(cur, static_cast<size_t>(kScanMaxBlocks) * sizeof(uint32_t));
        const size_t off_cta_offsets     = bump(cur, static_cast<size_t>(kScanMaxBlocks) * sizeof(uint32_t));
        const size_t off_cta_overflow    = bump(cur, static_cast<size_t>(kScanMaxBlocks) * sizeof(uint32_t));
        const size_t off_scan_counts     = bump(cur, static_cast<size_t>(kScanMaxBlocks) * sizeof(uint32_t));
        const size_t off_scan_offsets    = bump(cur, static_cast<size_t>(kScanMaxBlocks) * sizeof(uint32_t));
        const size_t off_uncert_idx      = bump(cur, max_chunk_elems * sizeof(uint32_t));
        const size_t off_scalars         = bump(cur, 16u * sizeof(uint32_t));
        size_t off_low11[4]{0u, 0u, 0u, 0u};
        size_t off_esc32[4]{0u, 0u, 0u, 0u};
        for (int r = 0; r < 4; ++r) {
            off_low11[r] = bump(cur, low11_bytes_max);
            off_esc32[r] = bump(cur, max_chunk_elems * sizeof(EscapePatch));
        }
        const size_t off_uncert_f32_4r   = bump(cur, 4u * max_chunk_elems * sizeof(float));
        const size_t off_any_esc_u       = bump(cur, max_chunk_elems * sizeof(uint32_t));
        const size_t off_any_esc_idx     = bump(cur, max_chunk_elems * sizeof(uint32_t));

        const size_t total = align_up_size(cur, kAlign);
        void* raw = nullptr;
        if (cudaMalloc(&raw, total) != cudaSuccess || !raw) {
            return false;
        }

        auto* base = static_cast<uint8_t*>(raw);
        d_slab            = raw;
        slab_bytes        = total;
        cap_elems         = max_chunk_elems;
        emax_stride_bytes = emax_stride;
        r1_backup_stride  = r1_bkp_stride;
        bmap_stride_bytes = bmap_stride;

        d_codes_self      = reinterpret_cast<uint16_t*>(base + off_codes_self);
        d_emax_self       = reinterpret_cast<uint8_t*>(base + off_emax_self);
        d_emax_peer_tx    = reinterpret_cast<uint8_t*>(base + off_emax_peer_tx);
        d_r1_rx_backup    = reinterpret_cast<uint8_t*>(base + off_r1_rx_backup);
        d_bitmaps_4r      = reinterpret_cast<uint32_t*>(base + off_bitmaps_4r);
        d_stash           = reinterpret_cast<UncertStash*>(base + off_stash);
        d_cta_counts      = reinterpret_cast<uint32_t*>(base + off_cta_counts);
        d_cta_offsets     = reinterpret_cast<uint32_t*>(base + off_cta_offsets);
        d_cta_overflow    = reinterpret_cast<uint32_t*>(base + off_cta_overflow);
        d_scan_counts     = reinterpret_cast<uint32_t*>(base + off_scan_counts);
        d_scan_offsets    = reinterpret_cast<uint32_t*>(base + off_scan_offsets);
        d_uncert_idx      = reinterpret_cast<uint32_t*>(base + off_uncert_idx);

        auto* scalars     = reinterpret_cast<uint32_t*>(base + off_scalars);
        d_n_uncert_self   = scalars + 0;
        d_n_uncert_chk    = scalars + 1;
        d_peer_n_uncert   = scalars + 2; // [2, 3, 4]
        d_n_esc32_4r      = scalars + 5; // [5, 6, 7, 8]
        d_n_any_esc       = scalars + 9;

        for (int r = 0; r < 4; ++r) {
            d_patch_low11_4r[r] = reinterpret_cast<uint32_t*>(base + off_low11[r]);
            d_patch_esc32_4r[r] = reinterpret_cast<EscapePatch*>(base + off_esc32[r]);
        }
        d_uncert_f32_4r    = reinterpret_cast<float*>(base + off_uncert_f32_4r);
        d_any_esc_u_list   = reinterpret_cast<uint32_t*>(base + off_any_esc_u);
        d_any_esc_idx_list = reinterpret_cast<uint32_t*>(base + off_any_esc_idx);
        preload_cdfp16_ring_kernels();
        return true;
    }
};

// ============================================================================
// 1. Round-1 Fused 4-Quarter Encode Directly Into Self HBM + Ring TX Slot
// ============================================================================

static __global__ void ds41_cdfp16_encode_4q_ring_tx_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ d_in,
    size_t q_elems,
    size_t chunk_off,
    size_t cnt,
    size_t codes_bytes,
    size_t r1_bytes,
    size_t emax_stride_bytes,
    uint16_t* __restrict__ d_codes_self,
    uint8_t* __restrict__ d_emax_self,
    uint8_t* __restrict__ d_emax_peer_tx,
    const ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    uint8_t* tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || cnt == 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = ds->tx_buf[sidx];
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        ds41::comm::GpuDirectRingSlot* slot =
            &ctrl->slots[ds41::comm::ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41::comm::ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || cnt == 0u) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = slot->dev_tx_buf;
    }

    const int q = static_cast<int>(blockIdx.y);
    const bool is_self = (q == self_rank);
    const int pidx = is_self ? -1 : ds41::comm::ring_peer_index(self_rank, q);

    const float* __restrict__ src = d_in + static_cast<size_t>(q) * q_elems + chunk_off;
    uint16_t* __restrict__ codes_dst = is_self
        ? d_codes_self
        : reinterpret_cast<uint16_t*>(tx_base + static_cast<size_t>(pidx) * r1_bytes);
    uint8_t* __restrict__ emax_tx_dst = is_self
        ? d_emax_self
        : (tx_base + static_cast<size_t>(pidx) * r1_bytes + codes_bytes);
    uint8_t* __restrict__ emax_hbm_dst = is_self
        ? nullptr
        : (d_emax_peer_tx + static_cast<size_t>(pidx) * emax_stride_bytes);

    const uint64_t ef = evict_first_pol();
    const bool src_aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    const size_t n_full_blocks = cnt >> 5;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride_blocks = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 3;
    const uint32_t sub_lane = threadIdx.x & 7u;

    for (size_t b = (tid >> 3); b < n_full_blocks; b += stride_blocks) {
        const size_t elem4 = (b << 3) + sub_lane;
        float4 f;
        if (src_aligned16) {
            f = ld_f4_ef(reinterpret_cast<const float4*>(src) + elem4, ef);
        } else {
            const size_t i0 = elem4 << 2;
            f.x = src[i0 + 0u];
            f.y = src[i0 + 1u];
            f.z = src[i0 + 2u];
            f.w = src[i0 + 3u];
        }
        const uint32_t u0 = __float_as_uint(f.x);
        const uint32_t u1 = __float_as_uint(f.y);
        const uint32_t u2 = __float_as_uint(f.z);
        const uint32_t u3 = __float_as_uint(f.w);

        auto norm_exp = [](uint32_t u) -> uint32_t {
            const uint32_t e = (u >> 23) & 0xFFu;
            return (e >= 1u && e <= 254u) ? e : 0u;
        };
        uint32_t em = max(max(norm_exp(u0), norm_exp(u1)), max(norm_exp(u2), norm_exp(u3)));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
        const uint8_t em8 = static_cast<uint8_t>(em);

        const uint32_t c0 = encode_elem(u0, em8);
        const uint32_t c1 = encode_elem(u1, em8);
        const uint32_t c2 = encode_elem(u2, em8);
        const uint32_t c3 = encode_elem(u3, em8);
        uint2 pk;
        pk.x = c0 | (c1 << 16);
        pk.y = c2 | (c3 << 16);
        if (is_self) {
            st_u2_ef(reinterpret_cast<uint2*>(codes_dst) + elem4, pk, ef);
            if (sub_lane == 0u) emax_tx_dst[b] = em8;
        } else {
            __stcg(reinterpret_cast<uint2*>(codes_dst) + elem4, pk);
            if (sub_lane == 0u) {
                __stcg(emax_tx_dst + b, em8);
                emax_hbm_dst[b] = em8;
            }
        }
    }
}

static __global__ void ds41_cdfp16_encode_4q_ring_tx_tail_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ d_in,
    size_t q_elems,
    size_t chunk_off,
    size_t cnt,
    size_t codes_bytes,
    size_t r1_bytes,
    size_t emax_stride_bytes,
    uint16_t* __restrict__ d_codes_self,
    uint8_t* __restrict__ d_emax_self,
    uint8_t* __restrict__ d_emax_peer_tx,
    const ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    const size_t b = cnt >> 5;
    const size_t base = b << 5;
    if (base >= cnt) return;

    int self_rank = 0;
    uint8_t* tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = ds->tx_buf[sidx];
    } else {
        if (ds41::comm::ds41_ring_load_fault_device(ctrl) != 0u) return;
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        const ds41::comm::GpuDirectRingSlot* slot =
            &ctrl->slots[ds41::comm::ring_slot_index(next_seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = slot->dev_tx_buf;
    }

    const int q = static_cast<int>(blockIdx.x);
    const bool is_self = (q == self_rank);
    const int pidx = is_self ? -1 : ds41::comm::ring_peer_index(self_rank, q);

    const float* __restrict__ src = d_in + static_cast<size_t>(q) * q_elems + chunk_off;
    uint16_t* __restrict__ codes_dst = is_self
        ? d_codes_self
        : reinterpret_cast<uint16_t*>(tx_base + static_cast<size_t>(pidx) * r1_bytes);
    uint8_t* __restrict__ emax_tx_dst = is_self
        ? d_emax_self
        : (tx_base + static_cast<size_t>(pidx) * r1_bytes + codes_bytes);
    uint8_t* __restrict__ emax_hbm_dst = is_self
        ? nullptr
        : (d_emax_peer_tx + static_cast<size_t>(pidx) * emax_stride_bytes);

    const uint32_t lane = threadIdx.x & 31u;
    const size_t idx = base + lane;
    uint32_t u = 0u;
    uint32_t em = 0u;
    if (idx < cnt) {
        u = __float_as_uint(src[idx]);
        const uint32_t e = (u >> 23) & 0xFFu;
        if (e >= 1u && e <= 254u) em = e;
    }
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 8));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 16));
    const uint8_t em8 = static_cast<uint8_t>(em);

    if (is_self) {
        if (lane == 0u) emax_tx_dst[b] = em8;
        if (idx < cnt) codes_dst[idx] = encode_elem(u, em8);
    } else {
        if (lane == 0u) {
            __stcg(emax_tx_dst + b, em8);
            emax_hbm_dst[b] = em8;
        }
        if (idx < cnt) __stcg(codes_dst + idx, encode_elem(u, em8));
    }
}

// ============================================================================
// 2. Round-1 Direct-from-Ring-RX Coherent (`__ldcv`) Certify + Reduce4 Kernel
//    Eliminates Round-1 RX unpack copy; reads HOST_NUMA `rx_buf[0..2]` via
//    L1-bypassing `__ldcv` to stay 100% coherent with ConnectX-7 RDMA_WRITEs!
// ============================================================================

static __global__ void ds41_cdfp16_certify_ring_rx_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const uint16_t* __restrict__ d_codes_self,
    const uint8_t* __restrict__ d_emax_self,
    size_t cnt,
    size_t codes_bytes,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ bitmap,
    UncertStash* __restrict__ stash,
    size_t stash_cap,
    uint32_t* __restrict__ cta_counts,
    uint32_t* __restrict__ cta_overflow,
    const ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const uint8_t* rx0 = nullptr;
    const uint8_t* rx1 = nullptr;
    const uint8_t* rx2 = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        rx0 = ds->rx_buf[sidx][0];
        rx1 = ds->rx_buf[sidx][1];
        rx2 = ds->rx_buf[sidx][2];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41::comm::ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
        const ds41::comm::GpuDirectRingSlot* slot =
            &ctrl->slots[ds41::comm::ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        rx0 = slot->dev_rx_buf[0];
        rx1 = slot->dev_rx_buf[1];
        rx2 = slot->dev_rx_buf[2];
    }

    const uint16_t* c_ptr[4];
    const uint8_t* em_ptr[4];
    c_ptr[self_rank]  = d_codes_self;
    em_ptr[self_rank] = d_emax_self;
    const uint8_t* rx_arr[3] = {rx0, rx1, rx2};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = ds41::comm::ring_peer_rank(self_rank, k);
        c_ptr[p]  = reinterpret_cast<const uint16_t*>(rx_arr[k]);
        em_ptr[p] = rx_arr[k] + codes_bytes;
    }

    const uint16_t* __restrict__ c0 = c_ptr[0];
    const uint16_t* __restrict__ c1 = c_ptr[1];
    const uint16_t* __restrict__ c2 = c_ptr[2];
    const uint16_t* __restrict__ c3 = c_ptr[3];
    const uint8_t* __restrict__ em0 = em_ptr[0];
    const uint8_t* __restrict__ em1 = em_ptr[1];
    const uint8_t* __restrict__ em2 = em_ptr[2];
    const uint8_t* __restrict__ em3 = em_ptr[3];

    const uint64_t ef = evict_first_pol();
    const size_t n_blocks = num_blocks(cnt);
    const size_t blocks_per_cta = (n_blocks + gridDim.x - 1u) / gridDim.x;
    const size_t b_begin = static_cast<size_t>(blockIdx.x) * blocks_per_cta;
    const size_t b_end = min(b_begin + blocks_per_cta, n_blocks);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t sub_lane = tid & 7u;

    __shared__ uint32_t warp_totals[8];

    UncertStash* cta_stash = (stash != nullptr)
        ? (stash + static_cast<size_t>(blockIdx.x) * stash_cap) : nullptr;
    uint32_t cta_cnt = 0u;
    uint32_t ovf = (cta_stash == nullptr) ? 1u : 0u;

    for (size_t b_tile = b_begin; b_tile < b_end; b_tile += 32u) {
        const size_t b = b_tile + (tid >> 3);
        uint32_t m4 = 0u;
        uint16_t s_c0[4], s_c1[4], s_c2[4], s_c3[4];
        uint8_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u;
        size_t base_idx = 0u;

        if (b < b_end) {
            e0 = __ldcv(em0 + b);
            e1 = __ldcv(em1 + b);
            e2 = __ldcv(em2 + b);
            e3 = __ldcv(em3 + b);
            const size_t elem4 = (b << 3) + sub_lane;
            base_idx = elem4 << 2;

            if (base_idx + 4u <= cnt) {
                const uint2 p0 = __ldcv(reinterpret_cast<const uint2*>(c0) + elem4);
                const uint2 p1 = __ldcv(reinterpret_cast<const uint2*>(c1) + elem4);
                const uint2 p2 = __ldcv(reinterpret_cast<const uint2*>(c2) + elem4);
                const uint2 p3 = __ldcv(reinterpret_cast<const uint2*>(c3) + elem4);

                s_c0[0] = static_cast<uint16_t>(p0.x & 0xFFFFu); s_c0[1] = static_cast<uint16_t>(p0.x >> 16);
                s_c0[2] = static_cast<uint16_t>(p0.y & 0xFFFFu); s_c0[3] = static_cast<uint16_t>(p0.y >> 16);
                s_c1[0] = static_cast<uint16_t>(p1.x & 0xFFFFu); s_c1[1] = static_cast<uint16_t>(p1.x >> 16);
                s_c1[2] = static_cast<uint16_t>(p1.y & 0xFFFFu); s_c1[3] = static_cast<uint16_t>(p1.y >> 16);
                s_c2[0] = static_cast<uint16_t>(p2.x & 0xFFFFu); s_c2[1] = static_cast<uint16_t>(p2.x >> 16);
                s_c2[2] = static_cast<uint16_t>(p2.y & 0xFFFFu); s_c2[3] = static_cast<uint16_t>(p2.y >> 16);
                s_c3[0] = static_cast<uint16_t>(p3.x & 0xFFFFu); s_c3[1] = static_cast<uint16_t>(p3.x >> 16);
                s_c3[2] = static_cast<uint16_t>(p3.y & 0xFFFFu); s_c3[3] = static_cast<uint16_t>(p3.y >> 16);

                uint16_t bf[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (!certify_elem4(s_c0[k], e0, s_c1[k], e1, s_c2[k], e2, s_c3[k], e3, bf[k])) {
                        m4 |= (1u << k);
                    }
                }
                if ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u) {
                    uint2 out_pk;
                    out_pk.x = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
                    out_pk.y = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);
                    st_u2_ef(reinterpret_cast<uint2*>(out_bf16) + elem4, out_pk, ef);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) out_bf16[base_idx + k] = bf[k];
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = base_idx + k;
                    if (idx < cnt) {
                        s_c0[k] = __ldcv(c0 + idx);
                        s_c1[k] = __ldcv(c1 + idx);
                        s_c2[k] = __ldcv(c2 + idx);
                        s_c3[k] = __ldcv(c3 + idx);
                        uint16_t bf = 0u;
                        if (certify_elem4(s_c0[k], e0, s_c1[k], e1, s_c2[k], e2, s_c3[k], e3, bf)) {
                            out_bf16[idx] = bf;
                        } else {
                            out_bf16[idx] = 0u;
                            m4 |= (1u << k);
                        }
                    }
                }
            }
        }

        uint32_t bm = m4 << (sub_lane * 4u);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 1);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 2);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 4);
        if (b < b_end && sub_lane == 0u) {
            bitmap[b] = bm;
        }

        const uint32_t cnt4 = static_cast<uint32_t>(__popc(m4));
        uint32_t incl = cnt4;
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= static_cast<uint32_t>(off)) incl += t;
        }
        if (lane == 31u) warp_totals[wid] = incl;
        __syncthreads();

        if (wid == 0u) {
            uint32_t wt = (lane < 8u) ? warp_totals[lane] : 0u;
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= static_cast<uint32_t>(off)) wt += t;
            }
            if (lane < 8u) warp_totals[lane] = wt;
        }
        __syncthreads();

        const uint32_t tile_tot = warp_totals[7];
        if (tile_tot > 0u) {
            if (ovf == 0u && static_cast<size_t>(cta_cnt + tile_tot) <= stash_cap) {
                const uint32_t prev_warps = (wid > 0u) ? warp_totals[wid - 1u] : 0u;
                uint32_t pos = cta_cnt + prev_warps + incl - cnt4;
                if (m4 != 0u) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if ((m4 >> k) & 1u) {
                            UncertStash st;
                            st.idx = static_cast<uint32_t>(base_idx + k);
                            st.c0 = s_c0[k]; st.c1 = s_c1[k]; st.c2 = s_c2[k]; st.c3 = s_c3[k];
                            st.em0 = e0; st.em1 = e1; st.em2 = e2; st.em3 = e3;
                            st_u4_ef(reinterpret_cast<uint4*>(cta_stash + pos),
                                     *reinterpret_cast<const uint4*>(&st), ef);
                            ++pos;
                        }
                    }
                }
            } else {
                ovf = 1u;
            }
            cta_cnt += tile_tot;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        cta_counts[blockIdx.x] = cta_cnt;
        cta_overflow[blockIdx.x] = ovf;
    }
}

// Conditional backup of Round-1 RX ring buffers into HBM ONLY when any CTA overflowed
// (>25% uncertified adversarial case). Zero bytes copied (~1 us no-op) on normal LLM inputs!
static __global__ void ds41_cdfp16_backup_r1_if_overflow_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const uint32_t* __restrict__ d_cta_overflow,
    int n_ctas,
    size_t r1_bytes,
    size_t backup_stride,
    uint8_t* __restrict__ d_r1_rx_backup,
    const ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    __shared__ int s_need_backup;
    if (threadIdx.x < 32) {
        uint32_t any = 0u;
        for (int i = threadIdx.x; i < n_ctas; i += 32) {
            any |= d_cta_overflow[i];
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, any != 0u);
        if (threadIdx.x == 0) {
            const bool fault = ds ? (ds->fault_cached != 0u)
                                  : (ds41::comm::ds41_ring_load_fault_device(ctrl) != 0u);
            s_need_backup = (!fault && mask != 0u) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_need_backup) return;

    const uint64_t seq = ds ? ds->gpu_seq_counter
                            : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter));
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, init_seq);
    const uint8_t* rx[3];
    if (ds) {
        rx[0] = ds->rx_buf[sidx][0];
        rx[1] = ds->rx_buf[sidx][1];
        rx[2] = ds->rx_buf[sidx][2];
    } else {
        const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        rx[0] = slot->dev_rx_buf[0];
        rx[1] = slot->dev_rx_buf[1];
        rx[2] = slot->dev_rx_buf[2];
    }

    // r1_bytes is always 16B-aligned; rx_buf and d_r1_rx_backup are 256B-aligned.
    const size_t vec_per_peer = r1_bytes >> 4;
    const size_t total_vec = 3u * vec_per_peer;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total_vec; idx += stride) {
        const size_t k = idx / vec_per_peer;
        const size_t v = idx - k * vec_per_peer;
        const uint4* s4 = reinterpret_cast<const uint4*>(rx[k]);
        uint4* d4 = reinterpret_cast<uint4*>(d_r1_rx_backup + k * backup_stride);
        d4[v] = __ldcv(s4 + v);
    }
}

// ============================================================================
// 3. Round-2b Variable-Length Sparse Patch TX Stage & RX Unpack Kernels
// ============================================================================

static __global__ void ds41_cdfp16_stage_var_patch_tx_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    size_t max_slice_bytes,
    const uint32_t* __restrict__ d_peer_n_uncert,
    const uint32_t* __restrict__ d_n_esc32_4r,
    Cdfp16PatchPtrs4 src_ptrs,
    ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    uint8_t* tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = ds->tx_buf[sidx];
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        ds41::comm::GpuDirectRingSlot* slot =
            &ctrl->slots[ds41::comm::ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41::comm::ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = slot->dev_tx_buf;
    }

    const int k = static_cast<int>(blockIdx.y);
    const int peer = ds41::comm::ring_peer_rank(self_rank, k);
    const uint32_t n_u = d_peer_n_uncert[k];
    const uint32_t n_e = d_n_esc32_4r[peer];
    const size_t low11_w = patch_low11_words(n_u);
    const size_t low11_pad_bytes = r2_low11_padded_bytes(n_u);
    const size_t total_bytes = r2_patch_wire_bytes(n_u, n_e);

    if (total_bytes > max_slice_bytes) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                            static_cast<unsigned int>(ds41::comm::kRingStatusInvalidBounds));
            __threadfence_system();
            if (ds) ds->fault_cached = 1u;
        }
        return;
    }

    uint8_t* dst = tx_base + static_cast<size_t>(k) * max_slice_bytes;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint4 hdr_u4;
        hdr_u4.x = ds41::comm::kRingVarSliceMagic;
        hdr_u4.y = static_cast<uint32_t>(total_bytes);
        hdr_u4.z = n_u;
        hdr_u4.w = n_e;
        __stcg(reinterpret_cast<uint4*>(dst), hdr_u4);
        if (low11_pad_bytes > low11_w * sizeof(uint32_t)) {
            __stcg(reinterpret_cast<uint32_t*>(dst + kWirePatchHeaderBytes) + low11_w, 0u);
        }
    }

    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const uint32_t* __restrict__ s_low11 = src_ptrs.low11[peer];
    uint32_t* __restrict__ d_low11 = reinterpret_cast<uint32_t*>(dst + kWirePatchHeaderBytes);
    for (size_t i = tid; i < low11_w; i += stride) {
        __stcg(d_low11 + i, s_low11[i]);
    }

    const uint2* __restrict__ s_esc = reinterpret_cast<const uint2*>(src_ptrs.esc32[peer]);
    uint2* __restrict__ d_esc = reinterpret_cast<uint2*>(dst + kWirePatchHeaderBytes + low11_pad_bytes);
    for (size_t i = tid; i < static_cast<size_t>(n_e); i += stride) {
        __stcg(d_esc + i, s_esc[i]);
    }
}

static __global__ void ds41_cdfp16_unpack_var_patch_rx_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    size_t cnt,
    size_t max_slice_bytes,
    const uint32_t* __restrict__ d_n_uncert_self,
    uint32_t* __restrict__ d_n_esc32_4r,
    Cdfp16PatchPtrs4 dst_ptrs,
    ds41::comm::GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const uint8_t* rx_ptr = nullptr;
    const int k = static_cast<int>(blockIdx.y);
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        rx_ptr = ds->rx_buf[sidx][k];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41::comm::ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
        const ds41::comm::GpuDirectRingSlot* slot =
            &ctrl->slots[ds41::comm::ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        rx_ptr = slot->dev_rx_buf[k];
    }

    const uint4 hdr_u4 = __ldcv(reinterpret_cast<const uint4*>(rx_ptr));
    const uint32_t magic       = hdr_u4.x;
    const uint32_t total_bytes = hdr_u4.y;
    const uint32_t n_u         = hdr_u4.z;
    const uint32_t n_e         = hdr_u4.w;
    const uint32_t expected_nu = *d_n_uncert_self;

    const size_t low11_w = patch_low11_words(n_u);
    const size_t low11_pad_bytes = r2_low11_padded_bytes(n_u);
    const size_t expected_total = r2_patch_wire_bytes(n_u, n_e);

    if (magic != ds41::comm::kRingVarSliceMagic ||
        n_u != expected_nu ||
        static_cast<size_t>(n_e) > cnt ||
        static_cast<size_t>(total_bytes) != expected_total ||
        static_cast<size_t>(total_bytes) > max_slice_bytes) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                            static_cast<unsigned int>(ds41::comm::kRingStatusTransportFailed));
            __threadfence_system();
            if (ds) ds->fault_cached = 1u;
        }
        return;
    }

    const int peer = ds41::comm::ring_peer_rank(self_rank, k);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_n_esc32_4r[peer] = n_e;
    }

    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const uint32_t* __restrict__ s_low11 = reinterpret_cast<const uint32_t*>(rx_ptr + kWirePatchHeaderBytes);
    uint32_t* __restrict__ d_low11 = dst_ptrs.low11[peer];
    for (size_t i = tid; i < low11_w; i += stride) {
        d_low11[i] = __ldcv(s_low11 + i);
    }

    const uint2* __restrict__ s_esc = reinterpret_cast<const uint2*>(rx_ptr + kWirePatchHeaderBytes + low11_pad_bytes);
    uint2* __restrict__ d_esc = reinterpret_cast<uint2*>(dst_ptrs.esc32[peer]);
    for (size_t i = tid; i < static_cast<size_t>(n_e); i += stride) {
        d_esc[i] = __ldcv(s_esc + i);
    }
}

// ============================================================================
// 4. Full Chunked 100% Async GPU-Polled Direct-MR CDFP-16 ReduceScatter Launch
// ============================================================================

inline cudaError_t launch_cdfp16_ring_reducescatter_f32_to_bf16(
    ds41::comm::GpuDirectRingControl* d_ctrl,
    ds41::comm::GpuRingDevState* d_ds,
    Cdfp16RingWorkspace& ws,
    int self_rank,
    const float* d_in,
    uint16_t* d_out_bf16,
    size_t total_elems,
    size_t slot_cap_bytes,
    bool rsbal_enabled,
    int block_cap,
    cudaStream_t stream
) {
    if (total_elems == 0u) return cudaSuccess;
    if (!d_ctrl || !d_in || !d_out_bf16 || !ws.ready() ||
        (total_elems % 4u) != 0u || self_rank < 0 || self_rank >= 4) {
        return cudaErrorInvalidValue;
    }

    const size_t q_elems = total_elems / 4u;
    const size_t max_slot_elems = max_chunk_elems_for_slot_cap(slot_cap_bytes);
    const size_t chunk_cap_elems = std::min(ws.cap_elems, max_slot_elems);
    if (chunk_cap_elems < kBlockSize) {
        return cudaErrorInvalidValue;
    }

    const uint32_t r1_flags =
        (rsbal_enabled ? ds41::comm::kRingFlagRsbalDualRail : ds41::comm::kRingFlagNone) |
        ds41::comm::kRingFlagInlineHint;
    // Variable-length Round-2b ALWAYS uses deterministic dual-rail from `rsbal_enabled`
    // (every slice >= 16 B >= 2 B) so sender & receiver agree on rails without knowing peer length!
    const uint32_t r2_flags =
        (rsbal_enabled ? ds41::comm::kRingFlagForceDualRail : ds41::comm::kRingFlagNone) |
        ds41::comm::kRingFlagInlineHint;

    const unsigned int cap_blocks = static_cast<unsigned int>((block_cap > 0) ? block_cap : 48);

    Cdfp16PatchPtrs4 patch_ptrs{};
    for (int r = 0; r < 4; ++r) {
        patch_ptrs.low11[r] = ws.d_patch_low11_4r[r];
        patch_ptrs.esc32[r] = ws.d_patch_esc32_4r[r];
    }

    for (size_t chunk_off = 0u; chunk_off < q_elems; chunk_off += chunk_cap_elems) {
        const size_t cnt = std::min(chunk_cap_elems, q_elems - chunk_off);
        const size_t codes_bytes = r1_codes_bytes(cnt);
        const size_t r1_bytes = r1_wire_bytes(cnt);
        const size_t bmap_bytes = bitmap_bytes(cnt);
        const size_t patch_slot_stride = r2_max_patch_wire_bytes(cnt);
        cudaError_t lerr = cudaSuccess;

        // ---- Step 1: Round-1 Encode -> Ring TX (`PREFILL_RS_F32_TO_BF16`) ----
        if (d_ds) {
            ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        const size_t n_full_blocks = cnt >> 5;
        if (n_full_blocks > 0u) {
            const unsigned int enc_x = static_cast<unsigned int>(
                std::min<size_t>(cap_blocks, std::max<size_t>(1u, (n_full_blocks + 31u) / 32u)));
            ds41_cdfp16_encode_4q_ring_tx_kernel<<<dim3(enc_x, 4u), 256, 0, stream>>>(
                d_ctrl, d_in, q_elems, chunk_off, cnt, codes_bytes, r1_bytes,
                ws.emax_stride_bytes, ws.d_codes_self, ws.d_emax_self, ws.d_emax_peer_tx, d_ds);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        if ((cnt & 31u) != 0u) {
            ds41_cdfp16_encode_4q_ring_tx_tail_kernel<<<4, 32, 0, stream>>>(
                d_ctrl, d_in, q_elems, chunk_off, cnt, codes_bytes, r1_bytes,
                ws.emax_stride_bytes, ws.d_codes_self, ws.d_emax_self, ws.d_emax_peer_tx, d_ds);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, ds41::comm::GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
            static_cast<uint64_t>(r1_bytes / sizeof(float)),
            static_cast<uint32_t>(sizeof(float)), r1_flags, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        ds41::comm::ds41_ring_wait_ready_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(r1_bytes / sizeof(float)), 40000000u, 0ull, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        // ---- Step 2: Certify + Reduce4 Directly from Ring RX + Conditional Overflow Backup ----
        const int n_ctas = certify_num_ctas(cnt);
        const size_t stash_cap = stash_cap_per_cta(cnt, n_ctas);
        ds41_cdfp16_certify_ring_rx_kernel<<<n_ctas, 256, 0, stream>>>(
            d_ctrl, ws.d_codes_self, ws.d_emax_self, cnt, codes_bytes,
            d_out_bf16 + chunk_off, ws.bitmap_ptr(self_rank),
            ws.d_stash, stash_cap, ws.d_cta_counts, ws.d_cta_overflow, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        cdfp16_scan_cta_counts_kernel<<<1, 256, 0, stream>>>(
            ws.d_cta_counts, n_ctas, ws.d_cta_offsets, ws.d_n_uncert_self);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        const unsigned int bkp_blocks = static_cast<unsigned int>(
            std::min<size_t>(cap_blocks, std::max<size_t>(1u, ((3u * (r1_bytes >> 4)) + 255u) / 256u)));
        ds41_cdfp16_backup_r1_if_overflow_kernel<<<bkp_blocks, 256, 0, stream>>>(
            d_ctrl, ws.d_cta_overflow, n_ctas, r1_bytes, ws.r1_backup_stride,
            ws.d_r1_rx_backup, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        // ---- Step 3: Round-2a Bitmap Broadcast (`ALLGATHER_BYTES_1HOP`) ----
        if (d_ds) {
            ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        const size_t bm_stage_work = ((bmap_bytes & 15u) == 0u) ? (bmap_bytes >> 4) : bmap_bytes;
        const unsigned int bm_stage_blk = static_cast<unsigned int>(
            std::min<size_t>(cap_blocks, std::max<size_t>(1u, (bm_stage_work + 255u) / 256u)));
        ds41::comm::ds41_ring_stage_tx_bytes_kernel<<<bm_stage_blk, 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<const uint8_t*>(ws.bitmap_ptr(self_rank)),
            static_cast<uint64_t>(bmap_bytes), d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
            static_cast<uint64_t>(bmap_bytes), 1u, r1_flags, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(bmap_bytes), 40000000u, 0ull, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        const size_t bm_unpack_work = ((bmap_bytes & 15u) == 0u)
            ? ((3u * bmap_bytes) >> 4) : (3u * bmap_bytes);
        const unsigned int bm_unpack_blk = static_cast<unsigned int>(
            std::min<size_t>(cap_blocks, std::max<size_t>(1u, (bm_unpack_work + 255u) / 256u)));
        ds41::comm::ds41_ring_unpack_allgather_bytes_kernel<<<bm_unpack_blk, 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<uint8_t*>(ws.d_bitmaps_4r),
            static_cast<uint64_t>(bmap_bytes),
            static_cast<uint64_t>(ws.bmap_stride_bytes),
            0ull, 0ull, /*skip_self=*/1u, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        // ---- Step 4: Pack 3 Peer Sparse Patches -> Stage Variable TX -> Signal Round-2b ----
        if (d_ds) {
            ds41::comm::ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        for (int k = 0; k < 3; ++k) {
            const int peer = ds41::comm::ring_peer_rank(self_rank, k);
            launch_bitmap_to_uncert_idx(
                ws.bitmap_ptr(peer), cnt, ws.d_scan_counts, ws.d_scan_offsets,
                ws.d_uncert_idx, ws.d_peer_n_uncert + k, stream);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
            launch_pack_patch(
                d_in + static_cast<size_t>(peer) * q_elems + chunk_off,
                ws.emax_peer_tx_ptr(k), ws.d_uncert_idx, ws.d_peer_n_uncert + k,
                ws.d_patch_low11_4r[peer], ws.d_patch_esc32_4r[peer],
                ws.d_n_esc32_4r + peer, stream);
            if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        }
        const unsigned int patch_x = std::max<unsigned int>(1u, std::min<unsigned int>(cap_blocks, 16u));
        ds41_cdfp16_stage_var_patch_tx_kernel<<<dim3(patch_x, 3u), 256, 0, stream>>>(
            d_ctrl, patch_slot_stride, ws.d_peer_n_uncert, ws.d_n_esc32_4r, patch_ptrs, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        ds41::comm::ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, ds41::comm::GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
            static_cast<uint64_t>(patch_slot_stride), 1u, r2_flags, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        // ---- Step 5: Overlap Self Patch Packing with NIC Round-2b, Wait, Unpack & Apply ----
        launch_bitmap_to_uncert_idx(
            ws.bitmap_ptr(self_rank), cnt, ws.d_scan_counts, ws.d_scan_offsets,
            ws.d_uncert_idx, ws.d_n_uncert_chk, stream);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        launch_pack_patch(
            d_in + static_cast<size_t>(self_rank) * q_elems + chunk_off,
            ws.d_emax_self, ws.d_uncert_idx, ws.d_n_uncert_self,
            ws.d_patch_low11_4r[self_rank], ws.d_patch_esc32_4r[self_rank],
            ws.d_n_esc32_4r + self_rank, stream);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(patch_slot_stride), 40000000u, 0ull, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
        ds41_cdfp16_unpack_var_patch_rx_kernel<<<dim3(patch_x, 3u), 256, 0, stream>>>(
            d_ctrl, cnt, patch_slot_stride, ws.d_n_uncert_self, ws.d_n_esc32_4r, patch_ptrs, d_ds);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

        const uint16_t* c_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        const uint8_t*  em_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
        c_ptrs[self_rank]  = ws.d_codes_self;
        em_ptrs[self_rank] = ws.d_emax_self;
        for (int k = 0; k < 3; ++k) {
            const int peer = ds41::comm::ring_peer_rank(self_rank, k);
            const uint8_t* bkp = ws.r1_rx_backup_ptr(k);
            c_ptrs[peer]  = reinterpret_cast<const uint16_t*>(bkp);
            em_ptrs[peer] = bkp + codes_bytes;
        }
        const uint32_t* p_ptrs[4]{
            ws.d_patch_low11_4r[0], ws.d_patch_low11_4r[1],
            ws.d_patch_low11_4r[2], ws.d_patch_low11_4r[3]};
        const EscapePatch* e_ptrs[4]{
            ws.d_patch_esc32_4r[0], ws.d_patch_esc32_4r[1],
            ws.d_patch_esc32_4r[2], ws.d_patch_esc32_4r[3]};
        const uint32_t* ne_ptrs[4]{
            ws.d_n_esc32_4r + 0, ws.d_n_esc32_4r + 1,
            ws.d_n_esc32_4r + 2, ws.d_n_esc32_4r + 3};

        launch_apply_patch_reduce4(
            cnt, ws.d_stash, ws.d_cta_counts, ws.d_cta_offsets, ws.d_cta_overflow,
            c_ptrs, em_ptrs, p_ptrs, e_ptrs, ne_ptrs,
            ws.d_uncert_idx, ws.d_n_uncert_self, ws.cap_elems, ws.d_uncert_f32_4r,
            ws.d_any_esc_u_list, ws.d_any_esc_idx_list, ws.d_n_any_esc,
            d_out_bf16 + chunk_off, stream);
        if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    }

    return cudaSuccess;
}

// Pre-load CDFP-16 + ring CUDA kernels at startup so default CUDA_MODULE_LOADING=LAZY
// never triggers a first-layer driver lock that serializes `stream_` behind `comm_stream_`!
inline void preload_cdfp16_ring_kernels() noexcept {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_wait_send_credit_1thread_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_signal_ready_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_wait_ready_1thread_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_wait_peer_flags_1thread_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_stage_tx_bytes_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41::comm::ds41_ring_unpack_allgather_bytes_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_encode_4q_ring_tx_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_encode_4q_ring_tx_tail_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_certify_ring_rx_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_backup_r1_if_overflow_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_stage_var_patch_tx_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(ds41_cdfp16_unpack_var_patch_rx_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_zero_u32_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_scan_cta_counts_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_bitmap_count_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_bitmap_compact_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_pack_patch_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_apply_patch_stashed_4r_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_scatter_esc32_4r_kernel));
    (void)cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(cdfp16_finalize_any_esc_reduce4_kernel));
}

}  // namespace ds41::cdfp16::cuda
