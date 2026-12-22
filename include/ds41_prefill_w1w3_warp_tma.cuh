#pragma once
// ============================================================================
// include/ds41_prefill_w1w3_warp_tma.cuh — Pass 16A Lossless (0-ULP)
//   3-Stage 90.9 KiB SMEM Expert-Local Prefill MoE W1W3 Kernel
//   + Partitioned [A | B] CSR Kernels for Hybrid 16K W1W3 / Split 8K+8K W2
//   (Blackwell GB10 sm_121a)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_ldmatrix_moe.cuh`),
// or standalone inside `tests/test_p16a_w1w3_gpu.cu`.
//
// GB10 sm_121a Silicon-Verified Microarchitecture (100% 0-ULP bit-exact):
//   1. 3-stage unrolled-by-3 `cp.async` pipeline (`cp.async.wait_group 1` in
//      steady state, compile-time constant stage indices 0/1/2):
//        Dynamic SMEM = 3 * (128*128 + 96*64 + 96*64) = 86,016 B
//        Static  SMEM = smSFA[3][128] (1,536) + smSFB1[3][96] (1,152)
//                     + smSFB3[3][96] (1,152) + sm_rids[128] (512)
//                     + sm_rw[128] (512) = 4,864 B (+ 16 B persistent work_id)
//        Total   SMEM = 90,880 B (88.75 KiB <= 99 KiB GB10 block SMEM cap!)
//      384 threads (2 M-warps x 6 N-warps), `__maxnreg__(144)`, 0 B spills.
//   2. Expert-local N-major work table (`rt_p16a_build_expert_work_kernel`):
//      Groups all M-tiles of `(expert, nt)` strictly consecutively AND keeps
//      all `6 * M_e` tiles of each expert contiguous so the 384 MXFP4 weights
//      stay hot in GB10's 24 MiB L2 across sibling tiles. Non-persistent 1D
//      grid launch (`PERSISTENT=false`) avoids outer-loop register/GigaThread
//      overhead (`-2.0 ms/L` vs persistent 48-CTA on GB10!) and seamlessly
//      expands from 40 -> 48 SMs when overlapping RoCE collectives; a 48-CTA
//      persistent specialization (`PERSISTENT=true`) is also provided.
//   3. Register-hoisted `h_rid[A_ITERS]`, `x_sc_row_ptr`, and 16B `hyb_w[0..3]`
//      scale-burst reuse across scale modes (`mode 1` full preload, `mode 2`
//      16-step burst, `RAW` + `x_scale` 4-step `uint4` burst) eliminate
//      redundant SMEM loads and L1 thrashing under GB10's 90.9 KiB SMEM carveout.
//   4. Fixed L2 eviction policy:
//      - Single-M-tile experts (`m_cnt <= M_TILE`): `W` = `evict_first`.
//      - Multi-M-tile experts (`m_cnt > M_TILE`): ALL sibling M-tiles (incl.
//        fast partial tail tiles!) tag `W` = `evict_last` so fast tails warm
//        L2 for full sibling M-tiles instead of evicting `W` early.
//      - `X` = `(nt < n_tiles - 1) ? evict_last : evict_first`.
//      - Output stores (`act_fp8_out`, `act_sc_out`) stream `evict_first`.
//   5. Identical `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.
//      m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` ascending K32 reduction order
//      and `exact1214_swiglu_rw` BF16/UE8M0 epilogue -> 0 bit diffs!
// ============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

template <int M_TILE>
__host__ __device__ constexpr int ds41_w1w3_p16a_dyn_smem_bytes() {
    static_assert(M_TILE == 64 || M_TILE == 128);
    constexpr int N_TILE = 96;
    constexpr int STAGES = 3;
    // M_TILE=128: 3 * (16384 + 6144 + 6144) = 86,016 B (+ 4,864 B static = 90,880 B <= 101,376 B)
    // M_TILE=64:  3 * ( 8192 + 6144 + 6144) = 61,440 B (+ 4,096 B static = 65,536 B)
    return STAGES * (M_TILE * 128 + 2 * N_TILE * 64);
}

// Compact 8-byte expert-local work descriptor: `(ei, nt, m_off)`.
struct Ds41P16aWorkItem {
    int16_t ei;
    int16_t nt;
    int32_t m_off;
};

// Build expert-local N-major work table from `expert_offs[0..n_act]` in 1 CTA (< 3 us).
// For each active expert `ei` (in ascending order):
//   for nt = 0 .. n_tiles - 1:
//     for mi = 0 .. n_mt - 1:
//       emit {ei, nt, mi * m_tile_sz}
// Places all M-tiles of `(e, nt)` strictly adjacent for maximum L2 weight reuse
// while keeping all `n_tiles * n_mt` tiles of expert `e` contiguous for X reuse.
__global__ void rt_p16a_build_expert_work_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ d_num_active,
    int m_tile_sz,
    int n_tiles,
    int max_work,
    Ds41P16aWorkItem* __restrict__ out_work,
    int32_t* __restrict__ out_num_work
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int n_act = *d_num_active;
    int total = 0;
    for (int ei = 0; ei < n_act; ++ei) {
        const int cnt = expert_offs[ei + 1] - expert_offs[ei];
        if (cnt <= 0) continue;
        const int n_mt = (cnt + m_tile_sz - 1) / m_tile_sz;
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int mi = 0; mi < n_mt; ++mi) {
                if (total < max_work) {
                    out_work[total++] = Ds41P16aWorkItem{
                        static_cast<int16_t>(ei),
                        static_cast<int16_t>(nt),
                        mi * m_tile_sz
                    };
                }
            }
        }
    }
    *out_num_work = total;
}

// ============================================================================
// Partitioned [A | B] CSR Pack Kernels for Hybrid 16K W1W3 + Split 8K+8K W2
//
// Layout for each active expert `ei` (`e = active_exp[ei]`):
//   [ expert_offs[ei] .. expert_mid[ei]    ) : Half A pairs (tok in [0, Ma))
//   [ expert_mid[ei]  .. expert_offs[ei+1] ) : Half B pairs (tok in [Ma, M))
//
// - Unified W1W3 runs over `[expert_offs[ei], expert_offs[ei+1])`: reads all
//   384 MXFP4 experts ONCE for the full 16K chunk with ZERO A/B boundary padding.
// - Partitioned W2 A runs over `[expert_offs[ei], expert_mid[ei])` (tok_sub=0,
//   m_est=Ma) with 512-col L2-resident bands (`<= 16 MiB` inside 24 MiB L2).
// - Partitioned W2 B runs over `[expert_mid[ei], expert_offs[ei+1])` (tok_sub=Ma,
//   m_est=Mb) overlapping 100% with RS A, with 512-col L2-resident bands.
// ============================================================================
#include "ds41_prefill_csr_scan_ab.cuh"

__global__ void rt_moe_pack_csr_hist_ab_kernel(
    const int32_t* __restrict__ eids_a, // [n_pairs_a]
    int n_pairs_a,
    const int32_t* __restrict__ eids_b, // [n_pairs_b]
    int n_pairs_b,
    int32_t* __restrict__ blk_cnt_a,    // [48, 384]
    int32_t* __restrict__ blk_cnt_b     // [48, 384]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_a[ds41::kNumRoutedExperts];
    __shared__ int32_t sm_b[ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        sm_a[e] = 0;
        sm_b[e] = 0;
    }
    __syncthreads();

    const int chunk_a = (n_pairs_a + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int a0 = b * chunk_a;
    const int a1 = min(n_pairs_a, a0 + chunk_a);
    for (int i = a0 + tid; i < a1; i += 256) {
        const int e = __ldg(eids_a + i);
        if (e >= 0 && e < ds41::kNumRoutedExperts) atomicAdd(&sm_a[e], 1);
    }

    const int chunk_b = (n_pairs_b + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int b0 = b * chunk_b;
    const int b1 = min(n_pairs_b, b0 + chunk_b);
    for (int i = b0 + tid; i < b1; i += 256) {
        const int e = __ldg(eids_b + i);
        if (e >= 0 && e < ds41::kNumRoutedExperts) atomicAdd(&sm_b[e], 1);
    }
    __syncthreads();

    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        blk_cnt_a[b * ds41::kNumRoutedExperts + e] = sm_a[e];
        blk_cnt_b[b * ds41::kNumRoutedExperts + e] = sm_b[e];
    }
}

__global__ void rt_moe_pack_csr_scatter_ab_kernel(
    const int32_t* __restrict__ eids_a,     // [n_pairs_a]
    const float* __restrict__ rw_a,         // [n_pairs_a]
    int n_pairs_a,
    const int32_t* __restrict__ eids_b,     // [n_pairs_b]
    const float* __restrict__ rw_b,         // [n_pairs_b]
    int n_pairs_b,
    int tok_offset_b,                       // Ma
    const int32_t* __restrict__ blk_off_a,  // [48, 384]
    const int32_t* __restrict__ blk_off_b,  // [48, 384]
    int32_t* __restrict__ expert_rows,      // [n_pairs_a + n_pairs_b]
    float* __restrict__ pair_rw,            // [n_pairs_a + n_pairs_b]
    int32_t* __restrict__ tok_to_pairs,     // [n_pairs_a + n_pairs_b]
    uint8_t* __restrict__ pair_slot         // [n_pairs_a + n_pairs_b]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cur_a[ds41::kNumRoutedExperts];
    __shared__ int32_t sm_cur_b[ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        sm_cur_a[e] = blk_off_a[b * ds41::kNumRoutedExperts + e];
        sm_cur_b[e] = blk_off_b[b * ds41::kNumRoutedExperts + e];
    }
    __syncthreads();

    const int chunk_a = (n_pairs_a + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int a0 = b * chunk_a;
    const int a1 = min(n_pairs_a, a0 + chunk_a);
    for (int i = a0 + tid; i < a1; i += 256) {
        const int e = __ldg(eids_a + i);
        if (e >= 0 && e < ds41::kNumRoutedExperts) {
            const int dst = atomicAdd(&sm_cur_a[e], 1);
            const int tok = i / ds41::kTopK;
            expert_rows[dst] = tok;
            pair_rw[dst] = __ldg(rw_a + i);
            if (tok_to_pairs) tok_to_pairs[i] = dst;
            if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i - tok * ds41::kTopK);
        }
    }

    const int chunk_b = (n_pairs_b + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int b0 = b * chunk_b;
    const int b1 = min(n_pairs_b, b0 + chunk_b);
    for (int i = b0 + tid; i < b1; i += 256) {
        const int e = __ldg(eids_b + i);
        if (e >= 0 && e < ds41::kNumRoutedExperts) {
            const int dst = atomicAdd(&sm_cur_b[e], 1);
            const int tok_b = i / ds41::kTopK;
            expert_rows[dst] = tok_offset_b + tok_b;
            pair_rw[dst] = __ldg(rw_b + i);
            if (tok_to_pairs) tok_to_pairs[n_pairs_a + i] = dst;
            if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i - tok_b * ds41::kTopK);
        }
    }
}

// Pass 21B: Zero-Unpack Direct `moe_ag_buf` Partitioned [A | B] CSR Histogram & Scatter!
// Reads `eids` (`+5280`) and `rw` (`+5304`) directly from packed `moe_ag_buf [M, 5328]`
// with exact 0-ULP bit-identical block partitioning and scatter order.
__global__ void rt_moe_pack_csr_hist_ab_packed_kernel(
    const uint8_t* __restrict__ ag_a, // [Ma, row_bytes]
    int n_pairs_a,
    const uint8_t* __restrict__ ag_b, // [Mb, row_bytes]
    int n_pairs_b,
    int row_bytes,
    int eids_off,
    int32_t* __restrict__ blk_cnt_a,  // [48, 384]
    int32_t* __restrict__ blk_cnt_b   // [48, 384]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_a[ds41::kNumRoutedExperts];
    __shared__ int32_t sm_b[ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        sm_a[e] = 0;
        sm_b[e] = 0;
    }
    __syncthreads();

    const int chunk_a = (n_pairs_a + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int a0 = b * chunk_a;
    const int a1 = min(n_pairs_a, a0 + chunk_a);
    for (int i = a0 + tid; i < a1; i += 256) {
        const int tok = i / ds41::kTopK;
        const int slot = i - tok * ds41::kTopK;
        const int32_t* ep = reinterpret_cast<const int32_t*>(ag_a + static_cast<size_t>(tok) * row_bytes + eids_off);
        const int e = __ldg(ep + slot);
        if (e >= 0 && e < ds41::kNumRoutedExperts) atomicAdd(&sm_a[e], 1);
    }

    const int chunk_b = (n_pairs_b + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int b0 = b * chunk_b;
    const int b1 = min(n_pairs_b, b0 + chunk_b);
    for (int i = b0 + tid; i < b1; i += 256) {
        const int tok = i / ds41::kTopK;
        const int slot = i - tok * ds41::kTopK;
        const int32_t* ep = reinterpret_cast<const int32_t*>(ag_b + static_cast<size_t>(tok) * row_bytes + eids_off);
        const int e = __ldg(ep + slot);
        if (e >= 0 && e < ds41::kNumRoutedExperts) atomicAdd(&sm_b[e], 1);
    }
    __syncthreads();

    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        blk_cnt_a[b * ds41::kNumRoutedExperts + e] = sm_a[e];
        blk_cnt_b[b * ds41::kNumRoutedExperts + e] = sm_b[e];
    }
}

__global__ void rt_moe_pack_csr_scatter_ab_packed_kernel(
    const uint8_t* __restrict__ ag_a,       // [Ma, row_bytes]
    int n_pairs_a,
    const uint8_t* __restrict__ ag_b,       // [Mb, row_bytes]
    int n_pairs_b,
    int tok_offset_b,                       // Ma
    int row_bytes,
    int eids_off,
    int rw_off,
    const int32_t* __restrict__ blk_off_a,  // [48, 384]
    const int32_t* __restrict__ blk_off_b,  // [48, 384]
    int32_t* __restrict__ expert_rows,      // [n_pairs_a + n_pairs_b]
    float* __restrict__ pair_rw,            // [n_pairs_a + n_pairs_b]
    int32_t* __restrict__ tok_to_pairs,     // [n_pairs_a + n_pairs_b]
    uint8_t* __restrict__ pair_slot         // [n_pairs_a + n_pairs_b]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cur_a[ds41::kNumRoutedExperts];
    __shared__ int32_t sm_cur_b[ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        sm_cur_a[e] = blk_off_a[b * ds41::kNumRoutedExperts + e];
        sm_cur_b[e] = blk_off_b[b * ds41::kNumRoutedExperts + e];
    }
    __syncthreads();

    const int chunk_a = (n_pairs_a + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int a0 = b * chunk_a;
    const int a1 = min(n_pairs_a, a0 + chunk_a);
    for (int i = a0 + tid; i < a1; i += 256) {
        const int tok = i / ds41::kTopK;
        const int slot = i - tok * ds41::kTopK;
        const uint8_t* row_p = ag_a + static_cast<size_t>(tok) * row_bytes;
        const int e = __ldg(reinterpret_cast<const int32_t*>(row_p + eids_off) + slot);
        if (e >= 0 && e < ds41::kNumRoutedExperts) {
            const int dst = atomicAdd(&sm_cur_a[e], 1);
            expert_rows[dst] = tok;
            pair_rw[dst] = __ldg(reinterpret_cast<const float*>(row_p + rw_off) + slot);
            if (tok_to_pairs) tok_to_pairs[i] = dst;
            if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(slot);
        }
    }

    const int chunk_b = (n_pairs_b + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
    const int b0 = b * chunk_b;
    const int b1 = min(n_pairs_b, b0 + chunk_b);
    for (int i = b0 + tid; i < b1; i += 256) {
        const int tok_b = i / ds41::kTopK;
        const int slot = i - tok_b * ds41::kTopK;
        const uint8_t* row_p = ag_b + static_cast<size_t>(tok_b) * row_bytes;
        const int e = __ldg(reinterpret_cast<const int32_t*>(row_p + eids_off) + slot);
        if (e >= 0 && e < ds41::kNumRoutedExperts) {
            const int dst = atomicAdd(&sm_cur_b[e], 1);
            expert_rows[dst] = tok_offset_b + tok_b;
            pair_rw[dst] = __ldg(reinterpret_cast<const float*>(row_p + rw_off) + slot);
            if (tok_to_pairs) tok_to_pairs[n_pairs_a + i] = dst;
            if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(slot);
        }
    }
}

// Paired 32K W1/W3: 4-way Zero-Unpack Direct `moe_ag_buf` Partitioned [A1 | B1 | A2 | B2] CSR Histogram & Scatter.
__global__ void rt_moe_pack_csr_hist_ab4_packed_kernel(
    const uint8_t* __restrict__ ag_a1, int n_pairs_a1,
    const uint8_t* __restrict__ ag_b1, int n_pairs_b1,
    const uint8_t* __restrict__ ag_a2, int n_pairs_a2,
    const uint8_t* __restrict__ ag_b2, int n_pairs_b2,
    int row_bytes,
    int eids_off,
    int32_t* __restrict__ blk_cnt_a1, // [48, 384]
    int32_t* __restrict__ blk_cnt_b1, // [48, 384]
    int32_t* __restrict__ blk_cnt_a2, // [48, 384]
    int32_t* __restrict__ blk_cnt_b2  // [48, 384]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cnt[4][ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        sm_cnt[0][e] = 0;
        sm_cnt[1][e] = 0;
        sm_cnt[2][e] = 0;
        sm_cnt[3][e] = 0;
    }
    __syncthreads();

    auto count_half = [&](int h, const uint8_t* ag, int n_pairs) {
        const int chunk = (n_pairs + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
        const int lo = b * chunk;
        const int hi = min(n_pairs, lo + chunk);
        for (int i = lo + tid; i < hi; i += 256) {
            const int tok = i / ds41::kTopK;
            const int slot = i - tok * ds41::kTopK;
            const int32_t* ep = reinterpret_cast<const int32_t*>(ag + static_cast<size_t>(tok) * row_bytes + eids_off);
            const int e = __ldg(ep + slot);
            if (e >= 0 && e < ds41::kNumRoutedExperts) atomicAdd(&sm_cnt[h][e], 1);
        }
    };
    count_half(0, ag_a1, n_pairs_a1);
    count_half(1, ag_b1, n_pairs_b1);
    count_half(2, ag_a2, n_pairs_a2);
    count_half(3, ag_b2, n_pairs_b2);
    __syncthreads();

    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        const int dst = b * ds41::kNumRoutedExperts + e;
        blk_cnt_a1[dst] = sm_cnt[0][e];
        blk_cnt_b1[dst] = sm_cnt[1][e];
        blk_cnt_a2[dst] = sm_cnt[2][e];
        blk_cnt_b2[dst] = sm_cnt[3][e];
    }
}

// For in-place gather buffers (DS41_PREFILL_AG_DIRECT_MR), between histogram and scan. After a
// transport fault a late peer write can change the expert ids once they have been counted, and the
// scatter would then run past the counted ranges. With all counts at zero no expert is active, and
// every scatter cursor starts at 0 and stays below one block's share of the pairs.
__global__ void rt_moe_pack_csr_drop_on_fault_kernel(
    const uint32_t* __restrict__ fault,
    int32_t* __restrict__ blk_cnt, // four consecutive [48, 384] arrays
    int n
) {
    if (*fault == 0u) return;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) blk_cnt[i] = 0;
}

__global__ void rt_moe_pack_csr_scatter_ab4_packed_kernel(
    const uint8_t* __restrict__ ag_a1, int n_pairs_a1, int tok_off_a1,
    const uint8_t* __restrict__ ag_b1, int n_pairs_b1, int tok_off_b1,
    const uint8_t* __restrict__ ag_a2, int n_pairs_a2, int tok_off_a2,
    const uint8_t* __restrict__ ag_b2, int n_pairs_b2, int tok_off_b2,
    int row_bytes,
    int eids_off,
    int rw_off,
    const int32_t* __restrict__ blk_off_a1, // [48, 384]
    const int32_t* __restrict__ blk_off_b1, // [48, 384]
    const int32_t* __restrict__ blk_off_a2, // [48, 384]
    const int32_t* __restrict__ blk_off_b2, // [48, 384]
    int32_t* __restrict__ expert_rows,      // [sum n_pairs]
    float* __restrict__ pair_rw,            // [sum n_pairs]
    uint8_t* __restrict__ pair_slot         // [sum n_pairs]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cur[4][ds41::kNumRoutedExperts];
    for (int e = tid; e < ds41::kNumRoutedExperts; e += 256) {
        const int src = b * ds41::kNumRoutedExperts + e;
        sm_cur[0][e] = blk_off_a1[src];
        sm_cur[1][e] = blk_off_b1[src];
        sm_cur[2][e] = blk_off_a2[src];
        sm_cur[3][e] = blk_off_b2[src];
    }
    __syncthreads();

    auto scatter_half = [&](int h, const uint8_t* ag, int n_pairs, int tok_off) {
        const int chunk = (n_pairs + kP16aCsrBlocks - 1) / kP16aCsrBlocks;
        const int lo = b * chunk;
        const int hi = min(n_pairs, lo + chunk);
        for (int i = lo + tid; i < hi; i += 256) {
            const int tok = i / ds41::kTopK;
            const int slot = i - tok * ds41::kTopK;
            const uint8_t* row_p = ag + static_cast<size_t>(tok) * row_bytes;
            const int e = __ldg(reinterpret_cast<const int32_t*>(row_p + eids_off) + slot);
            if (e >= 0 && e < ds41::kNumRoutedExperts) {
                const int dst = atomicAdd(&sm_cur[h][e], 1);
                expert_rows[dst] = tok_off + tok;
                pair_rw[dst] = __ldg(reinterpret_cast<const float*>(row_p + rw_off) + slot);
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(slot);
            }
        }
    };
    scatter_half(0, ag_a1, n_pairs_a1, tok_off_a1);
    scatter_half(1, ag_b1, n_pairs_b1, tok_off_b1);
    scatter_half(2, ag_a2, n_pairs_a2, tok_off_a2);
    scatter_half(3, ag_b2, n_pairs_b2, tok_off_b2);
}

// Build ascending-ei M-tile table over per-expert intervals `[starts[ei], ends[ei])`
// (skips empty experts where `ends[ei] <= starts[ei]`). Used for Partitioned W2 A & B.
__global__ void rt_moe_build_tiles_range_kernel(
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    const int32_t* __restrict__ d_num_active,
    int m_tile_sz,
    int max_tiles,
    int32_t* __restrict__ out_tile_ei,
    int32_t* __restrict__ out_tile_moff,
    int32_t* __restrict__ out_num_tiles
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int n_act = *d_num_active;
    int nt = 0;
    for (int ei = 0; ei < n_act; ++ei) {
        const int cnt = ends[ei] - starts[ei];
        for (int mo = 0; mo < cnt && nt < max_tiles; mo += m_tile_sz) {
            out_tile_ei[nt] = ei;
            out_tile_moff[nt] = mo;
            ++nt;
        }
    }
    *out_num_tiles = nt;
}

// ============================================================================
// Pass 16A: 3-Stage Unrolled-by-3 90.9 KiB SMEM Expert-Local W1W3 Kernel
//   `rt_prefill_moe_w1w3_p16a_kernel<M_TILE, PERSISTENT>`
//
//   - `PERSISTENT = false` (default, silicon-fastest on GB10):
//       1D Expert-Local N-Major grid (`<<<max_work, 384, 86016>>>`) indexing
//       `work_items[blockIdx.x]` when `work_items != nullptr`, or 2D grid
//       `dim3(n_tiles, max_tiles)` fallback when `work_items == nullptr`.
//   - `PERSISTENT = true`:
//       48-CTA persistent expert-local work queue (`atomicAdd(work_ctr, 1u)`)
//       over `work_items[wid]` (or `(wid / n_tiles, wid % n_tiles)`).
// ============================================================================
template <int M_TILE = 128, bool PERSISTENT = false>
__global__ __maxnreg__(144) void rt_prefill_moe_w1w3_p16a_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const Ds41P16aWorkItem* __restrict__ work_items = nullptr,
    const int32_t* __restrict__ d_num_work = nullptr,
    uint32_t* __restrict__ work_ctr = nullptr
) {
    constexpr int N_TILE  = 96;
    constexpr int K_STEP  = 128;
    constexpr int STAGES  = 3;
    constexpr int M_WARPS = 2;
    constexpr int N_WARPS = 6;
    constexpr int M_SUB   = M_TILE / (M_WARPS * 16); // 4 for MT=128, 2 for MT=64
    constexpr int N_SUB   = 2;                       // 16 cols/warp
    constexpr int A_ITERS = (M_TILE * 8 + 383) / 384;// 3 for MT=128, 2 for MT=64
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id / N_WARPS;      // 0..1
    const int nw      = warp_id - mw * N_WARPS; // 0..5
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * 16;

    const int k_blks  = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE;
    const int n_blks  = N >> 5;
    const bool preload_m1 = (K == 5120);

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    const int ln_load   = tid >> 2;
    const int kb_load   = tid & 3;
    const int sw_b_load = kb_load ^ ((ln_load >> 1) & 3);
    const int a_lane_r  = lane & 15;
    const int a_lane_c  = lane >> 4;

    extern __shared__ uint8_t dyn_p16a_w1w3[];
    uint4* smA_base  = reinterpret_cast<uint4*>(dyn_p16a_w1w3);
    uint4* smB1_base = smA_base  + STAGES * M_TILE * 8;
    uint4* smB3_base = smB1_base + STAGES * N_TILE * 4;
    uint8_t* smOut   = dyn_p16a_w1w3;
    float* smAmax    = reinterpret_cast<float*>(dyn_p16a_w1w3 + M_TILE * N_TILE);

    __shared__ __align__(16) uint32_t smSFA[STAGES][M_TILE];
    __shared__ __align__(16) uint32_t smSFB1[STAGES][N_TILE];
    __shared__ __align__(16) uint32_t smSFB3[STAGES][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_work_id;

    auto read_4sc_fallback = [&](const uint8_t* sp, uint8_t mode, uint8_t base, int kb0) -> uint32_t {
        if (mode == 255u) {
            const uint8_t* p = sp + kb0;
            if (kb0 + 4 <= k_blks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
                return __ldg(reinterpret_cast<const uint32_t*>(p));
            }
            uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 1u) {
            const uint32_t b = base;
            const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((bits >> 0) & 1u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((bits >> 1) & 1u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((bits >> 2) & 1u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((bits >> 3) & 1u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if (mode == 2u) {
            const uint32_t b = base;
            const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
            uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((byte >> 0) & 3u)) : 127u;
            uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((byte >> 2) & 3u)) : 127u;
            uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((byte >> 4) & 3u)) : 127u;
            uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((byte >> 6) & 3u)) : 127u;
            return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        const uint8_t* p = sp + 1 + kb0;
        uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    };

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

    auto execute_tile = [&](int ei, int m_off, int nt) {
        const int p0    = expert_offs[ei];
        const int m_cnt = expert_offs[ei + 1] - p0;
        if (m_off >= m_cnt) return;
        const int m_valid  = min(M_TILE, m_cnt - m_off);
        const int e        = active_exp[ei];
        const int col_base = nt * N_TILE;

        const uint8_t* w1_e  = w1_ptrs[e];
        const uint8_t* s1_e  = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e  = w3_ptrs[e];
        const uint8_t* s3_e  = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

        // Sibling-aware L2 policy: retain W across ALL M-tiles of multi-tile experts
        // (prevents fast partial tail tiles from evicting W before full siblings!),
        // stream W on single-M-tile experts, and retain X until the final N-tile.
        const uint64_t w_pol = (m_cnt > M_TILE) ? el : ef;
        const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

        const uint4* w1_row_base = reinterpret_cast<const uint4*>(
            w1_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));
        const uint4* w3_row_base = reinterpret_cast<const uint4*>(
            w3_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));

        const int m_sub_act    = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        if (tid < M_TILE) {
            const bool v = (tid < m_valid);
            sm_rids[tid] = v ? __ldg(expert_rows + p0 + m_off + tid) : -1;
            sm_rw[tid]   = v ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
        }
        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 384) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[0 * M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[1 * M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[2 * M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }

        // Disjoint scale preload: tid 0..95 -> s1, tid 96..191 -> s3
        const uint8_t* sp_row = nullptr;
        uint8_t mode_row = 0u, base_row = 0u;
        bool sp_aligned16 = false;
        uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
        auto load_u32_unaligned = [](const uint8_t* p) -> uint32_t {
            return static_cast<uint32_t>(__ldg(p + 0))
                 | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                 | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                 | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
        };
        if (tid < 2 * N_TILE) {
            const bool is3 = (tid >= N_TILE);
            const int sc_row = col_base + (is3 ? (tid - N_TILE) : tid);
            const uint8_t* s_e = is3 ? s3_e : s1_e;
            const uint32_t* o_e = is3 ? o3_e : o1_e;
            if (o_e == nullptr) {
                sp_row = s_e + static_cast<size_t>(sc_row) * k_blks;
                mode_row = 255u;
                sp_aligned16 = ((reinterpret_cast<uintptr_t>(sp_row) & 15u) == 0u);
            } else {
                sp_row = s_e + __ldg(o_e + sc_row);
                mode_row = __ldg(sp_row);
                if (mode_row == 1u) {
                    base_row = __ldg(sp_row + 1);
                    if (preload_m1) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) {
                            hyb_w[w] = load_u32_unaligned(sp_row + 2 + w * 4);
                        }
                    }
                } else if (mode_row == 2u) {
                    base_row = __ldg(sp_row + 1);
                }
            }
        }
        __syncthreads();

        // Register-hoist loop-invariant token row IDs and x_scale row pointers
        const int a_lim = m_valid * 8;
        int32_t h_rid[A_ITERS];
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            const int u = tid + i * 384;
            h_rid[i] = (u < a_lim) ? sm_rids[u >> 3] : -1;
        }
        const uint8_t* x_sc_row_ptr = nullptr;
        bool x_sc_aligned16 = false;
        if (tid >= 256 && tid < 256 + M_TILE) {
            const int rid = sm_rids[tid - 256];
            if (rid >= 0) {
                x_sc_row_ptr = x_scale + static_cast<size_t>(rid) * k_blks;
                x_sc_aligned16 = ((reinterpret_cast<uintptr_t>(x_sc_row_ptr) & 15u) == 0u);
            }
        }

        auto issue_cp_and_sc = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            #pragma unroll
            for (int i = 0; i < A_ITERS; ++i) {
                const int u = tid + i * 384;
                if (u < a_lim) {
                    const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(h_rid[i]) * K + kb0 * 32);
                    dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, x_pol);
                }
            }
            uint4* smB1_st = smB1_base + stage * (N_TILE * 4);
            uint4* smB3_st = smB3_base + stage * (N_TILE * 4);
            dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, w_pol);
            dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, w_pol);
            dev_cp_async_commit();

            if (tid < 2 * N_TILE) {
                uint32_t pk;
                if (mode_row == 1u && preload_m1) {
                    const uint32_t w_idx = static_cast<uint32_t>(ks_step) >> 3;
                    const uint32_t shift = (static_cast<uint32_t>(ks_step) & 7u) * 4u;
                    const uint32_t wv = (w_idx == 0u) ? hyb_w[0]
                                      : ((w_idx == 1u) ? hyb_w[1]
                                      : ((w_idx == 2u) ? hyb_w[2]
                                      : ((w_idx == 3u) ? hyb_w[3] : hyb_w[4])));
                    const uint32_t bits = (wv >> shift) & 0x0Fu;
                    const uint32_t b = base_row;
                    pk = (b + ((bits >> 0) & 1u))
                       | ((b + ((bits >> 1) & 1u)) << 8)
                       | ((b + ((bits >> 2) & 1u)) << 16)
                       | ((b + ((bits >> 3) & 1u)) << 24);
                } else if (mode_row == 255u && preload_m1 && sp_aligned16) {
                    // Reuse hyb_w[0..3] for 16B (4 K-step) vectorized bursts -> eliminates L1 thrashing!
                    const int sub = ks_step & 3;
                    if (sub == 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(sp_row + kb0));
                        hyb_w[0] = v.x; hyb_w[1] = v.y; hyb_w[2] = v.z; hyb_w[3] = v.w;
                    }
                    pk = (sub == 0) ? hyb_w[0]
                       : ((sub == 1) ? hyb_w[1] : ((sub == 2) ? hyb_w[2] : hyb_w[3]));
                } else if (mode_row == 2u && preload_m1) {
                    const int sub = ks_step & 15;
                    if (sub == 0) {
                        const uint8_t* p = sp_row + 2 + ks_step;
                        const int rem = 40 - ks_step;
                        hyb_w[0] = load_u32_unaligned(p + 0);
                        hyb_w[1] = load_u32_unaligned(p + 4);
                        hyb_w[2] = (rem > 8)  ? load_u32_unaligned(p + 8)  : 0u;
                        hyb_w[3] = (rem > 12) ? load_u32_unaligned(p + 12) : 0u;
                    }
                    const int wi = sub >> 2;
                    const uint32_t wv = (wi == 0) ? hyb_w[0]
                                      : ((wi == 1) ? hyb_w[1] : ((wi == 2) ? hyb_w[2] : hyb_w[3]));
                    const uint32_t bv = (wv >> ((sub & 3) * 8)) & 0xFFu;
                    const uint32_t b = base_row;
                    pk = (b + ((bv >> 0) & 3u))
                       | ((b + ((bv >> 2) & 3u)) << 8)
                       | ((b + ((bv >> 4) & 3u)) << 16)
                       | ((b + ((bv >> 6) & 3u)) << 24);
                } else {
                    pk = read_4sc_fallback(sp_row, mode_row, base_row, kb0);
                }
                if (tid < N_TILE) smSFB1[stage][tid] = pk;
                else              smSFB3[stage][tid - N_TILE] = pk;
            } else if (tid >= 256 && tid < 256 + M_TILE) {
                if (x_sc_row_ptr != nullptr && preload_m1 && x_sc_aligned16) {
                    const int sub = ks_step & 3;
                    if (sub == 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x_sc_row_ptr + kb0));
                        hyb_w[0] = v.x; hyb_w[1] = v.y; hyb_w[2] = v.z; hyb_w[3] = v.w;
                    }
                    smSFA[stage][tid - 256] = (sub == 0) ? hyb_w[0]
                                            : ((sub == 1) ? hyb_w[1] : ((sub == 2) ? hyb_w[2] : hyb_w[3]));
                } else {
                    smSFA[stage][tid - 256] = (x_sc_row_ptr != nullptr)
                        ? __ldg(reinterpret_cast<const uint32_t*>(x_sc_row_ptr + kb0))
                        : 0x7F7F7F7Fu;
                }
            }
        };

        float g0[M_SUB][N_SUB], g1[M_SUB][N_SUB], g2[M_SUB][N_SUB], g3[M_SUB][N_SUB];
        float u0[M_SUB][N_SUB], u1[M_SUB][N_SUB], u2[M_SUB][N_SUB], u3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                g0[mi][ni] = g1[mi][ni] = g2[mi][ni] = g3[mi][ni] = 0.0f;
                u0[mi][ni] = u1[mi][ni] = u2[mi][ni] = u3[mi][ni] = 0.0f;
            }

        auto compute_stage = [&](int cur_st) {
            if (!warp_active) return;
            const uint4* smA_c  = smA_base  + cur_st * (M_TILE * 8);
            const uint4* smB1_c = smB1_base + cur_st * (N_TILE * 4);
            const uint4* smB3_c = smB3_base + cur_st * (N_TILE * 4);
            uint32_t sfa_pk[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                sfa_pk[mi] = smSFA[cur_st][(t & 1) ? (r0 + 8) : r0];
            }
            uint32_t sfb1_pk[N_SUB], sfb3_pk[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                sfb1_pk[ni] = smSFB1[cur_st][col];
                sfb3_pk[ni] = smSFB3[cur_st][col];
            }
            auto compute_kb = [&](auto kb_tag) {
                constexpr int kb_in = decltype(kb_tag)::value;
                uint32_t b1_0[N_SUB], b1_1[N_SUB], b3_0[N_SUB], b3_1[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + g;
                    const int swb = kb_in ^ ((col >> 1) & 3);
                    const uint8_t* p1_b = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                    const uint8_t* p3_b = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                    const uint32_t pk1 = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + 8 + t * 2)),
                        0x5410u);
                    const uint32_t pk3 = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + 8 + t * 2)),
                        0x5410u);
                    dev_expand_8fp4_to_mxf8f6f4_b(pk1, b1_0[ni], b1_1[ni]);
                    dev_expand_8fp4_to_mxf8f6f4_b(pk3, b3_0[ni], b3_1[ni]);
                }
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    if (mi < m_sub_act) {
                        uint32_t a0, a1, a2, a3;
                        const int ar = wm + mi * 16 + a_lane_r;
                        const int ac = kb_in * 2 + a_lane_c;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                        #pragma unroll
                        for (int ni = 0; ni < N_SUB; ++ni) {
                            dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                                g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                                a0, a1, a2, a3, b1_0[ni], b1_1[ni], sfa_pk[mi], sfb1_pk[ni]);
                            dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                                u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                                a0, a1, a2, a3, b3_0[ni], b3_1[ni], sfa_pk[mi], sfb3_pk[ni]);
                        }
                    }
                }
            };
            compute_kb(std::integral_constant<int, 0>{});
            compute_kb(std::integral_constant<int, 1>{});
            compute_kb(std::integral_constant<int, 2>{});
            compute_kb(std::integral_constant<int, 3>{});
        };

        // 3-Stage cp.async Prologue: issue K0 -> stage 0, K1 -> stage 1
        issue_cp_and_sc(0, 0);
        if (k_steps > 1) issue_cp_and_sc(1, 1);

        // Unrolled-by-3 main loop: compile-time constant stage indices 0, 1, 2!
        int ks = 0;
        #pragma unroll 1
        for (; ks + 3 <= k_steps; ks += 3) {
            dev_cp_async_wait_n<1>();
            __syncthreads();
            if (ks + 2 < k_steps) issue_cp_and_sc(2, ks + 2);
            compute_stage(0);

            dev_cp_async_wait_n<1>();
            __syncthreads();
            if (ks + 3 < k_steps) issue_cp_and_sc(0, ks + 3);
            compute_stage(1);

            if (ks + 3 < k_steps) dev_cp_async_wait_n<1>();
            else                  dev_cp_async_wait0();
            __syncthreads();
            if (ks + 4 < k_steps) issue_cp_and_sc(1, ks + 4);
            compute_stage(2);
        }
        // Tail for k_steps % 3 != 0 (e.g., K=5120 -> k_steps=40 -> 1 tail step at stage 0)
        int cur = 0;
        int iss = 2;
        for (; ks < k_steps; ++ks) {
            if (ks + 1 < k_steps) dev_cp_async_wait_n<1>();
            else                  dev_cp_async_wait0();
            __syncthreads();
            if (ks + 2 < k_steps) {
                issue_cp_and_sc(iss, ks + 2);
                if (++iss == STAGES) iss = 0;
            }
            compute_stage(cur);
            if (++cur == STAGES) cur = 0;
        }
        __syncthreads();

        // Epilogue Pass 1: exact1214 SwiGLU * rw -> 16-col amax -> smAmax[r][nw]
        if (warp_active) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi >= m_sub_act) break;
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                const float rw0 = (r0 < m_valid) ? sm_rw[r0] : 0.0f;
                const float rw1 = (r1 < m_valid) ? sm_rw[r1] : 0.0f;
                float amax0 = 0.0f, amax1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    g0[mi][ni] = exact1214_swiglu_rw(g0[mi][ni], u0[mi][ni], rw0);
                    g1[mi][ni] = exact1214_swiglu_rw(g1[mi][ni], u1[mi][ni], rw0);
                    amax0 = fmaxf(amax0, fabsf(g0[mi][ni]));
                    amax0 = fmaxf(amax0, fabsf(g1[mi][ni]));
                    g2[mi][ni] = exact1214_swiglu_rw(g2[mi][ni], u2[mi][ni], rw1);
                    g3[mi][ni] = exact1214_swiglu_rw(g3[mi][ni], u3[mi][ni], rw1);
                    amax1 = fmaxf(amax1, fabsf(g2[mi][ni]));
                    amax1 = fmaxf(amax1, fabsf(g3[mi][ni]));
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                if (t == 0) {
                    if (r0 < m_valid) smAmax[r0 * N_WARPS + nw] = amax0;
                    if (r1 < m_valid) smAmax[r1 * N_WARPS + nw] = amax1;
                }
            }
        }
        __syncthreads();

        // Epilogue Pass 2: paired 16-col amax -> exact 32-col UE8M0 scale + FP8 -> smOut
        const int n_blk_cta = (nt * N_TILE) >> 5;
        const int nw_pair   = nw >> 1; // 0..2
        const int nw_lo     = nw & ~1;
        const int nw_hi     = nw | 1;
        if (warp_active) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi >= m_sub_act) break;
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < m_valid) {
                    const float amax  = fmaxf(smAmax[r0 * N_WARPS + nw_lo], smAmax[r0 * N_WARPS + nw_hi]);
                    const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
                    const float inv_s = dev_ue8m0_to_inv_float(s_u8);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + t * 2;
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g0[mi][ni], inv_s)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g1[mi][ni], inv_s))))) << 8);
                        *reinterpret_cast<uint16_t*>(&smOut[r0 * N_TILE + col]) = pk;
                    }
                    if ((nw & 1) == 0 && t == 0) {
                        const size_t pid = static_cast<size_t>(p0 + m_off + r0);
                        dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw_pair, s_u8, ef);
                    }
                }
                if (r1 < m_valid) {
                    const float amax  = fmaxf(smAmax[r1 * N_WARPS + nw_lo], smAmax[r1 * N_WARPS + nw_hi]);
                    const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
                    const float inv_s = dev_ue8m0_to_inv_float(s_u8);
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + t * 2;
                        const uint16_t pk = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g2[mi][ni], inv_s)))))
                                          | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(g3[mi][ni], inv_s))))) << 8);
                        *reinterpret_cast<uint16_t*>(&smOut[r1 * N_TILE + col]) = pk;
                    }
                    if ((nw & 1) == 0 && t == 0) {
                        const size_t pid = static_cast<size_t>(p0 + m_off + r1);
                        dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw_pair, s_u8, ef);
                    }
                }
            }
        }
        __syncthreads();

        // Coalesced 16B streaming stores of quantized FP8 activations
        const int total_out_u4 = m_valid * 6;
        for (int u = tid; u < total_out_u4; u += 384) {
            const int mr  = u / 6;
            const int c16 = u - mr * 6;
            const size_t pid = static_cast<size_t>(p0 + m_off + mr);
            uint4 v = reinterpret_cast<const uint4*>(smOut + mr * N_TILE)[c16];
            dev_st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base) + c16, v, ef);
        }
    };

    if constexpr (!PERSISTENT) {
        if (work_items != nullptr && d_num_work != nullptr) {
            const int wid = static_cast<int>(blockIdx.x);
            if (wid >= *d_num_work) return;
            const Ds41P16aWorkItem it = work_items[wid];
            execute_tile(static_cast<int>(it.ei), it.m_off, static_cast<int>(it.nt));
        } else {
            const int wt = static_cast<int>(blockIdx.y);
            const int nt = static_cast<int>(blockIdx.x);
            if (wt >= *d_num_tiles) return;
            execute_tile(tile_ei[wt], tile_moff[wt], nt);
        }
    } else {
        const int total_work = (work_items != nullptr && d_num_work != nullptr)
            ? *d_num_work
            : ((*d_num_tiles) * n_tiles);
        if (total_work <= 0) return;
        while (true) {
            if (tid == 0) sm_work_id = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads(); // Also serves as end-of-previous-tile SMEM barrier!
            const int wid = sm_work_id;
            if (wid >= total_work) break;
            if (work_items != nullptr && d_num_work != nullptr) {
                const Ds41P16aWorkItem it = work_items[wid];
                execute_tile(static_cast<int>(it.ei), it.m_off, static_cast<int>(it.nt));
            } else {
                const int wt = wid / n_tiles;
                const int nt = wid - wt * n_tiles;
                execute_tile(tile_ei[wt], tile_moff[wt], nt);
            }
        }
    }
}
