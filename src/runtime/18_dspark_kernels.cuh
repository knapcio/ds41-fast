// src/runtime/18_dspark_kernels.cuh — 3-layer DSpark drafter, fork rollback, and host scale helper kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/18_dspark_kernels.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 9. Stock 3-Layer DSpark (`mtp.0/1/2`) & Exact Speculative KV Rollback Kernels
// ============================================================================

// Capture exact 4-stream mHC mean `h.float().mean(dim=2).to(bf16)` before tap layers
// (matching golden_teacher_1214.py:1550 & StockDSparkEvaluator1214 bit-for-bit!).
__global__ void rt_capture_mhc_mean_tap_kernel(
    const __nv_bfloat16* __restrict__ h4,         // [M, 4, H]
    const int32_t* __restrict__ tap_slot_dst,     // [M]: >=0 => also write to slot_taps[dst]
    __nv_bfloat16* __restrict__ batch_taps,       // [max_tap_rows, num_taps, H] (nullable)
    __nv_bfloat16* __restrict__ slot_taps,        // [max_slots, num_taps, H] (nullable)
    int M, int max_tap_rows, int num_taps, int tap_idx, int H,
    __nv_bfloat16* __restrict__ seed_taps = nullptr, // [<=128, num_taps, H] tail capture (nullable)
    int seed_tail_off = 0
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= H) return;

    const size_t base = static_cast<size_t>(m) * 4 * H;
    const float avg = 0.25f * (
        __bfloat162float(h4[base + 0 * H + d]) +
        __bfloat162float(h4[base + 1 * H + d]) +
        __bfloat162float(h4[base + 2 * H + d]) +
        __bfloat162float(h4[base + 3 * H + d]));
    const __nv_bfloat16 bv = __float2bfloat16(avg);

    if (batch_taps != nullptr && m < max_tap_rows) {
        batch_taps[(static_cast<size_t>(m) * num_taps + tap_idx) * H + d] = bv;
    }
    if (seed_taps != nullptr && m >= seed_tail_off) {
        const int sr = m - seed_tail_off;
        if (sr < kSwaWindow) {
            seed_taps[(static_cast<size_t>(sr) * num_taps + tap_idx) * H + d] = bv;
        }
    }
    if (slot_taps != nullptr && tap_slot_dst != nullptr) {
        const int dst_slot = tap_slot_dst[m];
        if (dst_slot >= 0) {
            slot_taps[(static_cast<size_t>(dst_slot) * num_taps + tap_idx) * H + d] = bv;
        }
    }
}

// Stitch N contiguous BF16 bands [num_bands, M_sp, band_cols] -> [M_sp, num_bands*band_cols] BF16 (uint4 coalesced!)
__global__ void rt_sp_stitch_nbands_bf16_kernel(
    const __nv_bfloat16* __restrict__ bands_in, // [num_bands, M_sp, band_cols]
    __nv_bfloat16* __restrict__ out_bf16,       // [M_sp, num_bands * band_cols]
    int M_sp, int band_cols, int num_bands
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int d = d8 * 8;
    const int H = num_bands * band_cols;
    if (m >= M_sp || d >= H) return;
    const int b = d / band_cols;
    const int lb = d - b * band_cols;
    const uint4 v = *reinterpret_cast<const uint4*>(
        bands_in + (static_cast<size_t>(b) * M_sp + m) * band_cols + lb);
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * H + d) = v;
}

// Fast exact indexer fill when max_c_len <= kIndexTopK (0-ULP match to rt_csa2_indexer_*!)
__global__ void rt_csa2_indexer_fast_small_ctx_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,   // [M, 512]
    int32_t* __restrict__ out_topk_n, // [M]
    int32_t* __restrict__ cand_count, // [M]
    int M, int layer_id, int ratio
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int cl = (positions[m] + 1) / ratio;
    if (tid == 0) {
        out_topk_n[m] = cl;
        if (layer_id == kCandidateSourceLayer) cand_count[m] = 0;
    }
    for (int i = tid; i < cl; i += static_cast<int>(blockDim.x)) {
        out_topk[static_cast<size_t>(m) * kIndexTopK + i] = i;
    }
}

// SP local 4-stream mean tap computation + post-AllGather tap scatter (0-ULP match to rt_capture_mhc_mean_tap_kernel!)
__global__ void rt_sp_mhc_mean_tap_local_kernel(
    const __nv_bfloat16* __restrict__ h4_local, // [M_sp, 4, H]
    __nv_bfloat16* __restrict__ out_local,      // [M_sp, H]
    int M_sp, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M_sp || d >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const float avg = 0.25f * (
        __bfloat162float(h4_local[base + 0 * H + d]) +
        __bfloat162float(h4_local[base + 1 * H + d]) +
        __bfloat162float(h4_local[base + 2 * H + d]) +
        __bfloat162float(h4_local[base + 3 * H + d]));
    out_local[static_cast<size_t>(m) * H + d] = __float2bfloat16(avg);
}

__global__ void rt_sp_scatter_taps_kernel(
    const __nv_bfloat16* __restrict__ all_taps,   // [M, H]
    const int32_t* __restrict__ tap_slot_dst,     // [M]
    __nv_bfloat16* __restrict__ batch_taps,       // [max_tap_rows, num_taps, H] (nullable)
    __nv_bfloat16* __restrict__ slot_taps,        // [max_slots, num_taps, H] (nullable)
    int M, int max_tap_rows, int num_taps, int tap_idx, int H,
    __nv_bfloat16* __restrict__ seed_taps = nullptr, // [<=128, num_taps, H] tail capture (nullable)
    int seed_tail_off = 0
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= H) return;
    const __nv_bfloat16 bv = all_taps[static_cast<size_t>(m) * H + d];
    if (batch_taps != nullptr && m < max_tap_rows) {
        batch_taps[(static_cast<size_t>(m) * num_taps + tap_idx) * H + d] = bv;
    }
    if (seed_taps != nullptr && m >= seed_tail_off) {
        const int sr = m - seed_tail_off;
        if (sr < kSwaWindow) {
            seed_taps[(static_cast<size_t>(sr) * num_taps + tap_idx) * H + d] = bv;
        }
    }
    if (slot_taps != nullptr && tap_slot_dst != nullptr) {
        const int dst_slot = tap_slot_dst[m];
        if (dst_slot >= 0) {
            slot_taps[(static_cast<size_t>(dst_slot) * num_taps + tap_idx) * H + d] = bv;
        }
    }
}

// Capture collapsed final hidden state `[M, H]` BF16 into per-batch and per-slot buffers
template <bool USE_PDL = false>
__global__ void rt_capture_last_hidden_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const int32_t* __restrict__ tap_slot_dst,
    __nv_bfloat16* __restrict__ batch_hidden, // [max_tap_rows, H] (nullable)
    __nv_bfloat16* __restrict__ slot_hidden,  // [max_slots, H] (nullable)
    int M, int max_tap_rows, int H
) {
    ds41::prim::pdl_wait<USE_PDL>();
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m < M && d < H) {
        const size_t base = static_cast<size_t>(m) * 4 * H;
        const float acc =
            pre_mix[m * 4 + 0] * __bfloat162float(h4[base + 0 * H + d]) +
            pre_mix[m * 4 + 1] * __bfloat162float(h4[base + 1 * H + d]) +
            pre_mix[m * 4 + 2] * __bfloat162float(h4[base + 2 * H + d]) +
            pre_mix[m * 4 + 3] * __bfloat162float(h4[base + 3 * H + d]);
        const __nv_bfloat16 bv = __float2bfloat16(acc);

        if (batch_hidden != nullptr && m < max_tap_rows) {
            batch_hidden[static_cast<size_t>(m) * H + d] = bv;
        }
        if (slot_hidden != nullptr && tap_slot_dst != nullptr) {
            const int dst_slot = tap_slot_dst[m];
            if (dst_slot >= 0) {
                slot_hidden[static_cast<size_t>(dst_slot) * H + d] = bv;
            }
        }
    }
    ds41::prim::pdl_launch_dependents<USE_PDL>();
}

// Compact live-row SP tap pack & scatter kernels (0-ULP match to rt_sp_mhc_mean_tap_local_kernel / rt_sp_scatter_taps_kernel!)
__global__ void rt_sp_compact_mhc_mean_tap_local_kernel(
    const __nv_bfloat16* __restrict__ h4_all,         // [M, 4, H]
    const int32_t* __restrict__ live_rows_self,       // [cnt]
    __nv_bfloat16* __restrict__ out_q,                // [cnt, H]
    int cnt, int H
) {
    const int r = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= cnt || d >= H) return;
    const size_t g = static_cast<size_t>(live_rows_self[r]);
    const size_t base = g * 4 * H;
    const float avg = 0.25f * (
        __bfloat162float(h4_all[base + 0 * H + d]) +
        __bfloat162float(h4_all[base + 1 * H + d]) +
        __bfloat162float(h4_all[base + 2 * H + d]) +
        __bfloat162float(h4_all[base + 3 * H + d]));
    out_q[static_cast<size_t>(r) * H + d] = __float2bfloat16(avg);
}

__global__ void rt_sp_compact_scatter_taps_kernel(
    const __nv_bfloat16* __restrict__ packed_all,     // [W, max_live, H]
    const int32_t* __restrict__ live_rows_all,        // [total_live]
    SpCompactRankMeta4 meta,
    int max_live,
    const int32_t* __restrict__ tap_slot_dst,         // [M]
    __nv_bfloat16* __restrict__ batch_taps,           // [max_tap_rows, num_taps, H] (nullable)
    __nv_bfloat16* __restrict__ slot_taps,            // [max_slots, num_taps, H] (nullable)
    int max_tap_rows, int num_taps, int tap_idx, int H,
    __nv_bfloat16* __restrict__ seed_taps = nullptr,  // [<=128, num_taps, H] (nullable)
    int seed_tail_off = 0
) {
    const int src = static_cast<int>(blockIdx.z);
    const int r   = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= meta.cnt[src] || d >= H) return;
    const int g = live_rows_all[meta.off[src] + r];
    const __nv_bfloat16 bv = packed_all[(static_cast<size_t>(src) * max_live + r) * H + d];
    if (batch_taps != nullptr && g < max_tap_rows) {
        batch_taps[(static_cast<size_t>(g) * num_taps + tap_idx) * H + d] = bv;
    }
    if (seed_taps != nullptr && g >= seed_tail_off) {
        const int sr = g - seed_tail_off;
        if (sr < kSwaWindow) {
            seed_taps[(static_cast<size_t>(sr) * num_taps + tap_idx) * H + d] = bv;
        }
    }
    if (slot_taps != nullptr && tap_slot_dst != nullptr) {
        const int dst_slot = tap_slot_dst[g];
        if (dst_slot >= 0) {
            slot_taps[(static_cast<size_t>(dst_slot) * num_taps + tap_idx) * H + d] = bv;
        }
    }
}

// Capture collapsed final hidden state `[num_live, H]` BF16 for indexed live rows only
__global__ void rt_capture_last_hidden_indexed_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const int32_t* __restrict__ live_rows,
    const int32_t* __restrict__ tap_slot_dst,
    __nv_bfloat16* __restrict__ batch_hidden, // [max_tap_rows, H] (nullable)
    __nv_bfloat16* __restrict__ slot_hidden,  // [max_slots, H] (nullable)
    int num_live, int max_tap_rows, int H
) {
    const int idx = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_live || d >= H) return;
    const int m = live_rows[idx];
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const float acc =
        pre_mix[m * 4 + 0] * __bfloat162float(h4[base + 0 * H + d]) +
        pre_mix[m * 4 + 1] * __bfloat162float(h4[base + 1 * H + d]) +
        pre_mix[m * 4 + 2] * __bfloat162float(h4[base + 2 * H + d]) +
        pre_mix[m * 4 + 3] * __bfloat162float(h4[base + 3 * H + d]);
    const __nv_bfloat16 bv = __float2bfloat16(acc);

    if (batch_hidden != nullptr && m < max_tap_rows) {
        batch_hidden[static_cast<size_t>(m) * H + d] = bv;
    }
    if (slot_hidden != nullptr && tap_slot_dst != nullptr) {
        const int dst_slot = tap_slot_dst[m];
        if (dst_slot >= 0) {
            slot_hidden[static_cast<size_t>(dst_slot) * H + d] = bv;
        }
    }
}

// Snapshot SWA ring slots `(base_pos + j) & 127` for `j = 0..snap_cnt-1` before speculative verify
__global__ void rt_kv_win_ring_snapshot_kernel(
    const __nv_bfloat16* __restrict__ win_ring, // [max_slots, num_layers, 128, 512]
    __nv_bfloat16* __restrict__ snap_ring,      // [max_slots, num_layers, kMaxSpecSnapRing, 512]
    int slot_id, int base_pos, int snap_cnt, int num_layers
) {
    const int j = static_cast<int>(blockIdx.z);
    const int layer = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= snap_cnt || layer >= num_layers || d >= kHeadDim) return;

    const int ring_slot = (base_pos + j) & (kSwaWindow - 1);
    const size_t src = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWindow) + ring_slot) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kMaxSpecSnapRing) + j) * kHeadDim + d;
    snap_ring[dst] = win_ring[src];
}

// Batched speculative verify KV snapshot (A3): replaces B_snap * (ring kernel + 3 carry D2Ds +
// pageable &base_i32 H2D + even_pos memset) with a single fused launch using by-value POD metadata.
__global__ void rt_kv_spec_snapshot_batch_kernel(
    const __nv_bfloat16* __restrict__ win_ring,    // [max_slots, num_layers, 128, 512]
    __nv_bfloat16* __restrict__ snap_ring,         // [max_slots, num_layers, kMaxSpecSnapRing, 512]
    const float* __restrict__ carry_ckv,           // [max_slots, 3, 512]
    const float* __restrict__ carry_cscore,        // [max_slots, 3, 512]
    const int32_t* __restrict__ carry_pos,         // [max_slots, 3]
    float* __restrict__ snap_carry_ckv,            // [max_slots, 3, 512]
    float* __restrict__ snap_carry_cscore,         // [max_slots, 3, 512]
    int32_t* __restrict__ snap_carry_pos,          // [max_slots, 3]
    int32_t* __restrict__ slot_snap_base,          // [max_slots]
    int32_t* __restrict__ spec_even_pos,           // [max_slots, 3, kMaxSpecEvenSlots]
    ds41::multislot_sync::SpecSnapshotBatchMeta meta,
    int num_layers
) {
    static_assert((kHeadDim % 8) == 0 && (kHeadDim / 8) == 64,
                  "rt_kv_spec_snapshot_batch_kernel requires kHeadDim == 512");
    const int b = static_cast<int>(blockIdx.y);
    if (b >= meta.count) return;
    const auto item = meta.items[b];
    const int slot_id = item.slot_id;
    const int base_pos = item.base_pos;
    const int snap_cnt = item.snap_cnt;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads

    const int blk_x = static_cast<int>(blockIdx.x);
    if (blk_x < num_layers) {
        const int layer = blk_x;
        const int grp = tid >> 6;  // 0..3 (4 ring positions in parallel)
        const int lane = tid & 63; // 0..63 (64 * 16B = 1024B = 512 BF16)
        const size_t src_layer_base =
            (static_cast<size_t>(slot_id) * static_cast<size_t>(num_layers) + static_cast<size_t>(layer)) *
            static_cast<size_t>(kSwaWindow);
        const size_t dst_layer_base =
            (static_cast<size_t>(slot_id) * static_cast<size_t>(num_layers) + static_cast<size_t>(layer)) *
            static_cast<size_t>(kMaxSpecSnapRing);
        for (int j = grp; j < snap_cnt; j += 4) {
            const int ring_slot = (base_pos + j) & (kSwaWindow - 1);
            const uint4* src4 = reinterpret_cast<const uint4*>(
                win_ring + (src_layer_base + static_cast<size_t>(ring_slot)) * static_cast<size_t>(kHeadDim));
            uint4* dst4 = reinterpret_cast<uint4*>(
                snap_ring + (dst_layer_base + static_cast<size_t>(j)) * static_cast<size_t>(kHeadDim));
            dst4[lane] = src4[lane];
        }
    } else if (blk_x == num_layers) {
        // Bit-exact copy of pre-verify 2:1 odd-token carry state + arm snap_base / clear spec_even_pos.
        constexpr int kCarryVec4 = (3 * kHeadDim) / 4; // 3 * 512 / 4 = 384 uint4s (6144 bytes)
        const size_t carry_slot_vec4 = static_cast<size_t>(slot_id) * static_cast<size_t>(kCarryVec4);
        const uint4* src_ckv4 = reinterpret_cast<const uint4*>(carry_ckv) + carry_slot_vec4;
        uint4* dst_ckv4 = reinterpret_cast<uint4*>(snap_carry_ckv) + carry_slot_vec4;
        const uint4* src_cs4 = reinterpret_cast<const uint4*>(carry_cscore) + carry_slot_vec4;
        uint4* dst_cs4 = reinterpret_cast<uint4*>(snap_carry_cscore) + carry_slot_vec4;
        for (int i = tid; i < kCarryVec4; i += 256) {
            dst_ckv4[i] = src_ckv4[i];
            dst_cs4[i] = src_cs4[i];
        }
        if (tid < 3) {
            const size_t pos_idx = static_cast<size_t>(slot_id) * 3u + static_cast<size_t>(tid);
            snap_carry_pos[pos_idx] = carry_pos[pos_idx];
        }
        if (tid == 0) {
            slot_snap_base[slot_id] = base_pos;
        }
        constexpr int kEvenPosSlots = 3 * kMaxSpecEvenSlots;
        for (int i = tid; i < kEvenPosSlots; i += static_cast<int>(blockDim.x)) {
            spec_even_pos[static_cast<size_t>(slot_id) * static_cast<size_t>(kEvenPosSlots) +
                          static_cast<size_t>(i)] = -1;
        }
    }
}

// Stream-ordered by-value update of `d_slot_swa_src_` (1..4 slots, zero pinned H2D DMA race).
__global__ void rt_kv_update_slot_swa_src_kernel(
    int32_t* __restrict__ d_slot_swa_src,
    ds41::fork_tail::SwaSrcUpdate4 upd
) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < upd.count) {
        d_slot_swa_src[upd.slot[i]] = upd.val[i];
    }
}

// All destinations are private until the next kernel on the same stream.
__global__ void rt_kv_fork_copy_kernel(
    const __grid_constant__ ds41::multislot_sync::ForkCopies copies, int32_t* snap_base, int32_t* even_pos,
    int slot, int pos
) {
    const auto span = copies.spans[blockIdx.y];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < span.words; i += stride) {
        memcpy(span.dst + i, span.src + i, sizeof(uint32_t));
    }
    if (pos >= 0 && blockIdx.y == 0) {
        if (tid == 0) snap_base[slot] = pos;
        for (int i = tid; i < 3 * kMaxSpecEvenSlots; i += stride) {
            even_pos[slot * 3 * kMaxSpecEvenSlots + i] = -1;
        }
    }
}

// Restore SWA ring slots `(new_len + j) & 127` for rejected positions `[new_len .. new_len + restore_cnt - 1]`
__global__ void rt_kv_win_ring_restore_kernel(
    const __nv_bfloat16* __restrict__ snap_ring, // [max_slots, num_layers, kMaxSpecSnapRing, 512]
    __nv_bfloat16* __restrict__ win_ring,        // [max_slots, num_layers, 128, 512]
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers
) {
    const int j = static_cast<int>(blockIdx.z);
    const int layer = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= restore_cnt || layer >= num_layers || d >= kHeadDim) return;

    const int pos = new_len + j;
    const int snap_j = pos - base_pos;
    if (snap_j < 0 || snap_j >= kMaxSpecSnapRing) return;
    const int ring_slot = pos & (kSwaWindow - 1);
    const size_t src = (((static_cast<size_t>(slot_id) * num_layers + layer) * kMaxSpecSnapRing) + snap_j) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWindow) + ring_slot) * kHeadDim + d;
    win_ring[dst] = snap_ring[src];
}

// Record all even-position `(ckv, cscore)` vectors during a speculative verify pass for exact 2:1 rollback
__global__ void rt_csa2_record_spec_even_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ cscore,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_snap_base, // [max_slots] (-1 => inactive)
    float* __restrict__ spec_even_ckv,          // [max_slots, 3, kMaxSpecEvenSlots, 512]
    float* __restrict__ spec_even_cscore,       // [max_slots, 3, kMaxSpecEvenSlots, 512]
    int32_t* __restrict__ spec_even_pos,        // [max_slots, 3, kMaxSpecEvenSlots]
    int M, int src_idx, int wgate_rows
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;

    const int pos = positions[m];
    if ((pos & 1) != 0) return; // only even positions can become a 2:1 carry!
    const int slot = slot_ids[m];
    const int base = slot_snap_base[slot];
    if (base < 0 || pos < base) return;
    const int e_idx = (pos - base) >> 1;
    if (e_idx < 0 || e_idx >= kMaxSpecEvenSlots) return;

    const size_t dst_base = ((static_cast<size_t>(slot) * 3 + src_idx) * kMaxSpecEvenSlots + e_idx) * kHeadDim;
    spec_even_ckv[dst_base + d] = ckv[static_cast<size_t>(m) * kHeadDim + d];
    if (d < wgate_rows) {
        spec_even_cscore[dst_base + d] = cscore[static_cast<size_t>(m) * wgate_rows + d];
    }
    if (d == 0) {
        spec_even_pos[(static_cast<size_t>(slot) * 3 + src_idx) * kMaxSpecEvenSlots + e_idx] = pos;
    }
}

// Validate even-token 2:1 carry inputs (ckv + cscore) at their original even position before
// saving into carry/spec_even buffers, so a speculative rollback that drops odd position p+1
// while retaining even position p cannot clear a fault originating in p's saved carry!
template <int kFaultCap = kMaxActiveRequests>
__global__ void rt_csa2_check_even_carry_kernel(
    const float* __restrict__ ckv,          // [M, kHeadDim]
    const float* __restrict__ cscore,       // [M, wgate_rows]
    const int32_t* __restrict__ slot_ids,   // [M] (or nullptr when fixed_slot >= 0)
    const int32_t* __restrict__ positions,  // [M] (or nullptr when fixed_pos >= 0)
    int M, int wgate_rows,
    uint32_t* __restrict__ slot_fault,
    uint32_t* __restrict__ slot_fault_pos,
    const uint32_t* __restrict__ fault_seq_ptr,
    uint32_t fault_seq,
    int fixed_slot = -1,
    int fixed_pos = -1
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M || slot_fault == nullptr) return;
    const int pos = (positions != nullptr) ? positions[m] : fixed_pos;
    if ((pos & 1) != 0) return; // odd rows are validated by rt_rmsnorm_bf16_inplace_kernel
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    bool bad = false;
    const float* ckv_row = ckv + static_cast<size_t>(m) * kHeadDim;
    const float* csc_row = (wgate_rows > 0 && cscore != nullptr)
        ? (cscore + static_cast<size_t>(m) * static_cast<size_t>(wgate_rows))
        : nullptr;
    for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {
        bad |= !isfinite(ckv_row[d]);
        if (csc_row != nullptr && d < wgate_rows) {
            bad |= !isfinite(csc_row[d]);
        }
    }
    if (__syncthreads_or(bad ? 1 : 0) != 0 && tid == 0) {
        const int slot = (slot_ids != nullptr) ? slot_ids[m] : fixed_slot;
        if (slot >= 0 && slot < kFaultCap) {
            if (slot_fault_pos != nullptr) {
                const uint32_t fpos = (pos >= 0) ? static_cast<uint32_t>(pos) : 0u;
                atomicMin_system(slot_fault_pos + slot, fpos);
                __threadfence_system();
            }
            slot_fault[slot] = (fault_seq_ptr != nullptr) ? *fault_seq_ptr : fault_seq;
        }
    }
}

// Restore exact 2:1 odd-token carry state for `slot_id` truncated to `new_len`
__global__ void rt_kv_restore_carry_kernel(
    const float* __restrict__ snap_carry_ckv,    // [max_slots, 3, 512]
    const float* __restrict__ snap_carry_cscore, // [max_slots, 3, 512]
    const int32_t* __restrict__ snap_carry_pos,  // [max_slots, 3]
    const float* __restrict__ spec_even_ckv,     // [max_slots, 3, kMaxSpecEvenSlots, 512]
    const float* __restrict__ spec_even_cscore,  // [max_slots, 3, kMaxSpecEvenSlots, 512]
    const int32_t* __restrict__ spec_even_pos,   // [max_slots, 3, kMaxSpecEvenSlots]
    float* __restrict__ carry_ckv,               // [max_slots, 3, 512]
    float* __restrict__ carry_cscore,            // [max_slots, 3, 512]
    int32_t* __restrict__ carry_pos,             // [max_slots, 3]
    int slot_id, int new_len
) {
    const int src_idx = static_cast<int>(blockIdx.x); // 0, 1, 2
    const int tid = static_cast<int>(threadIdx.x);    // 256 threads
    if (src_idx >= 3) return;

    const int cp_idx = slot_id * 3 + src_idx;
    if ((new_len & 1) == 0) {
        if (tid == 0) carry_pos[cp_idx] = -1;
        return;
    }

    const int target_even = new_len - 1;
    // Audit #3 P0-03: CTA-uniform early exit + sync before publishing carry_pos
    // so warp 0 cannot publish target_even before warps 1..7 finish restoring vectors!
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = (carry_pos[cp_idx] == target_even) ? 1 : 0;
    __syncthreads();
    if (sm_skip) return; // already exact!

    const size_t dst_base = static_cast<size_t>(cp_idx) * kHeadDim;
    if (snap_carry_pos[cp_idx] == target_even) {
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[dst_base + d] = snap_carry_ckv[dst_base + d];
            carry_cscore[dst_base + d] = snap_carry_cscore[dst_base + d];
        }
        __syncthreads();
        if (tid == 0) carry_pos[cp_idx] = target_even;
        return;
    }

    const int ep_base = cp_idx * kMaxSpecEvenSlots;
    int found = -1;
    for (int e = 0; e < kMaxSpecEvenSlots; ++e) {
        if (spec_even_pos[ep_base + e] == target_even) {
            found = e;
            break;
        }
    }
    if (found >= 0) {
        const size_t src_base = static_cast<size_t>(ep_base + found) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[dst_base + d] = spec_even_ckv[src_base + d];
            carry_cscore[dst_base + d] = spec_even_cscore[src_base + d];
        }
        __syncthreads();
        if (tid == 0) carry_pos[cp_idx] = target_even;
    } else if (tid == 0) {
        carry_pos[cp_idx] = -1;
    }
}

// ============================================================================
// Per-Pass Staged SWA-128 & 2:1 Carry Transaction Kernels (K > 15, up to 191)
// ============================================================================

// Snapshot pre-pass 2:1 odd-token carry state for `meta.count` slots in a staged pass.
// Live SWA ring is NOT modified during a staged forward pass, so no ring snapshot is needed.
__global__ void rt_kv_staged_snapshot_carry_kernel(
    const float* __restrict__ carry_ckv,       // [max_slots, 3, 512]
    const float* __restrict__ carry_cscore,    // [max_slots, 3, 512]
    const int32_t* __restrict__ carry_pos,     // [max_slots, 3]
    float* __restrict__ snap_carry_ckv,        // [max_slots, 3, 512]
    float* __restrict__ snap_carry_cscore,     // [max_slots, 3, 512]
    int32_t* __restrict__ snap_carry_pos,      // [max_slots, 3]
    ds41::multislot_sync::SpecSnapshotBatchMeta meta
) {
    static_assert((kHeadDim % 4) == 0, "kHeadDim must be divisible by 4");
    const int b = static_cast<int>(blockIdx.x);
    if (b >= meta.count) return;
    const int slot_id = meta.items[b].slot_id;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    constexpr int kCarryVec4 = (3 * kHeadDim) / 4; // 384 uint4s
    const size_t carry_slot_vec4 = static_cast<size_t>(slot_id) * static_cast<size_t>(kCarryVec4);
    const uint4* src_ckv4 = reinterpret_cast<const uint4*>(carry_ckv) + carry_slot_vec4;
    uint4* dst_ckv4 = reinterpret_cast<uint4*>(snap_carry_ckv) + carry_slot_vec4;
    const uint4* src_cs4 = reinterpret_cast<const uint4*>(carry_cscore) + carry_slot_vec4;
    uint4* dst_cs4 = reinterpret_cast<uint4*>(snap_carry_cscore) + carry_slot_vec4;
    for (int i = tid; i < kCarryVec4; i += static_cast<int>(blockDim.x)) {
        dst_ckv4[i] = src_ckv4[i];
        dst_cs4[i] = src_cs4[i];
    }
    if (tid < 3) {
        const size_t pos_idx = static_cast<size_t>(slot_id) * 3u + static_cast<size_t>(tid);
        snap_carry_pos[pos_idx] = carry_pos[pos_idx];
    }
}

// Stage layer's sliding-window KV rows [0..M-1] into per-pass buffer [num_layers, max_rows, 512] BF16.
// Leaves live d_win_ring_ completely untouched during forward.
__global__ void rt_kv_win_stage_write_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur, // [M, 512]
    __nv_bfloat16* __restrict__ staged_win,       // [num_layers, max_rows, 512]
    int M, int layer_id, int max_rows
) {
    static_assert((kHeadDim % 8) == 0 && (kHeadDim / 8) == 64, "kHeadDim must be 512");
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x); // 64 threads = 512 BF16 via uint4
    if (m >= M || m >= max_rows || lane >= 64) return;
    const uint4* src4 = reinterpret_cast<const uint4*>(kv_win_cur + static_cast<size_t>(m) * kHeadDim);
    uint4* dst4 = reinterpret_cast<uint4*>(
        staged_win + (static_cast<size_t>(layer_id) * static_cast<size_t>(max_rows) + static_cast<size_t>(m)) * kHeadDim);
    dst4[lane] = src4[lane];
}

// Commit ONLY the final `keep_count <= 128` retained rows `j in [first_j, first_j + keep_count)`
// from per-pass `staged_win` into live `win_ring[(slot_id, layer, (base_pos + j) & 127)]`.
// Every retained j maps to a distinct ring cell -> one writer per cell, 0 write races, 0-ULP exact!
__global__ void rt_kv_win_stage_commit_kernel(
    const __nv_bfloat16* __restrict__ staged_win, // [num_layers, max_rows, 512]
    __nv_bfloat16* __restrict__ win_ring,         // [max_slots, num_layers, 128, 512]
    int slot_id, int base_pos, int batch_start_row,
    int first_j, int keep_count, int num_layers, int max_rows
) {
    static_assert((kHeadDim % 8) == 0 && (kHeadDim / 8) == 64, "kHeadDim must be 512");
    const int layer = static_cast<int>(blockIdx.x);
    if (layer >= num_layers) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 4 rows x 64 uint4 lanes
    const int grp = tid >> 6;  // 0..3
    const int lane = tid & 63; // 0..63
    const size_t src_layer_base = static_cast<size_t>(layer) * static_cast<size_t>(max_rows);
    const size_t dst_layer_base =
        (static_cast<size_t>(slot_id) * static_cast<size_t>(num_layers) + static_cast<size_t>(layer)) *
        static_cast<size_t>(kSwaWindow);
    for (int t = grp; t < keep_count; t += 4) {
        const int j = first_j + t;
        const int m = batch_start_row + j;
        if (m >= max_rows) continue;
        const int ring_slot = (base_pos + j) & (kSwaWindow - 1);
        const uint4* src4 = reinterpret_cast<const uint4*>(
            staged_win + (src_layer_base + static_cast<size_t>(m)) * kHeadDim);
        uint4* dst4 = reinterpret_cast<uint4*>(
            win_ring + (dst_layer_base + static_cast<size_t>(ring_slot)) * kHeadDim);
        dst4[lane] = src4[lane];
    }
}

// Record even-position `(ckv, cscore)` inputs by global batch row `m` in a staged pass.
// Overwrites odd-row metadata with -1 so replay inside CUDA Graphs never reads stale entries.
__global__ void rt_csa2_record_staged_even_kernel(
    const float* __restrict__ ckv,
    const float* __restrict__ cscore,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ staged_even_ckv,    // [3, max_rows, 512]
    float* __restrict__ staged_even_cscore, // [3, max_rows, 512]
    int32_t* __restrict__ staged_even_pos,  // [3, max_rows]
    int32_t* __restrict__ staged_even_slot, // [3, max_rows]
    int M, int src_idx, int wgate_rows, int max_rows
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || m >= max_rows || d >= kHeadDim) return;

    const int pos = positions[m];
    const size_t meta_idx = static_cast<size_t>(src_idx) * static_cast<size_t>(max_rows) + static_cast<size_t>(m);
    if ((pos & 1) != 0) {
        if (d == 0) {
            staged_even_pos[meta_idx] = -1;
            staged_even_slot[meta_idx] = -1;
        }
        return;
    }

    const size_t dst_base = meta_idx * static_cast<size_t>(kHeadDim);
    staged_even_ckv[dst_base + d] = ckv[static_cast<size_t>(m) * kHeadDim + d];
    if (d < wgate_rows) {
        staged_even_cscore[dst_base + d] = cscore[static_cast<size_t>(m) * wgate_rows + d];
    }
    if (d == 0) {
        staged_even_pos[meta_idx] = pos;
        staged_even_slot[meta_idx] = slot_ids[m];
    }
}

// O(1) exact 2:1 odd-token carry restore for a staged speculative verify pass (K up to 191).
__global__ void rt_kv_restore_staged_carry_kernel(
    const float* __restrict__ snap_carry_ckv,     // [max_slots, 3, 512]
    const float* __restrict__ snap_carry_cscore,  // [max_slots, 3, 512]
    const int32_t* __restrict__ snap_carry_pos,   // [max_slots, 3]
    const float* __restrict__ staged_even_ckv,    // [3, max_rows, 512]
    const float* __restrict__ staged_even_cscore, // [3, max_rows, 512]
    const int32_t* __restrict__ staged_even_pos,  // [3, max_rows]
    const int32_t* __restrict__ staged_even_slot, // [3, max_rows]
    float* __restrict__ carry_ckv,                // [max_slots, 3, 512]
    float* __restrict__ carry_cscore,             // [max_slots, 3, 512]
    int32_t* __restrict__ carry_pos,              // [max_slots, 3]
    int slot_id, int base_pos, int batch_start_row, int batch_row_count, int new_len, int max_rows
) {
    const int src_idx = static_cast<int>(blockIdx.x); // 0, 1, 2
    const int tid = static_cast<int>(threadIdx.x);    // 256 threads
    if (src_idx >= 3) return;

    const int cp_idx = slot_id * 3 + src_idx;
    if ((new_len & 1) == 0) {
        if (tid == 0) carry_pos[cp_idx] = -1;
        return;
    }

    const int target_even = new_len - 1;
    __shared__ int sm_skip;
    if (tid == 0) sm_skip = (carry_pos[cp_idx] == target_even) ? 1 : 0;
    __syncthreads();
    if (sm_skip) return;

    const size_t dst_base = static_cast<size_t>(cp_idx) * kHeadDim;
    if (snap_carry_pos[cp_idx] == target_even) {
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[dst_base + d] = snap_carry_ckv[dst_base + d];
            carry_cscore[dst_base + d] = snap_carry_cscore[dst_base + d];
        }
        __syncthreads();
        if (tid == 0) carry_pos[cp_idx] = target_even;
        return;
    }

    const int rel = target_even - base_pos;
    if (rel >= 0 && rel < batch_row_count) {
        const int m = batch_start_row + rel;
        if (m >= 0 && m < max_rows) {
            const size_t meta_idx = static_cast<size_t>(src_idx) * static_cast<size_t>(max_rows) + static_cast<size_t>(m);
            if (staged_even_slot[meta_idx] == slot_id && staged_even_pos[meta_idx] == target_even) {
                const size_t src_base = meta_idx * static_cast<size_t>(kHeadDim);
                for (int d = tid; d < kHeadDim; d += blockDim.x) {
                    carry_ckv[dst_base + d] = staged_even_ckv[src_base + d];
                    carry_cscore[dst_base + d] = staged_even_cscore[src_base + d];
                }
                __syncthreads();
                if (tid == 0) carry_pos[cp_idx] = target_even;
                return;
            }
        }
    }
    if (tid == 0) carry_pos[cp_idx] = -1;
}

// Fused 0-ULP exact DSpark KV post-processing:
//   rms_norm(kv, kv_norm) -> RoPE(tail 64, theta=10000) -> act_quant_dequant_fp8 -> scatter(win_kv_pool[slot, pos & 127]) or in-place!
// Replaces 4 separate kernels + 4 global roundtrips with 1 single-CTA (256 threads) kernel!
__global__ void rt_dspark_kv_norm_rope_qdq_scatter_kernel(
    __nv_bfloat16* __restrict__ kv_buf,          // [N, 512] input (and output when win_kv_pool == nullptr)
    const void* __restrict__ kv_norm_w,          // [512]
    uint32_t kv_norm_dtype,
    const int32_t* __restrict__ positions,       // [N]
    const float* __restrict__ freqs32,           // [32] (theta=10000)
    const int32_t* __restrict__ slot_ids,        // [N] (nullable when win_kv_pool == nullptr)
    __nv_bfloat16* __restrict__ win_kv_pool,     // [max_slots, 128, 512] (nullable => write in-place to kv_buf)
    int N, float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps

    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ double sm_sq[256];

    // 1. Load [512] BF16 into SMEM + exact FP64 sum-of-squares (identical reduction order to rt_rmsnorm_bf16_inplace_kernel!)
    const __nv_bfloat16 b0 = xm[tid];
    const __nv_bfloat16 b1 = xm[tid + 256];
    sm_x[tid] = b0;
    sm_x[tid + 256] = b1;
    const double v0 = static_cast<double>(__bfloat162float(b0));
    const double v1 = static_cast<double>(__bfloat162float(b1));
    sm_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_sq[tid] += sm_sq[tid + s];
        __syncthreads();
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm_sq[0] / static_cast<double>(kHeadDim) + static_cast<double>(eps)));

    // 2. RMSNorm scale -> BF16 in SMEM
    {
        const float w0 = dev_load_dense_elem(kv_norm_w, kv_norm_dtype, tid);
        const float w1 = dev_load_dense_elem(kv_norm_w, kv_norm_dtype, tid + 256);
        sm_x[tid]       = __float2bfloat16(w0 * (__bfloat162float(b0) * inv_rms));
        sm_x[tid + 256] = __float2bfloat16(w1 * (__bfloat162float(b1) * inv_rms));
    }
    __syncthreads();

    // 3. RoPE on tail 64 dims [448..511]
    const int pos = __ldg(positions + row);
    if (tid < 32) {
        const float angle = static_cast<float>(pos) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();

    // 4. Block-32 FP8 E4M3 quant-dequant + direct write to destination (win_kv_pool[slot, pos & 127] or in-place!)
    __nv_bfloat16* dst = xm;
    if (win_kv_pool != nullptr && slot_ids != nullptr) {
        const int slot = __ldg(slot_ids + row);
        const int ridx = pos & (kSwaWindow - 1);
        dst = win_kv_pool + (static_cast<size_t>(slot) * kSwaWindow + ridx) * kHeadDim;
    }
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = wid + pass * 8; // covers all 16 blocks of 32 = 512 dims
        const int d = kb * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float sc = dev_ue8m0_to_float(s);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
        dst[d] = __float2bfloat16(dev_fp8_e4m3_to_float(q) * sc);
    }
}

// Bidirectional DSparkAttention over 128-token SWA window `win_kv_pool[slot, win_start..+win_count]`
// PLUS `blk` draft tokens `draft_kv[b*blk .. b*blk+blk-1]` + learned `attn_sink`.
// 1 warp (32 lanes x 16 dims = 512 dims) per `(m_d = b * blk + j, hd_local)`, vectorized uint4 loads/stores!
__global__ void rt_dspark_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [B * q_blk, H_local, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const int32_t* __restrict__ slot_ids,          // [B]
    const int32_t* __restrict__ win_start,         // [B] starting ring slot (0..127)
    const int32_t* __restrict__ win_count,         // [B] valid window length (0..128)
    const __nv_bfloat16* __restrict__ draft_kv,    // [B * blk, 512]
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,           // [B * q_blk, H_local, 512]
    float softmax_scale,
    int B, int blk, int H_local, int head_base_global,
    int q_blk = 0
) {
    const int m_d = static_cast<int>(blockIdx.y);
    const int hd = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    const int q_stride = (q_blk > 0) ? q_blk : blk;
    const int M_d = B * q_stride;
    if (m_d >= M_d || hd >= H_local) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int b = m_d / q_stride;

    auto unpack_u4 = [](const uint4& v, float out[8]) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    };

    const uint4* q4 = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim);
    float q_reg[16];
    float o_acc[16];
    unpack_u4(__ldg(q4 + lane), q_reg);
    unpack_u4(__ldg(q4 + 32 + lane), q_reg + 8);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_acc[i] = 0.0f;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = softmax_scale * kLog2E;
    float m_max = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + hd) * kLog2E;
    float l_sum = 1.0f;

    auto attend_vec = [&](const __nv_bfloat16* kv_ptr) {
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_ptr);
        float kv_reg[16];
        unpack_u4(__ldg(kv4 + lane), kv_reg);
        unpack_u4(__ldg(kv4 + 32 + lane), kv_reg + 8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dot = fmaf(q_reg[i], kv_reg[i], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float logit = dot * scale_log2;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = exp2f(m_max - new_max);
        const float exp_new = exp2f(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i] = fmaf(o_acc[i], exp_old, exp_new * kv_reg[i]);
        }
        m_max = new_max;
    };

    auto attend_vec4 = [&](const __nv_bfloat16* p0, const __nv_bfloat16* p1,
                           const __nv_bfloat16* p2, const __nv_bfloat16* p3) {
        const uint4* u0 = reinterpret_cast<const uint4*>(p0);
        const uint4* u1 = reinterpret_cast<const uint4*>(p1);
        const uint4* u2 = reinterpret_cast<const uint4*>(p2);
        const uint4* u3 = reinterpret_cast<const uint4*>(p3);
        const uint4 a0 = __ldg(u0 + lane), b0 = __ldg(u0 + 32 + lane);
        const uint4 a1 = __ldg(u1 + lane), b1 = __ldg(u1 + 32 + lane);
        const uint4 a2 = __ldg(u2 + lane), b2 = __ldg(u2 + 32 + lane);
        const uint4 a3 = __ldg(u3 + lane), b3 = __ldg(u3 + 32 + lane);
        float k0[16], k1[16], k2[16], k3[16];
        unpack_u4(a0, k0); unpack_u4(b0, k0 + 8);
        unpack_u4(a1, k1); unpack_u4(b1, k1 + 8);
        unpack_u4(a2, k2); unpack_u4(b2, k2 + 8);
        unpack_u4(a3, k3); unpack_u4(b3, k3 + 8);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            d0 = fmaf(q_reg[i], k0[i], d0);
            d1 = fmaf(q_reg[i], k1[i], d1);
            d2 = fmaf(q_reg[i], k2[i], d2);
            d3 = fmaf(q_reg[i], k3[i], d3);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
            d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
            d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
        }
        const float lg0 = d0 * scale_log2;
        const float lg1 = d1 * scale_log2;
        const float lg2 = d2 * scale_log2;
        const float lg3 = d3 * scale_log2;
        const float new_max = fmaxf(m_max, fmaxf(fmaxf(lg0, lg1), fmaxf(lg2, lg3)));
        const float w0 = exp2f(lg0 - new_max);
        const float w1 = exp2f(lg1 - new_max);
        const float w2 = exp2f(lg2 - new_max);
        const float w3 = exp2f(lg3 - new_max);
        if (new_max > m_max) {
            const float exp_old = exp2f(m_max - new_max);
            l_sum = fmaf(l_sum, exp_old, (w0 + w1) + (w2 + w3));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_acc[i] = fmaf(o_acc[i], exp_old,
                                fmaf(w0, k0[i], fmaf(w1, k1[i], fmaf(w2, k2[i], w3 * k3[i]))));
            }
            m_max = new_max;
        } else {
            l_sum += (w0 + w1) + (w2 + w3);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                o_acc[i] = fmaf(w0, k0[i], fmaf(w1, k1[i], fmaf(w2, k2[i], fmaf(w3, k3[i], o_acc[i]))));
            }
        }
    };

    // 1. Attend over all `w_cnt` cached main_kv window slots (`0..min(128, anchor_pos+1)-1` in steady state)
    const int slot = slot_ids[b];
    const int w_start = win_start[b];
    static_assert(kSwaWindow < 256);
    const auto window = ds41::predraft_p27d::unpack_dspark_window(win_count[b], blk);
    const int w_cnt = window.count;
    const __nv_bfloat16* slot_win =
        win_kv_pool + static_cast<size_t>(slot) * kSwaWindow * kHeadDim;
    if (w_start == 0) {
        int t = 0;
        for (; t + 3 < w_cnt; t += 4) {
            attend_vec4(slot_win + static_cast<size_t>(t + 0) * kHeadDim,
                        slot_win + static_cast<size_t>(t + 1) * kHeadDim,
                        slot_win + static_cast<size_t>(t + 2) * kHeadDim,
                        slot_win + static_cast<size_t>(t + 3) * kHeadDim);
        }
        for (; t < w_cnt; ++t) {
            attend_vec(slot_win + static_cast<size_t>(t) * kHeadDim);
        }
    } else {
        int t = 0;
        for (; t + 3 < w_cnt; t += 4) {
            attend_vec4(slot_win + static_cast<size_t>((w_start + t + 0) & (kSwaWindow - 1)) * kHeadDim,
                        slot_win + static_cast<size_t>((w_start + t + 1) & (kSwaWindow - 1)) * kHeadDim,
                        slot_win + static_cast<size_t>((w_start + t + 2) & (kSwaWindow - 1)) * kHeadDim,
                        slot_win + static_cast<size_t>((w_start + t + 3) & (kSwaWindow - 1)) * kHeadDim);
        }
        for (; t < w_cnt; ++t) {
            const int ridx = (w_start + t) & (kSwaWindow - 1);
            attend_vec(slot_win + static_cast<size_t>(ridx) * kHeadDim);
        }
    }

    // The physical stride is rectangular. Only the solo KV extent is visible, and
    // with protected slots queries 0..4 see only draft keys 0..4.
    const __nv_bfloat16* draft_base = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;
    const int n_visible = window.visible(m_d - b * q_stride);
    for (int j = 0; j < n_visible; ++j) {
        attend_vec(draft_base + static_cast<size_t>(j) * kHeadDim);
    }

    const float inv_l = 1.0f / l_sum;
    auto pack_u4 = [&](const float in[8]) -> uint4 {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0] * inv_l, in[1] * inv_l);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2] * inv_l, in[3] * inv_l);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4] * inv_l, in[5] * inv_l);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6] * inv_l, in[7] * inv_l);
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
    };
    uint4* o4 = reinterpret_cast<uint4*>(
        O_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim);
    o4[lane]      = pack_u4(o_acc);
    o4[32 + lane] = pack_u4(o_acc + 8);
}

// Compact demanded rows `[b * blk + j]` (`j < n_demand`) -> `[b * n_demand + j]`
// for exact Level-2 final-layer (`mtp.2`) demand pruning (0-ULP bit-exact!).
__global__ void rt_dspark_compact_mtp2_h4_meta_kernel(
    const __nv_bfloat16* __restrict__ h4_src,      // [B * blk, H4]
    const float* __restrict__ rsqrt_src,           // [B * blk]
    const int32_t* __restrict__ pos_src,           // [B * blk]
    __nv_bfloat16* __restrict__ h4_dst,            // [B * n_demand, H4]
    float* __restrict__ rsqrt_dst,                 // [B * n_demand]
    int32_t* __restrict__ pos_dst,                 // [B * n_demand]
    int B, int blk, int n_demand, int H4
) {
    const int m_dem = static_cast<int>(blockIdx.y);
    const int M_dem = B * n_demand;
    if (m_dem >= M_dem) return;
    const int b = m_dem / n_demand;
    const int j = m_dem - b * n_demand;
    const int src_m = b * blk + j;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_u4 = H4 >> 3;
    if (tid == 0) {
        rsqrt_dst[m_dem] = rsqrt_src[src_m];
        pos_dst[m_dem]   = pos_src[src_m];
    }
    const uint4* s4 = reinterpret_cast<const uint4*>(h4_src + static_cast<size_t>(src_m) * H4);
    uint4*       d4 = reinterpret_cast<uint4*>(h4_dst + static_cast<size_t>(m_dem) * H4);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n_u4; i += stride) {
        d4[i] = s4[i];
    }
}

__global__ void rt_dspark_compact_mtp2_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, // [B * blk, cols]
    __nv_bfloat16* __restrict__ dst,       // [B * n_demand, cols]
    int B, int blk, int n_demand, int cols
) {
    const int m_dem = static_cast<int>(blockIdx.y);
    const int M_dem = B * n_demand;
    if (m_dem >= M_dem) return;
    const int b = m_dem / n_demand;
    const int j = m_dem - b * n_demand;
    const int src_m = b * blk + j;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_u4 = cols >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_m) * cols);
    uint4*       d4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(m_dem) * cols);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n_u4; i += stride) {
        d4[i] = s4[i];
    }
}

__global__ void rt_dspark_compact_mtp2_act_fp8_kernel(
    const uint8_t* __restrict__ fp8_src, // [B * blk, H]
    const uint8_t* __restrict__ sc_src,  // [B * blk, H/32]
    uint8_t* __restrict__ fp8_dst,       // [B * n_demand, H]
    uint8_t* __restrict__ sc_dst,        // [B * n_demand, H/32]
    int B, int blk, int n_demand, int H
) {
    const int m_dem = static_cast<int>(blockIdx.y);
    const int M_dem = B * n_demand;
    if (m_dem >= M_dem) return;
    const int b = m_dem / n_demand;
    const int j = m_dem - b * n_demand;
    const int src_m = b * blk + j;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const int n_u4 = H >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(fp8_src + static_cast<size_t>(src_m) * H);
    uint4*       d4 = reinterpret_cast<uint4*>(fp8_dst + static_cast<size_t>(m_dem) * H);
    for (int i = tid; i < n_u4; i += stride) {
        d4[i] = s4[i];
    }
    const int sc_cols = H >> 5;
    const uint8_t* ss = sc_src + static_cast<size_t>(src_m) * sc_cols;
    uint8_t*       sd = sc_dst + static_cast<size_t>(m_dem) * sc_cols;
    for (int i = tid; i < sc_cols; i += stride) {
        sd[i] = ss[i];
    }
}

// Generic canonical Top-K router for DSpark (`E <= 384`, `topk <= 8`, e.g. `E = 128, topk = 3`)
__global__ void rt_router_topk_generic_canonical_kernel(
    const float* __restrict__ raw_scores, // [M, E]
    const void* __restrict__ gate_bias,   // [E]
    uint32_t bias_dtype,
    int32_t* __restrict__ out_ids,        // [M, topk] ascending expert IDs
    float* __restrict__ out_weights,      // [M, topk]
    int M, int E, int topk
) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 32 lanes
    if (m >= M) return;

    const float* rs = raw_scores + static_cast<size_t>(m) * E;
    const int n_tiles = (E + 31) >> 5;
    float r_reg[12];
    float b_reg[12];
    for (int t = 0; t < n_tiles; ++t) {
        const int e = t * 32 + lane;
        if (e < E) {
            const float r = rs[e];
            r_reg[t] = r;
            b_reg[t] = r + dev_load_dense_elem(gate_bias, bias_dtype, e);
        } else {
            r_reg[t] = 0.0f;
            b_reg[t] = -1e30f;
        }
    }

    uint32_t used_mask = 0u;
    int32_t top_id[8];
    float   top_r[8];

    for (int k = 0; k < topk; ++k) {
        float   lb = -1e30f;
        float   lr = 0.0f;
        int32_t le = (1 << 29);
        for (int t = 0; t < n_tiles; ++t) {
            const int ce = t * 32 + lane;
            if (ce < E && (used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                if (cb > lb || (cb == lb && ce < le)) {
                    lb = cb; lr = r_reg[t]; le = ce;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ob  = __shfl_xor_sync(0xFFFFFFFFu, lb, off);
            const float   or_ = __shfl_xor_sync(0xFFFFFFFFu, lr, off);
            const int32_t oe  = __shfl_xor_sync(0xFFFFFFFFu, le, off);
            if (ob > lb || (ob == lb && oe < le)) {
                lb = ob; lr = or_; le = oe;
            }
        }
        if (le < E && (le & 31) == lane) {
            used_mask |= (1u << (le >> 5));
        }
        if (lane == 0) {
            top_id[k] = le;
            top_r[k]  = lr;
        }
    }

    if (lane == 0) {
        double denom = 1e-20;
        for (int k = 0; k < topk; ++k) denom += static_cast<double>(top_r[k]);
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (top_id[j] < top_id[i]) {
                    int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                    float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                }
            }
        }
        // The drafter only proposes tokens, so an invalid row is made safe but not reported.
        const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m, topk, E, false);
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = top_id[k];
            out_weights[m * topk + k] = invalid ? 0.0f : static_cast<float>(
                (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
        }
    }
}

// Generic zero-host-sync CSR packer for arbitrary `E <= 384`, `topk <= 8`
__global__ void rt_moe_pack_csr_generic_kernel(
    const int32_t* __restrict__ eids,         // [M, topk]
    const float* __restrict__ rw,             // [M, topk]
    int M, int E, int topk,
    int32_t* __restrict__ active_exp,         // [E]
    int32_t* __restrict__ expert_offs,        // [E + 1]
    int32_t* __restrict__ expert_rows,        // [M * topk]
    float* __restrict__ pair_rw,              // [M * topk]
    int32_t* __restrict__ tok_to_pairs,       // [M * topk]
    int32_t* __restrict__ out_num_active      // [1]
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_pairs = M * topk;

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_cursor[kNumRoutedExperts];

    for (int e = tid; e < E; e += blockDim.x) {
        sm_counts[e] = 0;
        sm_cursor[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += blockDim.x) {
        int e = eids[i];
        if (e >= 0 && e < E) atomicAdd(&sm_counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int n_act = 0;
        int off = 0;
        expert_offs[0] = 0;
        for (int e = 0; e < E; ++e) {
            if (sm_counts[e] > 0) {
                active_exp[n_act] = e;
                sm_cursor[e] = off;
                off += sm_counts[e];
                ++n_act;
                expert_offs[n_act] = off;
            }
        }
        for (int ei = n_act; ei < E; ++ei) {
            active_exp[ei] = 0;
            expert_offs[ei + 1] = off;
        }
        out_num_active[0] = n_act;
    }
    __syncthreads();

    for (int e = tid; e < E; e += blockDim.x) {
        if (sm_counts[e] == 0) continue;
        int dst = sm_cursor[e];
        for (int i = 0; i < n_pairs; ++i) {
            if (eids[i] == e) {
                expert_rows[dst] = i / topk;
                pair_rw[dst] = rw[i];
                tok_to_pairs[i] = dst;
                ++dst;
            }
        }
    }
}

// Generic canonical ascending-expert-ID combine for arbitrary `topk`
__global__ void rt_moe_canonical_combine_generic_kernel(
    const float* __restrict__ pair_out_f32,
    const int32_t* __restrict__ tok_to_pairs,
    const float* __restrict__ shared_out,
    float* __restrict__ moe_out,
    int M, int H, int topk
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || h >= H) return;

    float acc = shared_out ? shared_out[static_cast<size_t>(m) * H + h] : 0.0f;
    const int32_t* pids = tok_to_pairs + static_cast<size_t>(m) * topk;
    for (int k = 0; k < topk; ++k) {
        const int p = pids[k];
        if (p >= 0) {
            acc = __fadd_rn(acc, pair_out_f32[static_cast<size_t>(p) * H + h]);
        }
    }
    moe_out[static_cast<size_t>(m) * H + h] = acc;
}

// Gather `[bc * K, H]` hidden rows from `[B * blk, H]` for single-pass LM head projection
__global__ void rt_dspark_gather_bk_hidden_kernel(
    const __nv_bfloat16* __restrict__ x_norm, // [B * blk, H]
    __nv_bfloat16* __restrict__ out_x,        // [bc * K, H]
    int b0, int bc, int blk, int K, int H
) {
    const int row = static_cast<int>(blockIdx.y); // 0 .. bc * K - 1
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= bc * K || d >= H) return;
    const int bi = row / K;
    const int j = row - bi * K;
    out_x[static_cast<size_t>(row) * H + d] =
        x_norm[static_cast<size_t>((b0 + bi) * blk + j) * H + d];
}

// Coalesced warp-per-vocab-row additive Markov head logit bias with optional proposal scaling:
//   logits[(bi * K + j) * V_local + v] =
//       base_scale * base + mk_scale * dot(mk_embed[prev_tok[bi]], mk_head[vocab_off + v])
__global__ void rt_dspark_markov_add_kernel(
    float* __restrict__ base_logits,        // [bc * K, V_local] updated in-place for step `j`
    const int32_t* __restrict__ prev_toks,  // [bc]
    const void* __restrict__ mk_embed,      // [V_emb, D_mk]
    uint32_t mk_embed_dtype, int mk_embed_rows,
    const void* __restrict__ mk_head,       // [V_head, D_mk]
    uint32_t mk_head_dtype, int mk_head_rows,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk,
    float base_scale = 1.0f,
    float mk_scale = 1.0f
) {
    const int bi = static_cast<int>(blockIdx.y);
    const int v = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (bi >= bc || v >= V_local) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int hrow = (mk_head_rows <= V_local && vocab_off > 0) ? v : (vocab_off + v);
    const int ptok = prev_toks[bi];

    float acc = 0.0f;
    if (hrow < mk_head_rows && ptok >= 0 && ptok < mk_embed_rows) {
        const size_t emb_base = static_cast<size_t>(ptok) * D_mk;
        const size_t hd_base  = static_cast<size_t>(hrow) * D_mk;
        for (int d = lane; d < D_mk; d += 32) {
            acc = fmaf(dev_load_dense_elem(mk_embed, mk_embed_dtype, emb_base + d),
                       dev_load_dense_elem(mk_head, mk_head_dtype, hd_base + d),
                       acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
    }
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(bi * K + j) * V_local + v;
        const float base_v = base_logits[idx];
        base_logits[idx] = (base_scale == 1.0f && mk_scale == 1.0f)
            ? (base_v + acc)
            : fmaf(base_v, base_scale, acc * mk_scale);
    }
}

__global__ void rt_scale_f32_inplace_kernel(float* __restrict__ data, size_t n, float scale) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        data[i] *= scale;
    }
}

// (audit P1-4): Device-staged proposal scale kernels (0 extra CUDA graph variants).
__global__ void rt_scale_f32_inplace_devscale_kernel(
    float* __restrict__ data,
    size_t n,
    const ds41::spec_fork::DeviceProposalScales* __restrict__ d_scales
) {
    const float scale = d_scales ? d_scales->base_scale : 1.0f;
    if (scale == 1.0f) return;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        data[i] *= scale;
    }
}

__global__ void rt_dspark_markov_add_devscale_kernel(
    float* __restrict__ base_logits,        // [bc * K, V_local] updated in-place for step `j`
    const int32_t* __restrict__ prev_toks,  // [bc]
    const void* __restrict__ mk_embed,      // [V_emb, D_mk]
    uint32_t mk_embed_dtype, int mk_embed_rows,
    const void* __restrict__ mk_head,       // [V_head, D_mk]
    uint32_t mk_head_dtype, int mk_head_rows,
    int bc, int K, int j, int V_local, int vocab_off, int D_mk,
    const ds41::spec_fork::DeviceProposalScales* __restrict__ d_scales
) {
    const int bi = static_cast<int>(blockIdx.y);
    const int v = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (bi >= bc || v >= V_local) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int hrow = (mk_head_rows <= V_local && vocab_off > 0) ? v : (vocab_off + v);
    const int ptok = prev_toks[bi];

    float acc = 0.0f;
    if (hrow < mk_head_rows && ptok >= 0 && ptok < mk_embed_rows) {
        const size_t emb_base = static_cast<size_t>(ptok) * D_mk;
        const size_t hd_base  = static_cast<size_t>(hrow) * D_mk;
        for (int d = lane; d < D_mk; d += 32) {
            acc = fmaf(dev_load_dense_elem(mk_embed, mk_embed_dtype, emb_base + d),
                       dev_load_dense_elem(mk_head, mk_head_dtype, hd_base + d),
                       acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
    }
    if (lane == 0) {
        const float base_scale = d_scales ? d_scales->base_scale : 1.0f;
        const float mk_scale   = d_scales ? d_scales->mk_scale   : 1.0f;
        const size_t idx = static_cast<size_t>(bi * K + j) * V_local + v;
        const float base_v = base_logits[idx];
        base_logits[idx] = (base_scale == 1.0f && mk_scale == 1.0f)
            ? (base_v + acc)
            : fmaf(base_v, base_scale, acc * mk_scale);
    }
}

// Use the same descriptor for eager launches and the captured decode slab.
using ForkMetaDev = ds41::p17g::DecodeMetaForkPod;

struct alignas(8) ForkLocalTop2 {
    double  sc1;
    double  sc2;
    double  x1;
    double  x2;
    double  max_x;
    double  sum_exp;
    int32_t id1;
    int32_t id2;
    int32_t raw_id1;
    int32_t raw_id2;
};

__global__ void rt_fork_fix_pair_kernel(
    const ForkMetaDev* __restrict__ meta,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ pair_even,
    int M
) {
    if (!meta || meta->num_forks <= 0) return;
    const int m = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const int sid = slot_ids[m];
    const int pos = positions[m];
    if ((pos & 1) != 1) return;
    const int nf = min(meta->num_forks, Ds41KvPool::kMaxForkBranches);
    for (int f = 0; f < nf; ++f) {
        const int pos_s = meta->base_pos + meta->j_star[f] + 1;
        if (sid == meta->fork_slot[f] && pos == pos_s) {
            pair_even[m] = meta->j_star[f];
            break;
        }
    }
}

__device__ __forceinline__ void dev_copy_comp_kv_entry(
    const int32_t* __restrict__ page_tables,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    int src_slot, int dst_slot, int c_idx,
    int src_idx, int max_pages_per_slot, int tid
) {
    const int page_i   = c_idx / kKvPageTokens;
    const int page_off = c_idx - page_i * kKvPageTokens;
    if (page_i < 0 || page_i >= max_pages_per_slot) return;
    const int src_pg = page_tables[(src_slot * kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    const int dst_pg = page_tables[(dst_slot * kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    if (src_pg < 0 || dst_pg < 0 || src_pg == dst_pg) return;

    kv_layout::kv_copy_entry(comp_kv_pool, comp_kv_fp4_pool, idx_k_pool, idx_k_packed_pool,
                             dst_pg, src_pg, page_off, tid);
}

// CUDA-Graph capturable (fixed grid=8 CTAs): syncs in-batch prefix compressed entries
// `[base_pos / ratio .. (base_pos + j_star[f] + 1) / ratio)` from src_slot -> fork_slot[f]!
__global__ void rt_fork_sync_prefix_comp_kv_kernel(
    const ForkMetaDev* __restrict__ meta,
    const int32_t* __restrict__ page_tables,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    int src_idx, int ratio, int max_pages_per_slot
) {
    if (!meta || meta->num_forks <= 0) return;
    const int c_start = meta->base_pos / ratio;
    const int c_idx   = c_start + static_cast<int>(blockIdx.x);
    const int nf      = min(meta->num_forks, Ds41KvPool::kMaxForkBranches);
    for (int f = 0; f < nf; ++f) {
        const int pos_s = meta->base_pos + meta->j_star[f] + 1;
        const int c_end = pos_s / ratio;
        if (c_idx < c_end) {
            dev_copy_comp_kv_entry(
                page_tables, comp_kv_pool, comp_kv_fp4_pool, idx_k_pool, idx_k_packed_pool,
                meta->src_slot, meta->fork_slot[f], c_idx, src_idx, max_pages_per_slot,
                static_cast<int>(threadIdx.x));
        }
    }
}

__global__ void rt_fork_copy_single_comp_entry_kernel(
    const int32_t* __restrict__ page_tables,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed_pool,
    int from_slot, int to_slot, int c_idx,
    int src_idx, int max_pages_per_slot
) {
    dev_copy_comp_kv_entry(
        page_tables, comp_kv_pool, comp_kv_fp4_pool, idx_k_pool, idx_k_packed_pool,
        from_slot, to_slot, c_idx, src_idx, max_pages_per_slot,
        static_cast<int>(threadIdx.x));
}

__global__ void rt_fork_commit_win_ring_kernel(
    __nv_bfloat16* __restrict__ win_ring, // [max_slots, num_layers, 128, 512]
    int from_slot, int to_slot, int pos_s, int num_layers, int count = 1
) {
    const int lid = static_cast<int>(blockIdx.x);
    if (lid >= num_layers) return;
    for (int t = 0; t < count; ++t) {
        const int ring_pos = (pos_s + t) & (kSwaWindow - 1);
        const size_t s_base = ((static_cast<size_t>(from_slot) * num_layers + lid) * kSwaWindow + ring_pos) * kHeadDim;
        const size_t d_base = ((static_cast<size_t>(to_slot)   * num_layers + lid) * kSwaWindow + ring_pos) * kHeadDim;
        for (int d = static_cast<int>(threadIdx.x); d < kHeadDim; d += 256) {
            win_ring[d_base + d] = win_ring[s_base + d];
        }
    }
}

// Exact 0-ULP 2:1 odd-token carry commit when a multi-token fork (`fork_len > 1`)
// commits a strict prefix (`win_fork_kv_len < fork_len`) ending at an even position `target_even`.
__global__ void rt_fork_commit_carry_from_spec_even_kernel(
    const float* __restrict__ spec_even_ckv,     // [max_slots, 3, kMaxSpecEvenSlots, 512]
    const float* __restrict__ spec_even_cscore,  // [max_slots, 3, kMaxSpecEvenSlots, 512]
    const int32_t* __restrict__ spec_even_pos,   // [max_slots, 3, kMaxSpecEvenSlots]
    float* __restrict__ carry_ckv,               // [max_slots, 3, 512]
    float* __restrict__ carry_cscore,            // [max_slots, 3, 512]
    int32_t* __restrict__ carry_pos,             // [max_slots, 3]
    int from_slot, int to_slot, int target_even
) {
    const int src_idx = static_cast<int>(blockIdx.x); // 0, 1, 2
    const int tid = static_cast<int>(threadIdx.x);    // 256 threads
    if (src_idx >= 3) return;

    const int dst_cp = to_slot * 3 + src_idx;
    const int src_cp = from_slot * 3 + src_idx;
    const size_t dst_base = static_cast<size_t>(dst_cp) * kHeadDim;

    const int ep_base = src_cp * kMaxSpecEvenSlots;
    int found = -1;
    for (int e = 0; e < kMaxSpecEvenSlots; ++e) {
        if (spec_even_pos[ep_base + e] == target_even) {
            found = e;
            break;
        }
    }
    if (found >= 0) {
        const size_t src_base = static_cast<size_t>(ep_base + found) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[dst_base + d] = spec_even_ckv[src_base + d];
            carry_cscore[dst_base + d] = spec_even_cscore[src_base + d];
        }
        __syncthreads();
        if (tid == 0) carry_pos[dst_cp] = target_even;
    } else if (carry_pos[src_cp] == target_even) {
        const size_t src_base = static_cast<size_t>(src_cp) * kHeadDim;
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[dst_base + d] = carry_ckv[src_base + d];
            carry_cscore[dst_base + d] = carry_cscore[src_base + d];
        }
        __syncthreads();
        if (tid == 0) carry_pos[dst_cp] = target_even;
    } else if (tid == 0) {
        carry_pos[dst_cp] = -1;
    }
}

__global__ void rt_dspark_local_top2_lse_kernel(
    const float* __restrict__ draft_logits, // [K, V_local]
    int K, int V_local, int vocab_off,
    uint64_t seed, uint64_t base_pos,
    double temperature, double gcouple,
    ForkLocalTop2* __restrict__ out_local   // [K]
) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= K) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads
    const float* row = draft_logits + static_cast<size_t>(j) * V_local;

    const bool greedy = (!isfinite(temperature) || temperature <= 0.0 ||
                         !isfinite(gcouple) || gcouple <= 0.0);
    const double gc = greedy ? 0.0 : ((gcouple > 1.0) ? 1.0 : gcouple);
    const double inv_t  = greedy ? 1.0 : (1.0 / temperature);
    const double inv_tq = greedy ? 1.0 : (1.0 / (temperature * gc));
    const uint64_t pos  = base_pos + static_cast<uint64_t>(j);

    // 1. Thread-local top-2 Plackett-Luce scores AND top-2 raw scaled logits (strictly causal)
    double sc1 = -1e300, sc2 = -1e300;
    int32_t id1 = -1, id2 = -1;
    double x1 = -1e300, x2 = -1e300;
    int32_t rid1 = -1, rid2 = -1;

    auto push_pair = [](double val, int32_t gid,
                        double& b1, int32_t& bi1, double& b2, int32_t& bi2) {
        if (bi1 < 0 || val > b1 || (val == b1 && gid < bi1)) {
            b2 = b1; bi2 = bi1;
            b1 = val; bi1 = gid;
        } else if (bi2 < 0 || val > b2 || (val == b2 && gid < bi2)) {
            b2 = val; bi2 = gid;
        }
    };

    for (int v = tid; v < V_local; v += 256) {
        const float lf = row[v];
        const int32_t gid = vocab_off + v;
        const bool ok = isfinite(lf);
        const double l = ok ? static_cast<double>(lf) : -1e300;
        const double x = ok ? (l * inv_tq) : -1e300;
        push_pair(x, gid, x1, rid1, x2, rid2);

        double sc = l;
        if (!greedy) {
            const double base = ok ? (l * inv_t) : -1e300;
            const double g = ds41::bverify::philox_verify_gumbel_f64(
                seed, pos, static_cast<uint32_t>(gid), ds41::bverify::kDomainDraftGumbel);
            sc = base + gc * g;
        }
        push_pair(sc, gid, sc1, id1, sc2, id2);
    }

    __shared__ double  sm_sc1[256], sm_sc2[256], sm_x1[256], sm_x2[256];
    __shared__ int32_t sm_id1[256], sm_id2[256], sm_rid1[256], sm_rid2[256];
    sm_sc1[tid] = sc1; sm_sc2[tid] = sc2; sm_id1[tid] = id1; sm_id2[tid] = id2;
    sm_x1[tid]  = x1;  sm_x2[tid]  = x2;  sm_rid1[tid] = rid1; sm_rid2[tid] = rid2;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_id1[tid + st] >= 0) push_pair(sm_sc1[tid + st], sm_id1[tid + st], sm_sc1[tid], sm_id1[tid], sm_sc2[tid], sm_id2[tid]);
            if (sm_id2[tid + st] >= 0) push_pair(sm_sc2[tid + st], sm_id2[tid + st], sm_sc1[tid], sm_id1[tid], sm_sc2[tid], sm_id2[tid]);
            if (sm_rid1[tid + st] >= 0) push_pair(sm_x1[tid + st], sm_rid1[tid + st], sm_x1[tid], sm_rid1[tid], sm_x2[tid], sm_rid2[tid]);
            if (sm_rid2[tid + st] >= 0) push_pair(sm_x2[tid + st], sm_rid2[tid + st], sm_x1[tid], sm_rid1[tid], sm_x2[tid], sm_rid2[tid]);
        }
        __syncthreads();
    }

    const double max_x = sm_x1[0];
    double sexp = 0.0;
    if (isfinite(max_x) && max_x > -1e299) {
        for (int v = tid; v < V_local; v += 256) {
            const float lf = row[v];
            if (isfinite(lf)) {
                const double dx = static_cast<double>(lf) * inv_tq - max_x;
                if (dx > -745.0) sexp += exp(dx);
            }
        }
    }
    __shared__ double sm_sum[256];
    sm_sum[tid] = sexp;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm_sum[tid] += sm_sum[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        ForkLocalTop2 res{};
        res.sc1 = sm_sc1[0]; res.sc2 = sm_sc2[0];
        res.id1 = sm_id1[0]; res.id2 = sm_id2[0];
        res.x1  = sm_x1[0];  res.x2  = sm_x2[0];
        res.raw_id1 = sm_rid1[0]; res.raw_id2 = sm_rid2[0];
        res.max_x = max_x;
        res.sum_exp = sm_sum[0];
        out_local[j] = res;
    }
}

// Position zero has already been reduced on every rank. Both histories
// use the same Philox coordinate and independent previous-token embeddings.
__global__ void rt_dspark_seed_y_kernel(
    const gumbel_top8::DsparkTop8Out* root, int32_t* prev, uint64_t* seeds,
    uint64_t* positions, float* temperatures, float* top_ps
) {
    prev[1] = root->fork_alt_id >= 0 ? root->fork_alt_id : root->primary_id;
    seeds[1] = seeds[0];
    positions[1] = positions[0];
    temperatures[1] = temperatures[0];
    top_ps[1] = top_ps[0];
}

// Stock 3L DSpark Confidence Gate (`sigmoid(confidence_proj([x_pre ; markov_embed(prev)]))`)
// Takes un-normed `x_pre = hc_pre(x, pre_mix)` matching official `model.py:401,412`!
__global__ void rt_dspark_confidence_step_kernel(
    const __nv_bfloat16* __restrict__ head_x,   // [bc * row_stride, H] (un-normed x_pre!)
    const int32_t* __restrict__ prev_toks,      // [bc]
    const void* __restrict__ mk_embed,          // [V_emb, D_mk] (nullable)
    uint32_t mk_embed_dtype, int mk_embed_rows, int D_mk,
    const void* __restrict__ conf_proj,         // [1, H + D_mk] or [H + D_mk]
    uint32_t conf_proj_dtype, int conf_proj_len,
    float* __restrict__ out_conf_step,          // [bc]
    int bc, int row_stride, int j, int H
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads

    const __nv_bfloat16* h_row = head_x + static_cast<size_t>(bi * row_stride + j) * H;
    float acc = 0.0f;
    const int h_lim = min(H, conf_proj_len);
    for (int d = tid; d < h_lim; d += 256) {
        acc = fmaf(__bfloat162float(h_row[d]),
                   dev_load_dense_elem(conf_proj, conf_proj_dtype, static_cast<size_t>(d)),
                   acc);
    }
    if (D_mk > 0 && mk_embed != nullptr && conf_proj_len >= H + D_mk) {
        const int ptok = prev_toks[bi];
        if (ptok >= 0 && ptok < mk_embed_rows) {
            const size_t emb_base = static_cast<size_t>(ptok) * D_mk;
            for (int d = tid; d < D_mk; d += 256) {
                acc = fmaf(dev_load_dense_elem(mk_embed, mk_embed_dtype, emb_base + d),
                           dev_load_dense_elem(conf_proj, conf_proj_dtype, static_cast<size_t>(H + d)),
                           acc);
            }
        }
    }
    __shared__ float sm[256];
    sm[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        const float z = sm[0];
        out_conf_step[bi] = isfinite(z) ? (1.0f / (1.0f + expf(-z))) : 0.5f;
    }
}

// ============================================================================
// Host Helpers: Hybrid Scale Decoder & Row-Offset Index Builder
// ============================================================================
bool decode_scale_hybrid_host(
    const uint8_t* encoded,
    size_t nbytes,
    int rows,
    int cols,
    std::vector<uint8_t>& out
) {
    out.assign(static_cast<size_t>(rows) * cols, 0u);
    const size_t bit1_bytes = (static_cast<size_t>(cols) + 7u) / 8u;
    const size_t bit2_bytes = (static_cast<size_t>(cols) + 3u) / 4u;
    size_t off = 0u;
    for (int r = 0; r < rows; ++r) {
        if (off >= nbytes) return false;
        const uint8_t mode = encoded[off++];
        uint8_t* dst = out.data() + static_cast<size_t>(r) * cols;
        if (mode == ds41::pack::kScaleRow1Bit) {
            if (nbytes - off < 1u + bit1_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit1_bytes;
            for (int c = 0; c < cols; ++c) {
                dst[c] = static_cast<uint8_t>(base + ((bits[c >> 3] >> (c & 7)) & 1u));
            }
        } else if (mode == ds41::pack::kScaleRow2Bit) {
            if (nbytes - off < 1u + bit2_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit2_bytes;
            for (int c = 0; c < cols; ++c) {
                dst[c] = static_cast<uint8_t>(base + ((bits[c >> 2] >> ((c & 3) * 2)) & 3u));
            }
        } else if (mode == ds41::pack::kScaleRowRaw) {
            if (nbytes - off < static_cast<size_t>(cols)) return false;
            std::memcpy(dst, encoded + off, static_cast<size_t>(cols));
            off += static_cast<size_t>(cols);
        } else {
            return false;
        }
    }
    return off == nbytes;
}

bool build_scale_hybrid_row_offsets(
    const uint8_t* encoded,
    size_t nbytes,
    int rows,
    int cols,
    std::vector<uint32_t>& offs_out
) {
    offs_out.resize(static_cast<size_t>(rows));
    const size_t bit1_bytes = (static_cast<size_t>(cols) + 7u) / 8u;
    const size_t bit2_bytes = (static_cast<size_t>(cols) + 3u) / 4u;
    size_t off = 0u;
    for (int r = 0; r < rows; ++r) {
        if (off >= nbytes || off > std::numeric_limits<uint32_t>::max()) return false;
        offs_out[static_cast<size_t>(r)] = static_cast<uint32_t>(off);
        const uint8_t mode = encoded[off++];
        if (mode == ds41::pack::kScaleRow1Bit) {
            if (nbytes - off < 1u + bit1_bytes) return false;
            off += 1u + bit1_bytes;
        } else if (mode == ds41::pack::kScaleRow2Bit) {
            if (nbytes - off < 1u + bit2_bytes) return false;
            off += 1u + bit2_bytes;
        } else if (mode == ds41::pack::kScaleRowRaw) {
            if (nbytes - off < static_cast<size_t>(cols)) return false;
            off += static_cast<size_t>(cols);
        } else {
            return false;
        }
    }
    return off == nbytes;
}

void compute_rope_freqs_host(float out_freqs[2][32]) {
    // [0]: Standard RoPE (theta=10000, no YaRN) for L=0,1
    // [1]: YaRN Compressed RoPE (theta=160000, orig=65536, factor=16, beta_fast=32, beta_slow=1) for L=2..39
    constexpr int dim = kQkRopeHeadDim; // 64
    for (int i = 0; i < 32; ++i) {
        double f0 = 1.0 / std::pow(static_cast<double>(kRopeThetaWin), static_cast<double>(2 * i) / dim);
        out_freqs[0][i] = static_cast<float>(f0);

        double base = static_cast<double>(kRopeThetaCompress);
        double f1 = 1.0 / std::pow(base, static_cast<double>(2 * i) / dim);
        auto corr_dim = [&](double rot) {
            return dim * std::log(static_cast<double>(kRopeOrigMaxPos) / (rot * 2.0 * M_PI))
                   / (2.0 * std::log(base));
        };
        double low  = std::max(std::floor(corr_dim(kRopeYarnBetaFast)), 0.0);
        double high = std::min(std::ceil(corr_dim(kRopeYarnBetaSlow)), static_cast<double>(dim - 1));
        double ramp = (static_cast<double>(i) - low) / std::max(high - low, 1e-3);
        ramp = std::min(1.0, std::max(0.0, ramp));
        double smooth = 1.0 - ramp;
        double f_yarn = (f1 / static_cast<double>(kRopeYarnFactor)) * (1.0 - smooth) + f1 * smooth;
        out_freqs[1][i] = static_cast<float>(f_yarn);
    }
}

