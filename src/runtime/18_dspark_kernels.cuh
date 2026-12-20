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

// Pass 6B/12H: Stitch N contiguous BF16 bands [num_bands, M_sp, band_cols] -> [M_sp, num_bands*band_cols] BF16 (uint4 coalesced!)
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

// Pass 6B: Fast exact indexer fill when max_c_len <= kIndexTopK (0-ULP match to rt_csa2_indexer_*!)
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

// Pass 6B: SP local 4-stream mean tap computation + post-AllGather tap scatter (0-ULP match to rt_capture_mhc_mean_tap_kernel!)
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
__global__ void rt_capture_last_hidden_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const int32_t* __restrict__ tap_slot_dst,
    __nv_bfloat16* __restrict__ batch_hidden, // [max_tap_rows, H] (nullable)
    __nv_bfloat16* __restrict__ slot_hidden,  // [max_slots, H] (nullable)
    int M, int max_tap_rows, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= H) return;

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

// Fused 0-ULP exact DSpark KV post-processing:
//   rms_norm(kv, kv_norm) -> RoPE(tail 64, theta=10000) -> act_quant_dequant_fp8 -> scatter(win_kv_pool[slot, pos & 127]) or in-place!
// Replaces 4 separate kernels + 4 global roundtrips with 1 single-CTA (256 threads) kernel!
__global__ void rt_dspark_kv_norm_rope_qdq_scatter_kernel(
    __nv_bfloat16* __restrict__ kv_buf,
    const void* __restrict__ kv_norm_w,
    uint32_t kv_norm_dtype,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ win_kv_pool,
    int N, float eps
) {
    ds41::dspark_body_opt::dspark_kv_norm_rope_qdq_scatter_body<false>(
        kv_buf, kv_norm_w, kv_norm_dtype, positions, freqs32, slot_ids, win_kv_pool, N, eps);
}

template <bool USE_PDL>
__global__ void rt_dspark_kv_norm_rope_qdq_scatter_pdl_kernel(
    __nv_bfloat16* __restrict__ kv_buf,
    const void* __restrict__ kv_norm_w,
    uint32_t kv_norm_dtype,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    const int32_t* __restrict__ slot_ids,
    __nv_bfloat16* __restrict__ win_kv_pool,
    int N, float eps
) {
    ds41::dspark_body_opt::dspark_kv_norm_rope_qdq_scatter_body<USE_PDL>(
        kv_buf, kv_norm_w, kv_norm_dtype, positions, freqs32, slot_ids, win_kv_pool, N, eps);
}

__global__ void rt_dspark_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ win_kv_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_count,
    const __nv_bfloat16* __restrict__ draft_kv,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,
    float softmax_scale,
    int B, int blk, int H_local, int head_base_global,
    int q_blk = 0
) {
    ds41::dspark_body_opt::dspark_bidir_attn_body<false>(
        Q_local, win_kv_pool, slot_ids, win_start, win_count, draft_kv,
        attn_sink, sink_dtype, O_local, softmax_scale, B, blk, H_local, head_base_global, q_blk);
}

template <bool USE_PDL>
__global__ void rt_dspark_bidir_attn_pdl_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ win_kv_pool,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_count,
    const __nv_bfloat16* __restrict__ draft_kv,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,
    float softmax_scale,
    int B, int blk, int H_local, int head_base_global,
    int q_blk = 0
) {
    ds41::dspark_body_opt::dspark_bidir_attn_body<USE_PDL>(
        Q_local, win_kv_pool, slot_ids, win_start, win_count, draft_kv,
        attn_sink, sink_dtype, O_local, softmax_scale, B, blk, H_local, head_base_global, q_blk);
}

// Pass 27C: Compact demanded rows `[b * blk + j]` (`j < n_demand`) -> `[b * n_demand + j]`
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

// Pass 15G (audit P1-4): Device-staged proposal scale kernels (0 extra CUDA graph variants).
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

// Pass 28A: Exact 0-ULP 2:1 odd-token carry commit when a multi-token fork (`fork_len > 1`)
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

// Pass 6C/7C: Stock 3L DSpark Confidence Gate (`sigmoid(confidence_proj([x_pre ; markov_embed(prev)]))`)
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

// Strided local argmax with configurable `gcouple` for DSpark step `j` inside `[bc, K, V_local]`
[[maybe_unused]] __global__ void rt_dspark_local_argmax_strided_kernel(
    const float* __restrict__ local_logits, // [bc * K, V_local]
    const uint64_t* __restrict__ seeds,     // [bc]
    const uint64_t* __restrict__ seq_pos,   // [bc]
    const float* __restrict__ temps,        // [bc]
    double gcouple,
    double* __restrict__ out_best_score,    // [bc]
    int32_t* __restrict__ out_best_id,      // [bc]
    int bc, int K, int j, int V_local, int vocab_offset
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = local_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float temp = temps ? temps[bi] : 0.0f;
    const bool greedy = (!isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const uint64_t seed = seeds ? seeds[bi] : 0ULL;
    const uint64_t pos  = seq_pos ? seq_pos[bi] : 0ULL;

    __shared__ int sm_cta_ord;
    if (tid == 0) sm_cta_ord = dev_float_to_ordered_int(-3.4e38f);
    __syncthreads();

    double best_s = -1e300;
    int32_t best_id = vocab_offset;
    if (greedy) {
        for (int v = tid; v < V_local; v += blockDim.x) {
            float lv = row[v];
            double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
            int32_t gid = vocab_offset + v;
            if (l > best_s || (l == best_s && gid < best_id)) {
                best_s = l;
                best_id = gid;
            }
        }
    } else {
        const float inv_t_f = static_cast<float>(inv_t);
        const float gcouple_f = static_cast<float>(gcouple);
        for (int v0 = 0; v0 < V_local; v0 += static_cast<int>(blockDim.x)) {
            const int v = v0 + tid;
            const bool active = (v < V_local);
            const float lv = active ? row[v] : 0.0f;
            dev_philox_gumbel_f64_update_warp_pruned(
                active, seed, pos, static_cast<uint32_t>(vocab_offset + v),
                lv, inv_t, inv_t_f, gcouple, gcouple_f,
                &sm_cta_ord, best_s, best_id);
        }
    }

    __shared__ double sm_s[256];
    __shared__ int32_t sm_id[256];
    sm_s[tid] = best_s;
    sm_id[tid] = best_id;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_best_score[bi] = sm_s[0];
        out_best_id[bi] = sm_id[0];
    }
}

// Pass 7C: Fused vectorized uint4 BF16 Markov-head dot + coupled Philox4x32 Gumbel-Max partial argmax!
// Runs across 64 CTAs x 8 warps = 512 warps per batch item (100% SM occupancy on GB10!),
// loads `mk_embed[prev_tok]` ONCE into SMEM, reads `mk_head` via coalesced `uint4` (1 load/lane for D_mk=256!),
// and avoids writing/re-reading `d_logits_local_` completely!
[[maybe_unused]] __global__ void rt_dspark_markov_argmax_part_kernel(
    const float* __restrict__ base_logits,       // [bc * K, V_local]
    const int32_t* __restrict__ prev_toks,       // [bc]
    const __nv_bfloat16* __restrict__ mk_embed,  // [V_emb, D_mk] BF16
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ mk_head,   // [V_head, D_mk] BF16
    int mk_head_rows,
    const uint64_t* __restrict__ seeds,          // [bc]
    const uint64_t* __restrict__ seq_pos,        // [bc]
    const float* __restrict__ temps,             // [bc]
    double gcouple,
    double* __restrict__ part_scores,            // [bc, n_ctas]
    int32_t* __restrict__ part_ids,              // [bc, n_ctas]
    int bc, int K, int j, int V_local, int vocab_off, int D_mk, int n_ctas
) {
    const int bi = static_cast<int>(blockIdx.y);
    const int cta = static_cast<int>(blockIdx.x);
    if (bi >= bc || cta >= n_ctas) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_emb[256];
    const int ptok = prev_toks[bi];
    const bool valid_emb = (ptok >= 0 && ptok < mk_embed_rows && D_mk <= 256);
    if (tid < D_mk) {
        sm_emb[tid] = valid_emb
            ? __bfloat162float(__ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid))
            : 0.0f;
    }
    __syncthreads();

    const float* row = base_logits + static_cast<size_t>(bi * K + j) * V_local;
    const float temp = temps ? temps[bi] : 0.0f;
    const bool greedy = (!isfinite(temp) || temp <= 0.0f || gcouple <= 0.0);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    const uint64_t seed = seeds ? seeds[bi] : 0ULL;
    const uint64_t pos  = seq_pos ? seq_pos[bi] : 0ULL;

    double best_s = -1e300;
    int32_t best_id = vocab_off;
    const int n8 = D_mk >> 3;
    const int stride = n_ctas * 8;

    for (int v = cta * 8 + wid; v < V_local; v += stride) {
        const int gid = vocab_off + v;
        float mk_bias = 0.0f;
        if (valid_emb && gid < mk_head_rows) {
            const uint4* hd4 = reinterpret_cast<const uint4*>(
                mk_head + static_cast<size_t>(gid) * D_mk);
            for (int d8 = lane; d8 < n8; d8 += 32) {
                const uint4 hv = __ldg(hd4 + d8);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
                const int base = d8 << 3;
                mk_bias = fmaf(sm_emb[base + 0], f0.x, mk_bias);
                mk_bias = fmaf(sm_emb[base + 1], f0.y, mk_bias);
                mk_bias = fmaf(sm_emb[base + 2], f1.x, mk_bias);
                mk_bias = fmaf(sm_emb[base + 3], f1.y, mk_bias);
                mk_bias = fmaf(sm_emb[base + 4], f2.x, mk_bias);
                mk_bias = fmaf(sm_emb[base + 5], f2.y, mk_bias);
                mk_bias = fmaf(sm_emb[base + 6], f3.x, mk_bias);
                mk_bias = fmaf(sm_emb[base + 7], f3.y, mk_bias);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mk_bias += __shfl_down_sync(0xFFFFFFFFu, mk_bias, off);
            }
        }
        if (lane == 0) {
            const float lv = __ldg(row + v) + mk_bias;
            const double l = isfinite(lv) ? static_cast<double>(lv) : -1e300;
            const double s = greedy
                ? l
                : (l * inv_t + gcouple * dev_philox_gumbel_f64(seed, pos, static_cast<uint32_t>(gid)));
            if (s > best_s || (s == best_s && gid < best_id)) {
                best_s = s;
                best_id = gid;
            }
        }
    }

    __shared__ double sm_s[8];
    __shared__ int32_t sm_id[8];
    if (lane == 0) {
        sm_s[wid] = best_s;
        sm_id[wid] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        double bs = sm_s[0];
        int32_t bid = sm_id[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_s[w] > bs || (sm_s[w] == bs && sm_id[w] < bid)) {
                bs = sm_s[w];
                bid = sm_id[w];
            }
        }
        part_scores[static_cast<size_t>(bi) * n_ctas + cta] = bs;
        part_ids[static_cast<size_t>(bi) * n_ctas + cta] = bid;
    }
}

[[maybe_unused]] __global__ void rt_dspark_argmax_final_kernel(
    const double* __restrict__ part_scores,  // [bc, n_ctas]
    const int32_t* __restrict__ part_ids,    // [bc, n_ctas]
    double* __restrict__ out_best_score,     // [bc]
    int32_t* __restrict__ out_best_id,       // [bc]
    int bc, int n_ctas
) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= bc) return;
    const int tid = static_cast<int>(threadIdx.x); // 64 threads
    __shared__ double sm_s[64];
    __shared__ int32_t sm_id[64];
    if (tid < n_ctas) {
        sm_s[tid] = part_scores[static_cast<size_t>(bi) * n_ctas + tid];
        sm_id[tid] = part_ids[static_cast<size_t>(bi) * n_ctas + tid];
    } else {
        sm_s[tid] = -1e300;
        sm_id[tid] = (1 << 30);
    }
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_s[tid + st] > sm_s[tid] ||
                (sm_s[tid + st] == sm_s[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_s[tid] = sm_s[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_best_score[bi] = sm_s[0];
        out_best_id[bi] = sm_id[0];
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

