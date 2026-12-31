// src/runtime/12_moe_router_csr.cuh — MoE router scoring, top-k selection, and CSR packing kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/12_moe_router_csr.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
#include "ds41_prefill_expert_scan.cuh" // for programs that include only this file, the library has it already
// ============================================================================
// 7. Exact-1214 MoE Kernels:
//    - Router (sqrtsoftplus + bias + canonical ascending-ID top-6)
//    - Arbitrary-M CSR Packer (M = 1..4096)
//    - Fused Native Blackwell sm_121a MXFP8xMXFP4 W1 + W3 + Clamped SwiGLU +
//      (rw * a) -> BF16 -> Block-32 MXFP8 Quant (ZERO intermediate FP32 DRAM!)
//    - Native Blackwell sm_121a MXFP8xMXFP4 W2 (ZERO post-W2 rw multiply!)
//    - Lock-Free Canonical Ascending-Expert-ID Combine + Shared Expert Add
// ============================================================================
__global__ void rt_router_scores_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, H]
    const void* __restrict__ gate_w,     // [384, H]
    uint32_t w_dtype,
    float* __restrict__ raw_scores,      // [M, 384]
    int M, int E, int H
) {
    const int m = static_cast<int>(blockIdx.y);
    const int e = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m >= M || e >= E) return;
    const int lane = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * H;
    const size_t w_base = static_cast<size_t>(e) * H;
    double dot = 0.0;
    for (int i = lane; i < H; i += 32) {
        dot += static_cast<double>(__bfloat162float(__ldg(xm + i)))
             * static_cast<double>(dev_load_dense_elem(gate_w, w_dtype, w_base + i));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    if (lane == 0) {
        double sp = (dot > 20.0) ? dot : log1p(exp(dot));
        raw_scores[static_cast<size_t>(m) * E + e] = static_cast<float>(sqrt(sp));
    }
}

// Tiny CUDA-Graph-safe kernel packing router top-6 expert IDs [M, 6] -> uint16_t
// for representative tap layers `{8, 16, 24, 36}` (< 0.5 us, L2-hot, zero sync!).
__global__ void rt_tetris_pack_eids_kernel(
    const int32_t* __restrict__ d_router_eids,
    uint16_t* __restrict__ d_tetris_dst,
    int n_pairs
) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx < n_pairs) {
        const int32_t eid = d_router_eids[idx];
        d_tetris_dst[idx] = (eid >= 0 && eid < ds41::kNumRoutedExperts)
            ? static_cast<uint16_t>(eid)
            : ds41::moe_tetris::kInvalidEid;
    }
}

// Stage B W3: In-Graph Pre-L0 Dead Verification Rows (`dead_rows_tau`, 100% 0-ULP & TVD=0 lossless).
// Credits: Christopher Owen (`spark-ds41f` `adaptive_verification.py`, patches `0010`/`0011`, Apache-2.0)
//          & Robert Hattala (`spark-1000gbs-moe`, Apache-2.0 — strict prefix truncation).
// Computes per-row dead mask directly inside the unbroken CUDA graph before Layer 0:
//   - Row 0 (root) of each slot is ALWAYS alive (`row_dead[root] = 0`).
//   - Row r (1 <= r <= k_slot) has cumulative survival S_r = prod_{j=0}^{r-1} clamp(conf[j], 0, 1).
//   - Once S_r < tau (for r > min_live_drafts), rows r..k_slot are marked dead (`row_dead = 1`)
//     so MoE routers write `pick = -1` and skip BOTH MoE compute AND cold NVMe expert reads!
//   - Negative sentinel or NaN confidences fail safe to keeping all rows alive.
__global__ void rt_tp2_compute_dead_rows_mask_kernel(
    const float* __restrict__ d_draft_conf,    // [B, conf_stride] (nullable -> all alive)
    const int32_t* __restrict__ d_slot_row_off,// [B] starting row offset in verify batch
    const int32_t* __restrict__ d_slot_k,      // [B] drafted tokens K_b per slot
    int B,
    int conf_stride,
    float tau,
    int min_live_drafts,
    uint8_t* __restrict__ out_row_dead_mask,   // [M_total] 0 = alive, 1 = dead (skip MoE + NVMe!)
    int32_t* __restrict__ out_slot_live_k      // [B] last unpruned row index L_b in [0, K_b] (nullable)
) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B) return;
    const int base_row = d_slot_row_off[b];
    const int k_slot   = d_slot_k[b];
    if (base_row < 0 || k_slot < 0) return;

    out_row_dead_mask[base_row] = 0u; // Root row is strictly always alive.
    if (k_slot == 0) {
        if (out_slot_live_k != nullptr) out_slot_live_k[b] = 0;
        return;
    }

    bool valid = (d_draft_conf != nullptr) && (tau > 0.0f) && isfinite(tau);
    const float* cb = valid ? (d_draft_conf + static_cast<size_t>(b) * static_cast<size_t>(conf_stride)) : nullptr;
    if (valid) {
        for (int j = 0; j < k_slot; ++j) {
            const float cj = cb[j];
            if (!isfinite(cj) || cj < 0.0f) {
                valid = false;
                break;
            }
        }
    }
    if (!valid) {
        for (int r = 1; r <= k_slot; ++r) out_row_dead_mask[base_row + r] = 0u;
        if (out_slot_live_k != nullptr) out_slot_live_k[b] = k_slot;
        return;
    }

    const int min_live = (min_live_drafts < 0) ? 0 : ((min_live_drafts > k_slot) ? k_slot : min_live_drafts);
    float surv = 1.0f;
    bool tail_dead = false;
    int last_live = 0;
    for (int r = 1; r <= k_slot; ++r) {
        float p = cb[r - 1];
        if (p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        surv *= p;
        if (!tail_dead && (r <= min_live || surv >= tau)) {
            out_row_dead_mask[base_row + r] = 0u;
            last_live = r;
        } else {
            tail_dead = true;
            out_row_dead_mask[base_row + r] = 1u;
        }
    }
    if (out_slot_live_k != nullptr) out_slot_live_k[b] = last_live;
}

// Standalone in-graph dead-row router mask helper (sets pick = -1, weight = 0.0f for dead rows).
__global__ void rt_router_mask_dead_rows_kernel(
    int32_t* __restrict__ out_ids,             // [M, 6]
    float* __restrict__ out_weights,           // [M, 6]
    const uint8_t* __restrict__ row_dead_mask, // [M] (nullable)
    int M
) {
    if (row_dead_mask == nullptr) return;
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || row_dead_mask[m] == 0u) return;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        out_ids[m * kTopK + k]     = -1;
        out_weights[m * kTopK + k] = 0.0f;
    }
}

__global__ void rt_router_topk6_canonical_kernel(
    const float* __restrict__ raw_scores, // [M, 384]
    const void* __restrict__ gate_bias,   // [384]
    uint32_t bias_dtype,
    int32_t* __restrict__ out_ids,        // [M, 6] ascending expert IDs
    float* __restrict__ out_weights,      // [M, 6]
    int M,
    uint8_t* __restrict__ out_moe_ag_packed = nullptr, // optional [M, ag_row_bytes] -> writes 48B tail at +5280
    int ag_row_bytes = kSpMoeAgRowBytes,
    const void* __restrict__ gate_bias_vl = nullptr,   // optional [384] VL bias (1214 native VL)
    uint32_t bias_vl_dtype = 0u,
    const uint8_t* __restrict__ row_image_mask = nullptr, // optional full-chunk [M_orig] mask
    int row_mask_base = 0,
    int row_mask_stride = 1,
    const uint8_t* __restrict__ row_dead_mask = nullptr,   // Stage B W3: optional [M] Pre-L0 dead_rows_tau mask
    const void* __restrict__ gate_bias_bos = nullptr,  // DS41_NON_BOS_GUARD: optional [384] bias of the pack for position 0
    uint32_t bias_bos_dtype = 0u,
    const uint8_t* __restrict__ bos_row_mask = nullptr  // optional full-chunk [M_orig] mask, 1 = position 0
) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 32 lanes, 12 experts/lane = 384
    if (m >= M) return;

    // Stage B W3 (`dead_rows_tau`): skip MoE routing & cold NVMe expert reads on doomed speculative tail rows.
    if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                out_ids[m * kTopK + k]     = -1;
                out_weights[m * kTopK + k] = 0.0f;
            }
            if (out_moe_ag_packed != nullptr) {
                const size_t rb = static_cast<size_t>((ag_row_bytes > 0) ? ag_row_bytes : kSpMoeAgRowBytes);
                uint8_t* tail = out_moe_ag_packed + static_cast<size_t>(m) * rb +
                                (static_cast<size_t>(kHiddenSize) + static_cast<size_t>(kHiddenSize / 32));
                int32_t* ep = reinterpret_cast<int32_t*>(tail);
                float*   rp = reinterpret_cast<float*>(tail + static_cast<size_t>(kTopK) * sizeof(int32_t));
                #pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    ep[k] = -1;
                    rp[k] = 0.0f;
                }
            }
        }
        return;
    }

    const int mask_row = row_mask_base + m * row_mask_stride;
    const bool use_bos_bias =
        (gate_bias_bos != nullptr && bos_row_mask != nullptr && bos_row_mask[mask_row] != 0u);
    const bool use_vl_bias = !use_bos_bias &&
        (gate_bias_vl != nullptr && row_image_mask != nullptr &&
         row_image_mask[mask_row] != 0u);
    const void* __restrict__ eff_bias = use_bos_bias ? gate_bias_bos : (use_vl_bias ? gate_bias_vl : gate_bias);
    const uint32_t eff_bias_dtype = use_bos_bias ? bias_bos_dtype : (use_vl_bias ? bias_vl_dtype : bias_dtype);

    const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
    float r_reg[12];
    float b_reg[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) {
        const int e = t * 32 + lane;
        const float r = rs[e];
        r_reg[t] = r;
        b_reg[t] = r + dev_load_dense_elem(eff_bias, eff_bias_dtype, e);
    }

    uint32_t used_mask = 0u;
    int32_t top_id[kTopK];
    float   top_r[kTopK];

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float   lb = -1e30f;
        float   lr = 0.0f;
        int32_t le = (1 << 29);
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            if ((used_mask & (1u << t)) == 0u) {
                const float cb = b_reg[t];
                const int32_t ce = t * 32 + lane;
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
        if (le < kNumRoutedExperts && (le & 31) == lane) {
            used_mask |= (1u << (le >> 5));
        }
        if (lane == 0) {
            top_id[k] = le;
            top_r[k]  = lr;
        }
    }

    if (lane == 0) {
        double denom = 1e-20;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
        // Sort winners ascending by expert ID for canonical 0-ULP combine
        #pragma unroll
        for (int i = 0; i < kTopK; ++i) {
            for (int j = i + 1; j < kTopK; ++j) {
                if (top_id[j] < top_id[i]) {
                    int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                    float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                }
            }
        }
        const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
        float w_out[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const float wv = invalid ? 0.0f : static_cast<float>(
                (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
            w_out[k] = wv;
            out_ids[m * kTopK + k] = top_id[k];
            out_weights[m * kTopK + k] = wv;
        }
        if (out_moe_ag_packed != nullptr) {
            const size_t rb = static_cast<size_t>((ag_row_bytes > 0) ? ag_row_bytes : kSpMoeAgRowBytes);
            uint8_t* tail = out_moe_ag_packed + static_cast<size_t>(m) * rb +
                            (static_cast<size_t>(kHiddenSize) + static_cast<size_t>(kHiddenSize / 32));
            int32_t* ep = reinterpret_cast<int32_t*>(tail);
            float*   rp = reinterpret_cast<float*>(tail + static_cast<size_t>(kTopK) * sizeof(int32_t));
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                ep[k] = top_id[k];
                rp[k] = w_out[k];
            }
        }
    }
}

// Fused Single-CTA Top-6 Router + Canonical CSR Packer for M <= 64 (`!sp_active`).
// Eliminates the kernel launch gap and global eids/rw round-trip between topk6 and CSR pack (0-ULP bit-exact!).
__global__ void rt_router_topk6_pack_csr_fused_kernel(
    const float* __restrict__ raw_scores, // [M, 384]
    const void* __restrict__ gate_bias,   // [384]
    uint32_t bias_dtype,
    int M,
    int32_t* __restrict__ out_ids,        // [M, 6]
    float* __restrict__ out_weights,      // [M, 6]
    int32_t* __restrict__ active_exp,     // [384]
    int32_t* __restrict__ expert_offs,    // [385]
    int32_t* __restrict__ expert_rows,    // [M * 6]
    float* __restrict__ pair_rw,          // [M * 6]
    int32_t* __restrict__ tok_to_pairs,   // [M * 6]
    uint8_t* __restrict__ pair_slot,      // [M * 6] (nullable)
    int32_t* __restrict__ out_num_active, // [1]
    int m_tile_sz,
    int32_t* __restrict__ out_tile_ei,    // [2048] (nullable)
    int32_t* __restrict__ out_tile_moff,  // [2048] (nullable)
    int32_t* __restrict__ out_num_tiles,  // [1]    (nullable)
    uint32_t* __restrict__ out_work_ctr,  // [2]    (nullable)
    const uint8_t* __restrict__ row_dead_mask = nullptr // Stage B W3: optional [M] Pre-L0 dead_rows_tau mask
) {
    if (blockIdx.x != 0) return;
    const int tid  = static_cast<int>(threadIdx.x); // 384 threads = 12 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_pairs = M * kTopK;

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_cursor[kNumRoutedExperts];
    __shared__ int16_t sm_eids[128 * kTopK]; // M <= 128 -> 768 entries = 1.5 KB
    __shared__ float   sm_rw[128 * kTopK];   // M <= 128 -> 768 entries = 3.0 KB
    __shared__ int32_t sm_w_act[12];
    __shared__ int32_t sm_w_off[12];
    __shared__ int32_t sm_w_til[12];
    __shared__ int32_t sm_n_act;

    if (tid == 0 && out_work_ctr != nullptr) {
        out_work_ctr[0] = 0u;
        out_work_ctr[1] = 0u;
    }
    sm_counts[tid] = 0;
    __syncthreads();

    // Phase 1: 12 warps compute exact canonical Top-6 in parallel across all M <= 64 rows
    for (int m = warp; m < M; m += 12) {
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    const int p = m * kTopK + k;
                    out_ids[p]      = -1;
                    out_weights[p]  = 0.0f;
                    sm_eids[p]      = static_cast<int16_t>(-1);
                    sm_rw[p]        = 0.0f;
                    tok_to_pairs[p] = -1;
                }
            }
            continue;
        }
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12];
        float b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = rs[e];
            r_reg[t] = r;
            b_reg[t] = r + dev_load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kTopK];
        float   top_r[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float   lb = -1e30f;
            float   lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t];
                    const int32_t ce = t * 32 + lane;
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
            if (le < kNumRoutedExperts && (le & 31) == lane) {
                used_mask |= (1u << (le >> 5));
            }
            if (lane == 0) {
                top_id[k] = le;
                top_r[k]  = lr;
            }
        }
        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
            #pragma unroll
            for (int i = 0; i < kTopK; ++i) {
                for (int j = i + 1; j < kTopK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const int32_t e = top_id[k];
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                const int p = m * kTopK + k;
                out_ids[p]     = e;
                out_weights[p] = w;
                sm_eids[p]     = static_cast<int16_t>(e);
                sm_rw[p]       = w;
                if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_counts[e], 1);
            }
        }
    }
    __syncthreads();

    // Phase 2: 384-Thread Parallel Warp-Scan CSR Pack directly from SMEM
    const int cnt    = sm_counts[tid];
    const int is_act = (cnt > 0) ? 1 : 0;
    const int n_til  = (m_tile_sz > 0 && cnt > 0) ? ((cnt + m_tile_sz - 1) / m_tile_sz) : 0;

    int p_act = is_act, p_off = cnt, p_til = n_til;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
        const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
        const int vt = __shfl_up_sync(0xFFFFFFFFu, p_til, s);
        if (lane >= s) { p_act += va; p_off += vo; p_til += vt; }
    }
    if (lane == 31) {
        sm_w_act[warp] = p_act;
        sm_w_off[warp] = p_off;
        sm_w_til[warp] = p_til;
    }
    __syncthreads();

    if (warp == 0) {
        int wa = (lane < 12) ? sm_w_act[lane] : 0;
        int wo = (lane < 12) ? sm_w_off[lane] : 0;
        int wt = (lane < 12) ? sm_w_til[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, wt, s);
            if (lane >= s) { wa += va; wo += vo; wt += vt; }
        }
        if (lane < 12) {
            sm_w_act[lane] = wa;
            sm_w_off[lane] = wo;
            sm_w_til[lane] = wt;
        }
        if (lane == 11) {
            sm_n_act = wa;
            expert_offs[0] = 0;
            out_num_active[0] = wa;
            if (m_tile_sz > 0 && out_num_tiles) out_num_tiles[0] = wt;
        }
    }
    __syncthreads();

    const int ba = (warp > 0) ? sm_w_act[warp - 1] : 0;
    const int bo = (warp > 0) ? sm_w_off[warp - 1] : 0;
    const int bt = (warp > 0) ? sm_w_til[warp - 1] : 0;
    const int act_idx  = ba + p_act - is_act;
    const int excl_off = bo + p_off - cnt;
    const int excl_til = bt + p_til - n_til;
    const int n_act    = sm_n_act;

    if (is_act) {
        active_exp[act_idx]      = tid;
        expert_offs[act_idx + 1] = excl_off + cnt;
        sm_cursor[tid]           = excl_off;
        if (m_tile_sz > 0 && out_tile_ei && out_tile_moff) {
            for (int t = 0; t < n_til; ++t) {
                out_tile_ei[excl_til + t]   = act_idx;
                out_tile_moff[excl_til + t] = t * m_tile_sz;
            }
        }
    }
    if (tid >= n_act) {
        active_exp[tid]      = 0;
        expert_offs[tid + 1] = n_pairs;
    }
    __syncthreads();

    if (is_act) {
        int dst = sm_cursor[tid];
        for (int i = 0; i < n_pairs; ++i) {
            if (static_cast<int>(sm_eids[i]) == tid) {
                expert_rows[dst] = i / kTopK;
                pair_rw[dst] = sm_rw[i];
                tok_to_pairs[i] = dst;
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kTopK);
                ++dst;
            }
        }
    }
}

// Single-Launch Fused Router BF16 GEMV + Last-CTA Canonical Top-6 + CSR Packer for M <= 7!
// Eliminates BOTH intermediate kernel launches (3 launches -> 1 launch/layer = -80 launches/step, 0-ULP bit-exact!).
template <int M_MAX, bool EXACT_M>
__global__ __launch_bounds__(256, 2) void rt_router_gemv_topk6_csr_fused_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, K]
    const __nv_bfloat16* __restrict__ W,  // [384, K]
    const void* __restrict__ gate_bias,   // [384]
    uint32_t bias_dtype,
    float* __restrict__ raw_scores,       // [M, 384]
    int32_t* __restrict__ out_ids,        // [M, 6]
    float* __restrict__ out_weights,      // [M, 6]
    int32_t* __restrict__ active_exp,     // [384]
    int32_t* __restrict__ expert_offs,    // [385]
    int32_t* __restrict__ expert_rows,    // [M * 6]
    float* __restrict__ pair_rw,          // [M * 6]
    int32_t* __restrict__ tok_to_pairs,   // [M * 6]
    uint8_t* __restrict__ pair_slot,      // [M * 6] (nullable)
    int32_t* __restrict__ out_num_active, // [1]
    uint32_t* __restrict__ out_work_ctr,  // [>= 8] ([0..1] zeroed; [6] = router arrive_ctr!)
    int M, int K,
    const uint8_t* __restrict__ row_dead_mask = nullptr // Stage B W3: optional [M] Pre-L0 dead_rows_tau mask
) {
    const int wid  = static_cast<int>(threadIdx.y); // 0..7
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int tid  = (wid << 5) | lane;             // 0..255
    const int n    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n8   = K >> 3;

    if (n < kNumRoutedExperts) {
        const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
        const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X);
        const uint64_t evict_first = dev_evict_first_pol();

        float acc[M_MAX];
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

        if (lane < n8) {
            uint4 wv = dev_ld_u4_pol(w_row_u4 + lane, evict_first);
            for (int i = lane; i < n8; i += 32) {
                uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
                if (i + 32 < n8) {
                    wv_next = dev_ld_u4_pol(w_row_u4 + i + 32, evict_first);
                }
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
                #pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if (EXACT_M || mi < M) {
                        const uint4 xv = __ldg(x_base_u4 + static_cast<size_t>(mi) * n8 + i);
                        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc[mi]));
                        acc[mi] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc[mi]));
                        acc[mi] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc[mi]));
                        acc[mi] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[mi]));
                    }
                }
                wv = wv_next;
            }
        }

        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (EXACT_M || mi < M) {
                float v = acc[mi];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0) {
                    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    raw_scores[static_cast<size_t>(mi) * kNumRoutedExperts + n] = sqrtf(sp);
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int sm_is_last;
    if (tid == 0) {
        if (ds41::prim::last_arrival_gpu(out_work_ctr + 26, gridDim.x)) {
            out_work_ctr[0] = 0u;
            out_work_ctr[1] = 0u;
            sm_is_last = 1;
        } else {
            sm_is_last = 0;
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int16_t sm_eids[8 * kTopK];
    __shared__ float   sm_rw[8 * kTopK];
    __shared__ int32_t sm_w_act[4];
    __shared__ int32_t sm_w_off[4];
    __shared__ int32_t sm_n_act;

    sm_counts[tid] = 0;
    if (tid < 128) sm_counts[tid + 256] = 0;
    __syncthreads();

    // All 8 warps run exact Top-6 in parallel (1 warp per token for M <= 8!)
    if (wid < M) {
        const int m = wid;
        if (row_dead_mask != nullptr && row_dead_mask[m] != 0u) {
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < kTopK; ++k) {
                    const int p = m * kTopK + k;
                    out_ids[p]      = -1;
                    out_weights[p]  = 0.0f;
                    sm_eids[p]      = static_cast<int16_t>(-1);
                    sm_rw[p]        = 0.0f;
                    tok_to_pairs[p] = -1;
                }
            }
        } else {
        const float* rs = raw_scores + static_cast<size_t>(m) * kNumRoutedExperts;
        float r_reg[12];
        float b_reg[12];
        #pragma unroll
        for (int t = 0; t < 12; ++t) {
            const int e = t * 32 + lane;
            const float r = dev_ld_cg_f32(rs + e);
            r_reg[t] = r;
            b_reg[t] = r + dev_load_dense_elem(gate_bias, bias_dtype, e);
        }
        uint32_t used_mask = 0u;
        int32_t top_id[kTopK];
        float   top_r[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float   lb = -1e30f;
            float   lr = 0.0f;
            int32_t le = (1 << 29);
            #pragma unroll
            for (int t = 0; t < 12; ++t) {
                if ((used_mask & (1u << t)) == 0u) {
                    const float cb = b_reg[t];
                    const int32_t ce = t * 32 + lane;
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
            if (le < kNumRoutedExperts && (le & 31) == lane) {
                used_mask |= (1u << (le >> 5));
            }
            if (lane == 0) {
                top_id[k] = le;
                top_r[k]  = lr;
            }
        }
        if (lane == 0) {
            double denom = 1e-20;
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) denom += static_cast<double>(top_r[k]);
            #pragma unroll
            for (int i = 0; i < kTopK; ++i) {
                for (int j = i + 1; j < kTopK; ++j) {
                    if (top_id[j] < top_id[i]) {
                        int32_t ti = top_id[i]; top_id[i] = top_id[j]; top_id[j] = ti;
                        float   tr = top_r[i];  top_r[i]  = top_r[j];  top_r[j]  = tr;
                    }
                }
            }
            const bool invalid = ds41::router_guard::repair_sorted(top_id, denom, m);
            #pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const int32_t e = top_id[k];
                const float w = invalid ? 0.0f : static_cast<float>(
                    (static_cast<double>(top_r[k]) / denom) * static_cast<double>(kRoutedScalingFactor));
                const int p = m * kTopK + k;
                out_ids[p]     = e;
                out_weights[p] = w;
                sm_eids[p]     = static_cast<int16_t>(e);
                sm_rw[p]       = w;
                if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_counts[e], 1);
            }
        }
        }
    }
    __syncthreads();

    // 128-thread exact 3-consecutive-experts/thread warp-scan CSR packer (384 = 128 * 3!)
    const int n_pairs = M * kTopK;
    int c0 = 0, c1 = 0, c2 = 0, loc_act = 0, loc_off = 0, p_act = 0, p_off = 0;
    if (tid < 128) {
        const int e_base = tid * 3;
        c0 = sm_counts[e_base + 0];
        c1 = sm_counts[e_base + 1];
        c2 = sm_counts[e_base + 2];
        loc_act = (c0 > 0 ? 1 : 0) + (c1 > 0 ? 1 : 0) + (c2 > 0 ? 1 : 0);
        loc_off = c0 + c1 + c2;

        p_act = loc_act;
        p_off = loc_off;
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
            if (lane >= s) { p_act += va; p_off += vo; }
        }
        if (lane == 31) {
            sm_w_act[wid] = p_act;
            sm_w_off[wid] = p_off;
        }
    }
    __syncthreads();

    if (wid == 0) {
        int wa = (lane < 4) ? sm_w_act[lane] : 0;
        int wo = (lane < 4) ? sm_w_off[lane] : 0;
        #pragma unroll
        for (int s = 1; s < 4; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
            if (lane >= s) { wa += va; wo += vo; }
        }
        if (lane < 4) {
            sm_w_act[lane] = wa;
            sm_w_off[lane] = wo;
        }
        if (lane == 3) {
            sm_n_act = wa;
            expert_offs[0] = 0;
            out_num_active[0] = wa;
        }
    }
    __syncthreads();

    const int n_act = sm_n_act;
    if (tid < 128) {
        const int e_base = tid * 3;
        const int ba = (wid > 0) ? sm_w_act[wid - 1] : 0;
        const int bo = (wid > 0) ? sm_w_off[wid - 1] : 0;
        int cur_act = ba + p_act - loc_act;
        int cur_off = bo + p_off - loc_off;

        const int cs[3] = {c0, c1, c2};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int ck = cs[k];
            if (ck > 0) {
                const int e = e_base + k;
                active_exp[cur_act]      = e;
                expert_offs[cur_act + 1] = cur_off + ck;
                int dst = cur_off;
                for (int i = 0; i < n_pairs; ++i) {
                    if (static_cast<int>(sm_eids[i]) == e) {
                        expert_rows[dst] = i / kTopK;
                        pair_rw[dst] = sm_rw[i];
                        tok_to_pairs[i] = dst;
                        if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kTopK);
                        ++dst;
                    }
                }
                ++cur_act;
                cur_off += ck;
            }
        }
    }
    for (int e = n_act + tid; e < kNumRoutedExperts; e += 256) {
        active_exp[e]      = 0;
        expert_offs[e + 1] = n_pairs;
    }
}

// Arbitrary-M (1..8192) Parallel Zero-Host-Sync Deterministic CSR Packer
// Also emits monotonic-ei flat `(tile_ei, tile_moff)` work queue for parallel hot-expert A4/C4!
__global__ void rt_moe_pack_csr_kernel(
    const int32_t* __restrict__ eids,         // [M, 6]
    const float* __restrict__ rw,             // [M, 6]
    int M,
    int32_t* __restrict__ active_exp,         // [384]
    int32_t* __restrict__ expert_offs,        // [385]
    int32_t* __restrict__ expert_rows,        // [M * 6]
    float* __restrict__ pair_rw,              // [M * 6]
    int32_t* __restrict__ tok_to_pairs,       // [M * 6]
    uint8_t* __restrict__ pair_slot,          // [M * 6] canonical slot 0..5 (nullable)
    int32_t* __restrict__ out_num_active,     // [1]
    int m_tile_sz,                            // 0 => skip tile list; 64 or 128 => emit parallel work queue
    int32_t* __restrict__ out_tile_ei,        // [2048] (nullable)
    int32_t* __restrict__ out_tile_moff,      // [2048] (nullable)
    int32_t* __restrict__ out_num_tiles,      // [1]    (nullable)
    uint32_t* __restrict__ out_work_ctr = nullptr, // optional [2] zeroed for dynamic W1W3/W2 work-stealing
    const uint8_t* __restrict__ row_dead_mask = nullptr, // Stage B W3: optional [M] Pre-L0 dead_rows_tau mask
    bool from_ring = false // `eids` is a receive buffer: check its rows (384 threads and M <= 128 only)
) {
    if (blockIdx.x != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && out_work_ctr != nullptr) {
        out_work_ctr[0] = 0u;
        out_work_ctr[1] = 0u;
    }
    const int n_pairs = M * kTopK;

    // Pass 7A-v2: 384-Thread Parallel Warp-Scan CSR Packer for M <= 128 (n_pairs <= 768) -> ~3.5 us vs 22.6 us!
    if (blockDim.x == kNumRoutedExperts && n_pairs <= 768) {
        __shared__ int32_t sm_counts[kNumRoutedExperts];
        __shared__ int32_t sm_cursor[kNumRoutedExperts];
        __shared__ int16_t sm_eids[768];
        __shared__ int32_t sm_w_act[12];
        __shared__ int32_t sm_w_off[12];
        __shared__ int32_t sm_w_til[12];
        __shared__ int32_t sm_n_act;

        sm_counts[tid] = 0;
        __syncthreads();

        for (int i = tid; i < n_pairs; i += kNumRoutedExperts) {
            const bool dead = (row_dead_mask != nullptr && row_dead_mask[i / kTopK] != 0u);
            int e = dead ? -1 : eids[i];
            if (from_ring) {
                const int row = i / kTopK;
                const int32_t* const r = eids + row * kTopK;
                if (!ds41::router_guard::ring_row_ok(r[0], r[1], r[2], r[3], r[4], r[5])) {
                    e = ds41::router_guard::ring_row_stand_in(row, i - row * kTopK);
                    if (i == row * kTopK) ds41::router_guard::report_ring_row();
                }
            }
            sm_eids[i] = static_cast<int16_t>(e);
            if (dead) tok_to_pairs[i] = -1;
            if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_counts[e], 1);
        }
        __syncthreads();

        const int cnt    = sm_counts[tid];
        const int is_act = (cnt > 0) ? 1 : 0;
        const int n_til  = (m_tile_sz > 0 && cnt > 0) ? ((cnt + m_tile_sz - 1) / m_tile_sz) : 0;
        const int warp   = tid >> 5;
        const int lane   = tid & 31;

        int p_act = is_act, p_off = cnt, p_til = n_til;
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int va = __shfl_up_sync(0xFFFFFFFFu, p_act, s);
            const int vo = __shfl_up_sync(0xFFFFFFFFu, p_off, s);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, p_til, s);
            if (lane >= s) { p_act += va; p_off += vo; p_til += vt; }
        }
        if (lane == 31) {
            sm_w_act[warp] = p_act;
            sm_w_off[warp] = p_off;
            sm_w_til[warp] = p_til;
        }
        __syncthreads();

        if (warp == 0) {
            int wa = (lane < 12) ? sm_w_act[lane] : 0;
            int wo = (lane < 12) ? sm_w_off[lane] : 0;
            int wt = (lane < 12) ? sm_w_til[lane] : 0;
            #pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int va = __shfl_up_sync(0xFFFFFFFFu, wa, s);
                const int vo = __shfl_up_sync(0xFFFFFFFFu, wo, s);
                const int vt = __shfl_up_sync(0xFFFFFFFFu, wt, s);
                if (lane >= s) { wa += va; wo += vo; wt += vt; }
            }
            if (lane < 12) {
                sm_w_act[lane] = wa;
                sm_w_off[lane] = wo;
                sm_w_til[lane] = wt;
            }
            if (lane == 11) {
                sm_n_act = wa;
                expert_offs[0] = 0;
                out_num_active[0] = wa;
                if (m_tile_sz > 0 && out_num_tiles) out_num_tiles[0] = wt;
            }
        }
        __syncthreads();

        const int ba = (warp > 0) ? sm_w_act[warp - 1] : 0;
        const int bo = (warp > 0) ? sm_w_off[warp - 1] : 0;
        const int bt = (warp > 0) ? sm_w_til[warp - 1] : 0;
        const int act_idx  = ba + p_act - is_act;
        const int excl_off = bo + p_off - cnt;
        const int excl_til = bt + p_til - n_til;
        const int n_act    = sm_n_act;

        if (is_act) {
            active_exp[act_idx]      = tid;
            expert_offs[act_idx + 1] = excl_off + cnt;
            sm_cursor[tid]           = excl_off;
            if (m_tile_sz > 0 && out_tile_ei && out_tile_moff) {
                for (int t = 0; t < n_til; ++t) {
                    out_tile_ei[excl_til + t]   = act_idx;
                    out_tile_moff[excl_til + t] = t * m_tile_sz;
                }
            }
        }
        if (tid >= n_act) {
            active_exp[tid]      = 0;
            expert_offs[tid + 1] = n_pairs;
        }
        __syncthreads();

        if (is_act) {
            int dst = sm_cursor[tid];
            for (int i = 0; i < n_pairs; ++i) {
                if (static_cast<int>(sm_eids[i]) == tid) {
                    expert_rows[dst] = i / kTopK;
                    pair_rw[dst] = rw[i];
                    tok_to_pairs[i] = dst;
                    if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kTopK);
                    ++dst;
                }
            }
        }
        return;
    }

    __shared__ int32_t sm_counts[kNumRoutedExperts];
    __shared__ int32_t sm_cursor[kNumRoutedExperts];

    if (n_pairs <= 256) {
        for (int e = tid; e < kNumRoutedExperts; e += blockDim.x) {
            sm_counts[e] = 0;
            sm_cursor[e] = 0;
        }
        __syncthreads();
        for (int i = tid; i < n_pairs; i += blockDim.x) {
            const bool dead = (row_dead_mask != nullptr && row_dead_mask[i / kTopK] != 0u);
            const int e = dead ? -1 : eids[i];
            if (dead) tok_to_pairs[i] = -1;
            if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_counts[e], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int n_act = 0, off = 0;
            expert_offs[0] = 0;
            for (int e = 0; e < kNumRoutedExperts; ++e) {
                if (sm_counts[e] > 0) {
                    active_exp[n_act] = e;
                    sm_cursor[e] = off;
                    off += sm_counts[e];
                    ++n_act;
                    expert_offs[n_act] = off;
                }
            }
            for (int ei = n_act; ei < kNumRoutedExperts; ++ei) {
                active_exp[ei] = 0;
                expert_offs[ei + 1] = off;
            }
            out_num_active[0] = n_act;
            if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
                int nt_tot = 0;
                for (int ei = 0; ei < n_act; ++ei) {
                    const int cnt = expert_offs[ei + 1] - expert_offs[ei];
                    for (int mo = 0; mo < cnt; mo += m_tile_sz) {
                        out_tile_ei[nt_tot] = ei;
                        out_tile_moff[nt_tot] = mo;
                        ++nt_tot;
                    }
                }
                out_num_tiles[0] = nt_tot;
            }
        }
        __syncthreads();
        for (int e = tid; e < kNumRoutedExperts; e += blockDim.x) {
            if (sm_counts[e] == 0) continue;
            int dst = sm_cursor[e];
            for (int i = 0; i < n_pairs; ++i) {
                if ((row_dead_mask == nullptr || row_dead_mask[i / kTopK] == 0u) && eids[i] == e) {
                    expert_rows[dst] = i / kTopK;
                    pair_rw[dst] = rw[i];
                    tok_to_pairs[i] = dst;
                    if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kTopK);
                    ++dst;
                }
            }
        }
        return;
    }

    // Fast O(n_pairs / 32) zero-atomic deterministic chunked scatter for prefill!
    constexpr int CHUNKS = 32;
    __shared__ uint16_t sm_ccnt[CHUNKS][kNumRoutedExperts]; // 32 * 384 * 2B = 24 KB

    uint32_t* cc32 = reinterpret_cast<uint32_t*>(sm_ccnt);
    for (int i = tid; i < (CHUNKS * kNumRoutedExperts) / 2; i += 256) cc32[i] = 0u;
    __syncthreads();

    const int chunk_sz = (n_pairs + CHUNKS - 1) / CHUNKS;
    if (tid < CHUNKS) {
        const int i0 = tid * chunk_sz;
        const int i1 = min(n_pairs, i0 + chunk_sz);
        for (int i = i0; i < i1; ++i) {
            const int e = eids[i];
            if (e >= 0 && e < kNumRoutedExperts) sm_ccnt[tid][e] += 1u;
        }
    }
    __syncthreads();

    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        int s = 0;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) s += static_cast<int>(sm_ccnt[c][e]);
        sm_counts[e] = s;
    }
    __syncthreads();

    if (tid == 0) {
        int n_act = 0, off = 0;
        expert_offs[0] = 0;
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            if (sm_counts[e] > 0) {
                active_exp[n_act] = e;
                sm_cursor[e] = off;
                off += sm_counts[e];
                ++n_act;
                expert_offs[n_act] = off;
            }
        }
        for (int ei = n_act; ei < kNumRoutedExperts; ++ei) {
            active_exp[ei] = 0;
            expert_offs[ei + 1] = off;
        }
        out_num_active[0] = n_act;
        if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
            int nt_tot = 0;
            for (int ei = 0; ei < n_act; ++ei) {
                const int cnt = expert_offs[ei + 1] - expert_offs[ei];
                for (int mo = 0; mo < cnt; mo += m_tile_sz) {
                    out_tile_ei[nt_tot] = ei;
                    out_tile_moff[nt_tot] = mo;
                    ++nt_tot;
                }
            }
            out_num_tiles[0] = nt_tot;
        }
    }
    __syncthreads();

    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        if (sm_counts[e] == 0) continue;
        int cur = sm_cursor[e];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int cnt = static_cast<int>(sm_ccnt[c][e]);
            sm_ccnt[c][e] = static_cast<uint16_t>(cur);
            cur += cnt;
        }
    }
    __syncthreads();

    if (tid < CHUNKS) {
        const int i0 = tid * chunk_sz;
        const int i1 = min(n_pairs, i0 + chunk_sz);
        for (int i = i0; i < i1; ++i) {
            const int e = eids[i];
            if (e >= 0 && e < kNumRoutedExperts) {
                const int dst = static_cast<int>(sm_ccnt[tid][e]++);
                expert_rows[dst] = i / kTopK;
                pair_rw[dst] = rw[i];
                tok_to_pairs[i] = dst;
                if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i % kTopK);
            }
        }
    }
}

// Fast 48-CTA Parallel Zero-Host-Sync GPU CSR Packer for Prefill (M >= 128)!
// Replaces 0.75 ms/L single-CTA CSR with ~0.025 ms/L 48-CTA histogram -> 1-CTA scan -> 48-CTA scatter!
static constexpr int kCsrParallelBlocks = 48;

__global__ void rt_moe_pack_csr_hist_kernel(
    const int32_t* __restrict__ eids, // [M * 6]
    int n_pairs,
    int32_t* __restrict__ blk_cnt     // [48, 384]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cnt[kNumRoutedExperts];
    for (int e = tid; e < kNumRoutedExperts; e += 256) sm_cnt[e] = 0;
    __syncthreads();

    const int chunk = (n_pairs + kCsrParallelBlocks - 1) / kCsrParallelBlocks;
    const int i0 = b * chunk;
    const int i1 = min(n_pairs, i0 + chunk);
    for (int i = i0 + tid; i < i1; i += 256) {
        const int e = __ldg(eids + i);
        if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sm_cnt[e], 1);
    }
    __syncthreads();
    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        blk_cnt[b * kNumRoutedExperts + e] = sm_cnt[e];
    }
}

__global__ void rt_moe_pack_csr_scan_kernel(
    int32_t* __restrict__ blk_cnt,        // [48, 384] in: counts; out: per-block global write cursor
    int32_t* __restrict__ active_exp,     // [384]
    int32_t* __restrict__ expert_offs,    // [385]
    int32_t* __restrict__ out_num_active, // [1]
    int m_tile_sz,
    int32_t* __restrict__ out_tile_ei,    // [2048]
    int32_t* __restrict__ out_tile_moff,  // [2048]
    int32_t* __restrict__ out_num_tiles   // [1]
) {
    const int tid = static_cast<int>(threadIdx.x); // 384 threads (1 per expert!)
    __shared__ int32_t sm_tot[kNumRoutedExperts];
    __shared__ int32_t sm_base[kNumRoutedExperts];

    int tot = 0;
    #pragma unroll 4
    for (int b = 0; b < kCsrParallelBlocks; ++b) {
        tot += blk_cnt[b * kNumRoutedExperts + tid];
    }
    sm_tot[tid] = tot;
    __syncthreads();

    if (tid == 0) {
        int n_act = 0, off = 0;
        expert_offs[0] = 0;
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            const int c = sm_tot[e];
            sm_base[e] = off;
            if (c > 0) {
                active_exp[n_act] = e;
                off += c;
                ++n_act;
                expert_offs[n_act] = off;
            }
        }
        for (int ei = n_act; ei < kNumRoutedExperts; ++ei) {
            active_exp[ei] = 0;
            expert_offs[ei + 1] = off;
        }
        out_num_active[0] = n_act;
        if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
            int nt_tot = 0;
            for (int ei = 0; ei < n_act; ++ei) {
                const int cnt = expert_offs[ei + 1] - expert_offs[ei];
                for (int mo = 0; mo < cnt; mo += m_tile_sz) {
                    out_tile_ei[nt_tot] = ei;
                    out_tile_moff[nt_tot] = mo;
                    ++nt_tot;
                }
            }
            out_num_tiles[0] = nt_tot;
        }
    }
    __syncthreads();

    int cur = sm_base[tid];
    #pragma unroll 4
    for (int b = 0; b < kCsrParallelBlocks; ++b) {
        const int c = blk_cnt[b * kNumRoutedExperts + tid];
        blk_cnt[b * kNumRoutedExperts + tid] = cur;
        cur += c;
    }
}

__global__ void rt_moe_pack_csr_scatter_kernel(
    const int32_t* __restrict__ eids,     // [M * 6]
    const float* __restrict__ rw,         // [M * 6]
    int n_pairs,
    const int32_t* __restrict__ blk_off,  // [48, 384]
    int32_t* __restrict__ expert_rows,    // [M * 6]
    float* __restrict__ pair_rw,          // [M * 6]
    int32_t* __restrict__ tok_to_pairs,   // [M * 6]
    uint8_t* __restrict__ pair_slot       // [M * 6]
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t sm_cur[kNumRoutedExperts];
    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        sm_cur[e] = blk_off[b * kNumRoutedExperts + e];
    }
    __syncthreads();

    const int chunk = (n_pairs + kCsrParallelBlocks - 1) / kCsrParallelBlocks;
    const int i0 = b * chunk;
    const int i1 = min(n_pairs, i0 + chunk);
    for (int i = i0 + tid; i < i1; i += 256) {
        const int e = __ldg(eids + i);
        if (e >= 0 && e < kNumRoutedExperts) {
            const int dst = atomicAdd(&sm_cur[e], 1);
            const int tok = i / kTopK;
            expert_rows[dst] = tok;
            pair_rw[dst] = __ldg(rw + i);
            tok_to_pairs[i] = dst;
            if (pair_slot) pair_slot[dst] = static_cast<uint8_t>(i - tok * kTopK);
        }
    }
}

// Preserve canonical ascending ei for ticket-ordered W2. P24B also
// clears the persistent counters here after hybrid W1W3 has retired.
__global__ void rt_moe_build_tiles_seq_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ d_num_active,
    int32_t m_tile_sz,
    int32_t max_tiles,
    int32_t* __restrict__ out_tile_ei,
    int32_t* __restrict__ out_tile_moff,
    int32_t* __restrict__ out_num_tiles,
    uint32_t* __restrict__ w2_counters = nullptr,
    const int32_t* __restrict__ expert_ends = nullptr
) {
    __shared__ int sums[12];
    const int ei = threadIdx.x;
    if (w2_counters && ei < 32) w2_counters[ei] = 0;
    // A uses [offs,mid), B uses [mid,offs+1), unified uses [offs,offs+1).
    const int32_t* ends = expert_ends ? expert_ends : expert_offs + 1;
    const int count = ei < *d_num_active ? ends[ei] - expert_offs[ei] : 0;
    const int n = (count + m_tile_sz - 1) / m_tile_sz;
    const auto tiles = ds41_expert_prefix(n, sums);
    for (int j = 0; j < n && tiles.begin + j < max_tiles; ++j) {
        out_tile_ei[tiles.begin + j] = ei;
        out_tile_moff[tiles.begin + j] = j * m_tile_sz;
    }
    if (ei == 0) *out_num_tiles = min(max_tiles, tiles.total);
}

// 1-CTA (< 0.5 us) Expert-Adaptive CSR Split for Hybrid W1W3 (0-ULP, zero host sync!).
// Partitions active experts [0..n_act) WITHOUT altering canonical `active_exp`/`expert_offs`:
//   - m_cnt <= sparse_max_cnt (16) -> `out_sparse_ei[0..n_sparse)` for `p13c<16>` (245 GB/s!)
//   - m_cnt >  sparse_max_cnt (16) -> `out_dense_ei/moff[0..n_dtiles)` for `a4_opt<128>` (1x weight read!)
__global__ void rt_moe_split_sparse_dense_w1w3_kernel(
    const int32_t* __restrict__ expert_offs,   // [385]
    const int32_t* __restrict__ d_num_active,  // [1]
    int sparse_max_cnt,
    int dense_m_tile,
    int max_dense_tiles,
    int32_t* __restrict__ out_sparse_ei,       // [384]
    int32_t* __restrict__ out_num_sparse,      // [1]
    int32_t* __restrict__ out_dense_ei,        // [4096]
    int32_t* __restrict__ out_dense_moff,      // [4096]
    int32_t* __restrict__ out_num_dense_tiles, // [1]
    uint32_t* __restrict__ work_ctr_to_zero    // optional [1]
) {
    if (blockIdx.x != 0) return;
    const int tid  = static_cast<int>(threadIdx.x); // 384 threads = 12 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0 && work_ctr_to_zero != nullptr) {
        work_ctr_to_zero[0] = 0u;
    }
    const int n_act = *d_num_active;
    const int cnt = (tid < n_act) ? (expert_offs[tid + 1] - expert_offs[tid]) : 0;
    const int is_sp = (cnt > 0 && cnt <= sparse_max_cnt) ? 1 : 0;
    const int n_dt  = (cnt > sparse_max_cnt) ? ((cnt + dense_m_tile - 1) / dense_m_tile) : 0;

    int p_sp = is_sp, p_dt = n_dt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v_sp = __shfl_up_sync(0xFFFFFFFFu, p_sp, off);
        const int v_dt = __shfl_up_sync(0xFFFFFFFFu, p_dt, off);
        if (lane >= off) { p_sp += v_sp; p_dt += v_dt; }
    }
    __shared__ int32_t sm_w_sp[12];
    __shared__ int32_t sm_w_dt[12];
    if (lane == 31) {
        sm_w_sp[warp] = p_sp;
        sm_w_dt[warp] = p_dt;
    }
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 12) ? sm_w_sp[lane] : 0;
        int wd = (lane < 12) ? sm_w_dt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int vs = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            const int vd = __shfl_up_sync(0xFFFFFFFFu, wd, off);
            if (lane >= off) { ws += vs; wd += vd; }
        }
        if (lane < 12) {
            sm_w_sp[lane] = ws;
            sm_w_dt[lane] = wd;
        }
    }
    __syncthreads();
    const int base_sp = (warp > 0) ? sm_w_sp[warp - 1] : 0;
    const int base_dt = (warp > 0) ? sm_w_dt[warp - 1] : 0;
    const int sp_off  = base_sp + p_sp - is_sp;
    const int dt_off  = base_dt + p_dt - n_dt;

    if (is_sp) {
        out_sparse_ei[sp_off] = tid;
    }
    if (n_dt > 0) {
        for (int t = 0; t < n_dt; ++t) {
            const int idx = dt_off + t;
            if (idx < max_dense_tiles) {
                out_dense_ei[idx]   = tid;
                out_dense_moff[idx] = t * dense_m_tile;
            }
        }
    }
    if (tid == kNumRoutedExperts - 1) {
        out_num_sparse[0] = base_sp + p_sp;
        const int tot_dt = base_dt + p_dt;
        out_num_dense_tiles[0] = (tot_dt < max_dense_tiles) ? tot_dt : max_dense_tiles;
    }
}

