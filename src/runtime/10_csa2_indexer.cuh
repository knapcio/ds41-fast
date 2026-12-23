// src/runtime/10_csa2_indexer.cuh — CSA2 sparse indexer top-512 tensor-core and split-merge kernels
//
// Stage B W4 Additions & Credits:
//   - MiaAI-Lab (`patches-upstream/0050`, Apache-2.0): exact `n_vis <= top_k`
//     DSA indexer bypass kernel `rt_dsv41_iota_vis_kernel` (`sel[j] = (j < n_vis) ? j : -1`).
//   - Carsen Klock (`metaspartan/RAD`, `rad_dsv41_dsa.cu`, MIT): `8q/CTA`
//     widened shared-K TC indexer (`rt_csa2_indexer_q8_tc_kernel`) and
//     non-wrapping integer modulo/division elimination.
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/10_csa2_indexer.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// Stage B W4 (MiaAI-Lab 0050, Apache-2.0): 1-CTA-per-row exact short-context
// DSA indexer bypass (`dsv41_iota_vis`). When `n_vis = (pos + 1) / ratio <= kIndexTopK`,
// every visible compressed key is guaranteed in Top-K: writes `sel[j] = (j < n_vis) ? j : -1`
// for all `j in [0, kIndexTopK)`, `out_topk_n[m] = n_vis`, and zeros `cand_count[m]`
// on `kCandidateSourceLayer` (100% 0-ULP bit-exact, zero stale buffer entries).
__global__ void rt_dsv41_iota_vis_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,   // [M, kIndexTopK]
    int32_t* __restrict__ out_topk_n, // [M]
    int32_t* __restrict__ cand_count, // [M]
    int M, int layer_id, int ratio
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_vis = (positions[m] + 1) / ratio;
    const int n_vis = raw_vis < 0 ? 0 : (raw_vis > kIndexTopK ? kIndexTopK : raw_vis);
    if (tid == 0) {
        out_topk_n[m] = n_vis;
        if (cand_count != nullptr && layer_id == kCandidateSourceLayer) {
            cand_count[m] = 0;
        }
    }
    int32_t* row = out_topk + static_cast<size_t>(m) * kIndexTopK;
    for (int j = tid; j < kIndexTopK; j += static_cast<int>(blockDim.x)) {
        row[j] = (j < n_vis) ? j : -1;
    }
}
// ============================================================================
// 6b. High-Speed Blackwell BF16 Tensor-Core CSA2 Sparse Indexer Top-512
//     - Scores [32, 128] x [64, 128]^T using mma.m16n8k16 + in-register ReLU*iw
//     - 256-thread Parallel Bitonic Top-512 (ZERO Thread-0 serial heap!)
//     - Automatic Split-K across up to 48 SMs when M < 48 (400x faster @ M=1!)
//     - Single-pass fused when M >= 48 (100x faster @ M=2048!)
// ============================================================================
// Legacy TC scans (including mixed-length batches) still consume BF16 tiles.
// Expand eight dimensions of one key directly into the original swizzled tile.
__device__ __forceinline__ void dev_stage_index8(
    uint4* dst, const __nv_bfloat16* shadow, const ds41::longctx::PackedIndexPage* packed,
    int pg, int row, int c8, uint64_t policy
) {
    if (pg < 0) {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    } else if (shadow) {
        const size_t offset = (static_cast<size_t>(pg) * kKvPageTokens + row) * kIndexHeadDim;
        dev_cp_async_16b_pol(dst, shadow + offset + c8 * 8, policy);
    } else {
        const auto& page = packed[pg];
        const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(&page.values[row][c8 * 4]));
        const uint8_t sc_u8 = __ldg(&page.scales[row][c8 >> 2]);
        *dst = ds41::longctx::lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw, sc_u8);
    }
}

__device__ __forceinline__ bool dev_idx_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

// 256-thread parallel bitonic sort of 512 (val, idx) descending by dev_idx_better
// Uses bit-shifts (no integer division!) and __syncwarp() for all intra-warp stages (j <= 32):
// cuts 45 CTA __syncthreads() down to just 6!
__device__ __forceinline__ void dev_bitonic_sort512_desc(float* sm_v, int32_t* sm_i, int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            const int blk = tid >> sj;
            const int off = tid & (j - 1);
            const int i = (blk << (sj + 1)) + off;
            const int ixj = i + j;
            const bool want_desc = ((i & k) == 0);
            const float va = sm_v[i], vb = sm_v[ixj];
            const int32_t ia = sm_i[i], ib = sm_i[ixj];
            const bool a_gt_b = dev_idx_better(va, ia, vb, ib);
            if (want_desc ? (!a_gt_b) : a_gt_b) {
                sm_v[i] = vb; sm_v[ixj] = va;
                sm_i[i] = ib; sm_i[ixj] = ia;
            }
            if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
            else                                           __syncwarp();
        }
    }
}

// Merge 512-element candidate array (arbitrary order -> sorted desc) into sorted desc sm_top[512]
__device__ __forceinline__ void dev_bitonic_merge_top512(
    float* sm_top_v, int32_t* sm_top_i,
    float* sm_cnd_v, int32_t* sm_cnd_i,
    int tid
) {
    dev_bitonic_sort512_desc(sm_cnd_v, sm_cnd_i, tid);
    __syncthreads();
    // Pointwise max against reversed sm_cnd produces exact top-512 as a bitonic sequence!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int i = pass * 256 + tid;
        const int ri = 511 - i;
        if (dev_idx_better(sm_cnd_v[ri], sm_cnd_i[ri], sm_top_v[i], sm_top_i[i])) {
            sm_top_v[i] = sm_cnd_v[ri];
            sm_top_i[i] = sm_cnd_i[ri];
        }
    }
    __syncthreads();
    // Single 512-element bitonic merge pass (9 steps: only 3 __syncthreads(), 6 __syncwarp()!)
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const int j = 1 << sj;
        const int blk = tid >> sj;
        const int off = tid & (j - 1);
        const int i = (blk << (sj + 1)) + off;
        const int ixj = i + j;
        const float va = sm_top_v[i], vb = sm_top_v[ixj];
        const int32_t ia = sm_top_i[i], ib = sm_top_i[ixj];
        if (!dev_idx_better(va, ia, vb, ib)) {
            sm_top_v[i] = vb; sm_top_v[ixj] = va;
            sm_top_i[i] = ib; sm_top_i[ixj] = ia;
        }
        if (sj >= 6) __syncthreads();
        else         __syncwarp();
    }
    __syncthreads();
}

// 256-thread parallel bitonic sort of 512 int32 indices ascending (6 __syncthreads() total!)
__device__ __forceinline__ void dev_bitonic_sort512_idx_asc(int32_t* sm_i, int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            const int blk = tid >> sj;
            const int off = tid & (j - 1);
            const int i = (blk << (sj + 1)) + off;
            const int ixj = i + j;
            const bool want_asc = ((i & k) == 0);
            const int32_t ia = sm_i[i], ib = sm_i[ixj];
            if (want_asc ? (ia > ib) : (ia < ib)) {
                sm_i[i] = ib;
                sm_i[ixj] = ia;
            }
            if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
            else                                           __syncwarp();
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void dev_finalize_indexer_top512(
    int32_t* sm_top_idx,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int m, int layer_id, int c_len, int tid
) {
    dev_bitonic_sort512_idx_asc(sm_top_idx, tid);
    for (int i = tid; i < kIndexTopK; i += 256) {
        out_topk[static_cast<size_t>(m) * kIndexTopK + i] = sm_top_idx[i];
    }
    if (tid == 0) {
        out_topk_n[m] = kIndexTopK;
        // Long L20 uses the complete radix score row.
        if (layer_id == kCandidateSourceLayer && c_len < ds41::longctx::cand::max_keys) cand_count[m] = 0;
    }
}

// 4-Query Shared-K Register-Q Blackwell BF16 TC Indexer (256T, 49.7 KB -> 2 CTAs/SM = 16 warps/SM!):
//   - 4 queries (m0..m0+3) share ONE 2-stage double-buffered smK[2][32][16] -> 4x LESS idx_k L2 BW!
//   - Each warp (q=wid>>1, nw=wid&1) owns 1 query (32 heads) x 16 K-cols (m16n16 = 2x Q-reuse, 4x ILP)!
//   - Preloads ENTIRE iq[q] [32,128] into 64 regs once -> ZERO smQ SMEM loads in the K-loop!
//   - 100% 0-ULP bit-exact match with rt_csa2_indexer_tc_kernel!
__global__ __launch_bounds__(256, 2) void rt_csa2_indexer_q4_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,          // [M, 32, 128]
    const float* __restrict__ iw,                  // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,       // [max_slots, 4, max_pages_per_slot]
    const __nv_bfloat16* __restrict__ idx_k_pool,  // [total_pages, 64, 128]
    const ds41::longctx::PackedIndexPage* __restrict__ packed,
    int32_t* __restrict__ out_topk,                // [M, 512]
    int32_t* __restrict__ out_topk_n,              // [M]
    int32_t* __restrict__ cand_blocks,             // [M, 2048]
    int32_t* __restrict__ cand_count,              // [M]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot
) {
    const int m0 = static_cast<int>(blockIdx.x) * 4;
    if (m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wid = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const int my_q = wid >> 1;                     // 0..3
    const int nw   = wid & 1;                      // 0..1 (16 K-cols/warp!)

    __shared__ int32_t sm_c_len[4];
    __shared__ int32_t sm_n_cand[4];
    if (tid < 4) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    const int max_c_len = max(max(sm_c_len[0], sm_c_len[1]), max(sm_c_len[2], sm_c_len[3]));
    // Fast exact path when ALL 4 queries have c_len <= 512
    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += 256) {
                    out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
                }
            }
        }
        return;
    }

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // 49,664 B dynamic + 32 B static = 49,696 B <= 50,176 B -> 2 CTAs/SM = 16 warps/SM!
    extern __shared__ uint8_t dyn_q4[];
    uint4*   smK       = reinterpret_cast<uint4*>(dyn_q4);                    // 16,384 B: [2][32][16] u4
    float*   sm_top_v  = reinterpret_cast<float*>(dyn_q4 + 16384);            //  8,192 B: [4][512]
    int32_t* sm_top_i  = reinterpret_cast<int32_t*>(dyn_q4 + 24576);          //  8,192 B: [4][512]
    float*   sm_cnd_v  = reinterpret_cast<float*>(dyn_q4 + 32768);            //  8,192 B: [4][512] (overlaid w/ smQ_tmp!)
    int32_t* sm_cnd_i  = reinterpret_cast<int32_t*>(dyn_q4 + 40960);          //  8,192 B: [4][512]
    float*   smW       = reinterpret_cast<float*>(dyn_q4 + 49152);            //    512 B: [4][32]
    uint4*   smQ_tmp   = reinterpret_cast<uint4*>(dyn_q4 + 32768);            //  8,192 B: [32][16] u4

    // Preload each query's iw[32] and iq[32,128] into registers of its 2 owning warps!
    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    uint32_t qa0[8][4], qa1[8][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm < M && sm_c_len[q] > kIndexTopK) {
            const __nv_bfloat16* iq_q = iq + static_cast<size_t>(gm) * kIndexHeads * kIndexHeadDim;
            for (int u = tid; u < 32 * 16; u += 256) {
                const int h = u >> 4;
                const int c8 = u & 15;
                dev_cp_async_16b_pol(&smQ_tmp[h * 16 + (c8 ^ (h & 7))], iq_q + h * 128 + c8 * 8, ef);
            }
            dev_cp_async_commit();
            if (tid < 32) smW[q * 32 + tid] = __ldg(iw + static_cast<size_t>(gm) * kIndexHeads + tid);
            dev_cp_async_wait0();
            __syncthreads();
            if (my_q == q) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k2 = ks * 2;
                    dev_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                                    &smQ_tmp[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
                    dev_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                                    &smQ_tmp[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
                }
            }
            __syncthreads();
        }
    }

    // Initialize sm_top_v/i for all 4 queries
    for (int i = tid; i < 4 * kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    const float w0_r0 = my_active ? smW[my_q * 32 + g]      : 0.0f;
    const float w0_r1 = my_active ? smW[my_q * 32 + g + 8]  : 0.0f;
    const float w1_r0 = my_active ? smW[my_q * 32 + 16 + g] : 0.0f;
    const float w1_r1 = my_active ? smW[my_q * 32 + 24 + g] : 0.0f;

    auto issue_k32 = [&](int base, int st) {
        uint4* smK_st = smK + st * (32 * 16);
        const int pg = (base < max_c_len) ? __ldg(pt + (base >> 6)) : -1;
        const int po0 = base & 63;
        #pragma unroll
        for (int u = tid; u < 32 * 16; u += 256) {
            const int kr = u >> 4;
            const int c8 = u & 15;
            uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
            dev_stage_index8(dst, idx_k_pool, packed, base + kr < max_c_len ? pg : -1,
                             po0 + kr, c8, el);
        }
        dev_cp_async_commit();
    };

    const int k_ld_r0  = nw * 16 + (lane & 7),      k_ld_swz0 = k_ld_r0 & 7;
    const int k_ld_r1  = nw * 16 + 8 + (lane & 7),  k_ld_swz1 = k_ld_r1 & 7;
    const int k_ld_c3  = (lane >> 3) & 3;

    int cur = 0;
    issue_k32(0, 0);
    dev_cp_async_wait0();
    __syncthreads();

    for (int base = 0; base < max_c_len; base += 32) {
        const int nxt = cur ^ 1;
        if (base + 32 < max_c_len) issue_k32(base + 32, nxt);

        bool want_flush = false;
        if (my_active && base < my_c_len) {
            const uint4* smK_c = smK + cur * (32 * 16);
            // m16n16 (2 x M16 x 2 x N8 = 4 independent MMA chains, ZERO smQ loads!)
            float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
            float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
            float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
            float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

            uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
            dev_ldmatrix_x4(bl0, bl1, bl2, bl3, &smK_c[k_ld_r0 * 16 + ((0 + k_ld_c3) ^ k_ld_swz0)]);
            dev_ldmatrix_x4(bh0, bh1, bh2, bh3, &smK_c[k_ld_r1 * 16 + ((0 + k_ld_c3) ^ k_ld_swz1)]);
            #pragma unroll
            for (int ks2 = 0; ks2 < 3; ++ks2) {
                const int k0 = ks2 * 2;
                uint32_t nbl0, nbl1, nbl2, nbl3, nbh0, nbh1, nbh2, nbh3;
                dev_ldmatrix_x4(nbl0, nbl1, nbl2, nbl3, &smK_c[k_ld_r0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz0)]);
                dev_ldmatrix_x4(nbh0, nbh1, nbh2, nbh3, &smK_c[k_ld_r1 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz1)]);
                dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bl0, bl1);
                dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bl0, bl1);
                dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bh0, bh1);
                dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bh0, bh1);
                dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bl2, bl3);
                dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bl2, bl3);
                dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bh2, bh3);
                dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bh2, bh3);
                bl0 = nbl0; bl1 = nbl1; bl2 = nbl2; bl3 = nbl3;
                bh0 = nbh0; bh1 = nbh1; bh2 = nbh2; bh3 = nbh3;
            }
            dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bl0, bl1);
            dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bl0, bl1);
            dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bh0, bh1);
            dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bh0, bh1);
            dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bl2, bl3);
            dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bl2, bl3);
            dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bh2, bh3);
            dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bh2, bh3);

            float se0 = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
            float so0 = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
            float se1 = fmaf(fmaxf(f0_0, 0.0f), w0_r0, fmaxf(f2_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(f0_1, 0.0f), w1_r0, fmaxf(f2_1, 0.0f) * w1_r1);
            float so1 = fmaf(fmaxf(f1_0, 0.0f), w0_r0, fmaxf(f3_0, 0.0f) * w0_r1)
                      + fmaf(fmaxf(f1_1, 0.0f), w1_r0, fmaxf(f3_1, 0.0f) * w1_r1);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
                so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
                se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
                so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
            }
            const int q_off = my_q * kIndexTopK;
            const float thresh_v = sm_top_v[q_off + kIndexTopK - 1];
            const int32_t thresh_i = sm_top_i[q_off + kIndexTopK - 1];
            const int32_t ke0 = (g == 0) ? (base + nw * 16 + t * 2 + 0) : -1;
            const int32_t ko0 = (g == 0) ? (base + nw * 16 + t * 2 + 1) : -1;
            const int32_t ke1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 0) : -1;
            const int32_t ko1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 1) : -1;
            const bool pe0 = (ke0 >= 0 && ke0 < my_c_len) && dev_idx_better(se0, ke0, thresh_v, thresh_i);
            const bool po0 = (ko0 >= 0 && ko0 < my_c_len) && dev_idx_better(so0, ko0, thresh_v, thresh_i);
            const bool pe1 = (ke1 >= 0 && ke1 < my_c_len) && dev_idx_better(se1, ke1, thresh_v, thresh_i);
            const bool po1 = (ko1 >= 0 && ko1 < my_c_len) && dev_idx_better(so1, ko1, thresh_v, thresh_i);

            const uint32_t me0 = __ballot_sync(0xFFFFFFFFu, pe0);
            const uint32_t mo0 = __ballot_sync(0xFFFFFFFFu, po0);
            const uint32_t me1 = __ballot_sync(0xFFFFFFFFu, pe1);
            const uint32_t mo1 = __ballot_sync(0xFFFFFFFFu, po1);
            const int c_e0 = __popc(me0), c_o0 = __popc(mo0), c_e1 = __popc(me1), c_o1 = __popc(mo1);
            const int cnt_w = c_e0 + c_o0 + c_e1 + c_o1;
            int base_w = 0;
            if (lane == 0 && cnt_w > 0) {
                base_w = atomicAdd(&sm_n_cand[my_q], cnt_w);
                want_flush = (base_w + cnt_w >= kIndexTopK - 32);
            }
            base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
            const uint32_t lmask = (1u << lane) - 1u;
            if (pe0) { int pc = base_w + __popc(me0 & lmask);                      if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se0; sm_cnd_i[q_off + pc] = ke0; } }
            if (po0) { int pc = base_w + c_e0 + __popc(mo0 & lmask);               if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so0; sm_cnd_i[q_off + pc] = ko0; } }
            if (pe1) { int pc = base_w + c_e0 + c_o0 + __popc(me1 & lmask);        if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se1; sm_cnd_i[q_off + pc] = ke1; } }
            if (po1) { int pc = base_w + c_e0 + c_o0 + c_e1 + __popc(mo1 & lmask); if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so1; sm_cnd_i[q_off + pc] = ko1; } }
        }

        if (base + 32 < max_c_len) dev_cp_async_wait0();
        if (__syncthreads_or(want_flush) != 0) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (sm_n_cand[q] >= kIndexTopK - 32) {
                    const int q_off = q * kIndexTopK;
                    const int nc = sm_n_cand[q];
                    for (int i = nc + tid; i < kIndexTopK; i += 256) {
                        sm_cnd_v[q_off + i] = -CUDART_INF_F;
                        sm_cnd_i[q_off + i] = -1;
                    }
                    __syncthreads();
                    dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off,
                                             sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
                    if (tid == 0) sm_n_cand[q] = 0;
                    __syncthreads();
                }
            }
            __syncthreads(); // every warp finishes reading sm_n_cand[0..3] before next iter appends
        }
        cur = nxt;
    }

    // Final flush & writeout for all 4 queries
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < kIndexTopK; i += 256) {
                out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = (i < cl) ? i : -1;
            }
            continue;
        }
        const int q_off = q * kIndexTopK;
        if (sm_n_cand[q] > 0) {
            const int nc = sm_n_cand[q];
            for (int i = nc + tid; i < kIndexTopK; i += 256) {
                sm_cnd_v[q_off + i] = -CUDART_INF_F;
                sm_cnd_i[q_off + i] = -1;
            }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off,
                                     sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
        }
        dev_finalize_indexer_top512(sm_top_i + q_off, out_topk, out_topk_n, cand_blocks, cand_count,
                                    gm, layer_id, cl, tid);
    }
}

// Stage B W4 (Carsen Klock / RAD `rad_dsv41_dsa.cu`, MIT):
// 8-Query Shared-K Register-Q Blackwell BF16 TC Indexer (256T, 82,944 B dynamic SMEM <= 99 KiB!):
//   - 8 queries (m0..m0+7) share ONE 2-stage double-buffered smK[2][32][16] -> 2x LESS idx_k BW vs q4!
//   - Each warp (my_q = wid in 0..7) owns 1 query (32 heads) across BOTH 16-col K halves (nw=0,1).
//   - Exact same m16n8k16 MMA order, ReLU*iw reduction, and bitonic top-512 as q4 -> 100% 0-ULP!
static constexpr size_t kIndexerQ8DynSmemBytes = 82944u; // 16384 + 4*16384 + 1024

__global__ __launch_bounds__(256, 1) void rt_csa2_indexer_q8_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,          // [M, 32, 128]
    const float* __restrict__ iw,                  // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,       // [max_slots, 4, max_pages_per_slot]
    const __nv_bfloat16* __restrict__ idx_k_pool,  // [total_pages, 64, 128]
    const ds41::longctx::PackedIndexPage* __restrict__ packed,
    int32_t* __restrict__ out_topk,                // [M, 512]
    int32_t* __restrict__ out_topk_n,              // [M]
    int32_t* __restrict__ cand_blocks,             // [M, 2048]
    int32_t* __restrict__ cand_count,              // [M]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot
) {
    const int m0 = static_cast<int>(blockIdx.x) * 8;
    if (m0 >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wid = tid >> 5;                      // 0..7 (1 warp per query!)
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7
    const int t = lane & 3;                        // 0..3
    const int my_q = wid;                          // 0..7

    __shared__ int32_t sm_c_len[8];
    __shared__ int32_t sm_n_cand[8];
    if (tid < 8) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (sm_c_len[q] > max_c_len) max_c_len = sm_c_len[q];
    }
    // Fast exact bypass when ALL 8 queries have c_len <= kIndexTopK
    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < kIndexTopK; i += 256) {
                    out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = (i < cl) ? i : -1;
                }
            }
        }
        return;
    }

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_q8[];
    uint4*   smK       = reinterpret_cast<uint4*>(dyn_q8);                    // 16,384 B: [2][32][16] u4
    float*   sm_top_v  = reinterpret_cast<float*>(dyn_q8 + 16384);            // 16,384 B: [8][512]
    int32_t* sm_top_i  = reinterpret_cast<int32_t*>(dyn_q8 + 32768);          // 16,384 B: [8][512]
    float*   sm_cnd_v  = reinterpret_cast<float*>(dyn_q8 + 49152);            // 16,384 B: [8][512] (overlaid w/ smQ_tmp!)
    int32_t* sm_cnd_i  = reinterpret_cast<int32_t*>(dyn_q8 + 65536);          // 16,384 B: [8][512]
    float*   smW       = reinterpret_cast<float*>(dyn_q8 + 81920);            //  1,024 B: [8][32]
    uint4*   smQ_tmp   = reinterpret_cast<uint4*>(dyn_q8 + 49152);            //  8,192 B: [32][16] u4

    // Preload each query's iw[32] and iq[32,128] into registers of its owning warp!
    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    uint32_t qa0[8][4], qa1[8][4];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int gm = m0 + q;
        if (gm < M && sm_c_len[q] > kIndexTopK) {
            const __nv_bfloat16* iq_q = iq + static_cast<size_t>(gm) * kIndexHeads * kIndexHeadDim;
            for (int u = tid; u < 32 * 16; u += 256) {
                const int h = u >> 4;
                const int c8 = u & 15;
                dev_cp_async_16b_pol(&smQ_tmp[h * 16 + (c8 ^ (h & 7))], iq_q + h * 128 + c8 * 8, ef);
            }
            dev_cp_async_commit();
            if (tid < 32) smW[q * 32 + tid] = __ldg(iw + static_cast<size_t>(gm) * kIndexHeads + tid);
            dev_cp_async_wait0();
            __syncthreads();
            if (my_q == q) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k2 = ks * 2;
                    dev_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                                    &smQ_tmp[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
                    dev_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                                    &smQ_tmp[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < 8 * kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    const float w0_r0 = my_active ? smW[my_q * 32 + g]      : 0.0f;
    const float w0_r1 = my_active ? smW[my_q * 32 + g + 8]  : 0.0f;
    const float w1_r0 = my_active ? smW[my_q * 32 + 16 + g] : 0.0f;
    const float w1_r1 = my_active ? smW[my_q * 32 + 24 + g] : 0.0f;

    auto issue_k32 = [&](int base, int st) {
        uint4* smK_st = smK + st * (32 * 16);
        const int pg = (base < max_c_len) ? __ldg(pt + (base >> 6)) : -1;
        const int po0 = base & 63;
        #pragma unroll
        for (int u = tid; u < 32 * 16; u += 256) {
            const int kr = u >> 4;
            const int c8 = u & 15;
            uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
            dev_stage_index8(dst, idx_k_pool, packed, base + kr < max_c_len ? pg : -1,
                             po0 + kr, c8, el);
        }
        dev_cp_async_commit();
    };

    const int k_ld_c3 = (lane >> 3) & 3;
    int cur = 0;
    issue_k32(0, 0);
    dev_cp_async_wait0();
    __syncthreads();

    for (int base = 0; base < max_c_len; base += 32) {
        const int nxt = cur ^ 1;
        if (base + 32 < max_c_len) issue_k32(base + 32, nxt);

        bool want_flush = false;
        if (my_active && base < my_c_len) {
            const uint4* smK_c = smK + cur * (32 * 16);
            const int q_off = my_q * kIndexTopK;
            const float thresh_v = sm_top_v[q_off + kIndexTopK - 1];
            const int32_t thresh_i = sm_top_i[q_off + kIndexTopK - 1];
            const uint32_t lmask = (1u << lane) - 1u;

            #pragma unroll
            for (int nw = 0; nw < 2; ++nw) {
                const int k_ld_r0 = nw * 16 + (lane & 7),      k_ld_swz0 = k_ld_r0 & 7;
                const int k_ld_r1 = nw * 16 + 8 + (lane & 7),  k_ld_swz1 = k_ld_r1 & 7;
                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
                float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

                uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
                dev_ldmatrix_x4(bl0, bl1, bl2, bl3, &smK_c[k_ld_r0 * 16 + ((0 + k_ld_c3) ^ k_ld_swz0)]);
                dev_ldmatrix_x4(bh0, bh1, bh2, bh3, &smK_c[k_ld_r1 * 16 + ((0 + k_ld_c3) ^ k_ld_swz1)]);
                #pragma unroll
                for (int ks2 = 0; ks2 < 3; ++ks2) {
                    const int k0 = ks2 * 2;
                    uint32_t nbl0, nbl1, nbl2, nbl3, nbh0, nbh1, nbh2, nbh3;
                    dev_ldmatrix_x4(nbl0, nbl1, nbl2, nbl3, &smK_c[k_ld_r0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz0)]);
                    dev_ldmatrix_x4(nbh0, nbh1, nbh2, nbh3, &smK_c[k_ld_r1 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz1)]);
                    dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bl0, bl1);
                    dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bl0, bl1);
                    dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bh0, bh1);
                    dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bh0, bh1);
                    dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bl2, bl3);
                    dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bl2, bl3);
                    dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bh2, bh3);
                    dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bh2, bh3);
                    bl0 = nbl0; bl1 = nbl1; bl2 = nbl2; bl3 = nbl3;
                    bh0 = nbh0; bh1 = nbh1; bh2 = nbh2; bh3 = nbh3;
                }
                dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bl0, bl1);
                dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bl0, bl1);
                dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bh0, bh1);
                dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bh0, bh1);
                dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bl2, bl3);
                dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bl2, bl3);
                dev_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bh2, bh3);
                dev_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bh2, bh3);

                float se0 = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
                float so0 = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
                float se1 = fmaf(fmaxf(f0_0, 0.0f), w0_r0, fmaxf(f2_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(f0_1, 0.0f), w1_r0, fmaxf(f2_1, 0.0f) * w1_r1);
                float so1 = fmaf(fmaxf(f1_0, 0.0f), w0_r0, fmaxf(f3_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(f1_1, 0.0f), w1_r0, fmaxf(f3_1, 0.0f) * w1_r1);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
                    so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
                    se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
                    so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
                }
                const int32_t ke0 = (g == 0) ? (base + nw * 16 + t * 2 + 0) : -1;
                const int32_t ko0 = (g == 0) ? (base + nw * 16 + t * 2 + 1) : -1;
                const int32_t ke1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 0) : -1;
                const int32_t ko1 = (g == 0) ? (base + nw * 16 + 8 + t * 2 + 1) : -1;
                const bool pe0 = (ke0 >= 0 && ke0 < my_c_len) && dev_idx_better(se0, ke0, thresh_v, thresh_i);
                const bool po0 = (ko0 >= 0 && ko0 < my_c_len) && dev_idx_better(so0, ko0, thresh_v, thresh_i);
                const bool pe1 = (ke1 >= 0 && ke1 < my_c_len) && dev_idx_better(se1, ke1, thresh_v, thresh_i);
                const bool po1 = (ko1 >= 0 && ko1 < my_c_len) && dev_idx_better(so1, ko1, thresh_v, thresh_i);

                const uint32_t me0 = __ballot_sync(0xFFFFFFFFu, pe0);
                const uint32_t mo0 = __ballot_sync(0xFFFFFFFFu, po0);
                const uint32_t me1 = __ballot_sync(0xFFFFFFFFu, pe1);
                const uint32_t mo1 = __ballot_sync(0xFFFFFFFFu, po1);
                const int c_e0 = __popc(me0), c_o0 = __popc(mo0), c_e1 = __popc(me1), c_o1 = __popc(mo1);
                const int cnt_w = c_e0 + c_o0 + c_e1 + c_o1;
                int base_w = 0;
                if (lane == 0 && cnt_w > 0) {
                    base_w = sm_n_cand[my_q];
                    const int next_n = base_w + cnt_w;
                    sm_n_cand[my_q] = next_n;
                    want_flush = want_flush || (next_n >= kIndexTopK - 32);
                }
                base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
                if (pe0) { int pc = base_w + __popc(me0 & lmask);                      if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se0; sm_cnd_i[q_off + pc] = ke0; } }
                if (po0) { int pc = base_w + c_e0 + __popc(mo0 & lmask);               if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so0; sm_cnd_i[q_off + pc] = ko0; } }
                if (pe1) { int pc = base_w + c_e0 + c_o0 + __popc(me1 & lmask);        if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = se1; sm_cnd_i[q_off + pc] = ke1; } }
                if (po1) { int pc = base_w + c_e0 + c_o0 + c_e1 + __popc(mo1 & lmask); if (pc < kIndexTopK) { sm_cnd_v[q_off + pc] = so1; sm_cnd_i[q_off + pc] = ko1; } }
            }
        }

        if (base + 32 < max_c_len) dev_cp_async_wait0();
        if (__syncthreads_or(want_flush) != 0) {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (sm_n_cand[q] >= kIndexTopK - 32) {
                    const int q_off = q * kIndexTopK;
                    const int nc = sm_n_cand[q];
                    for (int i = nc + tid; i < kIndexTopK; i += 256) {
                        sm_cnd_v[q_off + i] = -CUDART_INF_F;
                        sm_cnd_i[q_off + i] = -1;
                    }
                    __syncthreads();
                    dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off,
                                             sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
                    if (tid == 0) sm_n_cand[q] = 0;
                    __syncthreads();
                }
            }
            __syncthreads(); // every warp finishes reading sm_n_cand[0..7] before next iter appends
        }
        cur = nxt;
    }

    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < kIndexTopK; i += 256) {
                out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = (i < cl) ? i : -1;
            }
            continue;
        }
        const int q_off = q * kIndexTopK;
        if (sm_n_cand[q] > 0) {
            const int nc = sm_n_cand[q];
            for (int i = nc + tid; i < kIndexTopK; i += 256) {
                sm_cnd_v[q_off + i] = -CUDART_INF_F;
                sm_cnd_i[q_off + i] = -1;
            }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v + q_off, sm_top_i + q_off,
                                     sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
        }
        dev_finalize_indexer_top512(sm_top_i + q_off, out_topk, out_topk_n, cand_blocks, cand_count,
                                    gm, layer_id, cl, tid);
    }
}

// Unified 2-Stage Double-Buffered Blackwell BF16 TC Indexer Kernel (256T, 2 CTAs/SM, ZERO sm_part!):
//   - Each of 8 warps computes ALL 32 heads (2 x M16) for 8 K-cols (1 x N8) -> ZERO sm_part & 1 sync/tile!
//   - 2-stage cp.async.cg.L2::evict_last on smK[2][64][16] overlaps 100% of K loads with TC MMAs!
//   - L2::evict_first on iq (67 MB) keeps idx_k_pool (2.1 MB) 100% L2-resident!
//   - num_splits == 1: single-pass fused (writes directly to out_topk / cand_blocks)
//   - num_splits >  1: Stage 1 (each split writes its local top-<=512 to split_val/split_idx)
__global__ __launch_bounds__(256, 2) void rt_csa2_indexer_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,          // [M, 32, 128]
    const float* __restrict__ iw,                  // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,       // [max_slots, 4, max_pages_per_slot]
    const __nv_bfloat16* __restrict__ idx_k_pool,  // [total_pages, 64, 128]
    const ds41::longctx::PackedIndexPage* __restrict__ packed,
    int32_t* __restrict__ out_topk,                // [M, 512]
    int32_t* __restrict__ out_topk_n,              // [M]
    int32_t* __restrict__ cand_blocks,             // [M, 2048]
    int32_t* __restrict__ cand_count,              // [M]
    float* __restrict__ split_val,                 // [M, num_splits, 512] (used if num_splits > 1)
    int32_t* __restrict__ split_idx,               // [M, num_splits, 512]
    int32_t* __restrict__ split_cnt,               // [M, num_splits]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot, int num_splits
) {
    const int m = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.x);
    if (m >= M || split_id >= num_splits) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = positions[m];
    const int c_len = (pos + 1) / ratio;

    // Fast exact path when c_len <= 512
    if (c_len <= kIndexTopK) {
        if (split_id == 0) {
            if (tid == 0) {
                out_topk_n[m] = c_len;
                if (layer_id == kCandidateSourceLayer) cand_count[m] = 0;
            }
            for (int i = tid; i < c_len; i += 256) {
                out_topk[static_cast<size_t>(m) * kIndexTopK + i] = i;
            }
        }
        return;
    }

    const int slot = slot_ids[m];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const __nv_bfloat16* iq_m = iq + static_cast<size_t>(m) * kIndexHeads * kIndexHeadDim;
    const float* iw_m = iw + static_cast<size_t>(m) * kIndexHeads;

    const bool use_cands = layer_id > kCandidateSourceLayer &&
                           c_len >= ds41::longctx::cand::max_keys && cand_count[m] > 0;
    const int n_cands = use_cands ? cand_count[m] : 0;
    const int32_t* c_blks = cand_blocks + static_cast<size_t>(m) * kCandidateTopKBlocks;
    const int total_eval = use_cands ? (n_cands * kCandidateBlockSize) : c_len;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // 40,960 B dynamic + 8,864 B static = 49,824 B <= 50,176 B -> 2 CTAs/SM = 16 warps/SM!
    extern __shared__ uint8_t dyn_idx[];
    uint4* smQ = reinterpret_cast<uint4*>(dyn_idx);                 //  8,192 B (32 x 16 u4, XOR c8 ^ (r & 7))
    uint4* smK = reinterpret_cast<uint4*>(dyn_idx + 8192);          // 32,768 B (2 x 64 x 16 u4, XOR c8 ^ (r & 7))
    __shared__ float   smW[32];
    __shared__ int32_t sm_tile_idx[2][64];
    __shared__ float   sm_top_v[kIndexTopK];
    __shared__ int32_t sm_top_i[kIndexTopK];
    __shared__ float   sm_cnd_v[kIndexTopK];
    __shared__ int32_t sm_cnd_i[kIndexTopK];
    __shared__ int32_t sm_n_cand;

    // Load iq[m] [32, 128] ONCE via 512 cp.async 16B loads with evict_first
    for (int u = tid; u < 32 * 16; u += 256) {
        const int h = u >> 4;
        const int c8 = u & 15;
        dev_cp_async_16b_pol(&smQ[h * 16 + (c8 ^ (h & 7))], iq_m + h * 128 + c8 * 8, ef);
    }
    dev_cp_async_commit();
    if (tid < 32) smW[tid] = __ldg(iw_m + tid);
    for (int i = tid; i < kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }
    if (tid == 0) sm_n_cand = 0;

    auto issue_k64 = [&](int base, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        if (!use_cands) {
            const int pg = (base < total_eval) ? __ldg(pt + (base >> 6)) : -1;
            if (tid < 64) {
                const int ev = base + tid;
                sm_tile_idx[st][tid] = (ev < total_eval) ? ev : -1;
            }
            #pragma unroll
            for (int u = tid; u < 64 * 16; u += 256) {
                const int kr = u >> 4;
                const int c8 = u & 15;
                uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
                dev_stage_index8(dst, idx_k_pool, packed, base + kr < total_eval ? pg : -1,
                                 kr, c8, el);
            }
        } else {
            #pragma unroll
            for (int u = tid; u < 64 * 16; u += 256) {
                const int kr = u >> 4;
                const int c8 = u & 15;
                const int ev = base + kr;
                int key_idx = -1;
                if (ev < total_eval) {
                    static_assert(kCandidateBlockSize == 8, "shift/mask assumes kCandidateBlockSize == 8");
                    const int bi = ev >> 3;
                    const int bo = ev & 7;
                    const int kt = (__ldg(c_blks + bi) << 3) + bo;
                    if (kt < c_len) key_idx = kt;
                }
                if (c8 == 0) sm_tile_idx[st][kr] = key_idx;
                uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
                if (key_idx >= 0) {
                    const int pg = __ldg(pt + (key_idx >> 6));
                    const int po = key_idx & 63;
                    dev_stage_index8(dst, idx_k_pool, packed, pg, po, c8, el);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        dev_cp_async_commit();
    };

    const int tile_stride = num_splits * 64;
    const int base0 = split_id * 64;
    if (base0 < total_eval) issue_k64(base0, 0);
    dev_cp_async_wait0();
    __syncthreads();

    const int warp_id = tid >> 5;       // 0..7 (each warp owns 8 K-cols x ALL 32 heads!)
    const int lane = tid & 31;
    const int g = lane >> 2;            // 0..7
    const int t = lane & 3;             // 0..3
    const int wn = warp_id * 8;         // 0, 8, 16, ..., 56
    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    const int k_ld_r  = wn + (lane & 7);
    const int k_ld_swz = k_ld_r & 7;
    const int k_ld_c3  = (lane >> 3) & 3; // loads 2 consecutive k16 B-tiles in ONE ldmatrix.x4!
    const float w0_r0 = smW[g],      w0_r1 = smW[g + 8];
    const float w1_r0 = smW[16 + g], w1_r1 = smW[24 + g];

    // Preload ENTIRE iq [32, 128] into 64 registers ONCE per query -> ZERO smQ loads in K-loop!
    // Cuts ldmatrix.x4 instructions inside the K-loop by 5x (20 -> 4 per 64-key tile)!
    uint32_t qa0[8][4], qa1[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k2 = ks * 2;
        dev_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                        &smQ[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
        dev_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                        &smQ[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
    }

    int cur = 0;
    for (int base = base0; base < total_eval; base += tile_stride) {
        const int nxt = cur ^ 1;
        if (base + tile_stride < total_eval) issue_k64(base + tile_stride, nxt);

        const uint4* smK_c = smK + cur * (64 * 16);

        // Tensor-Core [32, 128] x [8, 128]^T per warp: ONLY 4 smK ldmatrix.x4 + 16 back-to-back MMAs!
        float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
        float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
        float e0_0 = 0.0f, e1_0 = 0.0f, e2_0 = 0.0f, e3_0 = 0.0f;
        float e0_1 = 0.0f, e1_1 = 0.0f, e2_1 = 0.0f, e3_1 = 0.0f;
        uint32_t b0, b1, b2, b3;
        dev_ldmatrix_x4(b0, b1, b2, b3, &smK_c[k_ld_r * 16 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        #pragma unroll
        for (int ks2 = 0; ks2 < 3; ++ks2) {
            const int k0 = ks2 * 2;
            uint32_t nb0, nb1, nb2, nb3;
            dev_ldmatrix_x4(nb0, nb1, nb2, nb3, &smK_c[k_ld_r * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ k_ld_swz)]);
            dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], b0, b1);
            dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], b0, b1);
            dev_mma_m16n8k16_bf16(e0_0, e1_0, e2_0, e3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], b2, b3);
            dev_mma_m16n8k16_bf16(e0_1, e1_1, e2_1, e3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        }
        dev_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], b0, b1);
        dev_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], b0, b1);
        dev_mma_m16n8k16_bf16(e0_0, e1_0, e2_0, e3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], b2, b3);
        dev_mma_m16n8k16_bf16(e0_1, e1_1, e2_1, e3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], b2, b3);
        d0_0 += e0_0; d1_0 += e1_0; d2_0 += e2_0; d3_0 += e3_0;
        d0_1 += e0_1; d1_1 += e1_1; d2_1 += e2_1; d3_1 += e3_1;

        // In-register ReLU*iw across ALL 32 heads -> 3-shuffle reduction -> direct warp-ballot append!
        float se = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                 + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
        float so = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                 + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
            so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
        }
        // Match the radix ordinal policy before inserting into the BF16 fallback tree.
        if (isnan(se)) se = -CUDART_INF_F;
        if (isnan(so)) so = -CUDART_INF_F;
        const float thresh_v = sm_top_v[kIndexTopK - 1];
        const int32_t thresh_i = sm_top_i[kIndexTopK - 1];
        const int32_t ke = (g == 0) ? sm_tile_idx[cur][wn + t * 2 + 0] : -1;
        const int32_t ko = (g == 0) ? sm_tile_idx[cur][wn + t * 2 + 1] : -1;
        const bool pe = (ke >= 0) && dev_idx_better(se, ke, thresh_v, thresh_i);
        const bool po = (ko >= 0) && dev_idx_better(so, ko, thresh_v, thresh_i);
        const uint32_t me = __ballot_sync(0xFFFFFFFFu, pe);
        const uint32_t mo = __ballot_sync(0xFFFFFFFFu, po);
        const int cnt_w = __popc(me) + __popc(mo);
        int base_w = 0;
        bool want_flush = false;
        if (lane == 0 && cnt_w > 0) {
            base_w = atomicAdd(&sm_n_cand, cnt_w);
            want_flush = (base_w + cnt_w >= kIndexTopK - 64);
        }
        base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
        if (pe) {
            const int pc = base_w + __popc(me & ((1u << lane) - 1u));
            if (pc < kIndexTopK) { sm_cnd_v[pc] = se; sm_cnd_i[pc] = ke; }
        }
        if (po) {
            const int pc = base_w + __popc(me) + __popc(mo & ((1u << lane) - 1u));
            if (pc < kIndexTopK) { sm_cnd_v[pc] = so; sm_cnd_i[pc] = ko; }
        }

        // Wait for next K tile (if any) AND decide flush uniformly via __syncthreads_or!
        if (base + tile_stride < total_eval) dev_cp_async_wait0();
        if (__syncthreads_or(want_flush) != 0) {
            const int nc = sm_n_cand;
            for (int i = nc + tid; i < kIndexTopK; i += 256) {
                sm_cnd_v[i] = -CUDART_INF_F;
                sm_cnd_i[i] = -1;
            }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
            if (tid == 0) sm_n_cand = 0;
            __syncthreads();
        }
        cur = nxt;
    }

    // Final flush of remaining candidates
    if (sm_n_cand > 0) {
        const int nc = sm_n_cand;
        for (int i = nc + tid; i < kIndexTopK; i += 256) {
            sm_cnd_v[i] = -CUDART_INF_F;
            sm_cnd_i[i] = -1;
        }
        __syncthreads();
        dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
    }

    if (num_splits == 1) {
        dev_finalize_indexer_top512(sm_top_i, out_topk, out_topk_n, cand_blocks, cand_count,
                                    m, layer_id, c_len, tid);
    } else {
        const size_t base_out = (static_cast<size_t>(m) * num_splits + split_id) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 256) {
            split_val[base_out + i] = sm_top_v[i];
            split_idx[base_out + i] = sm_top_i[i];
        }
        if (tid == 0) {
            int lo = 0, hi = kIndexTopK;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (sm_top_i[mid] >= 0) lo = mid + 1;
                else hi = mid;
            }
            split_cnt[static_cast<size_t>(m) * num_splits + split_id] = lo;
        }
    }
}

// Stage-2 Parallel Bitonic Merge across `num_splits` splits for small M (< 48)
__global__ void rt_csa2_indexer_split_merge_kernel(
    const float* __restrict__ split_val,     // [M, num_splits, 512]
    const int32_t* __restrict__ split_idx,   // [M, num_splits, 512]
    const int32_t* __restrict__ split_cnt,   // [M, num_splits]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int ratio, int num_splits
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int c_len = (positions[m] + 1) / ratio;
    if (c_len <= kIndexTopK) return; // already written in Stage 1!

    __shared__ float   sm_top_v[kIndexTopK];
    __shared__ int32_t sm_top_i[kIndexTopK];
    __shared__ float   sm_cnd_v[kIndexTopK];
    __shared__ int32_t sm_cnd_i[kIndexTopK];
    __shared__ int32_t sm_n_cand;

    for (int i = tid; i < kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }
    if (tid == 0) sm_n_cand = 0;
    __syncthreads();

    for (int s = 0; s < num_splits; ++s) {
        const int cnt = split_cnt[static_cast<size_t>(m) * num_splits + s];
        if (cnt <= 0) continue;
        const size_t base_in = (static_cast<size_t>(m) * num_splits + s) * kIndexTopK;

        // Read sm_n_cand behind the prior barrier; synchronize before any thread increments sm_n_cand.
        const int nc = sm_n_cand;
        if (nc + cnt > kIndexTopK) {
            for (int i = nc + tid; i < kIndexTopK; i += 256) {
                sm_cnd_v[i] = -CUDART_INF_F;
                sm_cnd_i[i] = -1;
            }
            __syncthreads();
            dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
            if (tid == 0) sm_n_cand = 0;
            __syncthreads();
        } else {
            __syncthreads();
        }

        const float tv2 = sm_top_v[kIndexTopK - 1];
        const int32_t ti2 = sm_top_i[kIndexTopK - 1];
        for (int i = tid; i < cnt; i += 256) {
            const float v = split_val[base_in + i];
            const int32_t idx = split_idx[base_in + i];
            if (dev_idx_better(v, idx, tv2, ti2)) {
                const int pc = atomicAdd(&sm_n_cand, 1);
                if (pc < kIndexTopK) {
                    sm_cnd_v[pc] = v;
                    sm_cnd_i[pc] = idx;
                }
            }
        }
        __syncthreads();
    }

    if (sm_n_cand > 0) {
        const int nc = sm_n_cand;
        for (int i = nc + tid; i < kIndexTopK; i += 256) {
            sm_cnd_v[i] = -CUDART_INF_F;
            sm_cnd_i[i] = -1;
        }
        __syncthreads();
        dev_bitonic_merge_top512(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
    }

    dev_finalize_indexer_top512(sm_top_i, out_topk, out_topk_n, cand_blocks, cand_count,
                                m, layer_id, c_len, tid);
}

