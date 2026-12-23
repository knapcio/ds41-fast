// src/runtime/11_csa2_flash_attn.cuh — CSA2 + SWA-128 FlashAttention, CQSP-64 v2, and FlashDecoding kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/11_csa2_flash_attn.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 6c-v2. CQSP-64 v2 Double-Buffered 8-Warp K_TILE=32 Prefill FlashAttention (M >= 64)
//   - 8 warps (256 threads), 91,840 B (90 KiB) dynamic SMEM <= 99 KiB on GB10!
//   - 2-stage double-buffered cp.async.cg smKV[2][32][64] overlaps next KV load with TC compute!
//   - Phase 1: m16n16 (2x Q-reuse, 4x ILP!) across 4 D128 slices x 2 N16 groups
//   - Softmax: All 8 warps in parallel (2 rows/warp, 5-shuffle warp-wide max/sum, ZERO smRed!)
//   - Phase 2: All 8 warps own 64 D-cols (8 o-tiles -> ~90 regs, 0 spills!)
//   - Fused Epilogue: Inverse-RoPE on warp 7 (d=448..511) + Block-32 MXFP8 Quant directly to
//     d_act_fp8_/d_act_scale_ (eliminates 67 MB O_local write + 17 MB inv-RoPE + 67 MB quant read!)
// Fast exact FP4*FP8_E4M3 -> BF16 dequant (E2M1*E4M3 <= 5 mantissa bits -> 0-ULP exact in FP16!)
__device__ __forceinline__ void dev_dequant_fp4_to_bf16_smem(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte
) {
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const uint32_t words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
            const float2 vals = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

// ============================================================================
// 6b-opt. CQSP-64 v2 Register-Score K_TILE=32 4-Warp 2-CTA/SM (49.8 KB SMEM,
//         ZERO smS_part, ZERO D-split!) + Exact 288B Packed FP4 CSA2 KV!
//   - 4 warps (128T) x 2 CTAs/SM = 8 warps/SM, up to 256 regs/thr -> 0 B spills!
//   - Phase 1: Each warp computes ALL D=512 for 8 K-cols -> scores 100% in registers!
//   - Phase 2: Each warp owns 128 D-cols (16 x N8 = 4 exact block-32s!) -> 32 MMAs!
//   - Split register prefetch hides 288B FP4 L2 reads under QK^T + P@V!
//   - L2::evict_first on Q & O, L2::evict_last on 2.36 MB FP4 KV pool!
// ============================================================================
// HEADS_PER_CTA = 8: the tail tile of 24 local heads (tp::head16_window).
// HEADS_PER_CTA = 4: Stage B W4 low-CTA multi-user MQA dispatch tuned for 32 local heads at WORLD=2
//   (8 CTAs/user saturating all 48 GB10 SMs by M=6; credit: Carsen Klock / RAD `rad_dsv41_mqa_multi.cu`, MIT).
// mma.m16n8k16 has 16 rows either way, so the instructions stay identical (100% 0-ULP exact!):
// unused rows hold leftover shared memory that never reaches stored heads.
template <int HEADS_PER_CTA = 16>
__global__ __launch_bounds__(128, 2) void rt_csa2_swa_flash_attn_cqsp_v2_kernel(
    const __nv_bfloat16* __restrict__ Q_local,      // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,     // [M, 128]
    const uint8_t* __restrict__ comp_kv_fp4_pool,   // [total_pages, 64, 288] exact packed FP4+FP8!
    const int32_t* __restrict__ page_tables,        // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,          // [M, 512]
    const int32_t* __restrict__ comp_topk_n,        // [M]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,              // [32] if non-null => fuse inverse-RoPE on d=448..511!
    __nv_bfloat16* __restrict__ O_local,            // [M, H_local, 512] (nullable if O_fp8_out set)
    uint8_t* __restrict__ O_fp8_out,                // [M, H_local * 512] (nullable)
    uint8_t* __restrict__ O_sc_out,                 // [M, H_local * 16]  (nullable)
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ slot_swa_src = nullptr
) {
    static_assert(HEADS_PER_CTA == 16 || HEADS_PER_CTA == 8 || HEADS_PER_CTA == 4,
                  "full 16-head tile, 8-head tail tile, or HB=4 low-CTA MQA tile");
    // Grid: (H_local / 16, M), Block: 128 (4 warps), 2 CTAs/SM!
    const int h_tile = static_cast<int>(blockIdx.x) * HEADS_PER_CTA;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || h_tile >= H_local) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // EXACT 50,176 B (49 KiB) dynamic SMEM + 0 B static -> GUARANTEED 2 CTAs/SM (8 warps/SM)!
    // Final 1,024 B overlays sm_win_ptrs (256 B), smRed (256 B), and smP_u32 (1,024 B)!
    extern __shared__ uint8_t dyn_smem[];
    uint4* smQ_u4  = reinterpret_cast<uint4*>(dyn_smem);         // 16,384 B (16 x 64 u4)
    uint4* smKV_u4 = reinterpret_cast<uint4*>(dyn_smem + 16384); // 32,768 B (32 x 64 u4)
    uint32_t* smP_u32 = reinterpret_cast<uint32_t*>(dyn_smem + 49152); // 1,024 B (16 x 16 u32)
    float*    smRed   = reinterpret_cast<float*>(dyn_smem + 49152);    //   256 B (16 x 4 f32)
    const __nv_bfloat16** sm_win_ptrs =
        reinterpret_cast<const __nv_bfloat16**>(dyn_smem + 49152);     //   256 B (32 ptrs)

    // 1. Issue async Q load with L2::evict_first
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim);
    #pragma unroll
    for (int u = tid; u < HEADS_PER_CTA * 64; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        dev_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
    }
    dev_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;

    // Register-only online softmax state (replicated across all 4 warps for rows g & g+8 -> deferred row_l!)
    // Guard sink reads for HEADS_PER_CTA == 4 so rows 4..7 never read past the last head tile.
    float row_m0 = -CUDART_INF_F;
    if (HEADS_PER_CTA >= 8 || g < HEADS_PER_CTA) {
        row_m0 = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g) * kLog2E;
    }
    // With 4 or 8 heads per block, rows 8..15 hold no head: the sinks behind the tile may lie outside the table.
    float row_m1 = -CUDART_INF_F;
    if constexpr (HEADS_PER_CTA == 16) {
        row_m1 = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g + 8) * kLog2E;
    }
    float row_l0 = (wid == 0) ? 1.0f : 0.0f;
    float row_l1 = (wid == 0) ? 1.0f : 0.0f;

    // Each warp owns 128 D-cols (16 x N8 = 64 FP32 accumulators!)
    float o0[16] = {}, o1[16] = {}, o2[16] = {}, o3[16] = {};

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len   = pos - win_start + 1;
    const int tk        = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;

    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * kSwaWindow)
        : nullptr;
    const int ring_slot = (slot_swa_src != nullptr) ? __ldg(slot_swa_src + slot) : slot;
    const size_t ring_layer_base = (static_cast<size_t>(ring_slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    const int q_ld_row = lane & 15, q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
    const int k_ld_row = wid * 8 + (lane & 7);
    const int k_ld_swz = k_ld_row & 7;
    const int k_ld_c3  = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16; // 16 uint4s = 128 BF16s per warp!

    dev_cp_async_wait0();
    __syncthreads();

    auto run_k32_compute = [&](int tile_cnt, uint8_t my_wmask, bool do_prefetch,
                               int next_t0, uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
        // Split prefetch Stage 1: resolve next tile's 8 CONTIGUOUS FP4 row offsets (wid*8 + r) under QK^T!
        // Uses 32-bit row indices (8 regs instead of 16 for 64-bit pointers) and ZERO cross-warp smMask!
        int32_t row_nxt[8];
        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int32_t ro = -1;
                const int ki = next_t0 + wid * 8 + r;
                if (ki < tk) {
                    const int c_idx = __ldcs(idx_row + ki);
                    if (c_idx >= 0) {
                        const int pg = __ldg(pt + (c_idx >> 6));
                        if (pg >= 0) ro = (pg << 6) + (c_idx & 63);
                    }
                }
                row_nxt[r] = ro;
            }
        }

        // Phase 1: Q[16, 512] @ K[8, 512]^T per warp -> COMPLETE scores in registers (ZERO smS_part!)
        // Software-pipelined ldmatrix.x4 hides SMEM latency completely!
        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        uint32_t b0, b1, b2, b3, a0, a1, a2, a3, na0, na1, na2, na3;
        dev_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        dev_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
        dev_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
        #pragma unroll 4
        for (int dc = 0; dc < 60; dc += 4) {
            uint32_t nb0, nb1, nb2, nb3, pa0, pa1, pa2, pa3, pna0, pna1, pna2, pna3;
            dev_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
            dev_ldmatrix_x4(pa0, pa1, pa2, pa3, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
            dev_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            dev_ldmatrix_x4(pna0, pna1, pna2, pna3, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
            dev_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            a0 = pa0; a1 = pa1; a2 = pa2; a3 = pa3;
            na0 = pna0; na1 = pna1; na2 = pna2; na3 = pna3;
        }
        dev_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
        dev_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
        sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;

        // Split prefetch Stage 2: issue next tile's 288B FP4 L2 loads NOW (hidden under Softmax + P@V!)
        if (do_prefetch) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t ro = row_nxt[r];
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                    raw_io[r] = dev_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_io[r]  = __ldg(kp + 256 + lane);
                    nm |= static_cast<uint8_t>(1u << r);
                } else {
                    raw_io[r] = make_uint2(0u, 0u);
                    sc_io[r]  = 0u;
                }
            }
            next_wmask = nm;
        }

        // Register-only online softmax with deferred row_l (ZERO smSum, ZERO smMask!)
        const int kc0 = wid * 8 + t * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (kc0 < tile_cnt) && (((my_wmask >> (t * 2 + 0)) & 1u) != 0u);
        const bool v1 = (kc1 < tile_cnt) && (((my_wmask >> (t * 2 + 1)) & 1u) != 0u);
        const float l00 = v0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
        const float l01 = v1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
        const float l10 = v0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
        const float l11 = v1 ? (sa3 * scale_log2e) : -CUDART_INF_F;

        float m0 = fmaxf(l00, l01);
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
        float m1 = fmaxf(l10, l11);
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));
        if (t == 0) {
            smRed[g * 4 + wid]       = m0;
            smRed[(g + 8) * 4 + wid] = m1;
        }
        __syncthreads();

        const float tm0 = fmaxf(fmaxf(smRed[g * 4 + 0], smRed[g * 4 + 1]), fmaxf(smRed[g * 4 + 2], smRed[g * 4 + 3]));
        const float tm1 = fmaxf(fmaxf(smRed[(g + 8) * 4 + 0], smRed[(g + 8) * 4 + 1]), fmaxf(smRed[(g + 8) * 4 + 2], smRed[(g + 8) * 4 + 3]));
        const float m_new0 = fmaxf(row_m0, tm0);
        const float m_new1 = fmaxf(row_m1, tm1);
        const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : dev_fast_exp2f(row_m0 - m_new0);
        const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : dev_fast_exp2f(row_m1 - m_new1);
        const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
        const bool rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
        row_m0 = m_new0;
        row_m1 = m_new1;

        const float p00 = v0 ? dev_fast_exp2f(l00 - m_new0) : 0.0f;
        const float p01 = v1 ? dev_fast_exp2f(l01 - m_new0) : 0.0f;
        const float p10 = v0 ? dev_fast_exp2f(l10 - m_new1) : 0.0f;
        const float p11 = v1 ? dev_fast_exp2f(l11 - m_new1) : 0.0f;

        float ls0 = p00 + p01;
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        float ls1 = p10 + p11;
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        row_l0 = fmaf(row_l0, al0, ls0);
        row_l1 = fmaf(row_l1, al1, ls1);

        // Barrier before smP_u32 overwrites overlaid smRed!
        __syncthreads();
        const __nv_bfloat162 pk0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 pk1 = __floats2bfloat162_rn(p10, p11);
        smP_u32[g * 16 + wid * 4 + t]       = *reinterpret_cast<const uint32_t*>(&pk0);
        smP_u32[(g + 8) * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk1);
        if (rs0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; }
        }
        if (rs1) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o2[j] *= al1; o3[j] *= al1; }
        }
        __syncthreads();

        // Phase 2: P[16, 32] @ V[32, 128] per warp (32 MMAs, double-buffered ldmatrix.x4.trans!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t pa0, pa1, pa2, pa3;
            dev_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP_u32[(lane & 15) * 16 + ks * 8 + (lane >> 4) * 4]);
            const int v_base = ks * 16 + v_ld_row;
            uint32_t bl0, bl1, br0, br1;
            dev_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
            #pragma unroll
            for (int j2 = 0; j2 < 7; ++j2) {
                uint32_t nbl0, nbl1, nbr0, nbr1;
                dev_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                dev_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                dev_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
            }
            dev_mma_m16n8k16_bf16(o0[14], o1[14], o2[14], o3[14], pa0, pa1, pa2, pa3, bl0, bl1);
            dev_mma_m16n8k16_bf16(o0[15], o1[15], o2[15], o3[15], pa0, pa1, pa2, pa3, br0, br1);
        }
    };

    uint2 raw_cur[8];
    uint8_t sc_cur[8];
    uint8_t wmask_cur = 0u;

    // 2. Stage A: Sliding-Window SWA-128 (BF16, <= 4 tiles of 32, L2::evict_last!)
    for (int w0 = 0; w0 < win_len; w0 += 32) {
        const int cnt = min(32, win_len - w0);
        if (tid < 32) {
            if (tid < cnt) {
                const int bm = (prev_row != nullptr)
                    ? prev_row[w0 + tid]
                    : ((win_start + w0 + tid) - inline_win_p0);
                sm_win_ptrs[tid] = (bm >= 0)
                    ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                    : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & (kSwaWindow - 1))) * kHeadDim);
            } else {
                sm_win_ptrs[tid] = nullptr;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = tid; u < 2048; u += 128) {
            const int kr = u >> 6;
            const int c = u & 63;
            const __nv_bfloat16* kp = sm_win_ptrs[kr];
            uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
            if (kp != nullptr) dev_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
            else               *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
        dev_cp_async_wait0();
        __syncthreads();
        const bool prefetch_fp4_0 = (w0 + 32 >= win_len) && (tk > 0) && (comp_kv_fp4_pool != nullptr);
        run_k32_compute(cnt, 0xFFu, prefetch_fp4_0, 0, raw_cur, sc_cur, wmask_cur);
        __syncthreads();
    }

    // 3. Stage B: CSA2 Compressed Top-512 (EXACT 288B PACKED FP4 -> 3.55x less L2 BW, 16 tiles of 32!)
    // Tile 0 was ALREADY prefetched during the final SWA tile (if win_len > 0)!
    if (tk > 0 && comp_kv_fp4_pool != nullptr) {
        if (win_len <= 0) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = wid * 8 + r;
                uint2 rv = make_uint2(0u, 0u);
                uint8_t sv = 0u;
                if (ki < tk) {
                    const int c_idx = __ldcs(idx_row + ki);
                    if (c_idx >= 0) {
                        const int pg = __ldg(pt + (c_idx >> 6));
                        if (pg >= 0) {
                            const uint8_t* kp = comp_kv_fp4_pool
                                + (static_cast<size_t>(pg) * kKvPageTokens + (c_idx & 63)) * kKvEntryBytes;
                            rv = dev_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                            sv = __ldg(kp + 256 + lane);
                            nm |= static_cast<uint8_t>(1u << r);
                        }
                    }
                }
                raw_cur[r] = rv; sc_cur[r] = sv;
            }
            wmask_cur = nm;
        }

        for (int t0 = 0; t0 < tk; t0 += 32) {
            const int cnt = min(32, tk - t0);
            const uint8_t wm = wmask_cur;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int kr = wid * 8 + r;
                if ((wm >> r) & 1u) {
                    dev_dequant_fp4_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                } else {
                    const int swz = kr & 7;
                    smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            run_k32_compute(cnt, wm, (t0 + 32 < tk), t0 + 32, raw_cur, sc_cur, wmask_cur);
            if (t0 + 32 < tk) __syncthreads();
        }
    }

    // 4. Final once-per-query deferred row_l reduction + Fused Inverse-RoPE (wid==3, j=8..15)
    //    + COALESCED 16-Byte L2::evict_first Epilogue via dead smQ_u4 (kills 4x DRAM write amp!)
    __syncthreads();
    if (t == 0) {
        smRed[g * 4 + wid]       = row_l0;
        smRed[(g + 8) * 4 + wid] = row_l1;
    }
    __syncthreads();

    const float inv0 = 1.0f / fmaxf((smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]), 1e-20f);
    const float inv1 = 1.0f / fmaxf((smRed[(g + 8) * 4 + 0] + smRed[(g + 8) * 4 + 1]) + (smRed[(g + 8) * 4 + 2] + smRed[(g + 8) * 4 + 3]), 1e-20f);
    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;
    const size_t h_r0 = h_base + g;
    const size_t h_r1 = h_r0 + 8;

    // Reuse dead smQ_u4 (16,384 B) for coalesced staging:
    //   - O_fp8_out staging: 16 x 512 B = 8,192 B (offset 0) + O_sc_out: 16 x 16 B = 256 B (offset 8192)
    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc  = smOut_fp8 + 8192;

    float2 rope_sc = make_float2(0.0f, 1.0f);
    if (freqs32 != nullptr && wid == 3) rope_sc = ds41::prim::inv_rope_sincos(pos, freqs32, lane);
    // Emit 4 block-32s per warp (bh = 0..3 -> 32 cols each = 128 cols/warp!)
    #pragma unroll
    for (int bh = 0; bh < 4; ++bh) {
        __nv_bfloat162 bf0[4], bf1[4];
        float2 f0[4], f1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
        const bool do_rope = (freqs32 != nullptr) && (wid == 3) && (bh >= 2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            float x0 = o0[j] * inv0, x1 = o1[j] * inv0;
            float y0 = o2[j] * inv1, y1 = o3[j] * inv1;
            if (do_rope) {
                ds41::prim::inv_rope_pair(ds41::prim::inv_rope_shfl(rope_sc, (j - 8) * 4 + t), x0, x1, y0, y1);
            }
            bf0[k] = __floats2bfloat162_rn(x0, x1);
            bf1[k] = __floats2bfloat162_rn(y0, y1);
            f0[k] = __bfloat1622float2(bf0[k]);
            f1[k] = __bfloat1622float2(bf1[k]);
            amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
            amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
        }
        if (O_local != nullptr) {
            __nv_bfloat16* o_r0 = O_local + h_r0 * kHeadDim + d_warp_base;
            __nv_bfloat16* o_r1 = O_local + h_r1 * kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                if (HEADS_PER_CTA >= 8 || g < HEADS_PER_CTA) *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                if constexpr (HEADS_PER_CTA == 16) *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
            }
        }
        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            const uint8_t s0_u8 = dev_ue8m0_from_amax_fp8(amax0);
            const uint8_t s1_u8 = dev_ue8m0_from_amax_fp8(amax1);
            const float is0 = dev_ue8m0_to_inv_float(s0_u8);
            const float is1 = dev_ue8m0_to_inv_float(s1_u8);
            uint8_t* sm_r0 = smOut_fp8 + g * kHeadDim + d_warp_base;
            uint8_t* sm_r1 = smOut_fp8 + (g + 8) * kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                const uint16_t p0 = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0))))
                                  | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                const uint16_t p1 = static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1))))
                                  | (static_cast<uint16_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p1;
            }
            if (t == 0) {
                smOut_sc[g * 16 + wid * 4 + bh]       = s0_u8;
                smOut_sc[(g + 8) * 16 + wid * 4 + bh] = s1_u8;
            }
        }
    }

    if (O_fp8_out != nullptr && O_sc_out != nullptr) {
        __syncthreads();
        uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_base * kHeadDim);
        const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
        #pragma unroll
        for (int u = tid; u < HEADS_PER_CTA * (kHeadDim / 16); u += 128) {
            dev_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < HEADS_PER_CTA) {
            dev_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * (kHeadDim >> 5)) + tid,
                          reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}

// ============================================================================
// 6c. Blackwell BF16 Tensor-Core CSA2 + SWA-128 FlashAttention + Split-K FlashDecoding
//     - 1 CTA (256 threads = 8 warps) shares ONE KV load across 16 local Q heads (16x less KV BW!)
//     - Q @ K^T and P @ V via native mma.m16n8k16.f32.bf16.bf16.f32!
//     - Split-K FlashDecoding for small M (M <= 16) saturates all 48 SMs!
// ============================================================================
__global__ __launch_bounds__(256, 2) void rt_csa2_swa_flash_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ Q_local,      // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,     // [M, 128]
    const __nv_bfloat16* __restrict__ comp_kv_pool, // [total_pages, 64, 512]
    const int32_t* __restrict__ page_tables,        // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,          // [M, 512]
    const int32_t* __restrict__ comp_topk_n,        // [M]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,            // [M, H_local, 512] (used if num_splits == 1)
    float* __restrict__ split_o,                    // [M, H_local, num_splits, 512] (if num_splits > 1)
    float* __restrict__ split_ml,                   // [M, H_local, num_splits, 2]
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    const uint8_t* __restrict__ comp_kv_fp4_pool = nullptr,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ slot_swa_src = nullptr
) {
    // Grid: (num_splits, H_local / 16, M)
    const int split_id = static_cast<int>(blockIdx.x);
    const int h_tile = static_cast<int>(blockIdx.y) * 16;
    const int m = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local || split_id >= num_splits) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3

    const int slot = slot_ids[m];
    const int pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len = pos - win_start + 1;
    const int tk = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv = win_len + tk;

    const int kv_per_split = (total_kv + num_splits - 1) / num_splits;
    const int kv_start = split_id * kv_per_split;
    const int kv_end = min(total_kv, kv_start + kv_per_split);

    constexpr int D_STRIDE = 520; // 512 + 8 BF16 pad (16B aligned, zero bank conflicts!)
    __shared__ __align__(16) __nv_bfloat16 smQ[16][D_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smK[16][D_STRIDE];
    __shared__ float smS_part[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_hi[16][16];
    __shared__ __align__(16) __nv_bfloat16 smP_lo[16][16];
    __shared__ float sm_max[16];
    __shared__ float sm_sum[16];
    __shared__ float sm_exp_old[16];

    // Initialize online softmax (split 0 carries exact learned attn_sink!)
    if (tid < 16) {
        if (split_id == 0) {
            sm_max[tid] = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + tid);
            sm_sum[tid] = 1.0f;
        } else {
            sm_max[tid] = -CUDART_INF_F;
            sm_sum[tid] = 0.0f;
        }
    }

    // Load 16 Q heads [16, 512] ONCE via 1024 uint4 loads (4 per thread)
    const __nv_bfloat16* q_base = Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim;
    for (int u = tid; u < 16 * 64; u += 256) {
        const int hr = u >> 6;
        const int c8 = u & 63;
        *reinterpret_cast<uint4*>(&smQ[hr][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(hr) * kHeadDim + c8 * 8));
    }
    __syncthreads();

    // Warp accumulators: each warp owns 64 output cols (col_base = warp_id * 64, 8 x N8 tiles)
    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) o0[ni] = o1[ni] = o2[ni] = o3[ni] = 0.0f;

    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * kSwaWindow)
        : nullptr;
    const int ring_slot = (slot_swa_src != nullptr) ? __ldg(slot_swa_src + slot) : slot;
    const size_t ring_layer_base = (static_cast<size_t>(ring_slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    __shared__ const void* sm_kv_ptrs[16];
    __shared__ uint8_t sm_kv_valid[16];
    __shared__ uint8_t sm_kv_isfp4[16];

    for (int k_base = kv_start; k_base < kv_end; k_base += 16) {
        const int tile_cnt = min(16, kv_end - k_base);
        // Resolve 16 KV vector pointers (288B FP4 for CSA2 when available -> 3.55x less KV DRAM!)
        if (tid < 16) {
            const void* ptr = nullptr;
            uint8_t valid = 0u;
            uint8_t isfp4 = 0u;
            if (tid < tile_cnt) {
                const int ki = k_base + tid;
                if (ki < win_len) {
                    const int bm = (prev_row != nullptr)
                        ? prev_row[ki]
                        : ((win_start + ki) - inline_win_p0);
                    ptr = (bm >= 0)
                        ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                        : (win_ring + (ring_layer_base + ((win_start + ki) & (kSwaWindow - 1))) * kHeadDim);
                    valid = 1u;
                } else {
                    const int c_idx = idx_row[ki - win_len];
                    if (c_idx >= 0) {
                        const int pg = pt[c_idx >> 6];
                        if (pg >= 0) {
                            const size_t row_i = static_cast<size_t>(pg) * kKvPageTokens + (c_idx & 63);
                            if (comp_kv_fp4_pool != nullptr) {
                                ptr   = comp_kv_fp4_pool + row_i * kKvEntryBytes;
                                isfp4 = 1u;
                            } else if (comp_kv_pool) {
                                ptr   = comp_kv_pool + row_i * kHeadDim;
                            }
                            valid = 1u;
                        }
                    }
                }
            }
            sm_kv_ptrs[tid]  = ptr;
            sm_kv_valid[tid] = valid;
            sm_kv_isfp4[tid] = isfp4;
        }
        __syncthreads();

        // Each of the 8 warps loads 2 KV rows (kr = warp_id*2 + r):
        //   - CSA2 FP4: 32 lanes load 288B (uint2 + 1 scale byte) -> dequant exact to smK[kr]! (3.55x less DRAM!)
        //   - Window BF16: 32 lanes load 1024B (2 uint4s/lane) -> smK[kr]!
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int kr = warp_id * 2 + r;
            const void* kp = sm_kv_ptrs[kr];
            uint4* dst_u4 = reinterpret_cast<uint4*>(&smK[kr][0]);
            if (kp == nullptr) {
                dst_u4[lane * 2 + 0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[lane * 2 + 1] = make_uint4(0u, 0u, 0u, 0u);
            } else if (sm_kv_isfp4[kr]) {
                const uint8_t* kp8 = static_cast<const uint8_t*>(kp);
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(kp8) + lane);
                const uint8_t sc_byte = __ldg(kp8 + 256 + lane);
                const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
                const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
                const uint32_t words[2] = {raw.x, raw.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t pk = words[w];
                    __nv_bfloat162 b2[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
                        const float2 vals = __half22float2(h2);
                        b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
                    }
                    dst_u4[lane * 2 + w] = *reinterpret_cast<const uint4*>(b2);
                }
            } else {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(kp);
                dst_u4[lane * 2 + 0] = __ldg(src_u4 + lane * 2 + 0);
                dst_u4[lane * 2 + 1] = __ldg(src_u4 + lane * 2 + 1);
            }
        }
        __syncthreads();

        // Phase 1: Q[16, 512] @ K[16, 512]^T split across 8 warps (64 dims/warp = 4 k-steps x 2 N8!)
        float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f};
        float s2[2] = {0.0f, 0.0f}, s3[2] = {0.0f, 0.0f};
        const int d_warp = warp_id * 64;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = d_warp + ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[g    ][ko + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][ko + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[g + 8][ko + 8 + t * 2]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int kr = ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[kr][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[kr][ko + 8 + t * 2]);
                dev_mma_m16n8k16_bf16(s0[ni], s1[ni], s2[ni], s3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 0] = s0[ni];
            smS_part[warp_id][g    ][ni * 8 + t * 2 + 1] = s1[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 0] = s2[ni];
            smS_part[warp_id][g + 8][ni * 8 + t * 2 + 1] = s3[ni];
        }
        __syncthreads();

        // Online Softmax: 256 threads = 16 heads x 16 keys (1 thread per (h, j)!)
        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float dot = smS_part[0][h][j] + smS_part[1][h][j] + smS_part[2][h][j] + smS_part[3][h][j]
                      + smS_part[4][h][j] + smS_part[5][h][j] + smS_part[6][h][j] + smS_part[7][h][j];
            const bool vld = (sm_kv_valid[j] != 0u);
            const float logit = vld ? (dot * softmax_scale) : -CUDART_INF_F;

            // 16-lane butterfly max within half-warp
            float tmax = logit;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            }
            const float m_old = sm_max[h];
            const float new_max = fmaxf(m_old, tmax);
            const float exp_old = (m_old == -CUDART_INF_F || new_max == -CUDART_INF_F) ? 0.0f : expf(m_old - new_max);
            const float p_val = (vld && new_max > -CUDART_INF_F) ? expf(logit - new_max) : 0.0f;
            const __nv_bfloat16 p_hi = __float2bfloat16(p_val);
            const __nv_bfloat16 p_lo = __float2bfloat16(p_val - __bfloat162float(p_hi));
            smP_hi[h][j] = p_hi;
            smP_lo[h][j] = p_lo;

            float tsum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, off);
            }
            if (j == 0) {
                sm_sum[h] = fmaf(sm_sum[h], exp_old, tsum);
                sm_max[h] = new_max;
                sm_exp_old[h] = exp_old;
            }
        }
        __syncthreads();

        // Phase 2: O_acc = O_acc * exp_old + (P_hi + P_lo)[16, 16] @ V[16, 512] (16-bit exact P, zero extra KV loads!)
        const float eo0 = sm_exp_old[g];
        const float eo1 = sm_exp_old[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][t * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][t * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP_hi[g    ][8 + t * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP_hi[g + 8][8 + t * 2]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][t * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][t * 2]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&smP_lo[g    ][8 + t * 2]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&smP_lo[g + 8][8 + t * 2]);

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o0[ni] *= eo0; o1[ni] *= eo0;
            o2[ni] *= eo1; o3[ni] *= eo1;
            const int col = d_warp + ni * 8 + g;
            const uint16_t v0 = *reinterpret_cast<const uint16_t*>(&smK[t * 2    ][col]);
            const uint16_t v1 = *reinterpret_cast<const uint16_t*>(&smK[t * 2 + 1][col]);
            const uint16_t v2 = *reinterpret_cast<const uint16_t*>(&smK[8 + t * 2    ][col]);
            const uint16_t v3 = *reinterpret_cast<const uint16_t*>(&smK[8 + t * 2 + 1][col]);
            const uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
            const uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
            dev_mma_m16n8k16_bf16(o0[ni], o1[ni], o2[ni], o3[ni], pa0, pa1, pa2, pa3, b0, b1);
            dev_mma_m16n8k16_bf16(o0[ni], o1[ni], o2[ni], o3[ni], pb0, pb1, pb2, pb3, b0, b1);
        }
        __syncthreads();
    }

    const int d_warp = warp_id * 64;
    if (num_splits == 1) {
        const float inv0 = 1.0f / sm_sum[g];
        const float inv1 = 1.0f / sm_sum[g + 8];
        __nv_bfloat16* o_r0 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g    ) * kHeadDim + d_warp;
        __nv_bfloat16* o_r1 = O_local + (static_cast<size_t>(m) * H_local + h_tile + g + 8) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = __floats2bfloat162_rn(o0[ni] * inv0, o1[ni] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = __floats2bfloat162_rn(o2[ni] * inv1, o3[ni] * inv1);
        }
    } else {
        if (tid < 16) {
            const size_t ml_idx = ((static_cast<size_t>(m) * H_local + h_tile + tid) * num_splits + split_id) * 2;
            split_ml[ml_idx + 0] = sm_max[tid];
            split_ml[ml_idx + 1] = sm_sum[tid];
        }
        float* so_r0 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g    ) * num_splits + split_id) * kHeadDim + d_warp;
        float* so_r1 = split_o + ((static_cast<size_t>(m) * H_local + h_tile + g + 8) * num_splits + split_id) * kHeadDim + d_warp;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t * 2;
            so_r0[c0 + 0] = o0[ni]; so_r0[c0 + 1] = o1[ni];
            so_r1[c0 + 0] = o2[ni]; so_r1[c0 + 1] = o3[ni];
        }
    }
}

// FlashDecoding Split-K Merge Kernel (exact FP32 log-sum-exp combine!)
__global__ void rt_csa2_flash_split_merge_kernel(
    const float* __restrict__ split_o,  // [M, H_local, num_splits, 512]
    const float* __restrict__ split_ml, // [M, H_local, num_splits, 2]
    __nv_bfloat16* __restrict__ O_local,// [M, H_local, 512] (nullable when fused FP8 quant!)
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32     = nullptr,
    uint8_t* __restrict__ act_fp8_out     = nullptr,
    uint8_t* __restrict__ act_sc_out      = nullptr
) {
    // Grid: (H_local, M), Block: 256 (each thread owns 2 dims of 512; 16 threads = 1 exact block-32!)
    const int hd = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) return;
    const int tid = static_cast<int>(threadIdx.x);

    const float* ml_row = split_ml + (static_cast<size_t>(m) * H_local + hd) * num_splits * 2;
    float gmax = -CUDART_INF_F;
    for (int s = 0; s < num_splits; ++s) {
        gmax = fmaxf(gmax, ml_row[s * 2 + 0]);
    }
    float gsum = 0.0f;
    float w_s[16];
    for (int s = 0; s < num_splits; ++s) {
        const float ms = ml_row[s * 2 + 0];
        const float ls = ml_row[s * 2 + 1];
        const float scale = (ls > 0.0f && ms > -CUDART_INF_F) ? expf(ms - gmax) : 0.0f;
        w_s[s] = scale;
        gsum = fmaf(ls, scale, gsum);
    }
    const float inv_g = 1.0f / gsum;
    const size_t o_base = (static_cast<size_t>(m) * H_local + hd) * num_splits * kHeadDim;
    const int d0 = tid * 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ws = w_s[s];
        if (ws > 0.0f) {
            const float2 ov = *reinterpret_cast<const float2*>(split_o + o_base + static_cast<size_t>(s) * kHeadDim + d0);
            acc0 = fmaf(ov.x, ws, acc0);
            acc1 = fmaf(ov.y, ws, acc1);
        }
    }
    __nv_bfloat162 b2 = __floats2bfloat162_rn(acc0 * inv_g, acc1 * inv_g);
    if (act_fp8_out != nullptr && act_sc_out != nullptr) {
        // Pass 7A-v2: ZERO-SMEM fused Inverse Tail-64 RoPE + Block-32 MXFP8 Quant!
        if (positions != nullptr && freqs32 != nullptr && tid >= 224) {
            const int pair = tid - 224;
            const float angle = static_cast<float>(__ldg(positions + m)) * __ldg(freqs32 + pair);
            float sn, cs;
            sincosf(angle, &sn, &cs);
            sn = -sn;
            const float2 v = __bfloat1622float2(b2);
            b2 = __floats2bfloat162_rn(v.x * cs - v.y * sn, v.x * sn + v.y * cs);
        }
        const float2 fv = __bfloat1622float2(b2);
        float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
        const unsigned hmask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(hmask, amax, 8));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint16_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv.x * inv_s)));
        const uint16_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv.y * inv_s)));
        const size_t flat_row = (static_cast<size_t>(m) * H_local + hd);
        *reinterpret_cast<uint16_t*>(act_fp8_out + flat_row * kHeadDim + d0) = static_cast<uint16_t>(q0 | (q1 << 8));
        if ((tid & 15) == 0) {
            act_sc_out[flat_row * (kHeadDim >> 5) + (tid >> 4)] = s;
        }
    } else if (O_local != nullptr) {
        *reinterpret_cast<__nv_bfloat162*>(O_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim + d0) = b2;
    }
}

// Fallback warp-per-head FlashAttention (only used if H_local % 16 != 0)
__global__ void rt_csa2_swa_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ Q_local,     // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,  // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,    // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,    // [M, 128] (>=0 => idx in kv_win_cur; -1 => win_ring)
    const __nv_bfloat16* __restrict__ comp_kv_pool,// optional BF16 shadow
    const uint8_t* __restrict__ comp_kv_fp4_pool,
    const int32_t* __restrict__ page_tables,       // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,         // [M, 512]
    const int32_t* __restrict__ comp_topk_n,       // [M]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    __nv_bfloat16* __restrict__ O_local,           // [M, H_local, 512]
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ slot_swa_src = nullptr
) {
    const int m = static_cast<int>(blockIdx.y);
    const int hd = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m >= M || hd >= H_local) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int slot = slot_ids[m];
    const int pos = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len = pos - win_start + 1;

    const __nv_bfloat16* q_ptr = Q_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim;
    float q_reg[16], o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = __bfloat162float(__ldg(q_ptr + i * 32 + lane));
        o_acc[i] = 0.0f;
    }

    float m_max = dev_load_dense_elem(attn_sink, sink_dtype, head_base_global + hd);
    float l_sum = 1.0f;

    auto attend_vec = [&](const __nv_bfloat16* kv_ptr, const uint8_t* fp4) {
        float kv_reg[16];
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = i * 32 + lane;
            if (fp4) {
                const float val = kv_layout::unpack_fp4(fp4, d, dev_fp8_e4m3_to_float(fp4[256 + (d >> 4)]));
                kv_reg[i] = __bfloat162float(__float2bfloat16(val));
            } else {
                kv_reg[i] = __bfloat162float(__ldg(kv_ptr + d));
            }
            dot = fmaf(q_reg[i], kv_reg[i], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float logit = dot * softmax_scale;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = expf(m_max - new_max);
        const float exp_new = expf(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[i] = fmaf(o_acc[i], exp_old, exp_new * kv_reg[i]);
        m_max = new_max;
    };

    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * kSwaWindow)
        : nullptr;
    const int ring_slot = (slot_swa_src != nullptr) ? __ldg(slot_swa_src + slot) : slot;
    const size_t ring_layer_base = (static_cast<size_t>(ring_slot) * num_layers + layer_id) * kSwaWindow;
    for (int w = 0; w < win_len; ++w) {
        const int bm = (prev_row != nullptr)
            ? prev_row[w]
            : ((win_start + w) - inline_win_p0);
        const __nv_bfloat16* kv_ptr = (bm >= 0)
            ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
            : (win_ring + (ring_layer_base + ((win_start + w) & (kSwaWindow - 1))) * kHeadDim);
        attend_vec(kv_ptr, nullptr);
    }
    if (ratio > 0 && src_idx >= 0) {
        const int tk = comp_topk_n[m];
        const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
        const int32_t* idx_row = comp_topk + static_cast<size_t>(m) * kIndexTopK;
        for (int k = 0; k < tk; ++k) {
            const int c_idx = idx_row[k];
            if (c_idx < 0) continue;
            static_assert(kKvPageTokens == 64, "shift/mask assumes kKvPageTokens == 64");
            const int pg = pt[c_idx >> 6];
            if (pg < 0) continue;
            const int po = c_idx & 63;
            const size_t row = (static_cast<size_t>(pg) << 6) + static_cast<size_t>(po);
            if (comp_kv_pool) attend_vec(comp_kv_pool + row * kHeadDim, nullptr);
            else attend_vec(nullptr, comp_kv_fp4_pool + row * kKvEntryBytes);
        }
    }
    const float inv_l = 1.0f / l_sum;
    __nv_bfloat16* o_ptr = O_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim;
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_ptr[i * 32 + lane] = __float2bfloat16(o_acc[i] * inv_l);
}

