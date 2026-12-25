// src/runtime/07_linear_mxfp8.cuh — Block-32x32 MXFP8 dense linear GEMV and Blackwell MMA kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/07_linear_mxfp8.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 4. Exact Block-32x32 MXFP8 Dense Linear (Native Blackwell sm_121a MMA for
//    ALL M >= 1, including grouped `wo_a` via blockIdx.z!) + Native Blackwell
//    BF16 Tensor-Core GEMM for LM Head, Router, mHC, Compressor, Indexer!
// ============================================================================
template <bool OUT_BF16>
__global__ void rt_linear_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ A_fp8,    // [M, K]
    const uint8_t* __restrict__ A_scale,  // [M, K/32]
    const uint8_t* __restrict__ W_fp8,    // [W_rows, W_cols]
    const uint8_t* __restrict__ W_scale,  // [W_rows/32, W_cols/32]
    void* __restrict__ C_out,             // [M, N] (BF16 or FP32)
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride
) {
    // Fallback for unaligned N % 32 != 0 or K % 32 != 0
    const int m = static_cast<int>(blockIdx.y);
    const int n = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m >= M || n >= N) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int k_blocks = K >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_n = w_row_off + n;
    const int w_kb_off = w_col_off >> 5;

    const uint8_t* a_row = A_fp8 + static_cast<size_t>(m) * K;
    const uint8_t* as_row = A_scale + static_cast<size_t>(m) * k_blocks;
    const uint8_t* w_row = W_fp8 + static_cast<size_t>(w_n) * w_cols_stride + w_col_off;
    const uint8_t* ws_row = W_scale + static_cast<size_t>(w_n >> 5) * w_k_blocks + w_kb_off;

    float acc = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
        const float sc_a = dev_ue8m0_to_float(__ldg(as_row + b));
        const float sc_w = dev_ue8m0_to_float(__ldg(ws_row + b));
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_row + b * 32));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_row + b * 32 + 16));
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_row + b * 32));
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_row + b * 32 + 16));
        const uint8_t* ab0 = reinterpret_cast<const uint8_t*>(&a0);
        const uint8_t* ab1 = reinterpret_cast<const uint8_t*>(&a1);
        const uint8_t* wb0 = reinterpret_cast<const uint8_t*>(&w0);
        const uint8_t* wb1 = reinterpret_cast<const uint8_t*>(&w1);
        float blk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            blk = fmaf(dev_fp8_e4m3_to_float(ab0[i]), dev_fp8_e4m3_to_float(wb0[i]), blk);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            blk = fmaf(dev_fp8_e4m3_to_float(ab1[i]), dev_fp8_e4m3_to_float(wb1[i]), blk);
        }
        acc = fmaf(blk, sc_a * sc_w, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        if constexpr (OUT_BF16) {
            static_cast<__nv_bfloat16*>(C_out)[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc);
        } else {
            static_cast<float*>(C_out)[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

// High-Bandwidth Multi-Token Vectorized MXFP8 GEMV for M = 1..8 (reads W ONCE via 128-bit uint4!)
// 1 warp = 1 output row (4 warps/CTA -> 128..1280 CTAs, 100% GB10 SM & 250 GB/s DRAM saturation!).
// 2 lanes/block = 512B contiguous burst per warp + hardware cvt.rn.f16x2.e4m3x2!
// Identical per-token reduction order across M = 1..8 -> 0-ULP bit-exact M=6 == 6 x M=1!
template <bool OUT_BF16, int M_MAX>
__global__ void rt_linear_mxfp8_gemv_multi_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride
) {
    const int gl = static_cast<int>(blockIdx.z);
    const int n  = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (n >= N) return;

    const int lane  = static_cast<int>(threadIdx.x); // 0..31
    const int half  = lane & 1;                      // 0 = [0..15], 1 = [16..31]
    const int l_blk = lane >> 1;                     // 0..15 (16 blocks = 512B/iter!)

    const int k_blocks   = K >> 5;
    const int a_k_blocks = a_row_stride >> 5;
    const int a_row_u4   = a_row_stride >> 4;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off   = w_col_off >> 5;
    const int g_w_n      = w_row_off + gl * w_group_row_stride + n;
    const int g_a_col_off = gl * a_group_off;
    const int g_a_kb_off  = g_a_col_off >> 5;
    const int g_c_col_off = gl * c_group_off;

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        W_fp8 + static_cast<size_t>(g_w_n) * w_cols_stride + w_col_off);
    const uint8_t* ws_row = W_scale + static_cast<size_t>(g_w_n >> 5) * w_k_blocks + w_kb_off;
    const uint4* a_base_u4 = reinterpret_cast<const uint4*>(A_fp8 + g_a_col_off);
    const uint8_t* as_base = A_scale + g_a_kb_off;

    const uint64_t evict_first = dev_evict_first_pol();

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    for (int kb = l_blk; kb < k_blocks; kb += 16) {
        const uint4 wv = dev_ld_u4_pol(w_row_u4 + kb * 2 + half, evict_first);
        const float ws = dev_ue8m0_to_float(__ldg(ws_row + kb));
        const float2 w0 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.x));
        const float2 w1 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.x >> 16));
        const float2 w2 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.y));
        const float2 w3 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.y >> 16));
        const float2 w4 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.z));
        const float2 w5 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.z >> 16));
        const float2 w6 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.w));
        const float2 w7 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(wv.w >> 16));

        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (mi < M) {
                const uint4 av = __ldg(a_base_u4 + static_cast<size_t>(mi) * a_row_u4 + kb * 2 + half);
                const float as = dev_ue8m0_to_float(__ldg(as_base + static_cast<size_t>(mi) * a_k_blocks + kb));
                const float2 a0 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.x));
                const float2 a1 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.x >> 16));
                const float2 a2 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.y));
                const float2 a3 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.y >> 16));
                const float2 a4 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.z));
                const float2 a5 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.z >> 16));
                const float2 a6 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.w));
                const float2 a7 = dev_fp8x2_e4m3_to_float2(static_cast<uint16_t>(av.w >> 16));
                float dot = fmaf(a0.x, w0.x, a0.y * w0.y);
                dot = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, dot));
                dot = fmaf(a2.x, w2.x, fmaf(a2.y, w2.y, dot));
                dot = fmaf(a3.x, w3.x, fmaf(a3.y, w3.y, dot));
                dot = fmaf(a4.x, w4.x, fmaf(a4.y, w4.y, dot));
                dot = fmaf(a5.x, w5.x, fmaf(a5.y, w5.y, dot));
                dot = fmaf(a6.x, w6.x, fmaf(a6.y, w6.y, dot));
                dot = fmaf(a7.x, w7.x, fmaf(a7.y, w7.y, dot));
                acc[mi] = fmaf(dot, ws * as, acc[mi]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < M) {
            float v = acc[mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(mi) * c_row_stride + g_c_col_off + n;
                if constexpr (OUT_BF16) {
                    static_cast<__nv_bfloat16*>(C_out)[idx] = __float2bfloat16(v);
                } else {
                    static_cast<float*>(C_out)[idx] = v;
                }
            }
        }
    }
}

// Small-M (M <= 16) Native Blackwell sm_121a MXFP8 x MXFP8 MMA (M_TILE=16, N_TILE=32/64, K_STEP=64)
// Reads W ONCE for all M = 1..16 tokens! Supports batched groups via blockIdx.z (wo_a)!
// 0-ULP BIT-IDENTICAL to 64x64 and 128x128 MMA kernels (identical K-order mma.m16n8k32)!
template <bool OUT_BF16, int N_TILE>
__global__ __launch_bounds__(128, 4) void rt_linear_mxfp8_mma_smallm_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride
) {
    constexpr int M_TILE = 16;
    constexpr int SM_STRIDE = 80; // 64 + 16B pad (zero bank conflicts)
    constexpr int N_WARP_TILES = (N_TILE / 4) / 8; // 1 for N_TILE=32, 2 for N_TILE=64
    constexpr int N_BLKS = N_TILE / 32;            // 1 or 2

    const int gl = static_cast<int>(blockIdx.z);
    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = warp_id * (N_TILE / 4);

    const int k_blocks = K >> 5;
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off = w_col_off >> 5;
    const int g_w_row_off = w_row_off + gl * w_group_row_stride;
    const int g_a_col_off = gl * a_group_off;
    const int g_a_kb_off  = g_a_col_off >> 5;
    const int g_c_col_off = gl * c_group_off;

    __shared__ __align__(16) uint8_t smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) uint8_t smB[2][N_TILE][SM_STRIDE];
    __shared__ uint8_t smSFA[2][M_TILE][2];
    __shared__ uint8_t smSFB[2][N_BLKS][2];

    float d0[N_WARP_TILES], d1[N_WARP_TILES], d2[N_WARP_TILES], d3[N_WARP_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) d0[ni] = d1[ni] = d2[ni] = d3[ni] = 0.0f;

    auto issue_pair = [&](int kb0, int buf) {
        // A: 16 rows x 4 uint4 = 64 copies
        if (threadIdx.x < 64) {
            const int r = static_cast<int>(threadIdx.x) >> 2;
            const int c16 = static_cast<int>(threadIdx.x) & 3;
            const int gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b(&smA[buf][r][c16 * 16],
                                 A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(&smA[buf][r][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // B: N_TILE rows x 4 uint4 = 128 or 256 copies
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < N_TILE * 4; u += 128) {
            const int r = u >> 2;
            const int c16 = u & 3;
            const int gn = n_cta + r;
            if (gn < N) {
                dev_cp_async_16b(&smB[buf][r][c16 * 16],
                                 W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb0 * 32 + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(&smB[buf][r][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < M_TILE) {
            const int gm = m_cta + static_cast<int>(threadIdx.x);
            if (gm < M) {
                const uint8_t* p = A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0;
                smSFA[buf][threadIdx.x][0] = __ldg(p);
                smSFA[buf][threadIdx.x][1] = __ldg(p + 1);
            } else {
                smSFA[buf][threadIdx.x][0] = 127u;
                smSFA[buf][threadIdx.x][1] = 127u;
            }
        }
        if (threadIdx.x < N_BLKS) {
            const int gn = n_cta + static_cast<int>(threadIdx.x) * 32;
            if (gn < N) {
                const uint8_t* p = W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0;
                smSFB[buf][threadIdx.x][0] = __ldg(p);
                smSFB[buf][threadIdx.x][1] = __ldg(p + 1);
            } else {
                smSFB[buf][threadIdx.x][0] = 127u;
                smSFB[buf][threadIdx.x][1] = 127u;
            }
        }
        dev_cp_async_commit();
    };

    const int n_pairs = k_blocks >> 1;
    int cur = 0;
    if (n_pairs > 0) {
        issue_pair(0, cur);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int step = 0; step < n_pairs; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_pairs) issue_pair((step + 1) * 2, nxt);

        const int sfb_idx = wn >> 5;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            const int r0 = g;
            const int r1 = g + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][k_off + t * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][k_off + t * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][k_off + 16 + t * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][k_off + 16 + t * 4]);
            const uint32_t sfa = smSFA[cur][(t & 1) ? r1 : r0][ks];
            const uint32_t sfb = smSFB[cur][sfb_idx][ks];

            #pragma unroll
            for (int ni = 0; ni < N_WARP_TILES; ++ni) {
                const int col = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][k_off + t * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][k_off + 16 + t * 4]);
                dev_mma_m16n8k32_e4m3_e4m3(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        if (step + 1 < n_pairs) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    // Handle optional odd trailing k_block (if (K/32) is odd)
    if (k_blocks & 1) {
        const int kb = k_blocks - 1;
        __syncthreads();
        if (threadIdx.x < 32) {
            const int r = static_cast<int>(threadIdx.x) >> 1;
            const int c16 = static_cast<int>(threadIdx.x) & 1;
            const int gm = m_cta + r;
            uint4 v = (gm < M) ? __ldg(reinterpret_cast<const uint4*>(
                A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + kb * 32 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smA[0][r][c16 * 16]) = v;
        }
        for (int u = static_cast<int>(threadIdx.x); u < N_TILE * 2; u += 128) {
            const int r = u >> 1;
            const int c16 = u & 1;
            const int gn = n_cta + r;
            uint4 v = (gn < N) ? __ldg(reinterpret_cast<const uint4*>(
                W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb * 32 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smB[0][r][c16 * 16]) = v;
        }
        if (threadIdx.x < M_TILE) {
            const int gm = m_cta + static_cast<int>(threadIdx.x);
            smSFA[0][threadIdx.x][0] = (gm < M) ? __ldg(A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb) : 127u;
        }
        if (threadIdx.x < N_BLKS) {
            const int gn = n_cta + static_cast<int>(threadIdx.x) * 32;
            smSFB[0][threadIdx.x][0] = (gn < N) ? __ldg(W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb) : 127u;
        }
        __syncthreads();
        const int r0 = g, r1 = g + 8;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[0][r0][t * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[0][r1][t * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[0][r0][16 + t * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[0][r1][16 + t * 4]);
        const uint32_t sfa = smSFA[0][(t & 1) ? r1 : r0][0];
        const uint32_t sfb = smSFB[0][wn >> 5][0];
        #pragma unroll
        for (int ni = 0; ni < N_WARP_TILES; ++ni) {
            const int col = wn + ni * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[0][col][t * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[0][col][16 + t * 4]);
            dev_mma_m16n8k32_e4m3_e4m3(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }

    const int gr0 = m_cta + g;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int ni = 0; ni < N_WARP_TILES; ++ni) {
        const int c0 = n_cta + wn + ni * 8 + t * 2;
        if (c0 + 1 < N) {
            if (gr0 < M) {
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0) =
                        __floats2bfloat162_rn(d0[ni], d1[ni]);
                } else {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0;
                    dst[0] = d0[ni]; dst[1] = d1[ni];
                }
            }
            if (gr1 < M) {
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0) =
                        __floats2bfloat162_rn(d2[ni], d3[ni]);
                } else {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0;
                    dst[0] = d2[ni]; dst[1] = d3[ni];
                }
            }
        }
    }
}

// Pass 7A: 2-Stage cp.async.cg.L2::cache_hint Multi-Warp Blackwell MXFP8 Decode MMA (`mma.m16n8k32.e4m3.e4m3`)
// - Overlaps DRAM W_fp8 streaming (evict_first) + A_fp8 (evict_last) with Tensor Core MMA via 2-stage cp.async!
// - Covers ALL M = 1..96 in a SINGLE grid.y=1 pass (eliminates M=96 grid.y=2 double DRAM reads on wq_b/wo_b!)
// - Optional FUSE_FP8_QUANT (N_TILE == 32): fuses Block-32 MXFP8 quant into wo_a epilogue (0B extra SMEM, -40 launches!)
// - Optional DUAL_OUT: fuses wq_a + wkv (same A_fp8 input) into 1 launch (-40 launches + zero wkv tail wave!)
// - 0-ULP BIT-EXACT to rt_linear_mxfp8_mma_smallm_kernel & rt_linear_mxfp8_mma_tiled_kernel!
// Pass 7A-Final: 2-Stage cp.async.cg.L2::cache_hint Multi-Warp Blackwell MXFP8 Decode MMA (`mma.m16n8k32.e4m3.e4m3`)
// - Overlaps DRAM W_fp8 streaming (evict_first) + A_fp8 (evict_last) with Tensor Core MMA via 2-stage cp.async!
// - Covers ALL M = 1..96 in a SINGLE grid.y=1 pass (eliminates M=96 grid.y=2 double DRAM reads on wq_b/wo_b!)
// - Optional FUSE_FP8_QUANT (N_TILE == 32): fuses Block-32 MXFP8 quant into wo_a epilogue (0B extra SMEM, -40 launches!)
// - Optional DUAL_OUT: fuses wq_a + wkv (same A_fp8 input) into 1 launch (-40 launches + zero wkv tail wave!)
// - 0-ULP BIT-EXACT to rt_linear_mxfp8_mma_smallm_kernel & rt_linear_mxfp8_mma_tiled_kernel!
template <bool OUT_BF16, int M_WARPS, int N_WARPS, int K_BLKS_STEP = 8, int N_SUB = 1,
          bool FUSE_FP8_QUANT = false, bool DUAL_OUT = false>
__global__ __launch_bounds__(M_WARPS * N_WARPS * 32, (M_WARPS * N_WARPS <= 4 ? 4 : (M_WARPS * N_WARPS <= 8 ? 3 : 2)))
void rt_linear_mxfp8_tc_decode_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out  = nullptr,
    const uint8_t* __restrict__ W2_fp8   = nullptr,
    const uint8_t* __restrict__ W2_scale = nullptr,
    void* __restrict__ C2_out            = nullptr,
    int N2                               = 0
) {
    static_assert(K_BLKS_STEP == 4 || K_BLKS_STEP == 8);
    static_assert(!FUSE_FP8_QUANT || (N_WARPS * N_SUB * 8 == 32));
    constexpr int M_TILE    = M_WARPS * 16;
    constexpr int N_TILE    = N_WARPS * N_SUB * 8;
    constexpr int K_U4      = K_BLKS_STEP * 2; // 8 (128B) or 16 (256B)
    constexpr int K_U4_SH   = (K_BLKS_STEP == 8) ? 4 : 3;
    constexpr int K_SC_SH   = (K_BLKS_STEP == 8) ? 3 : 2;
    constexpr int TOTAL_W   = M_WARPS * N_WARPS;
    constexpr int THREADS   = TOTAL_W * 32;
    constexpr int LANES_PER_ROW = K_U4; // 8 or 16 lanes cover 1 entire row per step!
    constexpr int ROWS_PER_STEP = THREADS / LANES_PER_ROW;

    const int gl    = static_cast<int>(blockIdx.z);
    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    int n_cta       = static_cast<int>(blockIdx.x) * N_TILE;
    if constexpr (DUAL_OUT) {
        if (n_cta >= N) {
            n_cta       -= N;
            W_fp8        = W2_fp8;
            W_scale      = W2_scale;
            C_out        = C2_out;
            N            = N2;
            c_row_stride = N2;
        }
    }
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int mw      = warp_id / N_WARPS; // 0 .. M_WARPS - 1
    const int nw      = warp_id % N_WARPS; // 0 .. N_WARPS - 1
    const int lane    = tid & 31;
    const int my_row  = tid >> K_U4_SH;    // 0 .. ROWS_PER_STEP - 1
    const int hl      = tid & (K_U4 - 1);  // 0 .. K_U4 - 1
    const int g       = lane >> 2;         // 0 .. 7
    const int t       = lane & 3;          // 0 .. 3

    const int k_blocks    = K >> 5;
    const int a_k_blocks  = a_row_stride >> 5;
    const int w_k_blocks  = w_cols_stride >> 5;
    const int w_kb_off    = w_col_off >> 5;
    const int g_w_row_off = w_row_off + gl * w_group_row_stride;
    const int g_a_col_off = gl * a_group_off;
    const int g_a_kb_off  = g_a_col_off >> 5;
    const int g_c_col_off = gl * c_group_off;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) union {
        struct {
            uint4 smA[2][M_TILE][K_U4];
            uint4 smB[2][N_TILE][K_U4];
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
    } sm;
    __shared__ uint8_t smSFA[2][M_TILE][K_BLKS_STEP];
    __shared__ uint8_t smSFB[2][K_BLKS_STEP]; // N_TILE <= 32 & aligned -> 1 W_scale row per CTA!

    if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            const int r = m_valid + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            sm.p.smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            sm.p.smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
        const int pad_sc = (M_TILE - m_valid) * K_BLKS_STEP;
        for (int u = tid; u < pad_sc; u += THREADS) {
            const int r = m_valid + (u >> K_SC_SH);
            const int s = u & (K_BLKS_STEP - 1);
            smSFA[0][r][s] = 127u;
            smSFA[1][r][s] = 127u;
        }
    }

    const int ws_row = (g_w_row_off + n_cta) >> 5;

    auto issue_stage = [&](int kb0, int buf) {
        const int rem    = min(K_BLKS_STEP, k_blocks - kb0);
        const int rem_u4 = rem * 2;
        if (rem == K_BLKS_STEP) {
            const int tot_a_u4 = m_valid * K_U4;
            for (int u = tid; u < tot_a_u4; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                dev_cp_async_16b_pol(
                    &sm.p.smA[buf][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16,
                    el);
            }
        } else {
            const int tot_a_u4 = m_valid * rem_u4;
            for (int u = tid; u < tot_a_u4; u += THREADS) {
                const int r   = u / rem_u4;
                const int c16 = u - r * rem_u4;
                dev_cp_async_16b_pol(
                    &sm.p.smA[buf][r][c16 ^ (r & 7)],
                    A_fp8 + static_cast<size_t>(m_cta + r) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16,
                    el);
            }
        }
        if (hl < rem_u4) {
            #pragma unroll
            for (int lr = my_row; lr < N_TILE; lr += ROWS_PER_STEP) {
                const int gn = n_cta + lr;
                if (gn < N) {
                    dev_cp_async_16b_pol(
                        &sm.p.smB[buf][lr][hl ^ (lr & 7)],
                        W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb0 * 32 + hl * 16,
                        ef);
                } else {
                    sm.p.smB[buf][lr][hl ^ (lr & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        dev_cp_async_commit();
        const int tot_a_sc = m_valid * rem;
        for (int u = tid; u < tot_a_sc; u += THREADS) {
            const int r = (rem == K_BLKS_STEP) ? (u >> K_SC_SH) : (u / rem);
            const int s = (rem == K_BLKS_STEP) ? (u & (K_BLKS_STEP - 1)) : (u - r * rem);
            smSFA[buf][r][s] = __ldg(A_scale + static_cast<size_t>(m_cta + r) * a_k_blocks + g_a_kb_off + kb0 + s);
        }
        if (tid < rem) {
            smSFB[buf][tid] = __ldg(W_scale + static_cast<size_t>(ws_row) * w_k_blocks + w_kb_off + kb0 + tid);
        }
    };

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) d0[ns] = d1[ns] = d2[ns] = d3[ns] = 0.0f;

    const int ar      = mw * 16 + (lane & 15);
    const int a_lc    = lane >> 4;
    const int r0_sc   = mw * 16 + g;
    const int sfa_row = (t & 1) ? (r0_sc + 8) : r0_sc;
    const int n_warp_base = nw * (N_SUB * 8);

    const int n_steps = (k_blocks + K_BLKS_STEP - 1) / K_BLKS_STEP;
    if (n_steps > 0) {
        issue_stage(0, 0);
    }

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int kb0 = step * K_BLKS_STEP;
        const int rem = min(K_BLKS_STEP, k_blocks - kb0);

        if (step + 1 < n_steps) {
            issue_stage((step + 1) * K_BLKS_STEP, nxt);
            dev_cp_async_wait_n<1>();
        } else {
            dev_cp_async_wait0();
        }
        if constexpr (TOTAL_W > 1) __syncthreads(); else __syncwarp();

        if (rem == K_BLKS_STEP) {
            #pragma unroll
            for (int kb_in = 0; kb_in < K_BLKS_STEP; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                const int ac = kb_in * 2 + a_lc;
                dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][ac ^ (ar & 7)]);
                const uint32_t sfa = smSFA[cur][sfa_row][kb_in];
                const uint32_t sfb = smSFB[cur][kb_in];
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    const int col_w = n_warp_base + ns * 8 + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                    dev_mma_m16n8k32_e4m3_e4m3(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        } else {
            for (int kb_in = 0; kb_in < rem; ++kb_in) {
                uint32_t a0, a1, a2, a3;
                const int ac = kb_in * 2 + a_lc;
                dev_ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[cur][ar][ac ^ (ar & 7)]);
                const uint32_t sfa = smSFA[cur][sfa_row][kb_in];
                const uint32_t sfb = smSFB[cur][kb_in];
                #pragma unroll
                for (int ns = 0; ns < N_SUB; ++ns) {
                    const int col_w = n_warp_base + ns * 8 + g;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 0) ^ (col_w & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.p.smB[cur][col_w][(kb_in * 2 + 1) ^ (col_w & 7)])[t];
                    dev_mma_m16n8k32_e4m3_e4m3(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }

        if (step + 1 < n_steps) {
            if constexpr (TOTAL_W > 1) __syncthreads(); else __syncwarp();
        }
    }

    if constexpr (FUSE_FP8_QUANT) {
        __syncthreads();
        const int lr0 = mw * 16 + g;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ns = 0; ns < N_SUB; ++ns) {
            const int lc0 = n_warp_base + ns * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[ns], d1[ns]);
            *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[ns], d3[ns]);
        }
        __syncthreads();
        const int c_k_blocks = c_row_stride >> 5;
        const int g_c_kb_off = g_c_col_off >> 5;
        const int q_grp = tid >> 3;
        const int q_sub = tid & 7;
        const int num_q_grps = THREADS >> 3;
        const unsigned q_mask = 0xFFu << ((tid & 24));
        for (int r = q_grp; r < m_valid; r += num_q_grps) {
            const int gm = m_cta + r;
            const uint2 bv = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][q_sub * 4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(q_mask, amax, 4));
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s);
            const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
            const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
            const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
            const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
            *reinterpret_cast<uint32_t*>(
                C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + n_cta + q_sub * 4) =
                q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (q_sub == 0) {
                C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (n_cta >> 5)] = s;
            }
        }
        return;
    }

    const int gr0 = m_cta + mw * 16 + g;
    const int gr1 = gr0 + 8;
    #pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
        const int c0 = n_cta + n_warp_base + ns * 8 + t * 2;
        if (c0 + 1 < N) {
            if (gr0 < M) {
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0) =
                        __floats2bfloat162_rn(d0[ns], d1[ns]);
                } else {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gr0) * c_row_stride + g_c_col_off + c0;
                    dst[0] = d0[ns]; dst[1] = d1[ns];
                }
            }
            if (gr1 < M) {
                if constexpr (OUT_BF16) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0) =
                        __floats2bfloat162_rn(d2[ns], d3[ns]);
                } else {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gr1) * c_row_stride + g_c_col_off + c0;
                    dst[0] = d2[ns]; dst[1] = d3[ns];
                }
            }
        }
    }
}

// High-Throughput 3-Stage cp.async Blackwell sm_121a MXFP8 x MXFP8 Tiled GEMM (128x128 & 64x64)
// Features:
//   - 3-stage cp.async.cg.L2::evict_last pipeline (49.9 KB SMEM -> 2 CTAs/SM = 16 warps/SM!)
//   - XOR-swizzled 64B SMEM + double-buffered B ldmatrix.x4 + 2D L2 CTA Swizzle
//   - Coalesced 16B SMEM epilogue with L2::evict_first full-line stores
//   - Optional 0-ULP fused Tail-64 RoPE (for wq_b -> eliminates rt_rope_tail64_bf16_kernel!)
//   - Optional 0-ULP fused Block-32 MXFP8 Quant (for wo_a -> eliminates d_o_mid_local_ + act_quant!)
template <bool OUT_BF16, int M_TILE, int N_TILE, bool FUSE_FP8_QUANT = false>
__global__ __launch_bounds__(256, 2) void rt_linear_mxfp8_mma_tiled_kernel(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    int M, int N, int K,
    int w_row_off, int w_col_off, int w_cols_stride,
    int a_row_stride, int a_group_off,
    int c_row_stride, int c_group_off,
    int w_group_row_stride,
    uint8_t* __restrict__ C_fp8_out = nullptr,
    uint8_t* __restrict__ C_sc_out = nullptr,
    bool c_evict_last = false
) {
    constexpr int STAGES = (M_TILE == 128 && N_TILE == 128) ? 3 : 2;
    constexpr int WM_SUB = (M_TILE / 4) / 16; // 1 for M_TILE=64, 2 for M_TILE=128
    constexpr int WN_SUB = (N_TILE / 2) / 8;  // 4 for N_TILE=64, 8 for N_TILE=128
    constexpr int N_BLKS = N_TILE / 32;       // 2 for N_TILE=64, 4 for N_TILE=128

    // 2D L2-cache-friendly CTA swizzle (panels of GROUP_M M-tiles reuse W & A in L2!)
    const int gl = static_cast<int>(blockIdx.z);
    const int grid_n = static_cast<int>(gridDim.x);
    const int grid_m = static_cast<int>(gridDim.y);
    const int lin = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int grp = lin / group_size;
    const int first_m = grp * GROUP_M;
    const int cur_gm = min(GROUP_M, grid_m - first_m);
    const int rem = lin - grp * group_size;
    const int bm = first_m + (rem % cur_gm);
    const int bn = rem / cur_gm;
    const int m_cta = bm * M_TILE;
    const int n_cta = bn * N_TILE;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int wm = (warp_id >> 1) * (M_TILE / 4);
    const int wn = (warp_id & 1) * (N_TILE / 2);
    const int k_blocks = K >> 5;
    const int a_k_blocks = a_row_stride >> 5;
    const int w_k_blocks = w_cols_stride >> 5;
    const int w_kb_off = w_col_off >> 5;
    const int g_w_row_off = w_row_off + gl * w_group_row_stride;
    const int g_a_col_off = gl * a_group_off;
    const int g_a_kb_off  = g_a_col_off >> 5;
    const int g_c_col_off = gl * c_group_off;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // 3-stage 64B-stride XOR-swizzled SMEM (49.9 KB for 128x128 -> 2 CTAs/SM = 16 warps/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[STAGES][M_TILE][4];
            uint4 smB[STAGES][N_TILE][4];
        } p;
        __nv_bfloat16 smC_bf[M_TILE][N_TILE];
        float         smC_f32[M_TILE / 2][N_TILE];
    } sm;
    __shared__ uint16_t smSFA[STAGES][M_TILE];
    __shared__ uint16_t smSFB[STAGES][N_BLKS];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    auto issue_pair = [&](int kb0, int buf) {
        #pragma unroll
        for (int u = tid; u < M_TILE * 4; u += 256) {
            const int r = u >> 2;
            const int c16 = u & 3;
            const int sw = c16 ^ (r & 3);
            const int gm = m_cta + r;
            if (gm < M) {
                if constexpr (STAGES == 3) {
                    dev_cp_async_16b_pol(&sm.p.smA[buf][r][sw],
                                         A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16, el);
                } else {
                    dev_cp_async_16b(&sm.p.smA[buf][r][sw],
                                     A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + kb0 * 32 + c16 * 16);
                }
            } else {
                sm.p.smA[buf][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int u = tid; u < N_TILE * 4; u += 256) {
            const int r = u >> 2;
            const int c16 = u & 3;
            const int sw = c16 ^ (r & 3);
            const int gn = n_cta + r;
            if (gn < N) {
                if constexpr (STAGES == 3) {
                    dev_cp_async_16b_pol(&sm.p.smB[buf][r][sw],
                                         W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb0 * 32 + c16 * 16, el);
                } else {
                    dev_cp_async_16b(&sm.p.smB[buf][r][sw],
                                     W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb0 * 32 + c16 * 16);
                }
            } else {
                sm.p.smB[buf][r][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            if (gm < M) {
                const uint8_t* p = A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb0;
                smSFA[buf][tid] = static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
            } else {
                smSFA[buf][tid] = 0x7F7Fu;
            }
        }
        if (tid < N_BLKS) {
            const int gn = n_cta + tid * 32;
            if (gn < N) {
                const uint8_t* p = W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb0;
                smSFB[buf][tid] = static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
            } else {
                smSFB[buf][tid] = 0x7F7Fu;
            }
        }
    };

    const int n_pairs = k_blocks >> 1;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_pairs) issue_pair(s * 2, s);
    }

    const int wn_blk0 = wn >> 5;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    for (int step = 0; step < n_pairs; ++step) {
        const int cur = step % STAGES;
        const int pref = step + (STAGES - 1);
        if (pref < n_pairs) issue_pair(pref * 2, pref % STAGES);
        if constexpr (STAGES == 3) {
            if (step + 2 < n_pairs)      dev_cp_async_wait_n<2>();
            else if (step + 1 < n_pairs) dev_cp_async_wait_n<1>();
            else                         dev_cp_async_wait0();
        } else {
            if (step + 1 < n_pairs)      dev_cp_async_wait_n<1>();
            else                         dev_cp_async_wait0();
        }
        __syncthreads();

        uint32_t sfa_pk[WM_SUB];
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int r0 = wm + mi * 16 + g;
            sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0 + 8) : r0];
        }
        const uint32_t sfb_pk0 = smSFB[cur][wn_blk0];
        const uint32_t sfb_pk1 = (WN_SUB > 4) ? smSFB[cur][wn_blk0 + 1] : sfb_pk0;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t sfb_lo = (sfb_pk0 >> (ks * 8)) & 0xFFu;
            const uint32_t sfb_hi = (sfb_pk1 >> (ks * 8)) & 0xFFu;

            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB], sfa_v[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                const int ar = wm + mi * 16 + a_lane_r;
                const int ac = ks * 2 + a_lane_c;
                dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[cur][ar][ac ^ (ar & 3)]);
                sfa_v[mi] = (sfa_pk[mi] >> (ks * 8)) & 0xFFu;
            }
            uint32_t b0_0, b1_0, b0_1, b1_1;
            {
                const int br = wn + b_lane_r;
                const int bc = ks * 2 + b_lane_c;
                dev_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[cur][br][bc ^ (br & 3)]);
            }
            #pragma unroll
            for (int ni2 = 0; ni2 < WN_SUB / 2; ++ni2) {
                uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
                if (ni2 + 1 < WN_SUB / 2) {
                    const int br = wn + (ni2 + 1) * 16 + b_lane_r;
                    const int bc = ks * 2 + b_lane_c;
                    dev_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.smB[cur][br][bc ^ (br & 3)]);
                }
                const uint32_t sfb_v = (ni2 < 2) ? sfb_lo : sfb_hi;
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    dev_mma_m16n8k32_e4m3_e4m3(
                        d0[mi][ni2 * 2 + 0], d1[mi][ni2 * 2 + 0], d2[mi][ni2 * 2 + 0], d3[mi][ni2 * 2 + 0],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                    dev_mma_m16n8k32_e4m3_e4m3(
                        d0[mi][ni2 * 2 + 1], d1[mi][ni2 * 2 + 1], d2[mi][ni2 * 2 + 1], d3[mi][ni2 * 2 + 1],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
                }
                if (ni2 + 1 < WN_SUB / 2) {
                    b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                }
            }
        }
        __syncthreads();
    }

    if (k_blocks & 1) {
        const int kb = k_blocks - 1;
        dev_cp_async_wait0();
        __syncthreads();
        for (int u = tid; u < M_TILE * 2; u += 256) {
            const int r = u >> 1, c16 = u & 1, gm = m_cta + r;
            uint4 v = (gm < M) ? __ldg(reinterpret_cast<const uint4*>(
                A_fp8 + static_cast<size_t>(gm) * a_row_stride + g_a_col_off + kb * 32 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            sm.p.smA[0][r][c16 ^ (r & 3)] = v;
        }
        for (int u = tid; u < N_TILE * 2; u += 256) {
            const int r = u >> 1, c16 = u & 1, gn = n_cta + r;
            uint4 v = (gn < N) ? __ldg(reinterpret_cast<const uint4*>(
                W_fp8 + static_cast<size_t>(g_w_row_off + gn) * w_cols_stride + w_col_off + kb * 32 + c16 * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            sm.p.smB[0][r][c16 ^ (r & 3)] = v;
        }
        if (tid < M_TILE) {
            const int gm = m_cta + tid;
            smSFA[0][tid] = (gm < M) ? __ldg(A_scale + static_cast<size_t>(gm) * a_k_blocks + g_a_kb_off + kb) : 127u;
        }
        if (tid < N_BLKS) {
            const int gn = n_cta + tid * 32;
            smSFB[0][tid] = (gn < N) ? __ldg(W_scale + static_cast<size_t>((g_w_row_off + gn) >> 5) * w_k_blocks + w_kb_off + kb) : 127u;
        }
        __syncthreads();
        const uint32_t sfb_lo = smSFB[0][wn_blk0] & 0xFFu;
        const uint32_t sfb_hi = (WN_SUB > 4) ? (smSFB[0][wn_blk0 + 1] & 0xFFu) : sfb_lo;
        uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB], sfa_v[WM_SUB];
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int ar = wm + mi * 16 + a_lane_r;
            dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm.p.smA[0][ar][a_lane_c ^ (ar & 3)]);
            const int r0 = wm + mi * 16 + g;
            sfa_v[mi] = smSFA[0][(t & 1) ? (r0 + 8) : r0] & 0xFFu;
        }
        #pragma unroll
        for (int ni2 = 0; ni2 < WN_SUB / 2; ++ni2) {
            const int br = wn + ni2 * 16 + b_lane_r;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            dev_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.smB[0][br][b_lane_c ^ (br & 3)]);
            const uint32_t sfb_v = (ni2 < 2) ? sfb_lo : sfb_hi;
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                dev_mma_m16n8k32_e4m3_e4m3(
                    d0[mi][ni2 * 2 + 0], d1[mi][ni2 * 2 + 0], d2[mi][ni2 * 2 + 0], d3[mi][ni2 * 2 + 0],
                    a0[mi], a1[mi], a2[mi], a3[mi], b0_0, b1_0, sfa_v[mi], sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(
                    d0[mi][ni2 * 2 + 1], d1[mi][ni2 * 2 + 1], d2[mi][ni2 * 2 + 1], d3[mi][ni2 * 2 + 1],
                    a0[mi], a1[mi], a2[mi], a3[mi], b0_1, b1_1, sfa_v[mi], sfb_v);
            }
        }
        __syncthreads();
    }

    // Coalesced 16B SMEM Epilogue + Optional Fused Tail-64 RoPE / Fused Block-32 MXFP8 Quant!
    if constexpr (OUT_BF16) {
        #pragma unroll
        for (int mi = 0; mi < WM_SUB; ++mi) {
            const int lr0 = wm + mi * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int lc0 = wn + ni * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr0][lc0]) = __floats2bfloat162_rn(d0[mi][ni], d1[mi][ni]);
                *reinterpret_cast<__nv_bfloat162*>(&sm.smC_bf[lr1][lc0]) = __floats2bfloat162_rn(d2[mi][ni], d3[mi][ni]);
            }
        }
        __syncthreads();

        // Optional 0-ULP fused Block-32 MXFP8 Quant in SMEM (compile-time templated -> 0B stack frame!)
        if constexpr (FUSE_FP8_QUANT) {
            constexpr int N_B32 = N_TILE >> 5;
            const int c_k_blocks = c_row_stride >> 5;
            const int g_c_kb_off = g_c_col_off >> 5;
            const int q_grp = tid >> 3; // 0..31 (32 groups of 8 threads!)
            const int q_sub = tid & 7;  // 0..7  (4 BF16s/thread = 32 elems!)
            const int total_b = M_TILE * N_B32;
            for (int bi = q_grp; bi < total_b; bi += 32) {
                const int r = bi / N_B32;
                const int nb = bi - r * N_B32;
                const int gm = m_cta + r;
                const int gn_blk = n_cta + nb * 32;
                const bool valid = (gm < M && gn_blk < N);
                float2 f0 = make_float2(0.0f, 0.0f);
                float2 f1 = make_float2(0.0f, 0.0f);
                float amax = 0.0f;
                if (valid) {
                    const int lc = nb * 32 + q_sub * 4;
                    const uint2 bv = *reinterpret_cast<const uint2*>(&sm.smC_bf[r][lc]);
                    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                    amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                }
                // Unconditional full-warp 8-lane butterfly reduction (legal CUDA warp participation for odd M!)
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                if (valid) {
                    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
                    const float inv_s = dev_ue8m0_to_inv_float(s);
                    const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
                    const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
                    const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
                    const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
                    *reinterpret_cast<uint32_t*>(
                        C_fp8_out + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn_blk + q_sub * 4) =
                        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    if (q_sub == 0) {
                        C_sc_out[static_cast<size_t>(gm) * c_k_blocks + g_c_kb_off + (gn_blk >> 5)] = s;
                    }
                }
            }
        } else {
            constexpr int ROW_U4 = N_TILE / 8; // 16 for N128, 8 for N64
            const uint4* smC4 = reinterpret_cast<const uint4*>(&sm.smC_bf[0][0]);
            #pragma unroll
            for (int u = tid; u < M_TILE * ROW_U4; u += 256) {
                const int r = u / ROW_U4;
                const int c8 = u - r * ROW_U4;
                const int gm = m_cta + r;
                const int gn = n_cta + c8 * 8;
                if (gm < M && gn + 7 < N) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(
                        static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                        smC4[u], ef);
                } else if (gm < M && gn < N) {
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                    for (int k = 0; k < 8 && gn + k < N; ++k) dst[k] = sm.smC_bf[r][c8 * 8 + k];
                }
            }
        }
    } else {
        // FP32 output: 2-half coalesced 16B float4 evict_first epilogue (fits in 32 KB SMEM!)
        constexpr int HALF_M = M_TILE / 2;
        constexpr int ROW_F4 = N_TILE / 4; // 32 for N128, 16 for N64
        const int mw_grp = warp_id >> 2;   // 0 (top half) or 1 (bottom half)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (mw_grp == half) {
                const int wm_loc = ((warp_id >> 1) & 1) * (M_TILE / 4);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    const int lr0 = wm_loc + mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < WN_SUB; ++ni) {
                        const int lc0 = wn + ni * 8 + t * 2;
                        sm.smC_f32[lr0][lc0 + 0] = d0[mi][ni];
                        sm.smC_f32[lr0][lc0 + 1] = d1[mi][ni];
                        sm.smC_f32[lr1][lc0 + 0] = d2[mi][ni];
                        sm.smC_f32[lr1][lc0 + 1] = d3[mi][ni];
                    }
                }
            }
            __syncthreads();
            const uint64_t c_pol = c_evict_last ? el : ef;
            const float4* smF4 = reinterpret_cast<const float4*>(&sm.smC_f32[0][0]);
            #pragma unroll
            for (int u = tid; u < HALF_M * ROW_F4; u += 256) {
                const int r = u / ROW_F4;
                const int c4 = u - r * ROW_F4;
                const int gm = m_cta + half * HALF_M + r;
                const int gn = n_cta + c4 * 4;
                if (gm < M && gn + 3 < N) {
                    dev_st_f4_cg_pol(reinterpret_cast<float4*>(
                        static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn),
                        smF4[u], c_pol);
                } else if (gm < M && gn < N) {
                    float* dst = static_cast<float*>(C_out) + static_cast<size_t>(gm) * c_row_stride + g_c_col_off + gn;
                    for (int k = 0; k < 4 && gn + k < N; ++k) dst[k] = sm.smC_f32[r][c4 * 4 + k];
                }
            }
            if (half == 0) __syncthreads();
        }
    }
}

thread_local bool g_tl_linear_cfg_override_active = false;
thread_local bool g_tl_lin_tc_decode_gemv_override = true;
thread_local int  g_tl_binv_exact_override = 0;
thread_local bool g_tl_prefill_attn_opt_override = true;

struct ScopedLinearCfgOverride {
    bool prev_active;
    bool prev_tc_gemv;
    int  prev_binv;
    bool prev_pf_attn;
    ScopedLinearCfgOverride(bool tc_gemv, int binv_val, bool pf_attn) noexcept
        : prev_active(g_tl_linear_cfg_override_active),
          prev_tc_gemv(g_tl_lin_tc_decode_gemv_override),
          prev_binv(g_tl_binv_exact_override),
          prev_pf_attn(g_tl_prefill_attn_opt_override) {
        g_tl_linear_cfg_override_active = true;
        g_tl_lin_tc_decode_gemv_override = tc_gemv;
        g_tl_binv_exact_override = binv_val;
        g_tl_prefill_attn_opt_override = pf_attn;
    }
    ~ScopedLinearCfgOverride() noexcept {
        g_tl_linear_cfg_override_active = prev_active;
        g_tl_lin_tc_decode_gemv_override = prev_tc_gemv;
        g_tl_binv_exact_override = prev_binv;
        g_tl_prefill_attn_opt_override = prev_pf_attn;
    }
};

cudaError_t launch_linear_fp8_prequant(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const Fp8WeightView& w,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off, int w_col_off,
    cudaStream_t stream,
    int groups = 1,
    int a_row_stride = 0,
    int a_group_off = 0,
    int c_row_stride = 0,
    int c_group_off = 0,
    int w_group_row_stride = 0,
    uint8_t* c_fp8_out = nullptr,
    uint8_t* c_sc_out = nullptr,
    bool c_evict_last = false,
    bool force_prefill_kernels = false
) {
    if (a_row_stride == 0) a_row_stride = K;
    if (c_row_stride == 0) c_row_stride = N;

    const bool aligned_mma = ((N & 31) == 0) && ((K & 31) == 0) &&
                             ((w_row_off & 31) == 0) && ((w_col_off & 31) == 0) &&
                             ((w.cols & 31) == 0) && ((a_row_stride & 31) == 0) &&
                             ((a_group_off & 31) == 0) && ((w_group_row_stride & 31) == 0) &&
                             ((reinterpret_cast<uintptr_t>(w.weight) & 15u) == 0u);
    const int eff_binv = g_tl_linear_cfg_override_active
        ? g_tl_binv_exact_override : env_batch_invariant_exact();
    const bool eff_tc_gemv = g_tl_linear_cfg_override_active
        ? g_tl_lin_tc_decode_gemv_override : env_tc_decode_gemv();
    const bool aligned_k128_opt = aligned_mma && (M >= 129) && env_prefill_opt_enabled() &&
                                  (eff_binv == 0 || (eff_binv == 1 && M > 1024)) &&
                                  ((K & 63) == 0) && ((w_col_off & 63) == 0) &&
                                  ((w.cols & 63) == 0) && ((a_row_stride & 63) == 0) &&
                                  ((a_group_off & 63) == 0) &&
                                  ((reinterpret_cast<uintptr_t>(d_act_scale) & 1u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(w.scale) & 1u) == 0u);
    if (aligned_k128_opt && c_fp8_out != nullptr && c_sc_out != nullptr && out_bf16 && N >= 128) {
        dim3 grid((N + 127) / 128, (M + 63) / 64, groups);
        rt_prefill_linear_mxfp8_64x128_k128_kernel<true, true><<<grid, 256, 0, stream>>>(
            d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
            M, N, K, w_row_off, w_col_off, w.cols,
            a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
            c_fp8_out, c_sc_out, false);
        return cudaPeekAtLastError();
    }
    if (aligned_mma && c_fp8_out != nullptr && c_sc_out != nullptr && out_bf16) {
        if (!force_prefill_kernels && M >= 1 && M <= 128 && eff_tc_gemv) {
            if (M <= 16) {
                dim3 grid((N + 31) / 32, 1, groups);
                rt_linear_mxfp8_tc_decode_kernel<true, 1, 4, 8, 1, true><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                    c_fp8_out, c_sc_out);
            } else if (M <= 32) {
                dim3 grid((N + 31) / 32, 1, groups);
                rt_linear_mxfp8_tc_decode_kernel<true, 2, 4, 8, 1, true><<<grid, 256, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                    c_fp8_out, c_sc_out);
            } else if (M <= 64) {
                dim3 grid((N + 31) / 32, 1, groups);
                rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1, true><<<grid, 512, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                    c_fp8_out, c_sc_out);
            } else if (M <= 96) {
                dim3 grid((N + 31) / 32, 1, groups);
                rt_linear_mxfp8_tc_decode_kernel<true, 6, 2, 4, 2, true><<<grid, 384, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                    c_fp8_out, c_sc_out);
            } else {
                // Pass 15M: Close M=97..128 dead zone via 2x64 M-tiled tc_decode!
                dim3 grid((N + 31) / 32, (M + 63) / 64, groups);
                rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1, true><<<grid, 512, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                    c_fp8_out, c_sc_out);
            }
            return cudaPeekAtLastError();
        }
        if (M <= 128 || N < 128 || (((N + 127) / 128) * ((M + 127) / 128) * groups < 36)) {
            dim3 grid((N + 63) / 64, (M + 63) / 64, groups);
            rt_linear_mxfp8_mma_tiled_kernel<true, 64, 64, true><<<grid, 256, 0, stream>>>(
                d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                M, N, K, w_row_off, w_col_off, w.cols,
                a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                c_fp8_out, c_sc_out);
        } else {
            dim3 grid((N + 127) / 128, (M + 127) / 128, groups);
            rt_linear_mxfp8_mma_tiled_kernel<true, 128, 128, true><<<grid, 256, 0, stream>>>(
                d_act_fp8, d_act_scale, w.weight, w.scale, nullptr,
                M, N, K, w_row_off, w_col_off, w.cols,
                a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                c_fp8_out, c_sc_out);
        }
        return cudaPeekAtLastError();
    }
    if (aligned_mma) {
        if (!force_prefill_kernels && M >= 1 && M <= 128 && eff_tc_gemv) {
            // Pass 7A-v4: Single-Buffered Native dev_ld_u4_pol (261 GB/s on GB10!) 256B-Burst Blackwell MXFP8 Decode MMA!
            if (M <= 16) {
                if (N <= 1536) {
                    dim3 grid((N + 15) / 16, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 1, 2, 8, 1><<<grid, 64, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 1, 2, 8, 1><<<grid, 64, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    dim3 grid((N + 31) / 32, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 1, 4, 8, 1><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 1, 4, 8, 1><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            } else if (M <= 32) {
                if (N <= 1536) {
                    dim3 grid((N + 15) / 16, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 2, 2, 8, 1><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 2, 2, 8, 1><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    dim3 grid((N + 31) / 32, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 2, 4, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 2, 4, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            } else if (M <= 64) {
                if (N <= 1536) {
                    dim3 grid((N + 15) / 16, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 4, 2, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 4, 2, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    dim3 grid((N + 31) / 32, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1><<<grid, 512, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 4, 4, 4, 1><<<grid, 512, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            } else if (M <= 96) {
                if (N <= 1536) {
                    dim3 grid((N + 15) / 16, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 6, 2, 4, 1><<<grid, 384, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 6, 2, 4, 1><<<grid, 384, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    dim3 grid((N + 31) / 32, 1, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 6, 2, 4, 2><<<grid, 384, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 6, 2, 4, 2><<<grid, 384, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            } else {
                // Pass 15M: Close M=97..128 dead zone via 2x64 M-tiled tc_decode!
                const int my = (M + 63) / 64;
                if (N <= 1536) {
                    dim3 grid((N + 15) / 16, my, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 4, 2, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 4, 2, 8, 1><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    dim3 grid((N + 31) / 32, my, groups);
                    if (out_bf16) rt_linear_mxfp8_tc_decode_kernel<true, 4, 4, 4, 1><<<grid, 512, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                    else          rt_linear_mxfp8_tc_decode_kernel<false, 4, 4, 4, 1><<<grid, 512, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            }
            return cudaPeekAtLastError();
        }
        if (!force_prefill_kernels && M <= 8) {
            dim3 block(32, 4);
            dim3 grid((N + 3) / 4, 1, groups);
            if (M == 1) {
                if (out_bf16) rt_linear_mxfp8_gemv_multi_kernel<true, 1><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                else          rt_linear_mxfp8_gemv_multi_kernel<false, 1><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
            } else if (M <= 4) {
                if (out_bf16) rt_linear_mxfp8_gemv_multi_kernel<true, 4><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                else          rt_linear_mxfp8_gemv_multi_kernel<false, 4><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
            } else {
                if (out_bf16) rt_linear_mxfp8_gemv_multi_kernel<true, 8><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                else          rt_linear_mxfp8_gemv_multi_kernel<false, 8><<<grid, block, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
            }
        } else if (!force_prefill_kernels && M <= 16) {
            if (N <= 1536) {
                dim3 grid((N + 31) / 32, (M + 15) / 16, groups);
                if (out_bf16) {
                    rt_linear_mxfp8_mma_smallm_kernel<true, 32><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    rt_linear_mxfp8_mma_smallm_kernel<false, 32><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            } else {
                dim3 grid((N + 63) / 64, (M + 15) / 16, groups);
                if (out_bf16) {
                    rt_linear_mxfp8_mma_smallm_kernel<true, 64><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    rt_linear_mxfp8_mma_smallm_kernel<false, 64><<<grid, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                }
            }
        } else if (!force_prefill_kernels && M <= 128 && (((N + 63) / 64) * ((M + 63) / 64) * groups < 36)) {
            // Keep all 48 GB10 SMs saturated on small-N projections (wkv=512, shared=576, wq_a=1280) at M=17..128!
            dim3 grid((N + 31) / 32, (M + 15) / 16, groups);
            if (out_bf16) {
                rt_linear_mxfp8_mma_smallm_kernel<true, 32><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
            } else {
                rt_linear_mxfp8_mma_smallm_kernel<false, 32><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols,
                    a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
            }
        } else {
            if (aligned_mma && (M >= 129) && env_prefill_opt_enabled() && prefill_cublaslt_allowed() &&
                env_prefill_superbatch() && groups == 1 && w_col_off == 0 &&
                a_row_stride == K && c_row_stride == N && w.cols == K && !w.cut_cols && !c_evict_last &&
                ((N & 15) == 0) && ((K & 31) == 0) && ((w_row_off & 31) == 0) &&
                (eff_binv == 0 || (eff_binv == 1 && M > 1024))) {
                bool fatal = false;
                cudaError_t fatal_err = cudaSuccess;
                const bool ok = ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out, out_bf16,
                    M, N, K, w_row_off, stream,
                    ds41::prefill_sb::frozen_rowsplit_config(), false, &fatal, &fatal_err,
                    /*allow_alloc=*/false);
                if (ok) {
                    ++g_tl_prefill_cublaslt_gemms;
                    return cudaPeekAtLastError();
                }
                if (fatal) {
                    const cudaError_t perr = cudaPeekAtLastError();
                    const cudaError_t ferr = (fatal_err != cudaSuccess) ? fatal_err
                                           : ((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure);
                    ds41_record_cublaslt_fatal(ferr);
                    return ferr;
                }
                if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
                    return perr;
                }
            } else if (!env_prefill_superbatch() && prefill_cublaslt_allowed() &&
                       aligned_k128_opt && out_bf16 && groups == 1 && w_col_off == 0 &&
                       a_row_stride == K && c_row_stride == N && w.cols == K && !w.cut_cols && !c_evict_last &&
                       (eff_binv == 0 || (eff_binv == 1 && M > 1024))) {
                bool fatal = false;
                cudaError_t fatal_err = cudaSuccess;
                const bool ok = ds41_prefill_try_cublaslt_mxfp8(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out, true,
                    M, N, K, w_row_off, stream, &fatal, &fatal_err,
                    /*allow_alloc=*/false);
                if (ok) {
                    ++g_tl_prefill_cublaslt_gemms;
                    return cudaPeekAtLastError();
                }
                if (fatal) {
                    const cudaError_t perr = cudaPeekAtLastError();
                    const cudaError_t ferr = (fatal_err != cudaSuccess) ? fatal_err
                                           : ((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure);
                    ds41_record_cublaslt_fatal(ferr);
                    return ferr;
                }
                if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
                    return perr;
                }
            }
            if (aligned_k128_opt && !out_bf16 && groups == 1 &&
                ds41::prefill_tma::try_launch_dense_fp32_tma(
                    d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                    M, N, K, w_row_off, w_col_off, w.cols, a_row_stride, c_row_stride,
                    c_evict_last, stream)) {
                return cudaPeekAtLastError();
            } else if (aligned_k128_opt && N >= 128 &&
                       (((N + 127) / 128) * ((M + 63) / 64) * groups >= 32)) {
                dim3 grid((N + 127) / 128, (M + 63) / 64, groups);
                if (out_bf16) {
                    rt_prefill_linear_mxfp8_64x128_k128_kernel<true, false><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                        nullptr, nullptr, false);
                } else {
                    rt_prefill_linear_mxfp8_64x128_k128_kernel<false, false><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                        nullptr, nullptr, c_evict_last);
                }
                return cudaPeekAtLastError();
            } else if (M <= 128 || N < 128 || (((N + 127) / 128) * ((M + 127) / 128) * groups < 36)) {
                dim3 grid((N + 63) / 64, (M + 63) / 64, groups);
                if (out_bf16) {
                    rt_linear_mxfp8_mma_tiled_kernel<true, 64, 64><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    rt_linear_mxfp8_mma_tiled_kernel<false, 64, 64><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                        nullptr, nullptr, c_evict_last);
                }
            } else {
                dim3 grid((N + 127) / 128, (M + 127) / 128, groups);
                if (out_bf16) {
                    rt_linear_mxfp8_mma_tiled_kernel<true, 128, 128><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride);
                } else {
                    rt_linear_mxfp8_mma_tiled_kernel<false, 128, 128><<<grid, 256, 0, stream>>>(
                        d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                        M, N, K, w_row_off, w_col_off, w.cols,
                        a_row_stride, a_group_off, c_row_stride, c_group_off, w_group_row_stride,
                        nullptr, nullptr, c_evict_last);
                }
            }
        }
    } else {
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, M);
        if (out_bf16) {
            rt_linear_mxfp8_gemv_kernel<true><<<grid, block, 0, stream>>>(
                d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                M, N, K, w_row_off, w_col_off, w.cols);
        } else {
            rt_linear_mxfp8_gemv_kernel<false><<<grid, block, 0, stream>>>(
                d_act_fp8, d_act_scale, w.weight, w.scale, d_out,
                M, N, K, w_row_off, w_col_off, w.cols);
        }
    }
    return cudaPeekAtLastError();
}

cudaError_t launch_linear_fp8(
    const __nv_bfloat16* d_x_bf16,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    const Fp8WeightView& w,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off, int w_col_off,
    cudaStream_t stream,
    bool force_prefill_kernels = false
) {
    launch_act_quant_mxfp8(d_x_bf16, d_act_fp8, d_act_scale, M, K, stream);
    return launch_linear_fp8_prequant(
        d_act_fp8, d_act_scale, w, d_out, out_bf16,
        M, N, K, w_row_off, w_col_off, stream,
        1, 0, 0, 0, 0, 0, nullptr, nullptr, false, force_prefill_kernels);
}

